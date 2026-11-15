import argparse
import os
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import nms
from tqdm import tqdm

from detectron2.data import MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.structures import ImageList

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

MODEL_CLASSES = ["Boat/ship", "Row boat", "Paddle board", "Buoy", "Swimmer", "Animal", "Float", "Other", "Static obstacle", "Water", "Sky"]
MODEL_THING_IDS = [1, 2, 3, 4, 5, 6, 7, 8]
MODEL_TO_SEMANTIC = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 1, 11: 2}
IGNORE = 255
FFN_TOKEN_CHUNK = 32768


def register_lars_metadata(names):
	colors = [(0, 0, 0)] * len(MODEL_CLASSES)

	for name in names:
		meta = MetadataCatalog.get(name)

		if "thing_dataset_id_to_contiguous_id" in meta.as_dict():
			continue

		meta.set(thing_dataset_id_to_contiguous_id={i: i for i in MODEL_THING_IDS}, stuff_dataset_id_to_contiguous_id={i: i for i in range(1, 13)}, thing_classes=MODEL_CLASSES, thing_colors=colors, stuff_classes=MODEL_CLASSES, stuff_colors=colors)


def chunked_ffn(self, src):
	return torch.cat([self.norm2(s + self.linear2(self.activation(self.linear1(s)))) for s in src.split(FFN_TOKEN_CHUNK, dim=1)], dim=1)


def upsample(masks, padded_size, h, w):
	return F.interpolate(masks[None], size=padded_size, mode="bilinear", align_corners=False)[0, :, :h, :w].sigmoid()


def update_best(best_val, best_idx, prob, offset):
	val, idx = prob.max(0)
	better = val > best_val
	return torch.where(better, val, best_val), torch.where(better, idx + offset, best_idx)


def predict(model, img, object_threshold, overlap_threshold, chunk_size):
	x = torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)), device=model.device).float()
	h, w = x.shape[-2:]
	images = ImageList.from_tensors([(x - model.pixel_mean) / model.pixel_std], model.size_divisibility)
	padded_size = images.tensor.shape[-2:]

	with torch.autocast("cuda", dtype=torch.float16):
		outputs, _ = model.sem_seg_head(model.backbone(images.tensor))

	masks = outputs["pred_masks"][0].float()
	boxes = model.box_postprocess(outputs["pred_boxes"][0].float(), *padded_size)
	probs = outputs["pred_logits"][0].float().sigmoid()
	del outputs

	if model.transform_eval:
		probs = F.softmax(probs / model.pano_temp, dim=-1)

	scores, labels = probs.max(-1)
	thing_ids = torch.tensor(list(model.metadata.thing_dataset_id_to_contiguous_id.values()), device=labels.device)
	isthing = torch.isin(labels, thing_ids)
	nms_keep = torch.zeros_like(isthing)
	nms_keep[nms(boxes, scores, 0.75)] = True
	keep = labels.ne(model.sem_seg_head.num_classes) & (scores > object_threshold) & (nms_keep | ~isthing)
	scores, labels, isthing, masks = scores[keep], labels[keep], isthing[keep], masks[keep]

	semantic = torch.full((h, w), IGNORE, dtype=torch.uint8, device=masks.device)
	confidence = torch.zeros((h, w), device=masks.device)

	if len(masks) == 0:
		return semantic, confidence

	bg_val = torch.full((h, w), float("-inf"), device=masks.device)
	fg_val = bg_val.clone()
	bg_idx = torch.zeros((h, w), dtype=torch.int64, device=masks.device)
	fg_idx = bg_idx.clone()

	for start in range(0, len(masks), chunk_size):
		prob = scores[start:start + chunk_size, None, None] * upsample(masks[start:start + chunk_size], padded_size, h, w)
		thing = isthing[start:start + chunk_size, None, None]
		bg_val, bg_idx = update_best(bg_val, bg_idx, prob * ~thing, start)
		fg_val, fg_idx = update_best(fg_val, fg_idx, prob * thing, start)

	foreground = fg_val > 0.5
	segment_ids = torch.where(foreground, fg_idx, bg_idx)
	best = torch.where(foreground, fg_val, bg_val)
	del bg_val, fg_val, bg_idx, fg_idx, foreground

	for start in range(0, len(masks), chunk_size):
		binary = upsample(masks[start:start + chunk_size], padded_size, h, w) >= 0.5

		for k in range(len(binary)):
			assigned = segment_ids == start + k
			mask = assigned & binary[k]

			if not mask.any() or assigned.sum() < overlap_threshold * binary[k].sum():
				continue

			semantic[mask] = MODEL_TO_SEMANTIC.get(labels[start + k].item(), IGNORE)
			confidence[mask] = best[mask]

	return semantic, confidence


def label_image(model, img, args):
	h, w = img.shape[:2]
	scale = min(1.0, args.max_side / max(h, w))
	retries = 0

	while True:
		torch.cuda.empty_cache()
		size = (round(w * scale), round(h * scale))
		resized = img if scale == 1.0 else np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR))

		try:
			with torch.inference_mode():
				semantic, confidence = predict(model, resized, args.object_threshold, args.overlap_threshold, args.chunk_size)
			break
		except torch.cuda.OutOfMemoryError:
			scale *= 0.75
			retries += 1

			if max(h, w) * scale < args.min_side:
				raise

	semantic = semantic.cpu().numpy()
	confidence = (confidence.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

	if scale != 1.0:
		semantic = np.asarray(Image.fromarray(semantic).resize((w, h), Image.NEAREST))
		confidence = np.asarray(Image.fromarray(confidence).resize((w, h), Image.NEAREST))

	return semantic, confidence, scale, retries


def save_png(array, path):
	tmp = path.with_name(path.name + ".tmp")
	Image.fromarray(array).save(tmp, format="PNG")
	os.replace(tmp, path)


def main():
	parser = argparse.ArgumentParser(description="Label every image under a directory tree with eWaSR semantic classes (0 obstacle, 1 water, 2 sky, 255 ignore) and the teacher's per-pixel confidence.")
	parser.add_argument("root", help="Directory searched recursively for images, e.g. /storage/datasets/marine/distill.")
	parser.add_argument("--masks", default=None, help="Output tree for semantic masks. Default: <root>_semantic_masks next to root.")
	parser.add_argument("--confidence", default=None, help="Output tree for confidence maps (0-255). Default: <root>_confidence next to root.")
	parser.add_argument("--model", default="/home/vid/wasrt/pansr-lars-swinl")
	parser.add_argument("--object-threshold", type=float, default=0.0)
	parser.add_argument("--overlap-threshold", type=float, default=0.0)
	parser.add_argument("--chunk-size", type=int, default=8)
	parser.add_argument("--max-side", type=int, default=1920, help="Images with a longer side are downscaled before inference; labels are scaled back to the original size.")
	parser.add_argument("--min-side", type=int, default=480, help="Give up on an image when out-of-memory retries would shrink its longer side below this.")
	parser.add_argument("--shard", type=int, default=0)
	parser.add_argument("--num-shards", type=int, default=1)
	parser.add_argument("--overwrite", action="store_true")
	args = parser.parse_args()

	root = Path(args.root).resolve()
	mask_root = Path(args.masks) if args.masks else root.with_name(root.name + "_semantic_masks")
	conf_root = Path(args.confidence) if args.confidence else root.with_name(root.name + "_confidence")

	paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)[args.shard::args.num_shards]
	print("shard %d/%d: %d images, writing to %s and %s" % (args.shard, args.num_shards, len(paths), mask_root, conf_root), flush=True)

	register_lars_metadata(["lars_train_panoptic", "lars_val_panoptic"])

	from pansr.hub import PanSRHF
	from pansr.modeling.pixel_decoder.pansr_encoder import MSDeformAttnTransformerEncoderLayer

	MSDeformAttnTransformerEncoderLayer.forward_ffn = chunked_ffn

	hf = PanSRHF.from_pretrained(args.model)
	model = hf.model.to(hf.cfg.MODEL.DEVICE).eval()

	for path in tqdm(paths, mininterval=60):
		rel = path.relative_to(root).with_suffix(".png")
		mask_path = mask_root / rel

		if mask_path.exists() and not args.overwrite:
			continue

		try:
			img = read_image(str(path), format=hf.cfg.INPUT.FORMAT)
			semantic, confidence, scale, retries = label_image(model, img, args)
		except Exception:
			print("failed on %s" % path, flush=True)
			traceback.print_exc()
			continue

		if retries:
			print("labelled %s at %.0f%% scale after running out of memory" % (path, 100 * scale), flush=True)

		mask_path.parent.mkdir(parents=True, exist_ok=True)
		(conf_root / rel).parent.mkdir(parents=True, exist_ok=True)
		save_png(confidence, conf_root / rel)
		save_png(semantic, mask_path)


if __name__ == "__main__":
	main()
