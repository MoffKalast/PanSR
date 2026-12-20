import argparse
import os
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from detectron2.data.detection_utils import read_image
from detectron2.structures import ImageList

from pansr.postprocess import panoptic_postprocess

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

FFN_TOKEN_CHUNK = 32768
IGNORE = 255


def chunked_ffn(self, src):
	return torch.cat([self.norm2(s + self.linear2(self.activation(self.linear1(s)))) for s in src.split(FFN_TOKEN_CHUNK, dim=1)], dim=1)


def run_postprocess(model, img, args):
	x = torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)), device=model.device).float()
	h, w = x.shape[-2:]
	images = ImageList.from_tensors([(x - model.pixel_mean) / model.pixel_std], model.size_divisibility)
	padded_size = images.tensor.shape[-2:]

	with torch.autocast("cuda", dtype=torch.float16):
		outputs, _ = model.sem_seg_head(model.backbone(images.tensor))

	masks = outputs["pred_masks"][0].float()
	raw = outputs.get("pred_masks_raw", outputs["pred_masks"])[0].float()
	boxes = model.box_postprocess(outputs["pred_boxes"][0].float(), *padded_size)
	logits = outputs["pred_logits"][0].float()
	del outputs

	def resize(m):
		return F.interpolate(m[None].float(), size=padded_size, mode="bilinear", align_corners=False)[0, :, :h, :w]

	return panoptic_postprocess(logits, masks, boxes, model.thing_ids, resize, raw_logits=raw, transform_eval=model.transform_eval, temperature=model.pano_temp, object_threshold=args.object_threshold, overlap_threshold=args.overlap_threshold, box_nms=args.box_nms, mask_nms=args.mask_nms, merge_contact=args.merge_contact, merge_evidence=args.merge_evidence, chunk_size=args.chunk_size, fill_void=args.fill_void if args.fill_void >= 0 else None)


def predict(model, img, args):
	result = run_postprocess(model, img, args)
	index = result["index"]
	semantic = torch.full(index.shape, IGNORE, dtype=torch.uint8, device=index.device)
	confidence = torch.zeros(index.shape, device=index.device)
	semantic_map = model.metadata.semantic_map

	for k in result["segments"]:
		mask = index == k
		semantic[mask] = semantic_map.get(result["labels"][k].item(), IGNORE)
		confidence[mask] = result["best"][mask]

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
				semantic, confidence = predict(model, resized, args)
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
	parser.add_argument("--model", default="/home/vid/pansr-lars-swinl", help="Hugging Face model folder or repo id, or a detectron2 checkpoint (.pth).")
	parser.add_argument("--config", default=None, help="Config for a .pth checkpoint. Default: config.yaml next to the checkpoint.")
	parser.add_argument("--object-threshold", type=float, default=0.0)
	parser.add_argument("--overlap-threshold", type=float, default=0.0)
	parser.add_argument("--chunk-size", type=int, default=8)
	parser.add_argument("--box-nms", type=float, default=None, help="Box IoU NMS among thing queries, 1 disables. Default: the model config's value.")
	parser.add_argument("--mask-nms", type=float, default=None, help="Suppress a thing query when this fraction of its mask is covered by a higher-scoring one, 1 disables. Default: the model config's value.")
	parser.add_argument("--merge-contact", type=float, default=None, help="Fraction of a fragment's border that must touch the larger instance it merges into. Default: the model config's value.")
	parser.add_argument("--merge-evidence", type=float, default=None, help="Mean unclipped mask probability of the larger instance over the fragment needed to merge, 1 disables merging. Default: the model config's value.")
	parser.add_argument("--fill-void", type=float, default=0.1, help="Give pixels that would be void to their best query (the per-pixel winner, or the best kept stuff query) where its score x mask probability is at least this. Negative disables.")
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

	from pansr.hub import load_pansr
	from pansr.modeling.pixel_decoder.pansr_encoder import MSDeformAttnTransformerEncoderLayer

	MSDeformAttnTransformerEncoderLayer.forward_ffn = chunked_ffn

	hf = load_pansr(args.model, args.config)
	model = hf.model.to(hf.cfg.MODEL.DEVICE).eval()

	for name in ("box_nms", "mask_nms", "merge_contact", "merge_evidence"):
		if getattr(args, name) is None:
			setattr(args, name, getattr(model, name))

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
