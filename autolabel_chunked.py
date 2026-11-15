import argparse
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
MODEL_TO_LARS = {1: 11, 2: 12, 3: 13, 4: 14, 5: 15, 6: 16, 7: 17, 8: 19, 9: 1, 10: 3, 11: 5}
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

	ids = torch.zeros((h, w), dtype=torch.int64, device=masks.device)

	if len(masks) == 0:
		return ids

	bg_val = torch.full((h, w), float("-inf"), device=masks.device)
	fg_val = bg_val.clone()
	bg_idx = torch.zeros((h, w), dtype=torch.int64, device=masks.device)
	fg_idx = bg_idx.clone()

	for start in range(0, len(masks), chunk_size):
		prob = scores[start:start + chunk_size, None, None] * upsample(masks[start:start + chunk_size], padded_size, h, w)
		thing = isthing[start:start + chunk_size, None, None]
		bg_val, bg_idx = update_best(bg_val, bg_idx, prob * ~thing, start)
		fg_val, fg_idx = update_best(fg_val, fg_idx, prob * thing, start)

	segment_ids = torch.where(fg_val > 0.5, fg_idx, bg_idx)
	del bg_val, fg_val, bg_idx, fg_idx
	instances = {}

	for start in range(0, len(masks), chunk_size):
		binary = upsample(masks[start:start + chunk_size], padded_size, h, w) >= 0.5

		for k in range(len(binary)):
			assigned = segment_ids == start + k
			mask = assigned & binary[k]

			if not mask.any() or assigned.sum() < overlap_threshold * binary[k].sum():
				continue

			category = MODEL_TO_LARS[labels[start + k].item()]

			if isthing[start + k]:
				instances[category] = instances.get(category, 0) + 1
				ids[mask] = category + 65536 * instances[category]
			else:
				ids[mask] = category

	return ids


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("dataset")
	parser.add_argument("--model", default="/home/vid/wasrt/pansr-lars-swinl")
	parser.add_argument("--object-threshold", type=float, default=0.0)
	parser.add_argument("--overlap-threshold", type=float, default=0.0)
	parser.add_argument("--chunk-size", type=int, default=8)
	parser.add_argument("--overwrite", action="store_true")
	args = parser.parse_args()

	register_lars_metadata(["lars_train_panoptic", "lars_val_panoptic"])

	from pansr.hub import PanSRHF
	from pansr.modeling.pixel_decoder.pansr_encoder import MSDeformAttnTransformerEncoderLayer

	MSDeformAttnTransformerEncoderLayer.forward_ffn = chunked_ffn

	hf = PanSRHF.from_pretrained(args.model)
	model = hf.model.to(hf.cfg.MODEL.DEVICE).eval()

	images_dir = Path(args.dataset) / "images"
	out_dir = Path(args.dataset) / "panoptic_masks"
	out_dir.mkdir(exist_ok=True)
	paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

	for path in tqdm(paths):
		out_path = out_dir / (path.stem + ".png")

		if out_path.exists() and not args.overwrite:
			continue

		img = read_image(str(path), format=hf.cfg.INPUT.FORMAT)

		with torch.inference_mode():
			ids = predict(model, img, args.object_threshold, args.overlap_threshold, args.chunk_size).cpu().numpy()

		rgb = np.stack([ids & 255, (ids >> 8) & 255, (ids >> 16) & 255], axis=-1).astype(np.uint8)
		Image.fromarray(rgb, "RGB").save(out_path)


if __name__ == "__main__":
	main()