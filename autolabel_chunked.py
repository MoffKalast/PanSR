import argparse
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
	ids = torch.zeros(index.shape, dtype=torch.int64, device=index.device)
	category_map = model.metadata.category_id_map
	instances = {}

	for k in result["segments"]:
		category = category_map[result["labels"][k].item()]
		mask = index == k

		if result["isthing"][k]:
			instances[category] = instances.get(category, 0) + 1
			ids[mask] = category + 65536 * instances[category]
		else:
			ids[mask] = category

	return ids


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("dataset")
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
	parser.add_argument("--overwrite", action="store_true")
	args = parser.parse_args()

	from pansr.hub import load_pansr
	from pansr.modeling.pixel_decoder.pansr_encoder import MSDeformAttnTransformerEncoderLayer

	MSDeformAttnTransformerEncoderLayer.forward_ffn = chunked_ffn

	hf = load_pansr(args.model, args.config)
	model = hf.model.to(hf.cfg.MODEL.DEVICE).eval()

	for name in ("box_nms", "mask_nms", "merge_contact", "merge_evidence"):
		if getattr(args, name) is None:
			setattr(args, name, getattr(model, name))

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
			ids = predict(model, img, args).cpu().numpy()

		rgb = np.stack([ids & 255, (ids >> 8) & 255, (ids >> 16) & 255], axis=-1).astype(np.uint8)
		Image.fromarray(rgb, "RGB").save(out_path)


if __name__ == "__main__":
	main()
