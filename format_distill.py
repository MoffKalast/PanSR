import argparse
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
OBSTACLE = 0
IGNORE = 255


def main():
	parser = argparse.ArgumentParser(description="Collect autolabelled images into one flat LaRS-style directory (images/, semantic_masks/, image_list.txt) using symlinks.")
	parser.add_argument("root", help="The image tree given to autolabel_semantic.py, e.g. /storage/datasets/marine/distill.")
	parser.add_argument("output", help="Directory to create, e.g. /storage/datasets/marine/distill_formatted.")
	parser.add_argument("--masks", default=None, help="Default: <root>_semantic_masks next to root.")
	parser.add_argument("--confidence", default=None, help="Default: <root>_confidence next to root.")
	parser.add_argument("--sources", nargs="*", default=None, help="Top-level subdirectories to include. All if omitted.")
	parser.add_argument("--threshold", type=float, default=0.0, help="Pixels where the teacher's confidence is below this (0-1) become ignore.")
	parser.add_argument("--keep_obstacles", action="store_true", help="Apply --threshold only to water and sky, never turning obstacle pixels into ignore.")
	parser.add_argument("--void_as_obstacle", action="store_true", help="Label pixels the teacher left unassigned (void) as obstacle instead of ignore.")
	parser.add_argument("--max_ignore", type=float, default=1.0, help="Leave out images whose ignored fraction is above this (0-1).")
	parser.add_argument("--overwrite", action="store_true", help="Replace an output directory previously created by this script.")
	args = parser.parse_args()

	root = Path(args.root).resolve()
	mask_root = Path(args.masks) if args.masks else root.with_name(root.name + "_semantic_masks")
	conf_root = Path(args.confidence) if args.confidence else root.with_name(root.name + "_confidence")
	output = Path(args.output)

	if output.exists():
		if not args.overwrite:
			raise SystemExit("%s already exists, pass --overwrite to replace it" % output)
		if not (output / "image_list.txt").exists():
			raise SystemExit("%s does not look like an output of this script, refusing to delete it" % output)
		shutil.rmtree(output)

	(output / "images").mkdir(parents=True)
	(output / "semantic_masks").mkdir()

	paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
	rewrite = args.threshold > 0 or args.max_ignore < 1 or args.void_as_obstacle
	names = []
	kept = Counter()
	unlabelled = Counter()
	too_ignored = Counter()

	for path in tqdm(paths, mininterval=10):
		rel = path.relative_to(root)
		source = rel.parts[0]

		if args.sources and source not in args.sources:
			continue

		mask_path = mask_root / rel.with_suffix(".png")

		if not mask_path.exists():
			unlabelled[source] += 1
			continue

		name = "__".join(rel.with_suffix("").parts)
		out_mask = output / "semantic_masks" / (name + ".png")

		if rewrite:
			semantic = np.array(Image.open(mask_path))
			void = semantic == IGNORE

			if args.threshold > 0:
				confidence = np.array(Image.open(conf_root / rel.with_suffix(".png")))
				uncertain = confidence < args.threshold * 255

				if args.keep_obstacles:
					uncertain &= semantic != OBSTACLE

				semantic[uncertain] = IGNORE

			if args.void_as_obstacle:
				semantic[void] = OBSTACLE

			if (semantic == IGNORE).mean() > args.max_ignore:
				too_ignored[source] += 1
				continue

			Image.fromarray(semantic).save(out_mask)
		else:
			out_mask.symlink_to(mask_path.resolve())

		(output / "images" / (name + ".jpg")).symlink_to(path)
		names.append(name)
		kept[source] += 1

	(output / "image_list.txt").write_text("\n".join(names) + "\n")

	print("%-24s %8s %8s %12s" % ("source", "kept", "no mask", "too ignored"))
	for source in sorted(set(kept) | set(unlabelled) | set(too_ignored)):
		print("%-24s %8d %8d %12d" % (source, kept[source], unlabelled[source], too_ignored[source]))
	print("wrote %d images to %s" % (len(names), output))


if __name__ == "__main__":
	main()
