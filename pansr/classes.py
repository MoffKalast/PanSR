from dataclasses import dataclass
from pathlib import Path

import yaml


LARS_CATEGORIES = {
	"Static Obstacle": {"id": 1, "isthing": False, "color": [255, 212, 25], "semantic": 0},
	"Water": {"id": 3, "isthing": False, "color": [70, 245, 255], "semantic": 1},
	"Sky": {"id": 5, "isthing": False, "color": [170, 0, 255], "semantic": 2},
	"Boat/ship": {"id": 11, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Row boats": {"id": 12, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Paddle board": {"id": 13, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Buoy": {"id": 14, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Swimmer": {"id": 15, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Animal": {"id": 16, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Float": {"id": 17, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Other": {"id": 19, "isthing": True, "color": [255, 39, 43], "semantic": 0},
	"Unknown": {"id": 2, "isthing": False, "color": [128, 128, 128], "semantic": 255},
}

CLASS_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "classes"


@dataclass
class ClassConfig:
	names: list
	isthing: list
	colors: list
	lars_ids: list
	semantic: list
	lars_to_class: dict
	void: list
	unknown: list

	@property
	def num_classes(self):
		return len(self.names) + 1

	@property
	def thing_ids(self):
		return [i + 1 for i, t in enumerate(self.isthing) if t]

	def contiguous(self, lars_name):
		return self.lars_to_class.get(lars_name)


def resolve_class_config(path):
	path = Path(path)

	if path.is_absolute() or path.exists():
		return path

	for candidate in (CLASS_CONFIG_DIR / path, CLASS_CONFIG_DIR / (str(path) + ".yaml")):
		if candidate.exists():
			return candidate

	raise FileNotFoundError("class config %s not found (also looked in %s)" % (path, CLASS_CONFIG_DIR))


def load_class_config(path):
	with open(resolve_class_config(path)) as f:
		spec = yaml.safe_load(f)

	names, isthing, colors, lars_ids, semantic = [], [], [], [], []
	lars_to_class = {}

	for i, entry in enumerate(spec["classes"]):
		members = entry["lars"]
		unknown = [m for m in members if m not in LARS_CATEGORIES]

		if unknown:
			raise ValueError("class %s maps unknown LaRS categories %s, known: %s" % (entry["name"], unknown, list(LARS_CATEGORIES)))

		kinds = {LARS_CATEGORIES[m]["isthing"] for m in members}

		if len(kinds) != 1:
			raise ValueError("class %s mixes thing and stuff categories" % entry["name"])

		for m in members:
			if m in lars_to_class:
				raise ValueError("LaRS category %s is mapped twice" % m)

			lars_to_class[m] = i + 1

		first = LARS_CATEGORIES[members[0]]
		names.append(entry["name"])
		isthing.append(kinds.pop())
		colors.append(list(entry.get("color", first["color"])))
		lars_ids.append(first["id"])
		semantic.append(first["semantic"])

	void = list(spec.get("void") or [])
	unknown = list(spec.get("unknown") or [])
	listed = list(lars_to_class) + void + unknown
	twice = sorted({name for name in listed if listed.count(name) > 1})

	if twice:
		raise ValueError("LaRS categories %s appear more than once across classes, void and unknown" % twice)

	return ClassConfig(names, isthing, colors, lars_ids, semantic, lars_to_class, void, unknown)


def build_metadata(classes):
	from detectron2.data.catalog import Metadata

	names = ["void"] + classes.names
	colors = [[0, 0, 0]] + classes.colors
	thing_map = {classes.lars_ids[i - 1]: i for i in classes.thing_ids}
	stuff_map = {classes.lars_ids[i]: i + 1 for i in range(len(classes.names))}

	return Metadata().set(
		thing_classes=names,
		thing_colors=colors,
		stuff_classes=names,
		stuff_colors=colors,
		thing_dataset_id_to_contiguous_id=thing_map,
		stuff_dataset_id_to_contiguous_id=stuff_map,
		category_id_map={i + 1: lid for i, lid in enumerate(classes.lars_ids)},
		semantic_map={i + 1: s for i, s in enumerate(classes.semantic)},
		label_divisor=256 * 256,
		ignore_label=255,
	)
