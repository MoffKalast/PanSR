# ------------------------------------------------------------------------
# Copyright (c) 2026 University of Ljubljana. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
import os
import os.path as osp
import json

import numpy as np
from PIL import Image
from detectron2.data import DatasetCatalog, MetadataCatalog

from ...classes import build_metadata

LARS_ROOT = os.environ.get("LARS_ROOT", "datasets/LaRS")
ANNOTATION_FILES = ("panoptic_annotations.json", "mmdet_annotations.json")


def map_categories(categories, classes):
    mapping = {}
    unknown = set()
    unmapped = []
    for cat in categories:
        name = cat["name"]
        if name in classes.void:
            continue
        if name in classes.unknown:
            unknown.add(cat["id"])
            continue
        idx = classes.contiguous(name)
        if idx is None:
            unmapped.append(name)
            continue
        mapping[cat["id"]] = idx
    if unmapped:
        raise ValueError(f"LaRS categories {unmapped} are not listed under classes, void or unknown in the class config")
    return mapping, unknown


def get_lars_dataset(root_dir, split, annotation_file, classes):
    with open(osp.join(root_dir, split, annotation_file), 'r') as json_file:
        dataset_annotations = json.load(json_file)

    id2img = {img['id']: img for img in dataset_annotations["images"]}
    mapping, unknown = map_categories(dataset_annotations["categories"], classes)

    dataset_dicts = []
    for ann_info in dataset_annotations["annotations"]:
        image_info = id2img[ann_info['image_id']]
        segments = []
        for seg_info in ann_info['segments_info']:
            category = seg_info["category_id"]
            if category in unknown:
                segments.append({"id": seg_info["id"], "category_id": 0, "isthing": 0, "iscrowd": 0, "ignore": True})
                continue
            if category not in mapping:
                continue
            seg_info = dict(seg_info)
            seg_info["category_id"] = mapping[category]
            seg_info["isthing"] = int(classes.isthing[seg_info["category_id"] - 1])
            seg_info["cls_weight"] = 1.
            segments.append(seg_info)

        dataset_dicts.append({
            "file_name": osp.join(root_dir, split, 'images', image_info["file_name"]),
            "image_id": ann_info['image_id'],
            "height": image_info["height"],
            "width": image_info["width"],
            "pan_seg_file_name": osp.join(root_dir, split, 'panoptic_masks', ann_info['file_name']),
            "segments_info": segments,
        })

    return dataset_dicts


def write_eval_gt(root_dir, split, annotation_file, classes, out_dir):
    with open(osp.join(root_dir, split, annotation_file), 'r') as f:
        data = json.load(f)

    mapping, _ = map_categories(data["categories"], classes)
    mask_dir = osp.join(out_dir, "panoptic_masks")
    os.makedirs(mask_dir, exist_ok=True)

    for ann in data["annotations"]:
        rgb = np.array(Image.open(osp.join(root_dir, split, "panoptic_masks", ann["file_name"])).convert("RGB")).astype(np.uint32)
        ids = rgb[..., 0] + (rgb[..., 1] << 8) + (rgb[..., 2] << 16)
        kept = [dict(seg, category_id=classes.lars_ids[mapping[seg["category_id"]] - 1]) for seg in ann["segments_info"] if seg["category_id"] in mapping]
        ids[~np.isin(ids, [seg["id"] for seg in kept])] = 0
        ann["segments_info"] = kept
        out = np.stack([ids & 255, (ids >> 8) & 255, (ids >> 16) & 255], axis=-1).astype(np.uint8)
        Image.fromarray(out, "RGB").save(osp.join(mask_dir, ann["file_name"]), compress_level=1)

    data["categories"] = [
        {"id": classes.lars_ids[i], "name": name, "supercategory": "", "isthing": int(classes.isthing[i]), "color": classes.colors[i]}
        for i, name in enumerate(classes.names)
    ]
    with open(osp.join(out_dir, "panoptic_annotations.json"), "w") as f:
        json.dump(data, f)


def find_annotation_file(root_dir, split):
    for name in ANNOTATION_FILES:
        if osp.isfile(osp.join(root_dir, split, name)):
            return name
    return None


def register_lars_split(root_dir, split, annotation_file, classes, eval_dir=None, write=True):
    name = f'lars_{split}_panoptic'
    if name in DatasetCatalog.list():
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)

    metadata = build_metadata(classes).as_dict()
    metadata.pop("name", None)

    if eval_dir is not None:
        gt_dir = osp.join(eval_dir, split)
        if write:
            write_eval_gt(root_dir, split, annotation_file, classes, gt_dir)
        panoptic_root = osp.join(gt_dir, "panoptic_masks")
        panoptic_json = osp.join(gt_dir, "panoptic_annotations.json")
    else:
        with open(osp.join(root_dir, split, annotation_file), 'r') as f:
            mapping, _ = map_categories(json.load(f)["categories"], classes)
        metadata["thing_dataset_id_to_contiguous_id"] = {k: v for k, v in mapping.items() if classes.isthing[v - 1]}
        metadata["stuff_dataset_id_to_contiguous_id"] = mapping
        panoptic_root = osp.join(root_dir, split, 'panoptic_masks')
        panoptic_json = osp.join(root_dir, split, annotation_file)

    DatasetCatalog.register(name, lambda: get_lars_dataset(root_dir, split, annotation_file, classes))
    MetadataCatalog.get(name).set(
        panoptic_root=panoptic_root,
        image_root=osp.join(root_dir, split, 'images'),
        panoptic_json=panoptic_json,
        evaluator_type="coco_panoptic_seg",
        **metadata,
    )
    return name


def register_lars(classes, root_dir=None, eval_dir=None, eval_names=(), write=True):
    root_dir = root_dir or LARS_ROOT
    registered = []
    if not osp.isdir(root_dir):
        return registered
    for split in sorted(os.listdir(root_dir)):
        annotation_file = find_annotation_file(root_dir, split)
        if annotation_file is None:
            continue
        evaluated = f'lars_{split}_panoptic' in eval_names
        registered.append(register_lars_split(root_dir, split, annotation_file, classes, eval_dir if evaluated else None, write))
    return registered
