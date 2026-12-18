# ------------------------------------------------------------------------
# Copyright (c) 2026 University of Ljubljana. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
import os
import os.path as osp
import json
from detectron2.data import DatasetCatalog, MetadataCatalog

from ...classes import build_metadata

LARS_ROOT = os.environ.get("LARS_ROOT", "datasets/LaRS")
ANNOTATION_FILES = ("panoptic_annotations.json", "mmdet_annotations.json")


def map_categories(categories, classes):
    mapping = {}
    unmapped = []
    for cat in categories:
        name = cat["name"]
        if name in classes.void:
            continue
        idx = classes.contiguous(name)
        if idx is None:
            unmapped.append(name)
            continue
        mapping[cat["id"]] = idx
    if unmapped:
        raise ValueError(f"LaRS categories {unmapped} are neither mapped nor listed as void in the class config")
    return mapping


def get_lars_dataset(root_dir, split, annotation_file, classes):
    with open(osp.join(root_dir, split, annotation_file), 'r') as json_file:
        dataset_annotations = json.load(json_file)

    id2img = {img['id']: img for img in dataset_annotations["images"]}
    mapping = map_categories(dataset_annotations["categories"], classes)

    dataset_dicts = []
    for ann_info in dataset_annotations["annotations"]:
        image_info = id2img[ann_info['image_id']]
        segments = []
        for seg_info in ann_info['segments_info']:
            if seg_info["category_id"] not in mapping:
                continue
            seg_info = dict(seg_info)
            seg_info["category_id"] = mapping[seg_info["category_id"]]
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


def find_annotation_file(root_dir, split):
    for name in ANNOTATION_FILES:
        if osp.isfile(osp.join(root_dir, split, name)):
            return name
    return None


def register_lars_split(root_dir, split, annotation_file, classes, name=None):
    name = name or f'lars_{split}_panoptic'
    if name in DatasetCatalog.list():
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)

    with open(osp.join(root_dir, split, annotation_file), 'r') as f:
        categories = json.load(f)["categories"]
    mapping = map_categories(categories, classes)

    metadata = build_metadata(classes).as_dict()
    metadata.pop("name", None)
    metadata["thing_dataset_id_to_contiguous_id"] = {k: v for k, v in mapping.items() if classes.isthing[v - 1]}
    metadata["stuff_dataset_id_to_contiguous_id"] = mapping

    DatasetCatalog.register(name, lambda: get_lars_dataset(root_dir, split, annotation_file, classes))
    MetadataCatalog.get(name).set(
        panoptic_root=osp.join(root_dir, split, 'panoptic_masks'),
        image_root=osp.join(root_dir, split, 'images'),
        panoptic_json=osp.join(root_dir, split, annotation_file),
        evaluator_type="coco_panoptic_seg",
        **metadata,
    )
    return name


def register_lars(classes, root_dir=None):
    root_dir = root_dir or LARS_ROOT
    registered = []
    if not osp.isdir(root_dir):
        return registered
    for split in sorted(os.listdir(root_dir)):
        annotation_file = find_annotation_file(root_dir, split)
        if annotation_file is not None:
            registered.append(register_lars_split(root_dir, split, annotation_file, classes))
    return registered
