# PanSR: An Object-Centric Mask Transformer for Panoptic Segmentation

[![arXiv](https://img.shields.io/badge/arXiv-2412.10589-b31b1b.svg)](https://arxiv.org/abs/2412.10589)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTITS.2026.3697512-blue.svg)](https://doi.org/10.1109/TITS.2026.3697512)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Models-yellow)](https://huggingface.co/collections/lojzezust/pansr)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-blue.svg)](#cite)

PanSR is a transformer-based panoptic segmentation model for maritime obstacle scenes,
trained and evaluated on the [LaRS](https://lojzezust.github.io/lars-dataset/) dataset.

![Examples of PanSR predictions.](assets/example.jpg)
Examples of PanSR predictions.

## Installation

Requirements:
- a CUDA 12.x toolkit (`nvcc`) and `gcc` on `PATH`,
- **Python 3.10 with development headers** (`Python.h`) — detectron2 and the CUDA op are compiled
  from source and need them. A `conda` Python ships these; otherwise `sudo apt install python3.10-dev`.

Create and activate an environment, then run `setup.sh`. It installs everything into the active
environment (PyTorch cu124, detectron2 from source, PanSR + deps, and the CUDA op):

```bash
conda create -n pansr python=3.10 -y && conda activate pansr   # or any venv with Python 3.10 + headers
bash setup.sh
```

`setup.sh` is configurable via env vars (`TORCH_VERSION`, `TORCHVISION_VERSION`, `TORCH_CUDA_INDEX`,
`TORCH_CUDA_ARCH_LIST`). By default the GPU compute capability is auto-detected from the visible GPU
at build time; set `TORCH_CUDA_ARCH_LIST` (e.g. `8.6` for Ampere) to target a specific architecture,
which is useful when building on a machine whose GPU differs from the deployment target.

### Manual installation

`setup.sh` is just the commands below — run them yourself if you'd rather not run the script. With
your environment activated, from the repo root:

```bash
# 1. PyTorch (CUDA 12.4) + torchvision, and build helpers
pip install -U pip
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install ninja wheel setuptools cython

# 2. detectron2 from source (matched to the installed PyTorch)
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

# 3. PanSR + Python dependencies
pip install -r requirements.txt
pip install -e .

# 4. Build the MultiScaleDeformableAttention CUDA op.
#    PyTorch auto-detects the arch from the visible GPU; if no GPU is visible at
#    build time, pin it (e.g. export TORCH_CUDA_ARCH_LIST=8.6 for Ampere) to avoid
#    an "IndexError: list index out of range" from torch's build system.
export FORCE_CUDA=1
( cd pansr/modeling/pixel_decoder/ops && python setup.py build install )

# 5. Verify (import torch first — the CUDA op links against torch's libc10.so)
python -c "import torch, detectron2, MultiScaleDeformableAttention, pansr; print('PanSR OK')"
```

> **Troubleshooting**
> - `fatal error: Python.h: No such file or directory` — your Python has no dev headers. Use a conda
>   Python or install them (`sudo apt install python3.10-dev`), then reinstall detectron2 and rebuild the op.
> - If the from-source detectron2 build is troublesome on your platform, fall back to a prebuilt combo
>   (e.g. `torch==2.1.2` + the matching detectron2 wheel) and re-run step 4.
> - `IndexError: list index out of range` from `torch/utils/cpp_extension.py` during a CUDA build
>   means no GPU was visible to auto-detect the arch — set `CUDA_VISIBLE_DEVICES` or pin
>   `TORCH_CUDA_ARCH_LIST` (e.g. `8.6`), then re-run.
> - If `torch.cuda.is_available()` is `False` despite GPUs being present, set `CUDA_VISIBLE_DEVICES`.

Point the code at your LaRS dataset (only needed for training and evaluation, inference reads the classes from the class config):

```bash
export LARS_ROOT=/path/to/LaRS
```

## PanSR inference

**Inference with HuggingFace model (easiest)**
```bash
python predict.py \
    --hf-model lojzezust/pansr-lars-resnet50 \
    --input assets/sample.jpg \
    --output out.png --vis
```

This writes a LaRS-format panoptic mask (`out.png`) and, with `--vis`, a human-friendly overlay
(`out_vis.png`). `--input` also accepts a glob (e.g. `'images/*.jpg'`) with `--output <dir>`.

**Inference using local weights**

```bash
python predict.py \
    --config-file configs/lars/panoptic/pansr_Swin_L.yaml \
    --weights weights/pansr_lars_swin_l.pth \
    --input assets/sample.jpg \
    --output out.png --vis
```

## Pretrained weights

| Backbone | Weights (md5) | HuggingFace | PQ (LaRS) |
|----------|---------------|-------------|-----------|
| ResNet-50 | [link](https://box.vicos.si/pansr/pansr_lars_resnet50.pth) (`c2554a5803c217c453bad78205ea4a3f`) | [lojzezust/pansr-lars-resnet50](https://huggingface.co/lojzezust/pansr-lars-resnet50) | 54.2 |
| Swin-L | [link](https://box.vicos.si/pansr/pansr_lars_swin_l.pth) (`e3948f8084d1bc33a180dce7a4122bf7`) | [lojzezust/pansr-lars-swinl](https://huggingface.co/lojzezust/pansr-lars-swinl) | 57.3|


## Using PanSR in code

Inference uses detectron2's `DefaultPredictor`, which handles preprocessing (resize +
normalization) and takes a single **BGR** `uint8` image. Class names and the mapping back to LaRS
ids come from the class config (see [Classes](#classes)), so no dataset is needed.

### Load the model

**From the HuggingFace Hub** (downloads config + weights, see [`pansr/hub.py`](pansr/hub.py)):

```python
import torch
from detectron2.engine.defaults import DefaultPredictor
from pansr.hub import PanSRHF

hf = PanSRHF.from_pretrained("lojzezust/pansr-lars-resnet50")   # or pansr-lars-swinl
cfg = hf.cfg
predictor = DefaultPredictor(cfg)
predictor.model = hf.model.to(cfg.MODEL.DEVICE).eval()
```

**From a local config + weights:**

```python
import torch
from detectron2.config import get_cfg
from detectron2.engine.defaults import DefaultPredictor
from detectron2.projects.deeplab import add_deeplab_config
from pansr import add_pansr_config

cfg = get_cfg()
add_deeplab_config(cfg)
add_pansr_config(cfg)
cfg.merge_from_file("configs/lars/panoptic/pansr_Swin_L.yaml")
cfg.MODEL.WEIGHTS = "weights/pansr_lars_swin_l.pth"
cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
cfg.freeze()

predictor = DefaultPredictor(cfg)
```

### Run on an image

```python
import torch
from detectron2.data.detection_utils import read_image

img = read_image("assets/sample.jpg", format="BGR")   # HxWx3 uint8, BGR
with torch.no_grad():
    predictions = predictor(img)

# Panoptic result: a HxW id map + per-segment metadata
panoptic_seg, segments_info = predictions["panoptic_seg"]

# Optional: draw a colored overlay
from detectron2.utils.visualizer import Visualizer
vis = Visualizer(img[:, :, ::-1], predictor.model.metadata)
overlay = vis.draw_panoptic_seg(panoptic_seg.to("cpu"), segments_info)
overlay.save("out_vis.jpg")
```

See [`predict.py`](predict.py) for a complete script (including encoding the result as a
LaRS-format panoptic PNG) and the CLI usage shown under [Inference](#inference).

## Classes

The model's classes are defined by a class config, set with `MODEL.PanSR.CLASS_CONFIG` (default
[`configs/classes/lars_v1.yaml`](configs/classes/lars_v1.yaml), the LaRS v1 classes the released
models were trained with). Each entry is a model class and the LaRS categories (by name) it covers;
the order defines the model's class indices, and predictions are written back as the first listed
LaRS category. Every category in the dataset JSON must be listed once, under `classes`, `void`
or `unknown`.

Unlabelled pixels are handled in two ways during training:

- **Ignore**: pixel id 0, plus categories listed under `void`. Every query is trained to predict
  nothing there, so the model learns to leave it empty. This is used for text overlays, logos and
  letterbox bars.
- **Unknown**: categories listed under `unknown` (the `Unknown` label, id 2), crowd regions and
  the padding added by crop augmentation. These pixels are left out of all mask losses, of the
  matching cost and of the proposal (OCP) losses, so the model may predict anything there.

For evaluation, the validation ground truth is rewritten once at startup into
`OUTPUT_DIR/eval_gt/<split>`. Classes become their output LaRS ids, and Unknown and void become
void, so they are not scored.

```yaml
classes:
  - name: Boat/ship
    lars: [Boat/ship]
  - name: Water
    lars: [Water]
void: [Float]
```

`MODEL.SEM_SEG_HEAD.NUM_CLASSES` must equal the number of classes + 1.

## Inference post-processing

Thing queries are de-duplicated and fragments merged before the panoptic map is built:

| Option (`MODEL.PanSR.TEST.*` / autolabel flag) | Default | Effect |
|---|---|---|
| `BOX_NMS_THRESHOLD` / `--box-nms` | 0.75 | Box IoU NMS among thing queries (stuff queries no longer take part). |
| `MASK_NMS_THRESHOLD` / `--mask-nms` | 0.8 | Drop a thing query when this fraction of its mask is covered by a higher-scoring thing query. 1 disables. |
| `MERGE_CONTACT` / `--merge-contact` | 0.15 | Fraction of a fragment's border that must touch the larger instance. |
| `MERGE_EVIDENCE` / `--merge-evidence` | 0.3 | Mean *unclipped* mask probability of the larger instance over the fragment needed to merge. 1 disables. |
| `FILL_VOID` / `--fill-void` | 0.1 | Pixels that would be void go to their best query when its score × mask probability is at least this. Negative disables. |

`--box-nms 0.75 --mask-nms 1 --merge-evidence 1 --fill-void -1` reproduces the previous behaviour, apart from stuff
queries no longer suppressing things. The autolabel scripts take `--box-nms`, `--mask-nms`, `--merge-contact` and
`--merge-evidence` from the model's config unless given, so a Mr. PanSR model (below) runs without suppression by default.

## Training

To train PanSR on LaRS, [download the dataset](https://lojzezust.github.io/lars-dataset/) and point to it with the `LARS_ROOT` environment variable.

```bash
export LARS_ROOT=/path/to/LaRS

# ResNet-50 (copy-paste disabled)
python train_net.py --num-gpus 4 --config-file configs/lars/panoptic/pansr_R50.yaml \
    INPUT.COPY_PASTE.ENABLED False

# Swin-L (set MODEL.WEIGHTS to the ImageNet-22k Swin-L backbone for from-scratch training)
python train_net.py --num-gpus 4 --config-file configs/lars/panoptic/pansr_Swin_L.yaml \
    INPUT.COPY_PASTE.ENABLED False \
    MODEL.WEIGHTS /path/to/swin_large_patch4_window12_384_22k.pkl
```

The Swin-L ImageNet-22k backbone weights (`swin_large_patch4_window12_384_22k.pkl`) are recommended for from-scratch training.

Every split under `LARS_ROOT` that has a `panoptic_annotations.json` (or the older
`mmdet_annotations.json`) is registered as `lars_<split>_panoptic`; to train on several splits list
them all, e.g. `DATASETS.TRAIN '("lars_train_panoptic", "lars_atlantis_panoptic")'`.

### LaRS 2

`configs/lars/panoptic/pansr_{R50,Swin_L}_lars2.yaml` train on the `train` and `atlantis` splits
with the LaRS 2 base classes (`configs/classes/lars_v2.yaml`: the LaRS 1 classes without Float,
10 classes, `NUM_CLASSES` 11) and evaluate on `val`. Copy-paste cutouts must be re-extracted from
the new training splits:

```bash
python -m pansr.data.utils.extract_objects \
    --dataset-dir $LARS_ROOT/train $LARS_ROOT/atlantis \
    --output-dir $LARS_ROOT/train/objects_v2
```

To start from the released LaRS 1 weights instead of the
ImageNet backbone, set `MODEL.WEIGHTS` to that checkpoint. The class head has a different size
and is skipped when loading, with a warning, while everything else is reused.

### Mr. PanSR (multi-route training)

With `MODEL.PanSR.MULTI_ROUTE.ENABLED True`, training follows the multi-route scheme of
[Mr. DETR](https://arxiv.org/abs/2412.10028) so that the model no longer needs duplicate suppression:

- The thing queries of every decoder layer are matched one-to-one (PanSR's recovery of extra
  positives is turned off there; the OCP proposal stage keeps it). This is the only route used at inference.
- During training, the same queries also run through the decoder a second time, with a separate
  feed-forward network in each layer, and are trained one-to-many: up to `MULTI_ROUTE.TOPK` (6)
  queries per object, scored by 0.8 × box IoU + 0.2 × class probability, at least
  `MULTI_ROUTE.THRESHOLD` (0.4), plus one query per object from a Hungarian assignment on that score,
  so every object gets its own query. Class and box losses apply on
  every layer, mask losses on the last.

The extra feed-forward networks are copied from the existing ones when a checkpoint without them is
loaded, so a PanSR checkpoint can be fine-tuned directly:

```bash
python train_net.py --num-gpus 4 --config-file configs/lars/panoptic/mr_pansr_Swin_B_lars2.yaml \
    MODEL.WEIGHTS output/runs/pansr_Swin_B_lars2/model_final.pth
```

`mr_pansr_Swin_B_lars2.yaml` switches box NMS, mask suppression and fragment merging off for evaluation.

### Stopping and resuming

Training resumes automatically: rerunning the same command continues from the last checkpoint in
`OUTPUT_DIR` (pass `--no-resume` to start over from `MODEL.WEIGHTS`). Press Ctrl+C (or send SIGTERM)
once to save a checkpoint after the current iteration and exit; press it again to abort without
saving. A checkpoint is written every `SOLVER.CHECKPOINT_PERIOD` iterations and only the last
`SOLVER.CHECKPOINTS_TO_KEEP` (default 2) are kept, plus `model_best.pth` (best `SOLVER.BEST_METRIC`,
default `panoptic_seg/PQ`, recorded in `model_best.json`) and `model_final.pth`.

> [!NOTE]
> Copy-paste augmentation is disabled in these examples. To enable it follow the instructions below.

### Copy-paste augmentation

Copy-paste pastes previously extracted foreground objects onto training images. Extract the
objects once from the LaRS train split with
[`pansr/data/utils/extract_objects.py`](pansr/data/utils/extract_objects.py):

```bash
python -m pansr.data.utils.extract_objects \
    --dataset-dir $LARS_ROOT/train \
    --output-dir $LARS_ROOT/train/objects_v2
```

This writes per-category RGBA cutouts under `--output-dir`. The configs default
`INPUT.COPY_PASTE.OBJECTS_DIR` to `train/objects_v2` (resolved relative to `LARS_ROOT`; an
absolute path also works), so once the objects exist you can train with copy-paste simply by
dropping the `INPUT.COPY_PASTE.ENABLED False` override:

```bash
python train_net.py --num-gpus 4 --config-file configs/lars/panoptic/pansr_R50.yaml
```

## Contributions (and where they live in the code)

The model entry point is [`pansr/pansr_model.py`](pansr/pansr_model.py). Each contribution
has its own clearly named module:

| # | Contribution | Module | What it does |
|---|--------------|--------|--------------|
| 1 | **Object-Centric Proposal (OCP)** | [`pansr/modeling/ocp.py`](pansr/modeling/ocp.py) | An FCOS-style dense head over the FPN that produces object-centric proposals used to initialize the decoder's object queries. |
| 2 | **Object-centric mask prediction** | [`pansr/modeling/object_centric_mask.py`](pansr/modeling/object_centric_mask.py) | Constrains each foreground mask to its predicted (dilated) box, suppressing mask leakage. |
| 3 | **Proposal-aware matching** | [`pansr/modeling/matching.py`](pansr/modeling/matching.py) (`proposal_aware_matching`) | Refines Hungarian assignment by removing low-IoU matches and recovering high-IoU false positives. |
| 4 | **Mask-conditioned queries** | [`pansr/modeling/mask_conditioned_queries.py`](pansr/modeling/mask_conditioned_queries.py) | Training-time auxiliary queries whose content is sampled *inside GT masks* and whose positions are noised GT boxes. |

Contributions (1), (2) and (4) are wired together in
[`pansr/modeling/transformer_decoder/pansr_decoder.py`](pansr/modeling/transformer_decoder/pansr_decoder.py);
(3) is applied in [`pansr/modeling/disjoint_criterion.py`](pansr/modeling/disjoint_criterion.py).


## License

Apache-2.0 (see [LICENSE](LICENSE)). Built on MaskDINO, Mask2Former, DINO, Deformable-DETR and FCOS.

## Cite

If you use PanSR in your research, please cite our work:

```bibtex
@article{Zust2026PanSR,
  author={Žust, Lojze and Kristan, Matej},
  journal={T-ITS}, 
  title={PanSR: An Object-Centric Mask Transformer for Maritime Panoptic Segmentation}, 
  year={2026},
  doi={10.1109/TITS.2026.3697512}
}
```
