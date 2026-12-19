"""HuggingFace Hub integration for PanSR.

``PanSRHF`` wraps the detectron2 PanSR model in a :class:`huggingface_hub.PyTorchModelHubMixin`
so weights + config can be loaded from the Hub:

    from pansr.hub import PanSRHF
    model = PanSRHF.from_pretrained("lojzezust/pansr-lars-swinl")

The full (resolved) detectron2 config is stored as a YAML string in ``config.json`` and the
model weights are stored as ``model.safetensors`` (handled by the mixin). Rebuilding the model
requires the PanSR package to be importable (which registers the architecture and the LaRS
metadata used at inference time).
"""
from pathlib import Path

import torch
from torch import nn

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import CfgNode, get_cfg
from detectron2.modeling import build_model
from detectron2.projects.deeplab import add_deeplab_config

from .config import add_pansr_config

try:
    from huggingface_hub import PyTorchModelHubMixin
except ImportError as e:  # pragma: no cover
    raise ImportError("huggingface_hub is required for pansr.hub; `pip install huggingface_hub safetensors`.") from e


def cfg_from_yaml(cfg_yaml: str) -> CfgNode:
    """Rebuild a fully-populated PanSR cfg from a dumped YAML string."""
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_pansr_config(cfg)
    cfg.merge_from_other_cfg(CfgNode.load_cfg(cfg_yaml))
    cfg.MODEL.WEIGHTS = ""  # weights are restored by the Hub mixin, not from a file
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


class PanSRHF(nn.Module, PyTorchModelHubMixin):
    """A Hub-serializable PanSR model. ``cfg_yaml`` is the dumped detectron2 config."""

    def __init__(self, cfg_yaml: str):
        super().__init__()
        self.cfg = cfg_from_yaml(cfg_yaml)
        self.cfg.freeze()
        self.model = build_model(self.cfg)

    def forward(self, batched_inputs):
        return self.model(batched_inputs)

    @classmethod
    def from_detectron2_cfg(cls, cfg: CfgNode) -> "PanSRHF":
        """Construct a wrapper from a detectron2 cfg (e.g. when exporting a local checkpoint)."""
        return cls(cfg_yaml=cfg.dump())


def load_pansr(model, config=None):
    path = Path(model)
    if not path.is_file():
        return PanSRHF.from_pretrained(str(model))

    config = Path(config) if config else path.with_name("config.yaml")
    if not config.is_file():
        raise FileNotFoundError(f"{path} is a detectron2 checkpoint and needs its config: pass --config, or keep the run's config.yaml next to it (looked for {config})")

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_pansr_config(cfg)
    cfg.merge_from_file(str(config))
    hf = PanSRHF.from_detectron2_cfg(cfg)
    DetectionCheckpointer(hf.model).load(str(path))
    return hf
