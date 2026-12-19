# ------------------------------------------------------------------------
# PanSR training script (LaRS panoptic segmentation).
# Built on MaskDINO / Mask2Former training scripts (Apache-2.0).
# ------------------------------------------------------------------------
try:
    from shapely.errors import ShapelyDeprecationWarning
    import warnings
    warnings.filterwarnings('ignore', category=ShapelyDeprecationWarning)
except Exception:
    pass

import copy
import glob
import itertools
import json
import logging
import os
import random
import signal
import weakref
from typing import Any, Dict, List, Set

import torch

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, build_detection_train_loader
from detectron2.engine import (
    AMPTrainer,
    DefaultTrainer,
    HookBase,
    SimpleTrainer,
    create_ddp_model,
    default_argument_parser,
    default_setup,
    hooks,
    launch,
)
from detectron2.evaluation import COCOEvaluator, COCOPanopticEvaluator, DatasetEvaluators, SemSegEvaluator
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger

from pansr import COCOPanopticNewBaselineDatasetMapper, add_pansr_config
from pansr.classes import load_class_config
from pansr.data.datasets import register_lars, LARS_ROOT


STOP = {"requested": False}


def request_stop(signum, frame):
    if torch.utils.data.get_worker_info() is not None:
        return
    if STOP["requested"]:
        raise KeyboardInterrupt
    STOP["requested"] = True
    logging.getLogger("detectron2").warning(
        "Stop requested: a checkpoint is saved after the current iteration (or evaluation) finishes. Signal again to abort without saving."
    )


class RetainingCheckpointer(hooks.PeriodicCheckpointer):
    def before_train(self):
        super().before_train()
        pattern = os.path.join(self.checkpointer.save_dir, f"{self.file_prefix}_[0-9]*.pth")
        self.recent_checkpoints = sorted(glob.glob(pattern))

    def save_now(self, iteration):
        if (iteration + 1) % self.period == 0:
            return
        name = f"{self.file_prefix}_{iteration:07d}"
        self.checkpointer.save(name, iteration=iteration)
        path = os.path.join(self.checkpointer.save_dir, name + ".pth")
        if path not in self.recent_checkpoints:
            self.recent_checkpoints.append(path)
        while self.max_to_keep is not None and len(self.recent_checkpoints) > self.max_to_keep:
            old = self.recent_checkpoints.pop(0)
            if os.path.exists(old):
                os.remove(old)


class BestCheckpointer(HookBase):
    def __init__(self, checkpointer, metric, file_prefix="model_best"):
        self.checkpointer = checkpointer
        self.metric = metric
        self.file_prefix = file_prefix
        self.best = None
        self.seen = None

    def before_train(self):
        self.record = os.path.join(self.checkpointer.save_dir, self.file_prefix + ".json")
        if os.path.isfile(self.record):
            with open(self.record) as f:
                self.best = json.load(f)["value"]

    def check(self):
        latest = self.trainer.storage.latest().get(self.metric)
        if latest is None or latest[1] == self.seen:
            return
        value, iteration = latest
        self.seen = iteration
        if self.best is not None and value <= self.best:
            return
        self.best = value
        self.checkpointer.save(self.file_prefix, iteration=iteration)
        if comm.is_main_process():
            with open(self.record, "w") as f:
                json.dump({"metric": self.metric, "value": value, "iteration": iteration}, f)
        logging.getLogger("detectron2").info(f"New best {self.metric} = {value:.3f} at iteration {iteration}, saved {self.file_prefix}.pth")

    def after_step(self):
        self.check()

    def after_train(self):
        self.check()


class StopOnSignal(HookBase):
    def after_step(self):
        requested = STOP["requested"]
        if comm.get_world_size() > 1:
            flag = torch.tensor([float(requested)], device=torch.device("cuda", torch.cuda.current_device()))
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            requested = flag.item() > 0
        if not requested:
            return
        for h in self.trainer._hooks:
            if isinstance(h, RetainingCheckpointer):
                h.save_now(self.trainer.iter)
        comm.synchronize()
        logging.getLogger("detectron2").info(
            f"Stopped after iteration {self.trainer.iter}; rerun the same command to resume."
        )
        raise SystemExit(0)


class Trainer(DefaultTrainer):
    """DefaultTrainer specialised for PanSR on LaRS panoptic segmentation."""

    def __init__(self, cfg):
        super(DefaultTrainer, self).__init__()
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):  # setup_logger is not called for d2
            setup_logger()
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        data_loader = self.build_train_loader(cfg)

        model = create_ddp_model(model, broadcast_buffers=False)
        self._trainer = (AMPTrainer if cfg.SOLVER.AMP.ENABLED else SimpleTrainer)(
            model, data_loader, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)
        self.checkpointer = DetectionCheckpointer(
            model, cfg.OUTPUT_DIR, trainer=weakref.proxy(self),
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg
        self.register_hooks(self.build_hooks())

    def build_hooks(self):
        ret = super().build_hooks()
        cfg = self.cfg
        for i, h in enumerate(ret):
            if isinstance(h, hooks.PeriodicCheckpointer):
                ret[i] = RetainingCheckpointer(self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD, max_to_keep=cfg.SOLVER.CHECKPOINTS_TO_KEEP)
        eval_index = next((i for i, h in enumerate(ret) if isinstance(h, hooks.EvalHook)), None)
        if eval_index is not None and cfg.SOLVER.BEST_METRIC:
            ret.insert(eval_index + 1, BestCheckpointer(self.checkpointer, cfg.SOLVER.BEST_METRIC))
        ret.append(StopOnSignal())
        return ret

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """Build evaluators for the LaRS ``coco_panoptic_seg`` dataset."""
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if evaluator_type != "coco_panoptic_seg":
            raise NotImplementedError(
                f"PanSR release only supports 'coco_panoptic_seg' datasets, got '{evaluator_type}'."
            )
        if cfg.MODEL.PanSR.TEST.PANOPTIC_ON:
            evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
        if cfg.MODEL.PanSR.TEST.INSTANCE_ON:
            evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        if cfg.MODEL.PanSR.TEST.SEMANTIC_ON:
            evaluator_list.append(SemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder))
        if len(evaluator_list) == 0:
            raise NotImplementedError(
                f"No evaluator enabled for {dataset_name}; set one of MODEL.PanSR.TEST.{{PANOPTIC,INSTANCE,SEMANTIC}}_ON."
            )
        if len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_train_loader(cls, cfg):
        assert cfg.INPUT.DATASET_MAPPER_NAME == "coco_panoptic_lsj", (
            f"PanSR release uses the 'coco_panoptic_lsj' mapper, got '{cfg.INPUT.DATASET_MAPPER_NAME}'."
        )
        mapper = COCOPanopticNewBaselineDatasetMapper(cfg, True)
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {"lr": cfg.SOLVER.BASE_LR, "weight_decay": cfg.SOLVER.WEIGHT_DECAY}

        norm_module_types = (
            torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm, torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d, torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm, torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                if value in memo:
                    continue
                memo.add(value)

                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                if ("relative_position_bias_table" in module_param_name
                        or "absolute_pos_embed" in module_param_name):
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer


def setup(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)  # for the poly LR schedule
    add_pansr_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="pansr")

    eval_dir = os.path.join(cfg.OUTPUT_DIR, "eval_gt")
    registered = register_lars(load_class_config(cfg.MODEL.PanSR.CLASS_CONFIG), eval_dir=eval_dir, eval_names=cfg.DATASETS.TEST, write=comm.is_main_process())
    comm.synchronize()
    missing = [d for d in cfg.DATASETS.TRAIN + cfg.DATASETS.TEST if d not in registered]
    if missing:
        raise RuntimeError(f"Datasets {missing} not found under LARS_ROOT={LARS_ROOT} (found {registered})")
    return cfg


def main(args):
    cfg = setup(args)
    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        return Trainer.test(cfg, model)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=not args.no_resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--no-resume', action='store_true', help="Start from MODEL.WEIGHTS even if OUTPUT_DIR has a checkpoint")
    args = parser.parse_args()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    port = random.randint(1000, 20000)
    args.dist_url = 'tcp://127.0.0.1:' + str(port)
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
