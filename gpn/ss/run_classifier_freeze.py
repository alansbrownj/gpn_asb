#!/usr/bin/env python
# coding: utf-8
"""
Freeze-method classifier training driver.

Variant of gpn.ss.run_classifier_sliced that supports three weight-freezing
strategies on top of an (optionally sliced) GPN backbone:

  - full_freeze : backbone requires_grad=False AND .eval() for the full run.
                  Only the classification head trains. (Linear probe.)
  - lpft        : Linear-Probe-then-Fine-Tune. Frozen+eval backbone for the
                  first lpft_unfreeze_step steps, then unfreeze + add backbone
                  to the optimizer at backbone_lr = head_lr * differential_lr_ratio.
                  Early stopping is suppressed until early_stop_min_step.
  - diff_lr     : Both train from step 1 with backbone_lr = head_lr * ratio
                  via two parameter groups in the optimizer.
  - none        : Standard fine-tune (all params trainable, single LR).

Reuses BalancedTrainer/data pipeline/compute_metrics from gpn.ss.run_classifier;
copies the seed -> random init -> overlay-pretrained logic from
gpn.ss.run_classifier_sliced and wraps it with freeze-method dispatch.

Notes on behavior:
  - freeze_method=none is equivalent to gpn.ss.run_classifier_sliced without
    --freeze_backbone.
  - --head_learning_rate (if > 0) replaces --learning_rate only when
    freeze_method != none; for freeze_method=none it is ignored.
  - lpft: the backbone param group is added by LpftUnfreezeCallback after the
    HF LR scheduler has been built, so the backbone LR stays flat at
    head_lr * differential_lr_ratio after unfreezing (no warmup/decay), while
    the head follows the scheduler. This is the behavior the published LP-FT
    runs used and is kept intentionally.

Usage (see workflow/tf_classifier/scripts/run_classifier_freeze.sh for the
full argument set used in the paper):
  torchrun --standalone --nproc_per_node=N -m gpn.ss.run_classifier_freeze \\
      --datadir DIR --output_dir OUT --tokenizer_name gonzalobenegas/tokenizer-dna-mlm \\
      --model_type ConvNet --pretrained_path CKPT_DIR --num_conv_layers 8 \\
      --freeze_method lpft ...
"""

import logging
import math
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file as load_safetensors
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import ConcatDataset
from transformers import (
    CONFIG_MAPPING,
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    HfArgumentParser,
    TrainerCallback,
)
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names

import gpn.model  # noqa: F401 — registers ConvNetConfig with AutoConfig

from gpn.ss.run_classifier import (
    BalancedTrainer,
    CustomTrainingArguments,
    DataTrainingArguments,
    ModelArguments,
    NumericalTrialFailure,
    ParquetClassificationDataset,
)


logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO
)


FREEZE_METHODS = ("none", "full_freeze", "lpft", "diff_lr")


@dataclass
class FreezeArguments:
    """Slicing + freeze-method controls."""

    num_conv_layers: Optional[int] = field(
        default=None,
        metadata={"help": "Use only the first N conv layers of the trunk. None = full depth from config."},
    )
    pretrained_path: str = field(
        default="None",
        metadata={"help": "Pretrained checkpoint dir, or the literal string 'None' for scratch runs."},
    )
    classification_head: str = field(
        default="mean_pooling",
        metadata={"help": "Classification head: 'mean_pooling' or 'lstm'."},
    )
    freeze_method: str = field(
        default="none",
        metadata={"help": f"Freeze method: one of {FREEZE_METHODS}."},
    )
    lpft_unfreeze_step: int = field(
        default=-1,
        metadata={"help": "Step at which lpft unfreezes the backbone. -1 = auto = max_steps // 2."},
    )
    differential_lr_ratio: float = field(
        default=0.1,
        metadata={"help": "backbone_lr = ratio * head_lr (used by lpft after unfreeze and diff_lr)."},
    )
    head_learning_rate: float = field(
        default=-1.0,
        metadata={
            "help": (
                "Override head LR (replaces training_args.learning_rate). -1 = no override. "
                "Ignored when freeze_method=none."
            )
        },
    )
    early_stop_min_step: int = field(
        default=-1,
        metadata={
            "help": (
                "Step before which early stopping is suppressed. -1 = auto: 0 for non-lpft, "
                "lpft_unfreeze_step + 4 * eval_steps for lpft."
            )
        },
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def _apply_runtime_config(cfg, data_args, training_args, freeze_args):
    cfg.num_labels = 2
    cfg.hidden_dropout_prob = training_args.hidden_dropout_prob
    setattr(cfg, "conv_dropout_p", training_args.conv_dropout_p)
    setattr(cfg, "seq_len", data_args.max_seq_length)
    setattr(cfg, "lstm_pool_size", training_args.lstm_pool_size)
    setattr(cfg, "lstm_pool_stride", training_args.lstm_pool_stride)
    setattr(cfg, "classification_head", freeze_args.classification_head)
    return cfg


def _encoder_module(model):
    """Return the encoder submodule. Cover both wrapped and unwrapped layouts."""
    inner = getattr(model, "model", model)
    return inner.encoder


def _is_backbone_param_name(name: str) -> bool:
    """True for parameter names that belong to the encoder backbone."""
    return name.startswith("model.encoder.") or name.startswith("model.model.encoder.")


def build_freeze_model(model_args, data_args, training_args, freeze_args):
    """Build the model with the seed -> init -> overlay-pretrained order, then apply freeze."""
    is_pretrained = (
        freeze_args.pretrained_path
        and freeze_args.pretrained_path.lower() != "none"
    )

    if is_pretrained:
        cfg = AutoConfig.from_pretrained(freeze_args.pretrained_path)
    else:
        if model_args.model_type not in CONFIG_MAPPING:
            raise ValueError(
                f"Unknown model_type={model_args.model_type!r}. Available: {list(CONFIG_MAPPING.keys())}"
            )
        cfg = CONFIG_MAPPING[model_args.model_type]()

    if freeze_args.num_conv_layers is not None:
        cfg.n_layers = int(freeze_args.num_conv_layers)

    cfg = _apply_runtime_config(cfg, data_args, training_args, freeze_args)

    seed_everything(training_args.seed)

    model = AutoModelForSequenceClassification.from_config(cfg)
    logger.info(
        "Built model from_config: n_layers=%s hidden_size=%s head=%s pretrained=%s seed=%s",
        cfg.n_layers,
        cfg.hidden_size,
        getattr(cfg, "classification_head", "lstm"),
        is_pretrained,
        training_args.seed,
    )

    if is_pretrained:
        safetensors_path = os.path.join(freeze_args.pretrained_path, "model.safetensors")
        if not os.path.exists(safetensors_path):
            raise FileNotFoundError(f"Expected pretrained weights at {safetensors_path}")
        full_sd = load_safetensors(safetensors_path)
        own_sd = model.state_dict()
        kept = {}
        shape_mismatched = []
        for key, tensor in full_sd.items():
            if key not in own_sd:
                continue
            if own_sd[key].shape != tensor.shape:
                shape_mismatched.append((key, tuple(own_sd[key].shape), tuple(tensor.shape)))
                continue
            kept[key] = tensor
        missing, unexpected = model.load_state_dict(kept, strict=False)
        backbone_loaded = sum(1 for k in kept if k.startswith("model.encoder."))
        logger.info(
            "Pretrained overlay: checkpoint_tensors=%d kept=%d backbone_layers_loaded=%d "
            "missing=%d unexpected=%d shape_mismatched=%d",
            len(full_sd), len(kept), backbone_loaded,
            len(missing), len(unexpected), len(shape_mismatched),
        )
        if shape_mismatched:
            logger.info("Shape-mismatched keys (first 5): %s", shape_mismatched[:5])
        if backbone_loaded == 0:
            raise RuntimeError(
                f"Pretrained overlay kept 0 backbone (model.encoder.*) tensors from "
                f"{safetensors_path}. Refusing to train on silent zero-overlay."
            )

    fm = freeze_args.freeze_method
    if fm not in FREEZE_METHODS:
        raise ValueError(f"Unknown freeze_method={fm!r}. Choices: {FREEZE_METHODS}")

    if fm in ("full_freeze", "lpft"):
        encoder = _encoder_module(model)
        for p in encoder.parameters():
            p.requires_grad = False
        encoder.eval()
        n_frozen = sum(1 for _ in encoder.parameters())
        logger.info(
            "Initial freeze applied (method=%s): backbone params=%d requires_grad=False, .eval()",
            fm, n_frozen,
        )

    encoder = _encoder_module(model)
    n_enc_train = sum(1 for p in encoder.parameters() if p.requires_grad)
    n_enc_total = sum(1 for _ in encoder.parameters())
    n_other_train = sum(
        1 for n, p in model.named_parameters()
        if p.requires_grad and not _is_backbone_param_name(n)
    )
    logger.info(
        "Param status after build: encoder_trainable=%d/%d encoder.training=%s head_trainable=%d",
        n_enc_train, n_enc_total, encoder.training, n_other_train,
    )

    return cfg, model


class EvalModeBackboneCallback(TrainerCallback):
    """Re-applies eval mode to the encoder before each step.

    HF Trainer calls model.train() at step start, which would re-enable conv
    dropout in the backbone. We override that for the backbone subtree only.
    Active for full_freeze (entire run) and lpft (until unfreeze).
    """

    def __init__(self):
        self._active = True

    def _maybe_eval(self, model):
        if self._active and model is not None:
            _encoder_module(model).eval()

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._maybe_eval(model)
        return control

    def on_substep_begin(self, args, state, control, model=None, **kwargs):
        self._maybe_eval(model)
        return control


class LpftUnfreezeCallback(TrainerCallback):
    """Unfreezes the backbone at unfreeze_step and adds it to the optimizer."""

    def __init__(self, unfreeze_step: int, eval_mode_callback: EvalModeBackboneCallback, ratio: float):
        self.unfreeze_step = int(unfreeze_step)
        self.eval_mode_callback = eval_mode_callback
        self.ratio = float(ratio)
        self._fired = False

    def on_step_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        if self._fired or model is None or optimizer is None:
            return control
        if state.global_step < self.unfreeze_step:
            return control

        encoder = _encoder_module(model)
        for p in encoder.parameters():
            p.requires_grad = True
        # Stop forcing eval mode; HF's model.train() will now govern the encoder.
        self.eval_mode_callback._active = False

        backbone_lr = args.learning_rate * self.ratio
        backbone_params = [p for p in encoder.parameters() if p.requires_grad]
        optimizer.add_param_group({
            "params": backbone_params,
            "lr": backbone_lr,
            "weight_decay": args.weight_decay,
            "initial_lr": backbone_lr,
        })
        logger.info(
            "LP-FT unfreeze fired at global_step=%d backbone_params=%d backbone_lr=%g "
            "optimizer.param_groups now=%d",
            state.global_step, len(backbone_params), backbone_lr, len(optimizer.param_groups),
        )
        self._fired = True
        return control


class MinStepEarlyStoppingCallback(EarlyStoppingCallback):
    """EarlyStopping that ignores evals before min_step and resets best_metric at min_step.

    Combined with load_best_model_at_end=True, this guarantees the post-unfreeze
    best is what gets loaded, never a linear-probe-era checkpoint.
    """

    def __init__(self, early_stopping_patience: int = 4, min_step: int = 0):
        super().__init__(early_stopping_patience=early_stopping_patience)
        self.min_step = int(min_step)
        self._reset_done = False

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if state.global_step < self.min_step:
            self.early_stopping_patience_counter = 0
            return
        if not self._reset_done:
            logger.info(
                "MinStepEarlyStopping: reset best_metric at global_step=%d (min_step=%d)",
                state.global_step, self.min_step,
            )
            state.best_metric = None
            state.best_model_checkpoint = None
            self.early_stopping_patience_counter = 0
            self._reset_done = True
        super().on_evaluate(args, state, control, metrics, **kwargs)


class FreezingTrainer(BalancedTrainer):
    """BalancedTrainer with diff_lr-aware optimizer construction."""

    def __init__(self, *args, freeze_method: str = "none", differential_lr_ratio: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.freeze_method = freeze_method
        self.differential_lr_ratio = float(differential_lr_ratio)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        if self.freeze_method != "diff_lr":
            return super().create_optimizer()

        head_lr = float(self.args.learning_rate)
        backbone_lr = head_lr * self.differential_lr_ratio
        wd = float(self.args.weight_decay)

        # Match HF's default decay-name selection: every param except those in
        # LayerNorm-like modules and bias terms.
        decay_names = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
        decay_names = [n for n in decay_names if "bias" not in n]
        decay_set = set(decay_names)

        backbone_decay, backbone_nodecay = [], []
        head_decay, head_nodecay = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            in_backbone = _is_backbone_param_name(n)
            in_decay = n in decay_set
            if in_backbone and in_decay:
                backbone_decay.append(p)
            elif in_backbone and not in_decay:
                backbone_nodecay.append(p)
            elif not in_backbone and in_decay:
                head_decay.append(p)
            else:
                head_nodecay.append(p)

        param_groups = [
            {"params": backbone_decay, "lr": backbone_lr, "weight_decay": wd},
            {"params": backbone_nodecay, "lr": backbone_lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": head_lr, "weight_decay": wd},
            {"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0},
        ]
        param_groups = [g for g in param_groups if len(g["params"]) > 0]

        optimizer_cls, optimizer_kwargs = transformers.Trainer.get_optimizer_cls_and_kwargs(self.args)
        optimizer_kwargs.pop("lr", None)
        self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)

        for i, g in enumerate(param_groups):
            logger.info(
                "diff_lr param_group[%d]: n_params=%d lr=%g weight_decay=%g",
                i, len(g["params"]), g["lr"], g["weight_decay"],
            )
        return self.optimizer


def _build_callbacks(freeze_args, training_args):
    callbacks = []
    fm = freeze_args.freeze_method

    if fm == "full_freeze":
        callbacks.append(EvalModeBackboneCallback())
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=4))
    elif fm == "lpft":
        eval_cb = EvalModeBackboneCallback()
        callbacks.append(eval_cb)
        callbacks.append(LpftUnfreezeCallback(
            unfreeze_step=freeze_args.lpft_unfreeze_step,
            eval_mode_callback=eval_cb,
            ratio=freeze_args.differential_lr_ratio,
        ))
        callbacks.append(MinStepEarlyStoppingCallback(
            early_stopping_patience=4,
            min_step=freeze_args.early_stop_min_step,
        ))
    elif fm in ("diff_lr", "none"):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=4))
    else:
        raise ValueError(f"Unknown freeze_method={fm!r}")
    return callbacks


def main():
    parser = HfArgumentParser(
        (ModelArguments, DataTrainingArguments, CustomTrainingArguments, FreezeArguments)
    )
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, freeze_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args, freeze_args = parser.parse_args_into_dataclasses()

    # Resolve head LR override (must happen before Trainer construction so all
    # downstream LR usage — scheduler, logging — sees the correct value).
    # Only applies to freeze methods that have a separate head; for
    # freeze_method=none the single --learning_rate is used as-is.
    if freeze_args.head_learning_rate > 0 and freeze_args.freeze_method != "none":
        logger.info(
            "Overriding training_args.learning_rate %g -> %g (head_learning_rate)",
            training_args.learning_rate, freeze_args.head_learning_rate,
        )
        training_args.learning_rate = freeze_args.head_learning_rate
    elif freeze_args.head_learning_rate > 0:
        logger.info(
            "head_learning_rate=%g ignored for freeze_method=none; using learning_rate=%g",
            freeze_args.head_learning_rate, training_args.learning_rate,
        )

    # Resolve LP-FT defaults
    if freeze_args.freeze_method == "lpft":
        if freeze_args.lpft_unfreeze_step <= 0:
            freeze_args.lpft_unfreeze_step = max(1, training_args.max_steps // 2)
        if freeze_args.early_stop_min_step <= 0:
            freeze_args.early_stop_min_step = (
                freeze_args.lpft_unfreeze_step + 4 * int(training_args.eval_steps or 0)
            )
        logger.info(
            "LP-FT resolved: unfreeze_step=%d early_stop_min_step=%d ratio=%g",
            freeze_args.lpft_unfreeze_step,
            freeze_args.early_stop_min_step,
            freeze_args.differential_lr_ratio,
        )

    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed: %s, fp16: %s",
        training_args.local_rank, training_args.device, training_args.n_gpu,
        bool(training_args.local_rank != -1), training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Freeze parameters %s", freeze_args)

    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name)

    train_pos_path = os.path.join(data_args.datadir, "train_positives.parquet")
    train_neg_path = os.path.join(data_args.datadir, "train_negatives.parquet")
    val_pos_path = os.path.join(data_args.datadir, "val_positives.parquet")
    val_neg_path = os.path.join(data_args.datadir, "val_negatives.parquet")

    logger.info("Loading classifier parquet datasets from %s", data_args.datadir)

    pos_dataset = ParquetClassificationDataset(train_pos_path, tokenizer, max_length=data_args.max_seq_length)
    neg_dataset = ParquetClassificationDataset(train_neg_path, tokenizer, max_length=data_args.max_seq_length)
    train_dataset = ConcatDataset([pos_dataset, neg_dataset])

    val_pos_dataset = ParquetClassificationDataset(val_pos_path, tokenizer, max_length=data_args.max_seq_length)
    val_neg_dataset = ParquetClassificationDataset(val_neg_path, tokenizer, max_length=data_args.max_seq_length)
    val_dataset = ConcatDataset([val_pos_dataset, val_neg_dataset])

    test_pos_path = os.path.join(data_args.datadir, "test_positives.parquet")
    test_neg_path = os.path.join(data_args.datadir, "test_negatives.parquet")
    if os.path.exists(test_pos_path) and os.path.exists(test_neg_path):
        test_pos_dataset = ParquetClassificationDataset(test_pos_path, tokenizer, max_length=data_args.max_seq_length)
        test_neg_dataset = ParquetClassificationDataset(test_neg_path, tokenizer, max_length=data_args.max_seq_length)
        test_dataset = ConcatDataset([test_pos_dataset, test_neg_dataset])
    else:
        test_dataset = None
        logger.warning("Test parquet files not found; skipping test metrics.")

    split_datasets = [
        ("train_pos", pos_dataset),
        ("train_neg", neg_dataset),
        ("val_pos", val_pos_dataset),
        ("val_neg", val_neg_dataset),
    ]
    if test_dataset is not None:
        split_datasets.extend([("test_pos", test_pos_dataset), ("test_neg", test_neg_dataset)])
    for split, ds in split_datasets:
        print(split, ds.df["label"].value_counts(), flush=True)

    world_size = max(1, training_args.world_size)
    eff_batch = (
        training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
        * world_size
    )
    steps_per_epoch = math.ceil(len(train_dataset) / eff_batch)
    print(
        f"Train examples: {len(train_dataset)}, world_size: {world_size}, "
        f"steps_per_epoch (optimizer steps): {steps_per_epoch}",
        flush=True,
    )

    train_labels = np.concatenate(
        [
            pos_dataset.df["label"].to_numpy(dtype=np.int64),
            neg_dataset.df["label"].to_numpy(dtype=np.int64),
        ]
    )
    class_counts = np.bincount(train_labels, minlength=2)
    inv_class_weights = np.zeros(2, dtype=np.float64)
    for cls_idx, count in enumerate(class_counts):
        if count > 0:
            inv_class_weights[cls_idx] = 1.0 / float(count)
    train_sample_weights = torch.tensor(inv_class_weights[train_labels], dtype=torch.double)
    logger.info(
        "Balanced sampler configured with class counts=%s inverse weights=%s",
        class_counts.tolist(), inv_class_weights.tolist(),
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        labels = np.asarray(labels)
        logits_t = torch.as_tensor(logits, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.long)
        if not torch.isfinite(logits_t).all():
            raise NumericalTrialFailure("non-finite logits during evaluation")
        probs_t = torch.softmax(logits_t, dim=-1)
        per_ex_xent_t = F.cross_entropy(logits_t, labels_t, reduction="none")
        probs = probs_t.cpu().numpy()[:, 1]
        preds = logits_t.argmax(dim=-1).cpu().numpy()
        per_ex_xent = per_ex_xent_t.cpu().numpy()
        pos_mask = labels == 1
        neg_mask = labels == 0
        xent_pos = per_ex_xent[pos_mask].mean() if pos_mask.any() else float("nan")
        xent_neg = per_ex_xent[neg_mask].mean() if neg_mask.any() else float("nan")
        xent_balanced = (
            0.5 * (xent_pos + xent_neg)
            if (pos_mask.any() and neg_mask.any())
            else float("nan")
        )
        return {
            "accuracy": accuracy_score(labels, preds),
            "auroc": roc_auc_score(labels, probs),
            "auprc": average_precision_score(labels, probs),
            "mcc": matthews_corrcoef(labels, preds),
            "random_auprc": labels.mean(),
            "cross_entropy_pos": xent_pos,
            "cross_entropy_neg": xent_neg,
            "cross_entropy_balanced": xent_balanced,
        }

    def model_init(trial=None):
        _, model = build_freeze_model(model_args, data_args, training_args, freeze_args)
        return model

    os.makedirs(training_args.output_dir, exist_ok=True)

    callbacks = _build_callbacks(freeze_args, training_args)

    trainer = FreezingTrainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        train_sample_weights=train_sample_weights,
        test_dataset=test_dataset,
        callbacks=callbacks,
        freeze_method=freeze_args.freeze_method,
        differential_lr_ratio=freeze_args.differential_lr_ratio,
    )

    print("Starting freeze-method training with args:", trainer.args, flush=True)
    print("Freeze args:", freeze_args, flush=True)
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    logger.info("Training complete and model saved to %s", training_args.output_dir)
    if trainer.state.best_model_checkpoint:
        logger.info("Best checkpoint on disk: %s", trainer.state.best_model_checkpoint)


if __name__ == "__main__":
    main()
