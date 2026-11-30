#!/usr/bin/env python
"""
Compare multiple sequence classification models (including GPN-based ones)
on a single fixed full-chromosome test set.

Perfect for comparing many runs like:
    v2_lowLRTEST_AP2-I/run_001
    v2_lowLRTEST_AP2-I/run_002
    v3_gpn_pretrain/checkpoint-best

Example:
time srun -n1 -c4 --gres=gpu:1 --mem=96G python run_auPRC_on_one.py \
  --test-data-dir output/test_chrom/AP2-I \
  --max-length 512 \
  --model-dirs \
    ./classifier_models/v2_lowLRTEST_AP2-I/PT_long_constant_w_warmup_lr2e-07_wd01 \
    ./classifier_models/v2_lowLRTEST_AP2-I/PT_long_constant_w_warmup_lr3e-07_wd01 \
    ./classifier_models/v2_lowLRTEST_AP2-I/PT_long_constant_w_warmup_lr8e-06_wd01 \
    ./classifier_models/v2_lowLRTEST_AP2-I/PT_long_constant_w_warmup_lr9e-06_wd01 \
  --model-names \
    "lr2e-07" \
    "lr3e-07" \
    "lr8e-06" \
    "lr9e-06" \
  --name AP2-I_learn_rates \
  --output-dir ./eval_outputs_classifier_models/AP2-I_testing_comparisons
"""

import argparse
from pathlib import Path
import os
import socket

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from typing import List, Tuple

from sklearn.metrics import (
    roc_curve, precision_recall_curve, auc, average_precision_score
)
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score,
    brier_score_loss
)
from sklearn.calibration import calibration_curve

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# THIS LINE IS CRITICAL FOR GPN MODELS
import gpn.model  # registers GPN model classes with HF AutoModel

# Plot settings – editable text in Adobe Illustrator
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
## the lower 2 do not work. helvetica is not installed. 
# mpl.rcParams['svg.fonttype'] = 'none'
# mpl.rcParams['font.sans-serif'] = ['Helvetica']

# Inference settings
BATCH_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare multiple models on one fixed test set (supports GPN, too)"
    )
    parser.add_argument("--test-data-dir", type=Path, required=True,
                        help="Dir with full_test_chrom_test_pos_all.parquet/full_test_chrom_test_neg_all.parquet "
                             "or test_positives.parquet/test_negatives.parquet")
    parser.add_argument("--model-dirs", type=Path, nargs="+", required=True,
                        help="One or more model directories (each must contain model.safetensors or pytorch_model.bin)")
    parser.add_argument("--model-names", type=str, nargs="+",
                        help="Display names for legend (same order as --model-dirs). "
                             "Defaults to folder name if omitted.")
    parser.add_argument("--max-length", type=int, required=True,
                        help="Max sequence length used for tokenization during inference (must match training/eval settings)")
    parser.add_argument("--name", type=str, required=True,
                        help="Experiment name → used in all output filenames")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory. Default: ./eval_<name>/")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Ignore cached probabilities and recompute")
    parser.add_argument("--debug-plots", action="store_true",
                    help="Write per-model debugging plots (score dists, thresholds, zoom PR, lift, calibration)")
    return parser.parse_args()


def _safe_name(s: str) -> str:
    return s.replace(" ", "_").replace("/", "_")

def prob_diagnostics(labels: np.ndarray, probs: np.ndarray) -> dict:
    probs = probs.astype(np.float64, copy=False)
    finite = np.isfinite(probs)
    n = probs.size
    out = {
        "n": int(n),
        "n_pos": int(labels.sum()),
        "pos_rate": float(labels.mean()),
        "n_nan": int(np.isnan(probs).sum()),
        "n_inf": int(np.isinf(probs).sum()),
        "n_finite": int(finite.sum()),
    }
    if finite.any():
        p = probs[finite]
        qs = np.quantile(p, [0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0])
        out.update({
            "min": float(qs[0]),
            "q0.1%": float(qs[1]),
            "q1%": float(qs[2]),
            "q5%": float(qs[3]),
            "median": float(qs[4]),
            "q95%": float(qs[5]),
            "q99%": float(qs[6]),
            "q99.9%": float(qs[7]),
            "max": float(qs[8]),
            "mean": float(p.mean()),
            "std": float(p.std()),
            "n_unique": int(np.unique(p).size),
            "n_unique_r6": int(np.unique(np.round(p, 6)).size),
            "n_unique_r3": int(np.unique(np.round(p, 3)).size),
        })
    return out

def plot_score_dists(labels: np.ndarray, probs: np.ndarray, out_prefix: Path, bins: int = 200):
    pos = probs[labels == 1]
    neg = probs[labels == 0]

    # Histogram
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(neg, bins=bins, density=True, alpha=0.5, label=f"neg (n={len(neg):,})")
    ax.hist(pos, bins=bins, density=True, alpha=0.5, label=f"pos (n={len(pos):,})")
    ax.set_xlabel("Predicted P(class=1)")
    ax.set_ylabel("Density")
    ax.set_title("Score distribution (pos vs neg)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_prefix}__score_hist.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ECDF
    def ecdf(x):
        x = np.sort(x)
        y = np.arange(1, len(x) + 1) / len(x)
        return x, y

    fig, ax = plt.subplots(figsize=(5, 4))
    x0, y0 = ecdf(neg)
    x1, y1 = ecdf(pos)
    ax.plot(x0, y0, label="neg ECDF", linewidth=2)
    ax.plot(x1, y1, label="pos ECDF", linewidth=2)
    ax.set_xlabel("Predicted P(class=1)")
    ax.set_ylabel("ECDF")
    ax.set_title("ECDF of scores")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_prefix}__score_ecdf.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_threshold_sweep(labels: np.ndarray, probs: np.ndarray, out_prefix: Path):
    # Use PR thresholds (these are the unique score cutoffs in descending-ish order)
    precision, recall, thresholds = precision_recall_curve(labels, probs)

    # thresholds has length = len(precision)-1
    thr = thresholds
    if thr.size == 0:
        return

    # For each threshold t, predict positive if prob >= t
    # Vectorized-ish: sort thresholds and evaluate in a loop (thr count is usually manageable)
    precs = []
    recs = []
    f1s = []
    pred_rates = []
    for t in thr:
        pred = (probs >= t).astype(int)
        precs.append(precision_score(labels, pred, zero_division=0))
        recs.append(recall_score(labels, pred, zero_division=0))
        f1s.append(f1_score(labels, pred, zero_division=0))
        pred_rates.append(pred.mean())

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thr, precs, label="precision", linewidth=2)
    ax.plot(thr, recs, label="recall", linewidth=2)
    ax.plot(thr, f1s, label="F1", linewidth=2)
    ax.plot(thr, pred_rates, label="predicted + rate", linewidth=2)
    ax.set_xlabel("Threshold on P(class=1)")
    ax.set_ylabel("Metric value")
    ax.set_title("Threshold sweep")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_prefix}__threshold_sweep.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_pr_zoom_and_lift(labels: np.ndarray, probs: np.ndarray, out_prefix: Path):
    pos_rate = labels.mean()
    precision, recall, _ = precision_recall_curve(labels, probs)

    # Zoom PR near baseline
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.step(recall, precision, where="post", linewidth=2)
    ax.hlines(pos_rate, 0, 1, linestyles="--", linewidth=0.8)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR (zoom)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(0.05, min(1.0, pos_rate * 20)))  # tweak as you like
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_prefix}__pr_zoom.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Lift curve: precision / prevalence
    lift = np.divide(precision, pos_rate, out=np.zeros_like(precision), where=pos_rate > 0)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.step(recall, lift, where="post", linewidth=2)
    ax.hlines(1.0, 0, 1, linestyles="--", linewidth=0.8)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Lift (precision / prevalence)")
    ax.set_title("Lift vs recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(2.0, np.nanmax(lift[np.isfinite(lift)]) if np.isfinite(lift).any() else 2.0))
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_prefix}__lift.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_calibration(labels: np.ndarray, probs: np.ndarray, out_prefix: Path, n_bins: int = 15):
    # With heavy imbalance, calibration is noisy; still useful to see if everything collapses near 0.5 or 0.
    frac_pos, mean_pred = calibration_curve(labels, probs, n_bins=n_bins, strategy="uniform")
    brier = brier_score_loss(labels, probs)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label="model")
    ax.plot([0, 1], [0, 1], "--", linewidth=0.8, label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(f"Calibration (Brier={brier:.4f})")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_prefix}__calibration.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ensure_gpu_available():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    slurm_gpus = os.environ.get("SLURM_JOB_GPUS", "unset")
    hostname = socket.gethostname()
    print(f"Host={hostname}; CUDA_VISIBLE_DEVICES={visible}; SLURM_JOB_GPUS={slurm_gpus}", flush=True)
    print(f"torch.version.cuda={torch.version.cuda}", flush=True)

    try:
        is_available = torch.cuda.is_available()
    except Exception as exc:
        is_available = False
        print(f"torch.cuda.is_available() failed: {exc!r}", flush=True)

    try:
        device_count = torch.cuda.device_count()
    except Exception as exc:
        device_count = 0
        print(f"torch.cuda.device_count() failed: {exc!r}", flush=True)

    if not is_available or device_count == 0:
        raise RuntimeError(
            "CUDA is not available. Check NVIDIA driver, CUDA runtime, and CUDA_VISIBLE_DEVICES."
        )

    device_index = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(device_index)
    print(
        f"GPU available: {device_name} (index {device_index}); "
        f"visible GPUs={device_count}; CUDA_VISIBLE_DEVICES={visible}", flush=True
    )


def load_test_set(data_dir: Path) -> Tuple[List[str], np.ndarray, str]:
    full_pos = data_dir / "full_test_chrom_test_pos_all.parquet"
    full_neg = data_dir / "full_test_chrom_test_neg_all.parquet"
    split_pos = data_dir / "test_positives.parquet"
    split_neg = data_dir / "test_negatives.parquet"

    if full_pos.exists() and full_neg.exists():
        pos_path, neg_path = full_pos, full_neg
        dataset_label = "full_test_chrom"
    elif split_pos.exists() and split_neg.exists():
        pos_path, neg_path = split_pos, split_neg
        dataset_label = "test_split"
    else:
        expected = [
            str(full_pos), str(full_neg),
            str(split_pos), str(split_neg),
        ]
        raise FileNotFoundError(
            "Missing test files. Expected either full_test_chrom_test_pos_all/full_test_chrom_test_neg_all "
            "or test_positives/test_negatives in: "
            f"{data_dir}. Checked: {expected}"
        )

    df_pos = pd.read_parquet(pos_path)
    df_neg = pd.read_parquet(neg_path)
    df = pd.concat([df_pos, df_neg], ignore_index=True)

    sequences = df["seq"].tolist()
    labels = df["label"].values.astype(int)
    assert set(np.unique(labels)).issubset({0, 1}), "Labels must be 0/1 for ROC/PR"

    return sequences, labels, dataset_label

@torch.inference_mode()
def get_predictions(model_dir: Path, sequences: List[str], max_length: int) -> np.ndarray:
    # Tokenizer: try model_dir first, fall back to default GPN if needed
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    except Exception:
        print(f"    Warning: Tokenizer not found in {model_dir}", flush=True)
        raise ValueError(f"Tokenizer not found in {model_dir}")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        trust_remote_code=True,
    ).to(DEVICE).eval()

    probs: List[float] = []

    for i in range(0, len(sequences), BATCH_SIZE):
        batch = sequences[i:i + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(DEVICE)

        # Some models (e.g., ConvNetForSequenceClassification) don't accept attention_mask.
        inputs.pop("attention_mask", None)

        outputs = model(**inputs)
        logits = outputs.logits  # shape: (batch_size, num_labels)
        # print(f"logits.shape = {logits.shape}", flush=True) #for AP2-I logits.shape = torch.Size([256, 2]) 

        # Binary classification: take probability of class 1
        batch_prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

        probs.extend(batch_prob.tolist())

    # Free VRAM if using GPU
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return np.array(probs, dtype=np.float32)


def main():
    args = parse_args()
    ensure_gpu_available()

    # Output directory
    if args.output_dir is None:
        args.output_dir = Path.cwd() / f"eval_{args.name}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutputs → {args.output_dir}\n", flush=True)

    # Load test data once
    sequences, labels, dataset_label = load_test_set(args.test_data_dir)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    pos_rate = labels.mean() # positive label is 1, negative label is 0
    print(
        f"Test set loaded ({dataset_label}): {len(labels):,} sequences "
        f"({n_pos:,} positive, {n_neg:,} negative); "
        f"inference max_length={args.max_length}",
        flush=True,
    )

    # Model list
    if args.model_names:
        if len(args.model_names) != len(args.model_dirs):
            raise ValueError("--model-names must have same length as --model-dirs")
        model_pairs = list(zip(args.model_names, args.model_dirs))
    else:
        model_pairs = [(p.name.replace("_", " "), p) for p in args.model_dirs]

    results = []
    roc_curves = {}
    pr_curves = {}

    print(f"Evaluating {len(model_pairs)} model(s):\n", flush=True)
    for display_name, model_dir in model_pairs:
        cache_file = args.output_dir / (
            f"{args.name}__probs__{_safe_name(display_name)}__maxlen{args.max_length}.npy"
        )

        if not args.force_rerun and cache_file.exists():
            print(f"  Cached → {display_name}", flush=True)
            probs = np.load(cache_file)
        else:
            print(f"  Inference → {display_name}  ({model_dir})", flush=True)
            probs = get_predictions(model_dir, sequences, args.max_length)
            np.save(cache_file, probs)
            print(f"    Cached → {cache_file.name}", flush=True)

        # Adding some new debug plots
        # Basic sanity checks
        assert probs.shape[0] == labels.shape[0], "probs/labels length mismatch"
        if not np.isfinite(probs).all():
            print(f"    WARNING: non-finite probs detected for {display_name}", flush=True)

        # Debug: score stats + plots
        dbg = prob_diagnostics(labels, probs)
        # Save these into results rows (super useful when something degenerates)
        # (you can keep them or write a separate CSV)
        dbg_row = {f"dbg_{k}": v for k, v in dbg.items()}

        if args.debug_plots:
            prefix = args.output_dir / f"{args.name}__{_safe_name(display_name)}"
            plot_score_dists(labels, probs, prefix)
            plot_threshold_sweep(labels, probs, prefix)
            plot_pr_zoom_and_lift(labels, probs, prefix)
            plot_calibration(labels, probs, prefix)
        
        # Metrics + curves
        fpr, tpr, _ = roc_curve(labels, probs)
        precision, recall, _ = precision_recall_curve(labels, probs)
        auroc = auc(fpr, tpr)
        auprc = average_precision_score(labels, probs)

        roc_curves[display_name] = (fpr, tpr, auroc)
        pr_curves[display_name] = (precision, recall, auprc)

        results.append({
            "model": display_name,
            "auROC": round(float(auroc), 4),
            "auPRC": round(float(auprc), 4),
            "n_pos": int(labels.sum()),
            "n_neg": int(len(labels) - labels.sum()),
            "n_total": int(len(labels)),
            "pos_rate": round(float(pos_rate), 4),
            **dbg_row,
        })

    # Save metrics
    metrics_df = pd.DataFrame(results)
    metrics_path = args.output_dir / f"{args.name}_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics → {metrics_path}", flush=True)

    # New dataframe for the model directory and the model name
    model_df = pd.DataFrame(model_pairs)
    model_df.columns = ["model_name", "model_dir"]
    model_df.to_csv(args.output_dir / f"{args.name}_models.csv", index=False)
    print(f"\nModels → {args.output_dir / f"{args.name}_models.csv"}", flush=True)

    # ROC plot
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (fpr, tpr, auroc) in roc_curves.items():
        ax.plot(fpr, tpr, label=f"{name} (auROC {auroc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "--", lw=0.8, color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{args.name.replace('_', ' ')} - ROC")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(args.output_dir / f"{args.name}_ROC.{ext}", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # PR plot
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (precision, recall, auprc) in pr_curves.items():
        ax.plot(recall, precision, label=f"{name} (auPRC {auprc:.3f})", linewidth=2)
    ax.hlines(pos_rate, 0, 1, linestyles="--", linewidth=0.8, color="gray",
              label=f"Baseline {pos_rate:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{args.name.replace('_', ' ')} - Precision-Recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False)
    # Trying to remove the black boarders. 
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(args.output_dir / f"{args.name}_PR.{ext}", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"\nAll done! Check the folder:\n  {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
