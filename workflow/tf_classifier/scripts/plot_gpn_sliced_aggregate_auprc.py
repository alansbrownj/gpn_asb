"""
Aggregate auPRC/auROC overlay plots for a (tf, depth) slice experiment.

Reads pre-computed per-run probability .npy files (produced by run_auPRC_on_one.py
via plot_gpn_sliced_per_run) and test-set labels from parquet files. Does NOT run
GPU inference.

Outputs (in --output-dir):
  {tf}_d{depth}_PR.pdf/png   — precision-recall overlay, one curve per condition×seed
  {tf}_d{depth}_ROC.pdf/png  — ROC overlay
  {tf}_d{depth}_metrics.csv  — one row per run: tf, depth, arm, condition, seed, auprc, auroc, n_pos, n_neg
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

CONDITION_COLORS = {
    "pretrained": "tab:blue",
    "scratch": "tab:orange",
}
# linestyles cycle for seeds within the same condition
_LS = ["-", "--", "-.", ":"]


def load_labels(test_data_dir: Path) -> np.ndarray:
    pos = pd.read_parquet(test_data_dir / "test_positives.parquet")
    neg = pd.read_parquet(test_data_dir / "test_negatives.parquet")
    labels = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)])
    return labels, len(pos), len(neg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-data-dir", required=True,
                        help="Dir containing test_positives.parquet + test_negatives.parquet")
    parser.add_argument("--probs-caches", nargs="+", required=True,
                        help="Per-run .npy probability arrays (parallel to --conditions/--seeds)")
    parser.add_argument("--conditions", nargs="+", required=True,
                        help="Condition string for each probs-cache entry (e.g. scratch pretrained)")
    parser.add_argument("--seeds", nargs="+", type=int, required=True,
                        help="Seed integer for each probs-cache entry")
    parser.add_argument("--arm", required=True,
                        help="Experiment arm (arm_a or arm_b)")
    parser.add_argument("--tf", required=True,
                        help="TF / chip_target name")
    parser.add_argument("--depth", type=int, required=True,
                        help="Number of backbone layers used (depth wildcard)")
    parser.add_argument("--freeze-method", default=None,
                        help="Freeze method label for plot titles and metrics rows")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to write plots and metrics CSV")
    args = parser.parse_args()

    if len(args.probs_caches) != len(args.conditions) or len(args.probs_caches) != len(args.seeds):
        raise ValueError(
            f"--probs-caches ({len(args.probs_caches)}), --conditions ({len(args.conditions)}), "
            f"and --seeds ({len(args.seeds)}) must all have the same length."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_data_dir = Path(args.test_data_dir)
    labels, n_pos, n_neg = load_labels(test_data_dir)
    pos_rate = labels.mean()

    fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))

    # track per-condition seed index for linestyle cycling
    condition_seed_idx: dict[str, int] = {}

    rows = []
    for probs_path, condition, seed in zip(args.probs_caches, args.conditions, args.seeds):
        probs = np.load(probs_path)

        auprc = float(average_precision_score(labels, probs))
        auroc = float(roc_auc_score(labels, probs))

        precision, recall, _ = precision_recall_curve(labels, probs)
        fpr, tpr, _ = roc_curve(labels, probs)

        color = CONDITION_COLORS.get(condition)
        idx = condition_seed_idx.get(condition, 0)
        ls = _LS[idx % len(_LS)]
        condition_seed_idx[condition] = idx + 1

        label_str = f"{condition} seed-{seed} (auPRC={auprc:.3f})"
        ax_pr.plot(recall, precision, color=color, linestyle=ls, alpha=0.8, label=label_str)

        roc_label = f"{condition} seed-{seed} (auROC={auroc:.3f})"
        ax_roc.plot(fpr, tpr, color=color, linestyle=ls, alpha=0.8, label=roc_label)

        rows.append({
            "tf": args.tf,
            "depth": args.depth,
            "arm": args.arm,
            "freeze_method": args.freeze_method,
            "condition": condition,
            "seed": seed,
            "auprc": auprc,
            "auroc": auroc,
            "n_pos": n_pos,
            "n_neg": n_neg,
        })

    title_suffix = f"  freeze-{args.freeze_method}" if args.freeze_method else ""
    ax_pr.axhline(pos_rate, ls="--", color="gray", linewidth=1,
                  label=f"Baseline (pos rate={pos_rate:.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1)
    ax_pr.set_title(f"{args.tf}  depth-{args.depth}{title_suffix}")
    ax_pr.legend(fontsize=7, loc="upper right")
    fig_pr.tight_layout()

    ax_roc.plot([0, 1], [0, 1], ls="--", color="gray", linewidth=1, label="Random")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1)
    ax_roc.set_title(f"{args.tf}  depth-{args.depth}{title_suffix}")
    ax_roc.legend(fontsize=7, loc="lower right")
    fig_roc.tight_layout()

    stem = f"{args.tf}_d{args.depth}"
    fig_pr.savefig(out_dir / f"{stem}_PR.pdf")
    fig_pr.savefig(out_dir / f"{stem}_PR.png", dpi=150)
    fig_roc.savefig(out_dir / f"{stem}_ROC.pdf")
    fig_roc.savefig(out_dir / f"{stem}_ROC.png", dpi=150)
    plt.close("all")

    metrics_df = pd.DataFrame(rows, columns=[
        "tf", "depth", "arm", "freeze_method", "condition", "seed",
        "auprc", "auroc", "n_pos", "n_neg",
    ])
    metrics_df.to_csv(out_dir / f"{stem}_metrics.csv", index=False)
    print(f"Wrote aggregate plots and metrics to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
