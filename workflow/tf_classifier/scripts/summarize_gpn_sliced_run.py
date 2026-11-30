"""
Emit a one-row JSON summary for a single Snakefile.gpn_sliced training run.

Pulls eval/test auPRC and loss values from the latest trainer_state.json in
the run's output directory, counts train/val/test positives and negatives
from the parquet files the run actually saw, and counts peaks from the
data-config's `post_chip_peak` BED.

Missing artifacts produce null values rather than hard errors.
"""

import argparse
import json
import math
import os
import re
from typing import Optional

import pyarrow.parquet as pq
import yaml


def _num_or_none(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def latest_trainer_state_path(run_dir: str) -> Optional[str]:
    if not os.path.isdir(run_dir):
        return None
    candidates = []
    for name in os.listdir(run_dir):
        m = re.fullmatch(r"checkpoint-(\d+)", name)
        if not m:
            continue
        state_path = os.path.join(run_dir, name, "trainer_state.json")
        if os.path.exists(state_path):
            candidates.append((int(m.group(1)), state_path))
    if not candidates:
        top = os.path.join(run_dir, "trainer_state.json")
        return top if os.path.exists(top) else None
    candidates.sort()
    return candidates[-1][1]


def extract_metrics(trainer_state_path: Optional[str]) -> dict:
    out = {
        "best_eval_auprc": None,
        "best_eval_step": None,
        "final_eval_auprc": None,
        "best_eval_loss": None,
        "final_eval_loss": None,
        "test_auprc_at_best_eval": None,
        "final_test_auprc": None,
        "final_train_loss": None,
        "global_step": None,
        "best_model_checkpoint": None,
    }
    if not trainer_state_path:
        return out

    with open(trainer_state_path) as f:
        state = json.load(f)

    out["global_step"] = state.get("global_step")
    out["best_model_checkpoint"] = state.get("best_model_checkpoint")

    log = state.get("log_history") or []

    eval_entries = [e for e in log if "eval_auprc" in e]
    test_entries = [e for e in log if "test_auprc" in e]
    # Training-step loss entries have "loss" without "eval_" prefix.
    train_entries = [e for e in log if "loss" in e and "eval_loss" not in e]

    if eval_entries:
        best_e = max(eval_entries, key=lambda e: _num_or_none(e.get("eval_auprc")) or -math.inf)
        out["best_eval_auprc"] = _num_or_none(best_e.get("eval_auprc"))
        out["best_eval_step"] = best_e.get("step")
        out["final_eval_auprc"] = _num_or_none(eval_entries[-1].get("eval_auprc"))

        eval_losses = [(_num_or_none(e.get("eval_loss")), e.get("step")) for e in eval_entries]
        eval_losses = [(v, s) for v, s in eval_losses if v is not None]
        if eval_losses:
            out["best_eval_loss"] = min(v for v, _ in eval_losses)
            out["final_eval_loss"] = eval_losses[-1][0]

        best_eval_step = best_e.get("step")
        test_at_best = next(
            (e for e in test_entries if e.get("step") == best_eval_step), None
        )
        out["test_auprc_at_best_eval"] = (
            _num_or_none(test_at_best.get("test_auprc")) if test_at_best else None
        )

    if test_entries:
        out["final_test_auprc"] = _num_or_none(test_entries[-1].get("test_auprc"))

    if train_entries:
        out["final_train_loss"] = _num_or_none(train_entries[-1].get("loss"))

    return out


def count_parquet_rows(path: str):
    if not os.path.exists(path):
        return None
    try:
        return int(pq.read_metadata(path).num_rows)
    except Exception:
        return None


def count_peaks(peak_file: Optional[str], val_chroms, test_chroms):
    if not peak_file or not os.path.exists(peak_file):
        return None, None, None, None
    val_set = set(val_chroms or [])
    test_set = set(test_chroms or [])
    total = n_val = n_test = 0
    with open(peak_file) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            chrom = line.split("\t", 1)[0]
            total += 1
            if chrom in val_set:
                n_val += 1
            elif chrom in test_set:
                n_test += 1
    n_train = total - n_val - n_test
    return total, n_train, n_val, n_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="Run directory containing checkpoint-*/trainer_state.json")
    ap.add_argument("--data-dir", required=True, help="Dir with {train,val,test}_{positives,negatives}.parquet")
    ap.add_argument("--data-config", required=True, help="Archive data-config YAML for this TF")
    ap.add_argument("--tf", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--freeze-method", default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pretrained-backbone-trainable", default="unknown")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    metrics = extract_metrics(latest_trainer_state_path(args.model_dir))

    counts = {}
    for split in ("train", "val", "test"):
        for pol in ("positives", "negatives"):
            pq_path = os.path.join(args.data_dir, f"{split}_{pol}.parquet")
            counts[f"n_{split}_{'pos' if pol == 'positives' else 'neg'}"] = count_parquet_rows(pq_path)

    peak_file = None
    val_chroms = test_chroms = []
    if os.path.exists(args.data_config):
        with open(args.data_config) as f:
            cfg = yaml.safe_load(f) or {}
        peak_file = cfg.get("post_chip_peak") or cfg.get("chip_peak_narrowPeak")
        val_chroms = cfg.get("val_chrom") or []
        test_chroms = cfg.get("test_chrom") or []

    n_peaks_total, n_peaks_train, n_peaks_val, n_peaks_test = count_peaks(
        peak_file, val_chroms, test_chroms
    )

    row = {
        "tf": args.tf,
        "arm": args.arm,
        "depth": args.depth,
        "condition": args.condition,
        "freeze_method": args.freeze_method,
        "seed": args.seed,
        "pretrained_backbone_trainable": args.pretrained_backbone_trainable,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "n_peaks_total": n_peaks_total,
        "n_peaks_train": n_peaks_train,
        "n_peaks_val": n_peaks_val,
        "n_peaks_test": n_peaks_test,
        **counts,
        **metrics,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(row, f, indent=2, sort_keys=False)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
