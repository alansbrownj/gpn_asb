"""
Collate per-run JSON summaries written by summarize_gpn_sliced_run.py into
one CSV, one row per (tf, arm, depth, condition, freeze_method, seed).
"""

import argparse
import csv
import json
import os


COLUMNS = [
    "tf", "arm", "depth", "condition", "freeze_method", "seed",
    "pretrained_backbone_trainable",
    "max_steps", "learning_rate",
    "n_peaks_total", "n_peaks_train", "n_peaks_val", "n_peaks_test",
    "n_train_pos", "n_train_neg",
    "n_val_pos", "n_val_neg",
    "n_test_pos", "n_test_neg",
    "best_eval_auprc", "best_eval_step", "final_eval_auprc",
    "best_eval_loss", "final_eval_loss",
    "test_auprc_at_best_eval", "final_test_auprc",
    "final_train_loss",
    "global_step", "best_model_checkpoint",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="Per-run JSON summaries")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rows = []
    for path in args.inputs:
        with open(path) as f:
            row = json.load(f)
        rows.append(row)

    rows.sort(key=lambda r: (
        r.get("tf") or "",
        r.get("arm") or "",
        r.get("depth") or 0,
        r.get("condition") or "",
        r.get("freeze_method") or "",
        r.get("seed") or 0,
    ))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote {len(rows)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
