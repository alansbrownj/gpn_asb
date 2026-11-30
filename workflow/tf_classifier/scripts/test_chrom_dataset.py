#!/usr/bin/env python
"""
Build a comprehensive evaluation set (positives & negatives) on a selected
held-out chromosome partition.

Positives:
  - Base: one L-bp window centered at each peak midpoint.
  - Aug: +K_pos per region such that the original center is inside the new window
         and at least `shift_center_buffer` bp from both edges.

Negatives:
  - Base: tile the complement of (positives expanded by ±exclusion_flank) and blacklist,
          with non-overlapping L-bp bins (drop tails < L).
  - Aug: +K_neg jittered per base bin, with integer shift d ∈ [-jitter_bp, +jitter_bp],
         constrained so the new window remains within the same negative interval.

Only exhaustive held-out-set construction; no training/domain/webdataset code.

Config (YAML) expected keys:
  post_chip_peak: path to peaks (3-column BED: chrom, start, end)
  genome_size_file: path to .fai
  blacklist_file: "" or path to BED (optional)
  val_chrom: [list, ...]
  test_chrom: [list, ...]
  target_window_length: 512 (default if absent)
  shift_center_buffer: 40 (default if absent)

Optional overrides (YAML or CLI):
  neg_exclusion_flank: 500 (default)
  pos_extra_per_region: 5 (default)
  neg_extra_per_bin: 5 (default)
  neg_jitter_bp: 256 (default)
  shuffle_seed: int (default = SEED if not provided)

Usage:
  python test_chrom_dataset.py -c config.yaml -o out_dir --prefix single
  time for i in AP2-EXP2 AP2-EXP AP2-G2 AP2-G3 AP2-G4 AP2-G5 AP2-G AP2-HC AP2-HS AP2-I AP2-L AP2-LT AP2-O2 AP2-O5 AP2-P AP2-Tel HP1 MORC PF3D7_0613800 PF3D7_1115500 PF3D7_1239200 SIP2 ; do python scripts/test_chrom_dataset.py -c configs/data_configs/${i}.yaml -o output/test_chrom/${i} --prefix full_test_chrom ; done
"""

import os
import argparse
import logging
import yaml
import numpy as np
import pandas as pd
from pybedtools import BedTool, Interval
from pysam import FastaFile


# If you prefer zero dependency on seqchromloader, parse the .fai yourself.
from seqchromloader import utils  # used for get_genome_sizes & filter_chromosomes

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

SEED = 223344
RNG = np.random.default_rng(SEED)


# -------------------- helpers --------------------

def _normalize_chrom_list(cfg: dict, key: str, *, require_non_empty: bool) -> list[str]:
    chroms = cfg.get(key)
    if not isinstance(chroms, list):
        raise ValueError(f"Config key '{key}' must be a YAML list of chromosome names.")
    normalized = []
    for idx, chrom in enumerate(chroms):
        if not isinstance(chrom, str) or not chrom.strip():
            raise ValueError(
                f"Config key '{key}' contains invalid chromosome at index {idx}: {chrom!r}"
            )
        normalized.append(chrom.strip())
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"Config key '{key}' contains duplicate chromosome names: {normalized}")
    if require_non_empty and len(normalized) == 0:
        raise ValueError(f"Config key '{key}' must be non-empty for full test chromosome generation.")
    return normalized

def validate_chrom_partitions(cfg: dict, *, require_test_non_empty: bool) -> tuple[list[str], list[str]]:
    val_chrom = _normalize_chrom_list(cfg, "val_chrom", require_non_empty=False)
    test_chrom = _normalize_chrom_list(cfg, "test_chrom", require_non_empty=require_test_non_empty)
    overlap = sorted(set(val_chrom) & set(test_chrom))
    if overlap:
        raise ValueError(
            f"Validation/test chromosome sets must be disjoint. Overlap: {', '.join(overlap)}"
        )
    return val_chrom, test_chrom

def assert_split_chrom_coverage(
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    expected_chroms: list[str],
    split_name: str,
) -> None:
    expected = set(expected_chroms)
    pos_chroms = set(pos_df["chrom"].unique()) if len(pos_df) > 0 else set()
    neg_chroms = set(neg_df["chrom"].unique()) if len(neg_df) > 0 else set()
    covered = pos_chroms | neg_chroms
    missing = sorted(expected - covered)
    if missing:
        raise ValueError(
            f"Full {split_name} chromosome output is missing configured chromosomes: "
            + ", ".join(missing)
        )
    missing_in_pos = sorted(expected - pos_chroms)
    missing_in_neg = sorted(expected - neg_chroms)
    if missing_in_pos:
        logging.warning(
            "Positives do not contain all %s chromosomes: %s",
            split_name,
            ", ".join(missing_in_pos),
        )
    if missing_in_neg:
        logging.warning(
            "Negatives do not contain all %s chromosomes: %s",
            split_name,
            ", ".join(missing_in_neg),
        )


def get_selected_chroms(cfg: dict, chrom_key: str) -> list[str]:
    val_chrom, test_chrom = validate_chrom_partitions(
        cfg,
        require_test_non_empty=(chrom_key == "test_chrom"),
    )
    if chrom_key == "val_chrom":
        selected = val_chrom
    elif chrom_key == "test_chrom":
        selected = test_chrom
    else:
        raise ValueError(f"Unsupported chrom_key: {chrom_key}")

    if not selected:
        raise ValueError(f"Config key '{chrom_key}' must be non-empty for exhaustive output generation.")
    return selected

# IUPAC-aware reverse complement
_RC = str.maketrans(
    "ACGTRYSWKMBDHVNacgtryswkmbdhvn",
    "TGCAYRSWMKVHDBNtgcayrswmkvhdbn"
)

def revcomp(seq: str) -> str:
    return seq.translate(_RC)[::-1]

def attach_sequences(df: pd.DataFrame, fasta_path: str) -> pd.DataFrame:
    """
    Add a 'seq' column using 0-based, half-open coordinates [start, end).
    If a 'strand' column exists and equals '-', reverse-complement the fetched slice.
    """
    out = df.copy()
    if out.empty:
        out["seq"] = ""
        return out

    # Ensure required columns are present and typed
    for col in ("chrom", "start", "end"):
        if col not in out.columns:
            raise KeyError(f"attach_sequences: missing required column '{col}'")
    out["start"] = out["start"].astype(int)
    out["end"]   = out["end"].astype(int)

    use_strand = "strand" in out.columns
    seqs = []

    with FastaFile(fasta_path) as fa:
        for r in out.itertuples(index=False):
            s = fa.fetch(getattr(r, "chrom"), int(getattr(r, "start")), int(getattr(r, "end"))).upper()
            if use_strand and getattr(r, "strand") == "-":
                s = revcomp(s)
            # Defensive: enforce expected length
            if len(s) != (int(getattr(r, "end")) - int(getattr(r, "start"))):
                raise RuntimeError(
                    f"Fetched length {len(s)} != interval length {(int(getattr(r, 'end')) - int(getattr(r, 'start')))} "
                    f"at {getattr(r, 'chrom')}:{getattr(r, 'start')}-{getattr(r, 'end')}"
                )
            seqs.append(s)

    out["seq"] = seqs
    return out

def shuffle_df(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Deterministic shuffle for any dataframe using a single seed."""
    if df is None or len(df) <= 1:
        return df
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

def add_strand_both(df: pd.DataFrame, default_label: int | None = None, default_type: str | None = None) -> pd.DataFrame:
    """
    Duplicate rows for both '+' and '-' strands.
    If default_label/type are provided and the columns are absent, they’re added.
    """
    base = df.copy()
    if default_label is not None and 'label' not in base.columns:
        base['label'] = int(default_label)
    if default_type is not None and 'type' not in base.columns:
        base['type'] = str(default_type)
    return pd.concat([base.assign(strand='+'), base.assign(strand='-')], ignore_index=True)

def write_parquet_safe(df: pd.DataFrame, path: str):
    """
    Write Parquet with pyarrow if available, else fall back to fastparquet.
    """
    try:
        df.to_parquet(path, index=False)  # pyarrow default if installed
    except Exception as e1:
        try:
            df.to_parquet(path, index=False, engine="fastparquet")
        except Exception as e2:
            import traceback as _tb
            logging.error(f"Failed to write Parquet with both pyarrow and fastparquet.\n"
                          f"pyarrow error: {e1}\nfastparquet error: {e2}\n{_tb.format_exc()}")
            raise

def genome_size_to_bdt(genome_size_df: pd.DataFrame) -> BedTool:
    """Convert a DataFrame with columns [chrom, length] to a BedTool of [chrom, 0, length]."""
    intervals = [Interval(row.chrom, 0, int(row.length)) for row in genome_size_df.itertuples()]
    return BedTool(intervals)

def read_peaks_3col(path: str) -> pd.DataFrame:
    return pd.read_table(path, header=None, usecols=[0,1,2], names=["chrom","start","end"])

def center_windows_from_peaks(peaks: pd.DataFrame, L: int, chrom_len: dict) -> pd.DataFrame:
    """One L-bp window centered at each peak midpoint (clipped to chrom bounds)."""
    half = L // 2
    df = peaks.copy()
    mid = ((df["start"] + df["end"]) // 2).astype(int)
    s = (mid - half)
    # clip to chromosome bounds
    s = s.clip(lower=0)
    e = s + L
    # if e > chrom_len, shift back
    s = np.minimum(s, np.array([chrom_len.get(c, 1_000_000_000) - L for c in df["chrom"]]))
    df["start"] = s.astype(int)
    df["end"] = (df["start"] + L).astype(int)
    return df[["chrom","start","end"]]

def expand_windows_clip(df: pd.DataFrame, flank: int, chrom_len: dict) -> pd.DataFrame:
    """
    Expand windows by ±flank and clip to [0, chrom_len[chrom]].
    Drops rows where end <= start after clipping.
    """
    ex = df.copy()
    ex["start"] = ex["start"] - flank
    ex["end"]   = ex["end"] + flank
    ex["chrom_len"] = ex["chrom"].map(chrom_len)
    ex["start"] = ex["start"].clip(lower=0)
    ex["end"]   = ex[["end", "chrom_len"]].min(axis=1)
    ex = ex[ex["end"] > ex["start"]]
    return ex[["chrom","start","end"]]

def clip_to_genome(bdt: BedTool, genome_bdt: BedTool) -> BedTool:
    return bdt.intersect(genome_bdt)

def subtract_if_nonempty(a: BedTool, b: BedTool | None) -> BedTool:
    if b is None or len(b) == 0:
        return a
    return a.subtract(b)

def tile_intervals_nonoverlap_with_span(bdt: BedTool, L: int) -> pd.DataFrame:
    """
    Tile each interval of `bdt` with non-overlapping L-bp bins.
    Also return the source interval [span_start, span_end] so later jitter
    can keep windows within the same negative interval.
    """
    rows = []
    for itv in bdt:
        span_start = int(itv.start)
        span_end   = int(itv.end)
        chrom = itv.chrom
        if span_end - span_start < L:
            continue
        for s in range(span_start, span_end - L + 1, L):
            rows.append((chrom, s, s + L, span_start, span_end))
    if not rows:
        return pd.DataFrame(columns=["chrom","start","end","span_start","span_end"])
    return pd.DataFrame(rows, columns=["chrom","start","end","span_start","span_end"])

def positives_jitter(pos_center: pd.DataFrame,
                     L: int,
                     buffer_bp: int,
                     chrom_len: dict,
                     blacklist_bdt: BedTool | None,
                     k: int) -> pd.DataFrame:
    """
    For each positive base window, generate k augmented windows such that:
      - the ORIGINAL center is inside the new window, and
      - the ORIGINAL center is ≥ buffer_bp from both edges.
    """
    if len(pos_center) == 0 or k <= 0:
        return pd.DataFrame(columns=["chrom","start","end"])

    # Compute original centers
    c = (pos_center["start"] + L//2).to_numpy()
    chroms = pos_center["chrom"].to_numpy()

    starts = []
    chrom_arr = []
    for i in range(len(pos_center)):
        ci = int(c[i])
        chrom = chroms[i]
        Lmax = chrom_len[chrom]
        # Allowed start range before bounds:
        s_lo = ci - (L - buffer_bp)
        s_hi = ci - buffer_bp
        # Clamp to bounds [0, Lmax-L]
        s_lo = max(0, s_lo)
        s_hi = min(s_hi, Lmax - L)
        if s_lo > s_hi:
            # No valid jitter that keeps the center ≥ buffer from both ends; skip.
            continue
        # Sample k integer starts uniformly from [s_lo, s_hi]
        # (with replacement; repeated starts are allowed)
        si = RNG.integers(low=s_lo, high=s_hi + 1, size=k, endpoint=False)
        starts.append(si)
        chrom_arr.append(np.full(k, chrom, dtype=object))

    if not starts:
        return pd.DataFrame(columns=["chrom","start","end"])

    starts = np.concatenate(starts)
    chrom_arr = np.concatenate(chrom_arr)
    df = pd.DataFrame({"chrom": chrom_arr, "start": starts})
    df["end"] = df["start"] + L

    # Exclude any jittered positives that overlap the blacklist
    if blacklist_bdt is not None and len(blacklist_bdt) > 0 and len(df) > 0:
        df = BedTool.from_dataframe(df).intersect(blacklist_bdt, v=True).to_dataframe()

    return df[["chrom","start","end"]]

def negatives_jitter(neg_bins: pd.DataFrame,
                     L: int,
                     jitter_bp: int,
                     k: int) -> pd.DataFrame:
    """
    For each negative base bin row with columns [chrom,start,end,span_start,span_end],
    sample k integer shifts d ∈ [-jitter_bp, +jitter_bp], constrained so the resulting
    window remains within [span_start, span_end].
    """
    if len(neg_bins) == 0 or k <= 0:
        return pd.DataFrame(columns=["chrom","start","end"])

    rows = []
    for r in neg_bins.itertuples(index=False):
        s = int(r.start)
        span_lo = int(r.span_start)
        span_hi = int(r.span_end) - L  # last valid start within span
        # Allowed jitter range after enforcing span bounds:
        dmin = max(-jitter_bp, span_lo - s)
        dmax = min(+jitter_bp, span_hi - s)
        if dmin > dmax:
            continue  # no room to jitter
        # Sample k integers in [dmin, dmax]
        ds = RNG.integers(low=dmin, high=dmax + 1, size=k, endpoint=False)
        starts = s + ds
        for st in starts:
            rows.append((r.chrom, int(st), int(st) + L))
    if not rows:
        return pd.DataFrame(columns=["chrom","start","end"])
    return pd.DataFrame(rows, columns=["chrom","start","end"])


# -------------------- main build --------------------

def build_test_exhaustive(config_path: str,
                          out_dir: str,
                          prefix: str,
                          chrom_key: str = "test_chrom",
                          pos_extra_per_region: int = 5,
                          neg_extra_per_bin: int = 5,
                          exclusion_flank: int = 500,
                          neg_jitter_bp: int = 256,
                          concat_outputs: bool = True,
                          strand_both: bool = True,
                          shuffle_seed: int | None = None):
    os.makedirs(out_dir, exist_ok=True)

    cfg = yaml.safe_load(open(config_path, "r"))
    genome_fasta = cfg.get("genome_fasta_file") or cfg.get("genome_fasta", None)
    if not genome_fasta:
        logging.warning("No genome_fasta_file provided; '.parquet' will be written without a 'seq' column. But this is REQUIRED for gpn models")

    peaks = read_peaks_3col(cfg["post_chip_peak"])
    selected_chroms = get_selected_chroms(cfg, chrom_key)
    split_label = "val" if chrom_key == "val_chrom" else "test"
    genome_size_file = cfg["genome_size_file"]
    blacklist_file = cfg.get("blacklist_file") or ""
    L = int(cfg.get("target_window_length", 512))
    buffer_bp = int(cfg.get("shift_center_buffer", 40))
    # single seed for ALL shuffles
    SHUFFLE_SEED = int(shuffle_seed if shuffle_seed is not None else cfg.get("shuffle_seed", SEED))

    # Build genome BedTools for the selected held-out chromosomes only
    gs_df_test = utils.get_genome_sizes(genome_size_file, to_keep=selected_chroms, to_filter=None)
    test_genome_bdt = genome_size_to_bdt(gs_df_test)
    chrom_len = dict(zip(gs_df_test["chrom"], gs_df_test["length"]))

    # Filter peaks to the selected held-out chromosomes
    peaks_test = utils.filter_chromosomes(peaks, to_keep=selected_chroms, to_filter=None)

    # Optional blacklist
    blacklist_bdt = None
    if isinstance(blacklist_file, str) and blacklist_file.strip() != "":
        blacklist_bdt = BedTool(blacklist_file)

    # ---------------- Positives ----------------
    # Base = centered L-bp windows
    pos_center = center_windows_from_peaks(peaks_test, L, chrom_len)
    # Drop those intersecting blacklist
    if blacklist_bdt is not None and len(blacklist_bdt) > 0 and len(pos_center) > 0:
        pos_center = BedTool.from_dataframe(pos_center).intersect(blacklist_bdt, v=True).to_dataframe()
        pos_center = pos_center[["chrom","start","end"]]

    # Augmented positives honoring buffer rule around the ORIGINAL center
    pos_aug = positives_jitter(pos_center, L, buffer_bp, chrom_len, blacklist_bdt, pos_extra_per_region)

    # ---------------- Negatives ----------------
    # Forbidden = expanded positives by ±exclusion_flank (clip to genome)
    pos_forbidden = expand_windows_clip(pos_center, exclusion_flank, chrom_len)
    pos_forbidden_bdt = BedTool.from_dataframe(pos_forbidden)  # already clipped; safe for bedtools

    # Negative space = test genome - forbidden - blacklist
    neg_space_bdt = subtract_if_nonempty(test_genome_bdt.subtract(pos_forbidden_bdt), blacklist_bdt)

    # Base negative bins = non-overlapping tiling with span
    neg_base = tile_intervals_nonoverlap_with_span(neg_space_bdt, L)

    # Augmented negatives = jitter within the same negative span (±neg_jitter_bp)
    neg_aug = negatives_jitter(neg_base, L, neg_jitter_bp, neg_extra_per_bin)

    # ---------------- Shuffle each set with ONE seed ----------------
    pos_center_sh = shuffle_df(pos_center, SHUFFLE_SEED)
    pos_aug_sh    = shuffle_df(pos_aug, SHUFFLE_SEED)
    neg_tiled_sh  = shuffle_df(neg_base[["chrom","start","end"]], SHUFFLE_SEED)
    neg_aug_sh    = shuffle_df(neg_aug, SHUFFLE_SEED)
    pos_coverage = pd.concat([pos_center_sh, pos_aug_sh], ignore_index=True)
    neg_coverage = pd.concat([neg_tiled_sh, neg_aug_sh], ignore_index=True)
    assert_split_chrom_coverage(pos_coverage, neg_coverage, selected_chroms, split_label)

    # ---------------- Write BEDs ----------------
    out_pos_center = os.path.join(out_dir, f"{prefix}_{split_label}_pos_center.bed")
    out_pos_aug    = os.path.join(out_dir, f"{prefix}_{split_label}_pos_aug.bed")
    out_neg_tiled  = os.path.join(out_dir, f"{prefix}_{split_label}_neg_tiled.bed")
    out_neg_aug    = os.path.join(out_dir, f"{prefix}_{split_label}_neg_aug.bed")

    if len(pos_center_sh) > 0:
        pos_center_sh.to_csv(out_pos_center, sep="\t", header=False, index=False)
    else:
        open(out_pos_center, "w").close()

    if len(pos_aug_sh) > 0:
        pos_aug_sh.to_csv(out_pos_aug, sep="\t", header=False, index=False)
    else:
        open(out_pos_aug, "w").close()

    if len(neg_tiled_sh) > 0:
        neg_tiled_sh.to_csv(out_neg_tiled, sep="\t", header=False, index=False)
    else:
        open(out_neg_tiled, "w").close()

    if len(neg_aug_sh) > 0:
        neg_aug_sh.to_csv(out_neg_aug, sep="\t", header=False, index=False)
    else:
        open(out_neg_aug, "w").close()

    # ---------------- Concat + Parquet (optional) ----------------
    if concat_outputs:
        # Prepare typed/labeled DataFrames (use the SHUFFLED components to build "all")
        pos_center_t = pos_center_sh.assign(type="pos_center", label=1)
        pos_aug_t    = pos_aug_sh.assign(type="pos_aug", label=1)
        neg_tiled_t  = neg_tiled_sh.assign(type="neg_tiled", label=0)
        neg_aug_t    = neg_aug_sh.assign(type="neg_aug", label=0)

        pos_all = pd.concat([pos_center_t, pos_aug_t], ignore_index=True)
        neg_all = pd.concat([neg_tiled_t, neg_aug_t], ignore_index=True)

        # Verify negatives don't intersect forbidden space (defensive)
        forbidden_bdt = BedTool.from_dataframe(expand_windows_clip(pos_center, exclusion_flank, chrom_len))
        if len(neg_all) > 0:
            bad = BedTool.from_dataframe(neg_all[["chrom","start","end"]]).intersect(forbidden_bdt, u=True)
            assert len(bad) == 0, f"{len(bad)} negative windows intersect forbidden space"

        # Optionally duplicate for both strands (to enable reverse complements downstream)
        if strand_both:
            pos_all = add_strand_both(pos_all)
            neg_all = add_strand_both(neg_all)

        # Single-seed shuffle (again) on the concatenated sets before writing
        pos_all_sh = shuffle_df(pos_all, SHUFFLE_SEED)
        neg_all_sh = shuffle_df(neg_all, SHUFFLE_SEED)

        if genome_fasta:
            logging.info("Attaching sequences to positives...")
            pos_all_sh = attach_sequences(pos_all_sh, genome_fasta)
            logging.info("Attaching sequences to negatives...")
            neg_all_sh = attach_sequences(neg_all_sh, genome_fasta)
        else:
            logging.warning("Skipping sequence attachment; 'seq' column will be absent.")

        out_pos_all_bed  = os.path.join(out_dir, f"{prefix}_{split_label}_pos_all.bed")
        out_neg_all_bed  = os.path.join(out_dir, f"{prefix}_{split_label}_neg_all.bed")
        out_pos_all_parq = os.path.join(out_dir, f"{prefix}_{split_label}_pos_all.parquet")
        out_neg_all_parq = os.path.join(out_dir, f"{prefix}_{split_label}_neg_all.parquet")

        # BEDs: include strand if present; write 3 or 4 columns accordingly
        pos_bed_cols = ["chrom","start","end","strand"] if "strand" in pos_all_sh.columns else ["chrom","start","end"]
        neg_bed_cols = ["chrom","start","end","strand"] if "strand" in neg_all_sh.columns else ["chrom","start","end"]

        if len(pos_all_sh) > 0:
            pos_all_sh[pos_bed_cols].to_csv(out_pos_all_bed, sep="\t", header=False, index=False)
        else:
            open(out_pos_all_bed, "w").close()

        if len(neg_all_sh) > 0:
            neg_all_sh[neg_bed_cols].to_csv(out_neg_all_bed, sep="\t", header=False, index=False)
        else:
            open(out_neg_all_bed, "w").close()

        # Parquet: keep rich columns for Snakemake (chrom,start,end,type,label[,strand])
        pos_cols = ["chrom","start","end","type","label"] + (["strand"] if "strand" in pos_all_sh.columns else [])
        neg_cols = ["chrom","start","end","type","label"] + (["strand"] if "strand" in neg_all_sh.columns else [])
        if "seq" in pos_all_sh.columns:
            pos_cols = ["chrom","start","end","seq"] + [c for c in pos_cols if c not in ("chrom","start","end")]
        if "seq" in neg_all_sh.columns:
            neg_cols = ["chrom","start","end","seq"] + [c for c in neg_cols if c not in ("chrom","start","end")]

        write_parquet_safe(pos_all_sh[pos_cols], out_pos_all_parq)
        write_parquet_safe(neg_all_sh[neg_cols], out_neg_all_parq)

        logging.info(f"Wrote: {out_pos_all_bed}")
        logging.info(f"Wrote: {out_neg_all_bed}")
        logging.info(f"Wrote: {out_pos_all_parq}")
        logging.info(f"Wrote: {out_neg_all_parq}")

    logging.info(f"Wrote: {out_pos_center}")
    logging.info(f"Wrote: {out_pos_aug}")
    logging.info(f"Wrote: {out_neg_tiled}")
    logging.info(f"Wrote: {out_neg_aug}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True, help="YAML with inputs & params")
    ap.add_argument("-o", "--output", required=True, help="Output directory")
    ap.add_argument("--prefix", default="full_test_chrom", help="Output file prefix")
    ap.add_argument(
        "--chrom-key",
        choices=["test_chrom", "val_chrom"],
        default="test_chrom",
        help="Which held-out chromosome list from the YAML config to materialize.",
    )
    # Optional overrides
    ap.add_argument("--pos-extra-per-region", type=int, default=None,
                    help="Augmented positives per base region (default 5)")
    ap.add_argument("--neg-extra-per-bin", type=int, default=None,
                    help="Augmented negatives per base bin (default 5)")
    ap.add_argument("--neg-exclusion-flank", type=int, default=None,
                    help="Flank for negative exclusion around positives (default 500)")
    ap.add_argument("--neg-jitter-bp", type=int, default=None,
                    help="Max absolute jitter (bp) for negative bins (default 256)")
    ap.add_argument("--no-concat-outputs", action="store_true",
                    help="Disable writing the concatenated (+ Parquet) positives/negatives outputs.")
    ap.add_argument("--no-strand-both", action="store_true",
                    help="Do not duplicate concatenated outputs with + and - strands.")
    ap.add_argument("--shuffle-seed", type=int, default=None,
                    help="Single seed used for shuffling all outputs (default: YAML shuffle_seed or SEED).")

    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))
    pos_extra = args.pos_extra_per_region if args.pos_extra_per_region is not None else int(cfg.get("pos_extra_per_region", 5))
    neg_extra = args.neg_extra_per_bin   if args.neg_extra_per_bin   is not None else int(cfg.get("neg_extra_per_bin", 5))
    excl_flank = args.neg_exclusion_flank if args.neg_exclusion_flank is not None else int(cfg.get("neg_exclusion_flank", 500))
    neg_jitter = args.neg_jitter_bp if args.neg_jitter_bp is not None else int(cfg.get("neg_jitter_bp", 256))
    concat_outputs = not args.no_concat_outputs
    strand_both = not args.no_strand_both

    build_test_exhaustive(
        config_path=args.config,
        out_dir=args.output,
        prefix=args.prefix,
        chrom_key=args.chrom_key,
        pos_extra_per_region=pos_extra,
        neg_extra_per_bin=neg_extra,
        exclusion_flank=excl_flank,
        neg_jitter_bp=neg_jitter,
        concat_outputs=concat_outputs,
        strand_both=strand_both,
        shuffle_seed=args.shuffle_seed
    )

if __name__ == "__main__":
    main()
