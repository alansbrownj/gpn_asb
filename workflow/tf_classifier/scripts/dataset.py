#!/usr/bin/env python

"""
dataset_v2.py

Compared to original dataset.py, add gc matched and motif matched regions into training set

read count predictor training set:
    - bound shift (1k)
    - unbound gc match (1k)
    - unbound flanking (2k)
    - unbound motif match (1k)
    - unbound random (1k)
domain discriminator training set:
    - accessible region (1k)
    - motif match region (1k)

* k represents the base number of samples

2025-04-07 Monday W15.1 -- Alan updating to make the following config options optional:
pre_bws: ""
pre_acc_peak: ""
post_chip_bam: ""
blacklist_file: ""

"""

import os
import argparse
import logging
from re import A
import seqchromloader
import yaml
import pysam
import numpy as np
import pandas as pd

from Bio import motifs
from functools import partial
from pybedtools import BedTool, Interval
from seqchromloader import utils, dump_data_webdataset 

DEFAULT_TRANSFORM_STR = "{'target': lambda t: np.log(t+1), 'label': lambda l: l.astype(np.float32)}"

SEED = 223344
RNG = np.random.default_rng(SEED)
# both of these are configurable in the yaml
SHIFT_CENTER_BUFFER = 25 # Same as old hard wired config or "shift_center_buffer" in yaml
NEG_EXCLUDE_CONTEXT = True # "neg_exclude_context" in yaml

DEFAULT_TRAIN_WIN = 712
DEFAULT_CENTER_WIN = 512

logging.basicConfig(level=logging.DEBUG)

def sanitize_config_options(p):
    if p is None:
        return None
    if isinstance(p, str) and p.strip() == "":
        print(f"Empty string {p} in config file, return None. (this shouldn't cause any problems...)")
        return None
    if isinstance(p, list):
        p = [x for x in p if x and str(x).strip() != ""]
        return p or None # return None if p is empty
    return p

def _normalize_chrom_list(config: dict, key: str) -> list[str]:
    chroms = config.get(key)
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
    return normalized

def validate_split_chrom_config(config: dict) -> tuple[list[str], list[str]]:
    val_chrom = _normalize_chrom_list(config, "val_chrom")
    test_chrom = _normalize_chrom_list(config, "test_chrom")
    overlap = sorted(set(val_chrom) & set(test_chrom))
    if overlap:
        raise ValueError(
            f"Validation/test chromosome sets must be disjoint. Overlap: {', '.join(overlap)}"
        )
    return val_chrom, test_chrom

def mark_region(regions, bdt, win=256):
    "mark regions whose center win regions intersect with bdt"
    half_win = int(win/2)
    regions_win = (regions.assign(midpoint=lambda x: ((x['start'] + x['end'])/2).astype(int))
                          .assign(start=lambda x: x['midpoint']-half_win, end=lambda x: x['midpoint']+half_win)[['chrom', 'start', 'end']])
    regions_win.loc[regions_win.start<0, 'start'] = 0 # set negative start coordinates as 0
    regions_win.loc[regions_win.end<0, 'end'] = 0 # set negative end coordinates as 0
    regions_win_bdt = BedTool.from_dataframe(regions_win)

    intersect = (regions_win_bdt.intersect(bdt, c=True).to_dataframe()['name'] > 0)

    return intersect

def remove_ambiguous_region(regions, chip_coords_bdt, center_win=DEFAULT_CENTER_WIN, train_win=DEFAULT_TRAIN_WIN):
    "Remove ambiguous regions that center regions don't intersects with peak but training regions do"

    intersect_center = mark_region(regions, chip_coords_bdt, win=center_win)
    intersect_train = mark_region(regions, chip_coords_bdt, win=train_win)
    
    return regions[~((~intersect_center)&(intersect_train))]

def define_random_coordinates(chip_coords: pd.DataFrame,
                              genome_size_file:str,
                              curr_genome_bdt: BedTool,
                              blacklist_bdt: BedTool, l:int, n:int):

    chip_coords_bdt = BedTool.from_dataframe(chip_coords)

    random_regions = utils.random_coords(gs=genome_size_file, l=l, n=n, incl=curr_genome_bdt,                                                                        
                                 excl=blacklist_bdt,                                                                                                                                      
                                 seed=SEED)

    random_regions = remove_ambiguous_region(random_regions, chip_coords_bdt)

    random_regions = (BedTool.from_dataframe(random_regions)
                      .intersect(chip_coords_bdt, c=True).to_dataframe()
                      .rename({'name': 'label'}, axis=1).assign(type='random_genome'))
    random_regions['label'] = (random_regions['label']>0) * 1

    return random_regions

def define_training_coordinates(chip_coords: pd.DataFrame, 
                                center_buffer: int,
                                genome_fasta_file: str,
                                genome_sizes_file: str,
                                curr_genome_bdt: BedTool,
                                blacklist_bdt: BedTool, 
                                motif: motifs.Motif | None, L,
                                bound_shift_factor: float,
                                unbound_random_factor: float,
                                unbound_gc_factor: float,
                                unbound_motif_factor: float,
                                unbound_flank_factor: float,
                                split=False):
    """
    Use the chip-seq peak file and the blacklist files to define a bound
    set and an unbound set of sites.
    The unbound/negative set is chosen randomly from the genome
    Label marks where the sample is from 0(source)/1(target)
    """

    chip_coords_num = len(chip_coords)
    chip_coords_bdt = BedTool.from_dataframe(chip_coords)

    # POS. SAMPLES
    # Take a sample from the chip_coords file,
    # Then apply a random shift.
    # Create a BedTool object for further use.
    bound_sample_shift = (chip_coords.sample(n=int(bound_shift_factor * chip_coords_num), replace=True, random_state=RNG)
                                            .pipe(utils.make_random_shift, L, buffer=center_buffer, rng=RNG)
                                            .query("start >= 0"))
    bound_sample_bdt_obj = BedTool.from_dataframe(bound_sample_shift).intersect(blacklist_bdt, v=True)
    bound_sample_shift = bound_sample_bdt_obj.to_dataframe().assign(type="pos_shift")

    logging.debug(f"Bound samples in total: {bound_sample_bdt_obj.count()}")

    # NEG. SAMPLES: RANDOM ACROSS WHOLE GENOME 
    unbound_genome_df = (utils.random_coords(gs=genome_sizes_file,
                                            l=L, n=int(unbound_random_factor * chip_coords_num),
                                            incl=curr_genome_bdt,
                                            excl=chip_coords_bdt.cat(blacklist_bdt),
                                            seed=SEED)
                                .assign(type="neg_random"))

    # NEG. SAMPLES: GC MATCH
    unbound_gc_df = seqchromloader.make_gc_match(chip_coords_bdt.to_dataframe(),
                                                 genome_fa=genome_fasta_file,
                                                 l=L, n=int(unbound_gc_factor * chip_coords_num),
                                                 seed=SEED, gc_diff_max=0.05,
                                                 incl=curr_genome_bdt,
                                                 excl=chip_coords_bdt.cat(blacklist_bdt)).assign(type="neg_gc")
    
    if motif is not None:
        unbound_motif_df = seqchromloader.make_motif_match(motif,
                                                       genome_fa=genome_fasta_file,
                                                       l=L, n=int(unbound_motif_factor * chip_coords_num),
                                                       seed=SEED,
                                                       incl=curr_genome_bdt,
                                                       excl=chip_coords_bdt.cat(blacklist_bdt)).assign(type="neg_motif")
    else:
        unbound_motif_df = None 
    
    unbound_flank_df = pd.concat([seqchromloader.make_flank(chip_coords.sample(n=int(unbound_flank_factor * chip_coords_num/4), replace=True, random_state=RNG)
                                                    .pipe(utils.make_random_shift, L, rng=RNG)
                                                    .query("start >= 0"), L=L, d=2*L).assign(type="neg_flank"),
                                  seqchromloader.make_flank(chip_coords.sample(n=int(unbound_flank_factor * chip_coords_num/4), replace=True, random_state=RNG)
                                                    .pipe(utils.make_random_shift, L, rng=RNG)
                                                    .query("start >= 0"), L=L, d=-2*L).assign(type="neg_flank"),
                                  seqchromloader.make_flank(chip_coords.sample(n=int(unbound_flank_factor * chip_coords_num/4), replace=True, random_state=RNG)
                                                    .pipe(utils.make_random_shift, L, rng=RNG)
                                                    .query("start >= 0"), L=L, d=4*L).assign(type="neg_flank"),
                                  seqchromloader.make_flank(chip_coords.sample(n=int(unbound_flank_factor * chip_coords_num/4), replace=True, random_state=RNG)
                                                    .pipe(utils.make_random_shift, L, rng=RNG)
                                                    .query("start >= 0"), L=L, d=-4*L).assign(type="neg_flank")])

    # Merge training set
    ## merge unbound sets
    unbound = pd.concat([unbound_genome_df, unbound_gc_df, unbound_motif_df, unbound_flank_df], ignore_index=True).query("start >= 0").reset_index(drop=True)
    ## OLD remove unbound regions whose 1024bp training windows intersect with chip peaks
    # unbound = unbound[~mark_region(unbound, chip_coords_bdt, win=1024)]
    
    # removes negatives whose full INPUT window touches a peak
    if neg_exclude_context:
        unbound = unbound[~mark_region(unbound, chip_coords_bdt, win=INPUT_WIN)]
    else:  # keep legacy 1024 rule
        unbound = unbound[~mark_region(unbound, chip_coords_bdt, win=TARGET_WIN)]

    ## merge all sets
    training_coords_bichrom = pd.concat([bound_sample_shift, unbound], ignore_index=True)
    
    # intersect with chip coords to get label
    training_coords_bichrom_intersect = BedTool.from_dataframe(training_coords_bichrom[['chrom', 'start', 'end']]).intersect(chip_coords_bdt, c=True).to_dataframe()
    training_coords_bichrom['label'] = (training_coords_bichrom_intersect['name'] > 0) * 1

    # sanity check
    num_false_neg_labels = len(training_coords_bichrom[(training_coords_bichrom.type.str.contains('pos')) & (training_coords_bichrom.label==0)])
    num_false_pos_labels = len(training_coords_bichrom[(training_coords_bichrom.type.str.contains('neg')) & (training_coords_bichrom.label==1)])
    logging.debug(f"There are {num_false_pos_labels} false positive labels!")
    logging.debug(f"There are {num_false_neg_labels} false negative labels!")
    if num_false_neg_labels > 0:
        raise ValueError(f"Sanity check failed: {num_false_neg_labels} positive-type samples received label=0. Check peak file for summits with no surrounding signal.")
    if num_false_pos_labels > 0:
        raise ValueError(f"Sanity check failed: {num_false_pos_labels} negative-type samples received label=1. Likely caused by overlapping peaks within the exclusion window — consider merging close summits or increasing INPUT_WIN.")


    # logging summary
    logging.debug(training_coords_bichrom.groupby(["label", "type"]).size())
    
    # shuffle
    training_coords_bichrom.sample(frac=1, random_state=RNG)

    if split:
        return training_coords_bichrom.loc[training_coords_bichrom.label==1], training_coords_bichrom.loc[training_coords_bichrom.label==0]
    else:
        return training_coords_bichrom # randomly shuffle the dataFrame

def define_domain_task_coordinates_new(genome_sizes_file: str,
                                       genome_fasta_file: str,
                                   chip_coords: pd.DataFrame,
                                   acc_bdt: BedTool,
                                   curr_genome_bdt: BedTool,
                                   blacklist_bdt: BedTool,
                                   motif,
                                   L:int, n:int):

    n_quota = n // 3 if motif is not None else n // 2
    chip_coords_bdt = BedTool.from_dataframe(chip_coords)

    random_accessible_coords_df = (utils.random_coords(gs=genome_sizes_file,
                                                       l=L, n=n_quota,
                                                       incl=acc_bdt.intersect(curr_genome_bdt),
                                                       excl=blacklist_bdt,
                                                       seed=SEED)
                                   .assign(type="accessible_for_domain_task"))

    random_inaccessible_coords_df = (utils.random_coords(gs=genome_sizes_file,
                                                         l=L, n=n_quota,
                                                         incl=curr_genome_bdt,
                                                         excl=acc_bdt.cat(blacklist_bdt),
                                                         seed=SEED)
                                     .assign(type="inaccessible_for_domain_task"))
    
    if motif is not None:
        motif_df = (seqchromloader.make_motif_match(motif,
                                                    genome_fa=genome_fasta_file,
                                                    l=L, n=n_quota,
                                                    seed=SEED,
                                                    incl=curr_genome_bdt,
                                                    excl=blacklist_bdt,
                                                    threshold=0)
                            .assign(type="motif_match_for_domain_task"))
    else:
        motif_df = None
    
    domain_coords_df = pd.concat([random_accessible_coords_df,
                                  random_inaccessible_coords_df,
                                  motif_df], ignore_index=True).sample(frac=1, random_state=RNG, ignore_index=True)
    
    # remove ambiguous regions
    domain_coords_df = remove_ambiguous_region(domain_coords_df, chip_coords_bdt)
    # assign labels based on if intervals overlap with chip-seq peak or not
    domain_coords_df = (BedTool.from_dataframe(domain_coords_df)
                                   .intersect(chip_coords_bdt, c=True)
                                   .to_dataframe()
                        .rename(columns={'name':'type', 'score':'label'}))
    domain_coords_df['label'] = (domain_coords_df['label']>0) * 1

    # logging summary
    logging.debug(domain_coords_df.groupby(["label", "type"]).size())

    return domain_coords_df

def genome_size_to_bdt(genome_size_df):
    genome_bed_data = []
    for item in genome_size_df.itertuples():
        genome_bed_data.append(Interval(item.chrom, 0, item.length))
    genome_bed_data = BedTool(genome_bed_data)
    
    return genome_bed_data

def define_coordinates_in_one_cell(chip_peak_file: str, center_buffer: int, dnase_peak_file, 
                                   genome_fasta_file: str, genome_size_file: str, blacklist_file,
                                   motif_file: str,
                                   augment_goal: int, window_length: int,
                                   val_chrom: list, test_chrom: list,
                                   out_prefix: str, out_dir: str):

    chip_seq_coordinates = pd.read_table(chip_peak_file, header=None, usecols=range(3), names=["chrom", "start", "end"])

    if dnase_peak_file is not None:
        acc_bdt = BedTool(dnase_peak_file)
    else:
        acc_bdt = BedTool.from_dataframe(pd.DataFrame(columns=["chrom", "start", "end"])) # empty bed

    if blacklist_file is not None:
        blacklist_bdt = BedTool(blacklist_file)
    else:
        blacklist_bdt = BedTool.from_dataframe(pd.DataFrame(columns=["chrom", "start", "end"]))
    
    motif = motifs.parse(open(motif_file, 'r'), "jaspar")[0] if motif_file is not None else None

    train_genome_bdt = genome_size_to_bdt(utils.get_genome_sizes(genome_size_file, to_keep=None, to_filter=val_chrom+test_chrom))
    val_genome_bdt = genome_size_to_bdt(utils.get_genome_sizes(genome_size_file, to_keep=val_chrom, to_filter=None))
    test_genome_bdt = genome_size_to_bdt(utils.get_genome_sizes(genome_size_file, to_keep=test_chrom, to_filter=None))

    # Define training coordinates
    def filter_and_define_coordinates(chip_coords, 
                                      center_buffer, 
                                      curr_genome_bdt, 
                                      to_keep=None, 
                                      to_filter=None, 
                                      bound_shift_factor=1.0, 
                                      unbound_random_factor=1.0, 
                                      unbound_gc_factor=1.0, 
                                      unbound_motif_factor=1.0, 
                                      unbound_flank_factor=1.0,
                                      split=False):
        
        chip_coords_filter = utils.filter_chromosomes(chip_coords, to_filter=to_filter, to_keep=to_keep)
        return define_training_coordinates(chip_coords_filter,
                                           center_buffer,
                                           genome_fasta_file, 
                                           genome_size_file, 
                                           curr_genome_bdt, 
                                           blacklist_bdt,
                                           motif=motif,
                                           L=window_length, 
                                           bound_shift_factor=bound_shift_factor,
                                           unbound_random_factor=unbound_random_factor,
                                           unbound_gc_factor=unbound_gc_factor,
                                           unbound_motif_factor=unbound_motif_factor,
                                           unbound_flank_factor=unbound_flank_factor,
                                           split=split) 
    
    # compute a global augment factor using # chip-seq peak regions
    bound_shift_factor = float(augment_goal)/len(chip_seq_coordinates)
    ## ASB
    negative_factor = 5 # use 5 times more negative samples than positive samples for training
    train_augment_factors = {
        "bound_shift_factor": bound_shift_factor,
        "unbound_random_factor": bound_shift_factor * negative_factor,
        "unbound_gc_factor": bound_shift_factor * negative_factor,
        "unbound_motif_factor": bound_shift_factor * negative_factor,
        "unbound_flank_factor": bound_shift_factor * negative_factor
    }
    val_test_augment_factors = {
        "bound_shift_factor": bound_shift_factor,
        "unbound_random_factor": bound_shift_factor * negative_factor,
        "unbound_gc_factor": bound_shift_factor * negative_factor,
        "unbound_motif_factor": bound_shift_factor * negative_factor,
        "unbound_flank_factor": bound_shift_factor * negative_factor
    }
    # val_test_augment_factors = {
    #     "bound_shift_factor": min(5, bound_shift_factor),
    #     "unbound_random_factor": min(5, bound_shift_factor),
    #     "unbound_gc_factor": min(5, bound_shift_factor),
    #     "unbound_motif_factor": min(5, bound_shift_factor),
    #     "unbound_flank_factor": min(5, bound_shift_factor)
    # }

    training_coords_readcount_bound, training_coords_readcount_unbound = filter_and_define_coordinates(chip_seq_coordinates, 
                                                                                                       center_buffer,
                                                                                                       train_genome_bdt,
                                                                                                       to_filter=val_chrom+test_chrom, to_keep=None,
                                                                                                       split=True, **train_augment_factors)
    
    validation_coords_readcount = filter_and_define_coordinates(chip_seq_coordinates,
                                                                center_buffer,
                                                                val_genome_bdt,
                                                                to_keep=val_chrom, to_filter=None,
                                                                split=False, **val_test_augment_factors)
    
    test_coords_readcount = filter_and_define_coordinates(chip_seq_coordinates,
                                                                 center_buffer,
                                                                 test_genome_bdt,
                                                                 to_keep=test_chrom, to_filter=None,
                                                                 split=False, **val_test_augment_factors)
    
    test_coords_random = define_random_coordinates(chip_seq_coordinates,
                                                   genome_size_file,
                                                   test_genome_bdt,
                                                   blacklist_bdt,
                                                   l=window_length,
                                                   n=100000)

    domain_sample_size = max(len(training_coords_readcount_bound), len(training_coords_readcount_unbound))
    training_coords_domain = None # sets to None if pre_acc_peak is not provided
    if config.get("pre_acc_peak"):
        training_coords_domain = define_domain_task_coordinates_new(
            chip_coords=chip_seq_coordinates,
            genome_sizes_file=genome_size_file,
            genome_fasta_file=genome_fasta_file,
            acc_bdt=acc_bdt,
            curr_genome_bdt=train_genome_bdt,
            blacklist_bdt=blacklist_bdt,
            motif=motif,
            L=window_length,
            n=domain_sample_size,
        )

    # save filenames into YAML
    df_config = {
        f"{out_prefix}_train_readcount_bound": training_coords_readcount_bound,
        f"{out_prefix}_train_readcount_unbound": training_coords_readcount_unbound,
        f"{out_prefix}_val_readcount": validation_coords_readcount,
        f"{out_prefix}_test_readcount": test_coords_readcount,
        f"{out_prefix}_test_random": test_coords_random,
        f"{out_prefix}_train_domain": training_coords_domain
    }
    
    # Assign strand information to the coordinates
    def forwardReverse(df):
        return pd.concat([df.assign(strand="+"), df.assign(strand="-")], ignore_index=True).reset_index(inplace=False, drop=True)
    
    bed_config = {}
    for key, df in df_config.items():
        if df is not None:
            df_config[key] = {}
            bed_config[key] = {}
            for t in df.type.unique():
                df_config[key][t] = forwardReverse(df.loc[df.type==t])
                bed_config[key][t] = os.path.join(out_dir, f"{key}_{t}.bed")    # create the bed file name dict
                df_config[key][t].to_csv(bed_config[key][t], header=False, sep="\t", index=False) # save the augmented dataframe into bed file
        else:
            bed_config[key] = None
    
    return bed_config, df_config

def writeWDS(df,
             genome_fasta,
             bigwigs,
             chip_bam,
             chip_bw,
             patch_left,
             patch_right,
             out_dir, key,
             transforms=None,
             processors=10,
             batch_size=None):
    """
    Given dataframe and bigwig and bam files, write webdataset
    """
    if (chip_bam is not None and chip_bw is not None):
        raise Warning("Only chip_bam will be used given both chip_bam and chip_bw as target!")
    wds_files = dump_data_webdataset(df, genome_fasta,
                                bigwig_filelist=bigwigs, 
                                target_bam=chip_bam,
                                target_bw=chip_bw,
                                patch_left=patch_left,
                                patch_right=patch_right,
                                outdir=out_dir,
                                outprefix=key,
                                compress=False,
                                numProcessors=processors,
                                transforms=transforms,
                                braceexpand=True,
                                samples_per_tar=int(5e3),
                                batch_size=batch_size
                               )
    return wds_files

def default_chroms_transform(c, mean:list, std:list):
    return (c - np.array(mean, dtype=np.float32)[:, np.newaxis])/np.array(std, dtype=np.float32)[:, np.newaxis]

def default_target_bam_transform(t, scale=1., vlog=True):
    return np.log(t/scale+1) if vlog else t/scale

def default_target_bw_transform(t):
    print(t)
    return np.sum(t)[np.newaxis]

def default_label_transform(l):
    return l.astype(np.float32)

def get_mean_and_std(bws):
    ms = []; stds = []
    for bwf in bws: 
        mean, std = utils.compute_mean_std_bigwig(bwf)
        ms.append(mean); stds.append(std)
        print(f"{bwf} Mean: {mean}, Standard Deviation {std} from {bwf}")
    return ms, stds

def standardize_transform(bigwigs, chip_bam, chip_bw, standardizeChrom=True, normalizeBAM=True):
    "return tranform library according to the standardization and normalization booleans"

    transforms = {
        "label": default_label_transform
    }
    if standardizeChrom:
        bws_mean, bws_std = get_mean_and_std(bigwigs)
        transforms["chrom"] = partial(default_chroms_transform, mean=bws_mean, std=bws_std)

    if normalizeBAM and chip_bam is not None:
        # compute scaling factor
        scale = float(pysam.AlignmentFile(chip_bam).mapped)/float(1e6)
        print(f"Scaling factor for bam: {scale}")
        transforms["target"] = partial(default_target_bam_transform, scale=scale, vlog=True)
    elif chip_bw is not None:
        transforms["target"] = default_target_bw_transform

    return transforms

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('-c', '--config', help="YAML config file on input files")
    parser.add_argument('-o', '--output', help="Output directory")
    parser.add_argument('--wds', action='store_true', default=False, help="If save into webdataset, pls provide bigwig and bam files if set True")
    parser.add_argument('-p', type=int, default=10, help="Number of processors for writing wds files")
    parser.add_argument('--normalizeBAM', action='store_true', default=False, help="Normalize target bam by RPM")
    parser.add_argument('--post-run-output', dest='post_run_output', default=None,
                        help="Optional explicit path for the generated .post_run.yaml. If omitted, writes next to the input config.")
    args = parser.parse_args()
    
    # make output directories
    print(f"Create directory {args.output}...")
    os.makedirs(args.output, exist_ok=True)
    # load config file
    config = yaml.safe_load(open(args.config, 'r'))
    for k in ["pre_bws", "pre_acc_peak", "post_chip_bam",
          "post_chip_bw", "blacklist_file"]:
        if k in config:
            config[k] = sanitize_config_options(config[k])

    val_chrom, test_chrom = validate_split_chrom_config(config)
    config["val_chrom"] = val_chrom
    config["test_chrom"] = test_chrom

    # get args from yaml, or use default values
    center_buffer = int(config.get("shift_center_buffer", SHIFT_CENTER_BUFFER))
    neg_exclude_context = bool(config.get("neg_exclude_context", NEG_EXCLUDE_CONTEXT))

    ## using these as globals, kinda bad idea
    INPUT_WIN  = config["input_window_length"]
    TARGET_WIN = config["target_window_length"]
    PATCH = int((INPUT_WIN - TARGET_WIN) / 2)

    print(f"standardizeChrom: {config.get('standardizeChrom', True)}")

    def transform_and_write_webdataset(coords, bigwigs, chip_bam, chip_bw, genome_fasta_file, key, standardizeChrom: bool, normalizeBAM:bool, out_dir:str, p:int):

        transforms = standardize_transform(bigwigs, chip_bam, chip_bw, standardizeChrom, normalizeBAM)
        
        patch = int((config["input_window_length"]-config["target_window_length"])/2)
        wds_files = writeWDS(df=coords, 
             genome_fasta=genome_fasta_file,
             bigwigs=bigwigs,
             chip_bam=chip_bam,
             chip_bw=chip_bw,
             patch_left=patch,
             patch_right=patch,
             out_dir=out_dir, key=key,
             transforms=transforms,
             processors=p,
             batch_size=128)

        return wds_files
    
    # construct dataset in single cell type
    coords_bed_dict, coords_df_dict = define_coordinates_in_one_cell(chip_peak_file=config["post_chip_peak"], 
                                                                     center_buffer=center_buffer,
                                                                     dnase_peak_file=config["pre_acc_peak"],
                                                                     genome_fasta_file=config["genome_fasta_file"],
                                                                     genome_size_file=config["genome_size_file"],
                                                                     blacklist_file=config["blacklist_file"],
                                                                     motif_file=config.get("motif_file"),
                                                                     augment_goal=config["augment_goal"],
                                                                     window_length=config["target_window_length"],
                                                                     val_chrom=config["val_chrom"],
                                                                     test_chrom=config["test_chrom"],
                                                                     out_prefix="single",
                                                                     out_dir=args.output)

    config["bed"] = coords_bed_dict

    if args.wds:
        genome_fasta_file = config["genome_fasta_file"]
        bigwigs = config["pre_bws"]
        post_chip_bam_file=None; post_chip_bw_file=None
        if config.get("post_chip_bam") is not None:
            post_chip_bam_file = config["post_chip_bam"]
        elif config.get("post_chip_bw") is not None:
            post_chip_bw_file = config["post_chip_bw"]

        config["webdataset"] = {}

        for key, df in coords_df_dict.items():
            config["webdataset"][key] = {}
            for t, df in coords_df_dict[key].items():
                wds_files = transform_and_write_webdataset(
                        coords=df,
                        bigwigs=bigwigs,
                        chip_bam=post_chip_bam_file,
                        chip_bw=post_chip_bw_file,
                        genome_fasta_file=genome_fasta_file,
                        key=f"{key}_{t}",
                        standardizeChrom=config.get('standardizeChrom', True),
                        normalizeBAM=args.normalizeBAM,
                        out_dir=args.output,
                        p=args.p
                        )
                config["webdataset"][key][t] = wds_files

    post_run_path = args.post_run_output or (args.config.replace(".yaml", "") + ".post_run.yaml")
    os.makedirs(os.path.dirname(os.path.abspath(post_run_path)), exist_ok=True)
    with open(post_run_path, 'w') as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)
