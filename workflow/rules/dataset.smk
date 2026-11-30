from gpn.data import Genome, make_windows, get_seq, add_jitter, intersect_intervals
import math
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import bioframe as bf

## removing this part... 
# split_proportions = [config["split_proportion"][split] for split in splits]
# assert np.isclose(sum(split_proportions), 1)
target_intervals = config["target_intervals"]

## make training assemblies... (these should use the non_blacklist intervals)
rule make_dataset_assembly_train:
    input:
        lambda wildcards: f"results/intervals/{wildcards['assembly']}/{wildcards['intervals']}.parquet",
        "results/genome/{assembly}.fa.gz",
        ## using this to make all training sets. 
    output:
        temp("results/dataset_assembly/{assembly}/{intervals}_train.parquet"),
        # temp(expand("results/dataset_assembly/{{assembly}}/{split}.parquet", split=splits)),
    threads: 2
    run:
        intervals = pd.read_parquet(input[0])
        genome = Genome(input[1])
        intervals = make_windows(
            intervals, config["window_size"], config["step_size"], config["add_rc"],
        )
        intervals = intervals.sample(frac=1.0, random_state=42)
        intervals["assembly"] = wildcards["assembly"]
        intervals = intervals[["assembly", "chrom", "start", "end", "strand"]]
        intervals = get_seq(intervals, genome)

        # chroms = intervals.chrom.unique()

        # Create a default split assignment
        # chrom_split = pd.Series("train", index=chroms)

        # Assign whitelist chromosomes explicitly
        # chrom_split.loc[np.isin(chroms, config["whitelist_validation_chroms"])] = "validation"
        # chrom_split.loc[np.isin(chroms, config["whitelist_test_chroms"])] = "test"

        # Ensure non-whitelisted chromosomes remain "train"
        # non_whitelist_chroms = ~chrom_split.index.isin(
            # config["whitelist_validation_chroms"] + config["whitelist_test_chroms"]
        # )
        # chrom_split.loc[non_whitelist_chroms] = "train"

        # Map split assignment back to intervals
        # intervals["split"] = chrom_split[intervals.chrom].values
        intervals.to_parquet(output[0], index=False) ## added to just make one file
        # for path, split in zip(output, splits):
        #     intervals[intervals["split"] == split].to_parquet(path, index=False)

rule make_dataset_assembly_random_seed_train:
    # start off with all defined intervals. Then jitter them in here
    input:
        lambda wildcards: f"results/intervals/{wildcards['assembly']}/defined.parquet",
        "results/genome/{assembly}.fa.gz",
        ## using this to make all training sets. 
    output:
        temp("results/random_seed_dataset_assembly/{assembly}/jitter_{seed}_train.parquet"),
        # temp(expand("results/dataset_assembly/{{assembly}}/{split}.parquet", split=splits)),
    threads: 2
    run:
        intervals = pd.read_parquet(input[0])
        genome = Genome(input[1])
        windows = make_windows(
            intervals, config["window_size"], config["step_size"], config["add_rc"],
        )
        ## randomly shift the windows
        seed   = int(wildcards.seed)
        rng    = np.random.default_rng(seed)
        # ±128 windows (the step size is 256 so this made sense to me)
        shifts = rng.integers(
            -128,  128 + 1,
            size=len(windows),
            endpoint=True
        )
        jittered = windows.copy()
        jittered["start"] = jittered["start"] + shifts
        jittered["end"  ] = jittered["end"  ] + shifts

        defined_bounds = genome.get_defined_intervals()

        overlap = bf.overlap(jittered,
                      defined_bounds,
                      how="inner",
                      return_overlap=True)
        clipped = pd.DataFrame({
        "chrom":         overlap.chrom,
        "start":         overlap.overlap_start,
        "end":           overlap.overlap_end,
        "strand":        overlap.strand,
        })

        # print("overlap")
        # print(overlap.head(), overlap.dtypes, flush=True)
        clipped = overlap[["chrom", "start", "end", "strand"]]
        # clip any too small
        clipped = clipped.loc[(clipped.end - clipped.start) >= config["window_size"]].reset_index(drop=True)

        clipped["assembly"] = wildcards["assembly"]
        clipped = clipped[["assembly", "chrom", "start", "end", "strand"]]
        # print("clipped")
        # print(clipped.head(), clipped.dtypes, flush=True)
        clipped = get_seq(clipped, genome)
        clipped = clipped[clipped["seq"].str.len() == config["window_size"]]   # make sure seq is the right length
        clipped.to_parquet(output[0], index=False) ## added to just make one file

# {config['target_intervals']}_white to non_blacklist_white beacuse I have a rule for that
rule make_dataset_whitelist_test:
    input:
        fasta=lambda wildcards: f"results/for_making_blacklist/{wildcards.assembly}",
        # Prefer a matching *_white set when available, otherwise fallback
        intervals=lambda wildcards: (
            f"results/intervals/{wildcards.assembly}/{config['target_intervals']}_white.parquet"
            if config.get('target_intervals') in {'feature_and_promoter_only','tss_centered'}
            else f"results/intervals/{wildcards.assembly}/non_blacklist_white.parquet"
        ),
    output:
        "results/dataset_assembly/{assembly}/test.parquet"
    threads: 2
    run:
        genome = Genome(input.fasta)
        intervals = pd.read_parquet(input.intervals)
        intervals = make_windows(
            intervals, config["window_size"], config["step_size"], config["add_rc"]
        )
        intervals = intervals.sample(frac=1.0, random_state=42)
        intervals["assembly"] = wildcards.assembly
        intervals = intervals[["assembly", "chrom", "start", "end", "strand"]]
        intervals = get_seq(intervals, genome)
        intervals.to_parquet(output[0], index=False)

rule make_dataset_whitelist_validation:
    input:
        fasta=lambda wildcards: f"results/for_making_blacklist/{wildcards.assembly}",
        # Prefer a matching *_white set when available, otherwise fallback
        intervals=lambda wildcards: (
            f"results/intervals/{wildcards.assembly}/{config['target_intervals']}_white.parquet"
            if config.get('target_intervals') in {'feature_and_promoter_only','tss_centered'}
            else f"results/intervals/{wildcards.assembly}/non_blacklist_white.parquet"
        ),
    output:
        "results/dataset_assembly/{assembly}/validation.parquet"
    threads: 2
    run:
        genome = Genome(input.fasta)
        intervals = pd.read_parquet(input.intervals)
        intervals = make_windows(
            intervals, config["window_size"], config["step_size"], config["add_rc"]
        )
        intervals = intervals.sample(frac=1.0, random_state=42)
        intervals["assembly"] = wildcards.assembly
        intervals = intervals[["assembly", "chrom", "start", "end", "strand"]]
        intervals = get_seq(intervals, genome)
        intervals.to_parquet(output[0], index=False)


rule merge_datasets:
    input:
        lambda wildcards: (
            expand("results/dataset_assembly/{assembly}/{intervals}_train.parquet", assembly=training_assemblies, intervals = target_intervals)
            if wildcards.split == "train" else
            expand("results/dataset_assembly/{assembly}/test.parquet", assembly=config["whitelist_test_hold_out"])
            if wildcards.split == "test" else
            expand("results/dataset_assembly/{assembly}/validation.parquet", assembly=config["whitelist_validation_hold_out"])
            if wildcards.split == "validation" else
            []
        )
    output:
        directory("results/dataset/{intervals}/data/{split}")
    threads: workflow.cores
    run:
        import os
        import math
        from tqdm import tqdm
        # Read and concatenate only the files for this split
        intervals = pd.concat(
            tqdm((pd.read_parquet(path) for path in input), total=len(input)),
            ignore_index=True,
        ).sample(frac=1, random_state=42)
        if "split" in intervals.columns:
            intervals = intervals.drop(columns="split")
            
        ## a subsampling idea. Not implemented. 
        # if wildcards.split == "train":
        #     n_target = (intervals.assembly == config["target_assembly"]).sum()
        #     intervals = intervals.groupby("assembly").sample(
        #         n=n_target, random_state=42
        #     ).sample(frac=1, random_state=42)

        n_shards = math.ceil(len(intervals) / config["samples_per_file"])
        assert n_shards < 10000
        os.makedirs(output[0], exist_ok=True)
        for i in tqdm(range(n_shards)):
            path = os.path.join(output[0], f"shard_{i:05}.jsonl.zst")
            intervals.iloc[i::n_shards].to_json(
                path, orient="records", lines=True,
                compression={'method': 'zstd', 'threads': -1}
            )
## random seed dataset assembly
rule merge_datasets_random_seed:
    input:
        lambda wildcards: (
            expand("results/random_seed_dataset_assembly/{assembly}/jitter_{seed}_train.parquet", assembly=training_assemblies, seed=wildcards.seed)
            if wildcards.split == "train" else
            expand("results/dataset_assembly/{assembly}/test.parquet", assembly=config["whitelist_test_hold_out"])
            if wildcards.split == "test" else
            expand("results/dataset_assembly/{assembly}/validation.parquet", assembly=config["whitelist_validation_hold_out"])
            if wildcards.split == "validation" else
            []
        )
    output:
        directory("results/random_seed_dataset/{seed}/data/{split}")
    threads: workflow.cores
    run:
        import os
        import math
        from tqdm import tqdm
        # Read and concatenate only the files for this split
        intervals = pd.concat(
            tqdm((pd.read_parquet(path) for path in input), total=len(input)),
            ignore_index=True,
        ).sample(frac=1, random_state=42)
        if "split" in intervals.columns:
            intervals = intervals.drop(columns="split")
            
        ## a subsampling idea. Not implemented. 
        # if wildcards.split == "train":
        #     n_target = (intervals.assembly == config["target_assembly"]).sum()
        #     intervals = intervals.groupby("assembly").sample(
        #         n=n_target, random_state=42
        #     ).sample(frac=1, random_state=42)

        n_shards = math.ceil(len(intervals) / config["samples_per_file"])
        assert n_shards < 10000
        os.makedirs(output[0], exist_ok=True)
        for i in tqdm(range(n_shards)):
            path = os.path.join(output[0], f"shard_{i:05}.jsonl.zst")
            intervals.iloc[i::n_shards].to_json(
                path, orient="records", lines=True,
                compression={'method': 'zstd', 'threads': -1}
            )
