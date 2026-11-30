# TF classifier workflow (sliced and frozen-weight GPN backbones)

This Snakemake workflow fine-tunes binary peak classifiers (ChIP TF binding, ATAC, histone marks, ...) on top of a pretrained GPN ConvNet backbone. It handles the whole process, from building the datasets to producing PR/ROC plots. It supports:

- **Layer slicing**: train on the first *N* conv layers of the trunk (`slice_depths`) as well as the full depth (`full_n_layers`).
- **Pretrained vs scratch**: overlay the pretrained weights on top of a seeded random init, or train from random init.
- **Freeze methods** for pretrained runs:

  | method | what it does |
  |---|---|
  | `none` | Standard fine-tune with all parameters trainable. These are the "sliced model" runs, equivalent to `gpn.ss.run_classifier_sliced`. |
  | `full_freeze` | The backbone is frozen and in eval mode for the whole run, so only the head trains (a linear probe). |
  | `lpft` | Linear probe until `lpft_unfreeze_step`, then the backbone is unfrozen and trained at `head_lr * differential_lr_ratio`. |
  | `diff_lr` | Backbone and head train from step 0, with backbone LR = `head_lr * differential_lr_ratio`. |

Training uses `python -m gpn.ss.run_classifier_freeze`, called through [`scripts/run_classifier_freeze.sh`](scripts/run_classifier_freeze.sh).

## Requirements
- gpn_asb installed in the environment you run Snakemake from. The Snakefile imports `gpn.data`, and the training/eval rules run in this environment. That environment also needs:
  - `torch`
  - `scikit-learn`
  - `matplotlib`
  - `optuna`
  - `plotly`
  - `scipy`
  - `pyyaml`
  - `tensorboard`
  - `snakemake` (>= 8)
  - `snakemake-executor-plugin-slurm`, if you use the slurm profile
- `conda`, for the dataset-building rules. With `--use-conda` they run in [`envs/tf_data.yaml`](envs/tf_data.yaml), which provides seqchromloader, pybedtools, pysam and bedtools.
- A pretrained GPN checkpoint directory containing `config.json` and `model.safetensors`.
- The genome FASTA and its `.fai` index. The defaults assume *P. falciparum* 3D7, holding out `Pf3D7_13_v3` for validation and `Pf3D7_14_v3` for test.

This directory is not installed by `pip install`, so use it from a git clone of gpn_asb.

## Setting up a project
```
my_project/
  config.yaml              # copied from config/config.yaml and edited
  data_configs/<TF>.yaml   # one per entry in `tfs` (template: config/data_configs/AP2-G.yaml)
  data/1024_<TF>_merged_summits.bed
```

Edit these fields in `config.yaml`:
- `tfs`
- `pretrained_checkpoint`
- `slice_depths`
- `seeds`
- `model_conditions`
- `freeze_methods`
- the `train` hyperparameters

The defaults are the values used in the paper.

Each data config's `post_chip_peak` points to a BED file of positive regions. The paths are relative to the project directory. Only the first three columns are used. In the paper, these were windows of about 1 kb centred on peak summits, pooled across replicates/datasets of the same factor. Also set `genome_fasta_file` and `genome_size_file` to your genome.

## Running
```bash
GPN_ASB=/path/to/gpn_asb
cd my_project

# dry run
snakemake -s $GPN_ASB/workflow/tf_classifier/Snakefile --configfile config.yaml --use-conda -n

# on slurm (edit profiles/slurm/config.yaml for your cluster)
snakemake -s $GPN_ASB/workflow/tf_classifier/Snakefile --configfile config.yaml \
    --executor slurm --workflow-profile $GPN_ASB/workflow/tf_classifier/profiles/slurm \
    --use-conda --conda-frontend conda \
    --jobs 12 --resources gpus=3 --keep-going --rerun-incomplete
```

`scripts/run_classifier_freeze.sh` uses whichever environment is active. To make it activate a conda environment itself, set `GPN_CONDA_ENV=<env>`.

### Sliced vs frozen runs
- **Sliced-model runs** use `freeze_methods: [none]`, which is the default in the template.
- **Frozen-weight runs** use, for example, `freeze_methods: [full_freeze, lpft, diff_lr]`.
- **Scratch runs** are always trained once per (TF, depth, seed) as `freeze-none`. They are overlaid as a baseline on every aggregate plot.

### Learning-rate details
- Pretrained runs use `train.learning_rate`.
- Scratch runs use `train.scratch_learning_rate`.
- For `full_freeze`, `lpft` and `diff_lr`, `train.head_learning_rate` (if > 0) replaces the LR of the classification head. It is ignored for `none`.
- In `lpft`, the backbone parameter group is added after the LR scheduler has been built. As a result, the backbone LR stays flat at `head_lr * differential_lr_ratio` after unfreezing, with no decay, while the head follows the linear schedule.

## Outputs
Paths are relative to the project directory, using the template's root names.

| path | contents |
|---|---|
| `output/data/basic_style_GPN/<TF>/{train,val,test}_{positives,negatives}.parquet` | Datasets (columns `seq`, `label`, ...). These can also be used directly with `gpn.ss.run_classifier_sliced` / `run_classifier_freeze --datadir`. |
| `classifier_models/<arm>/<TF>/depth-<N>/<condition>/freeze-<method>/seed-<S>/` | Trained models. `arm_a` = full depth, `arm_b` = sliced depths. |
| `eval_outputs/per_run_metrics.csv` | Val/test auPRC, loss and dataset sizes for every run. |
| `eval_outputs/per_run_auprc/...` | Per-run PR/ROC plots and cached test-set probabilities. |
| `eval_outputs/aggregate_auprc/<TF>/depth-<N>/freeze-<method>/` | PR/ROC overlays of all conditions and seeds. |

## Running a driver without Snakemake
Both drivers take a `--datadir` containing `train_/val_[/test_]{positives,negatives}.parquet`, with a `seq` string column and an integer `label` column. See [`scripts/run_classifier_freeze.sh`](scripts/run_classifier_freeze.sh) for the full set of arguments used in the paper. For example:
```bash
torchrun --standalone --nproc_per_node=1 -m gpn.ss.run_classifier_sliced \
    --datadir DATA --output_dir OUT --tokenizer_name gonzalobenegas/tokenizer-dna-mlm \
    --model_type ConvNet --pretrained_path CKPT --num_conv_layers 8 ...
```
