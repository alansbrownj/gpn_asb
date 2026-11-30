# GPN (Genomic Pre-trained Network) modified 
The GPN pretraining code is initially from: [GPN](https://doi.org/10.1073/pnas.2311219120).

It has been extended to allow for the different fine-tuning methods and analyses used in [An apicomplexan-specific foundation model improves prediction of regulatory genomic signals in _Plasmodium falciparum_](https://doi.org/10.64898/2026.11.12.766050).

## Table of contents
- [Installation](#installation)
- [Quick start](#quick-start)
- [GPN](#gpn)
  - [Training on your own data](#training-on-your-own-data)
  - [Pretraining on apicomplexan genomes (as in the paper)](#pretraining-on-apicomplexan-genomes-as-in-the-paper)
- [TF classifier fine-tuning (sliced / frozen backbones)](#tf-classifier-fine-tuning-sliced--frozen-backbones)
- [Citation](#citation)

## Installation
```bash
pip install git+https://github.com/alansbrownj/gpn_asb.git
```

## Quick start
```python
import gpn.model
from transformers import AutoModelForMaskedLM

model = AutoModelForMaskedLM.from_pretrained("songlab/gpn-brassicales")
# or
model = AutoModelForMaskedLM.from_pretrained("songlab/gpn-msa-sapiens")
# or a local checkpoint directory, e.g. an apicomplexan model trained as described below
model = AutoModelForMaskedLM.from_pretrained("path/to/apicomplexa_pretrain/seed_12178")
```
`import gpn.model` must come first: it registers the GPN/ConvNet architectures with `transformers`.
 
## GPN
Can also be called GPN-SS (single sequence).

### Examples
* Play with the model: `examples/ss/basic_example.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/songlab-cal/gpn/blob/main/examples/ss/basic_example.ipynb)

### Training on your own data
1. Create a dataset with Snakemake:
    - [workflow/](workflow) + [config/](config) is the apicomplexan workflow used in the paper (see [below](#pretraining-on-apicomplexan-genomes-as-in-the-paper)). It downloads genomes from NCBI given a list of accessions (`config/assemblies.tsv`), holds out whole chromosomes for validation/test, and blacklists regions of the training genomes that align to them.
    - [workflow/make_dataset](workflow/make_dataset) is the original upstream GPN workflow (Arabidopsis example, random chromosome splits). It can also use your own fasta files.
2. Training
    - Will automatically detect all available GPUs.
    - Track metrics with TensorBoard (`--report_to tensorboard`) or [Weights & Biases](https://wandb.ai/) (`--report_to wandb`).
    - Model types (`--model_type`):
      - `ConvNet` is the dilated-CNN architecture used in the paper. It is required by the classifier fine-tuning scripts below.
      - `GPN` and `GPNRoFormer` (Transformer) are also available.
    - Specify config overrides, e.g. `--config_overrides n_layers=30`.
    - The number of steps that you can train without overfitting depends on the size and diversity of your dataset.
    - Example (illustrative settings, single training run):
```bash
WANDB_PROJECT=your_project torchrun --nproc_per_node=$(echo $CUDA_VISIBLE_DEVICES | awk -F',' '{print NF}') -m gpn.ss.run_mlm --do_train --do_eval \
    --report_to wandb --prediction_loss_only True --remove_unused_columns False \
    --dataset_name results/dataset/defined --tokenizer_name gonzalobenegas/tokenizer-dna-mlm \
    --soft_masked_loss_weight_train 0.1 --soft_masked_loss_weight_evaluation 0.0 \
    --weight_decay 0.01 --optim adamw_torch \
    --dataloader_num_workers 16 --seed 42 \
    --save_strategy steps --save_steps 10000 --eval_strategy steps \
    --eval_steps 10000 --logging_steps 10000 --max_steps 120000 --warmup_steps 1000 \
    --learning_rate 1e-3 --lr_scheduler_type constant_with_warmup \
    --run_name your_run --output_dir your_output_dir --model_type ConvNet \
    --per_device_train_batch_size 512 --per_device_eval_batch_size 512 --gradient_accumulation_steps 1 \
    --torch_compile --ddp_find_unused_parameters False \
    --bf16 --bf16_full_eval
```
`--dataset_name` is a directory containing `data/{train,validation,test}/` shards, as written by the Snakemake workflows. `rule all` of the top-level workflow writes `results/dataset/<target_intervals>/`. `--bf16` needs an Ampere or newer GPU; use `--fp16` otherwise.

### Pretraining on apicomplexan genomes (as in the paper)
The paper's model has the following setup:
- **Architecture:** `ConvNet`, 25 dilated conv layers, hidden size 512, 512 bp windows.
- **Training genomes:** the 51 apicomplexan assemblies in [config/assemblies.tsv](config/assemblies.tsv).
- **Held out:** *P. falciparum* 3D7 chromosome 13 (validation) and chromosome 14 (test).
- **Schedule:** 2M steps in 10 stages of 200k. Each stage uses a freshly jittered training set: windows are shifted by a random ±128 bp per dataset seed, and training resumes from the previous stage's checkpoint.

The steps below run from a clone of this repo (the workflow reads `config/` from the working directory). Alternatively, run from a project directory containing a copy of `config/`, passing `-s /path/to/gpn_asb/workflow/Snakefile`.

**1. Requirements.** gpn_asb installed, plus `snakemake` and the following on `PATH`:
- [NCBI `datasets`](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/command-line-tools/download-and-install/)
- `unzip`
- `minimap2` (or set `minimap2:` in `config/config.yaml`)
- `samtools`
- `bedtools`

For example: `conda install -c conda-forge -c bioconda snakemake ncbi-datasets-cli unzip minimap2 samtools bedtools`.

**2. Provide the held-out chromosomes.** Validation/test are whole Pf3D7 chromosomes, read from `results/for_making_blacklist/`. Every training genome (including Pf3D7 itself) is aligned to them with `minimap2 -x asm5`, and the aligned regions are blacklisted from training.
```bash
mkdir -p results/for_making_blacklist
snakemake -c 1 results/genome/GCF_000002765.6.fa.gz      # downloads Pf3D7 from NCBI
zcat results/genome/GCF_000002765.6.fa.gz > Pf3D7.fa && samtools faidx Pf3D7.fa
samtools faidx Pf3D7.fa NC_004331.3 | gzip > results/for_making_blacklist/chr13_NC_004331.3.fa.gz  # validation
samtools faidx Pf3D7.fa NC_037283.1 | gzip > results/for_making_blacklist/chr14_NC_037283.1.fa.gz  # test
rm Pf3D7.fa Pf3D7.fa.fai
```

**3. Build a dataset for one seed.** This downloads all genomes, makes the blacklists, and writes shuffled `.jsonl.zst` shards:
```bash
snakemake -c 32 results/random_seed_dataset/1111/data/{train,validation,test}
```
Plain `snakemake -c 32` (`rule all`) instead builds a single non-jittered dataset in `results/dataset/<target_intervals>/`.

**4. Train.** One stage of the paper's run (2 GPUs, 256 sequences per GPU):
```bash
torchrun --nproc_per_node=2 -m gpn.ss.run_mlm --do_train --do_eval \
    --fp16 --report_to tensorboard --prediction_loss_only True --remove_unused_columns False \
    --dataset_name results/random_seed_dataset/1111 --tokenizer_name gonzalobenegas/tokenizer-dna-mlm \
    --soft_masked_loss_weight_train 1 --soft_masked_loss_weight_evaluation 0.1 \
    --weight_decay 0.01 --optim adamw_torch --dataloader_num_workers 1 --seed 42 \
    --save_strategy steps --save_steps 1000 --eval_strategy steps --eval_steps 1000 --logging_steps 1000 \
    --max_steps 200000 --warmup_steps 1000 --learning_rate 1e-3 --lr_scheduler_type cosine \
    --model_type ConvNet --output_dir apicomplexa_pretrain/seed_1111 \
    --per_device_train_batch_size 256 --per_device_eval_batch_size 256 --gradient_accumulation_steps 1 \
    --torch_compile --load_best_model_at_end True --metric_for_best_model eval_loss \
    --greater_is_better False --save_total_limit 25 --ignore_data_skip
```
To run the full 10-stage schedule (dataset build + training per stage, with resuming), use [examples/ss/pretrain_apicomplexa.sh](examples/ss/pretrain_apicomplexa.sh):
```bash
GPN_ASB=$PWD sbatch examples/ss/pretrain_apicomplexa.sh       # or: bash examples/ss/pretrain_apicomplexa.sh
```
The script also supports:
- `START_INDEX=k`: restart at stage *k*, resuming from `checkpoint-<k*200000>` of stage *k-1*;
- `OUT`, `SEEDS` and `STEP_INC`: change the output root, the dataset seeds and the steps per stage;
- `DRY_RUN=1`: print the commands without running them.

The final model is `$OUT/seed_12178`. The paper's run used 2× NVIDIA A6000 GPUs.

## TF classifier fine-tuning (sliced / frozen backbones)
These scripts fine-tune binary peak classifiers (TF ChIP, ATAC, histone marks, ...) on top of a pretrained `ConvNet` backbone. The backbone can be "sliced" (only its first *N* conv layers used) and/or frozen. Extra packages needed on top of the install above: `pip install torch scikit-learn optuna plotly scipy matplotlib tensorboard`.

**Input data.** `--datadir` must contain:
- `train_positives.parquet`, `train_negatives.parquet`
- `val_positives.parquet`, `val_negatives.parquet`
- optionally `test_positives.parquet`, `test_negatives.parquet` (test metrics are skipped if absent)

Each file needs a `seq` column (512 bp DNA string) and a `label` column (1 for positives, 0 for negatives). Training uses a class-balanced sampler. [workflow/tf_classifier](workflow/tf_classifier) builds these files from peak/summit BED files.

**Sliced model** (`gpn.ss.run_classifier_sliced`). The script:
1. builds the classifier with `--num_conv_layers N` conv layers;
2. seeds and randomly initialises it;
3. overlays the matching pretrained weights from `--pretrained_path`. Use `None` to train from scratch.

The head is `mean_pooling` or `lstm`. The arguments used in the paper:
```bash
torchrun --standalone --nproc_per_node=1 -m gpn.ss.run_classifier_sliced \
    --datadir output/data/AP2-G --output_dir models/AP2-G_d8_pretrained_seed11 \
    --pretrained_path path/to/apicomplexa_pretrain/seed_12178 --num_conv_layers 8 \
    --classification_head mean_pooling --tokenizer_name gonzalobenegas/tokenizer-dna-mlm --model_type ConvNet \
    --max_seq_length 512 --seed 11 --fp16 \
    --per_device_train_batch_size 256 --per_device_eval_batch_size 256 --gradient_accumulation_steps 2 \
    --learning_rate 1.25e-6 --lr_scheduler_type linear --use_cyclic_lr False --warmup_steps 1000 --max_steps 20000 \
    --optim adamw_torch --weight_decay 0.01 --conv_dropout_p 0 --hidden_dropout_prob 0.1 \
    --lstm_pool_size 4 --lstm_pool_stride 2 \
    --eval_strategy steps --eval_steps 1000 --save_strategy steps --save_steps 1000 --logging_steps 1000 \
    --save_total_limit 20 --load_best_model_at_end True --metric_for_best_model eval_loss --greater_is_better False \
    --report_to tensorboard --ddp_find_unused_parameters False --dataloader_num_workers 2 --overwrite_output_dir
```
Early stopping uses a patience of 4 evaluations. The paper compared depths 2, 4, 8, 16 and 25 (the full model), pretrained vs scratch, with 3 seeds each.

**Frozen weights** (`gpn.ss.run_classifier_freeze`). It takes the same arguments plus `--freeze_method`:

| `--freeze_method` | backbone | learning rates |
|---|---|---|
| `none` | trainable (identical to `run_classifier_sliced`) | `--learning_rate` |
| `full_freeze` | frozen and in eval mode for the whole run (linear probe) | head: `--head_learning_rate` |
| `lpft` | frozen until `--lpft_unfreeze_step` (default `max_steps/2`), then trainable | head: `--head_learning_rate`; backbone after unfreezing: head LR × `--differential_lr_ratio`, constant (not decayed) |
| `diff_lr` | trainable from step 0 | head: `--head_learning_rate`; backbone: head LR × `--differential_lr_ratio` |

`--head_learning_rate` (if > 0) replaces `--learning_rate`, except for `none`, where it is ignored. For `lpft`, early stopping is held off until `--early_stop_min_step` (default: unfreeze step + 4 evaluations). Example, using the command above:
```bash
torchrun --standalone --nproc_per_node=1 -m gpn.ss.run_classifier_freeze \
    ...same arguments as above... \
    --freeze_method lpft --head_learning_rate 1e-5 --differential_lr_ratio 0.1
```
[workflow/tf_classifier/scripts/run_classifier_freeze.sh](workflow/tf_classifier/scripts/run_classifier_freeze.sh) is a ready-made wrapper with these arguments.

**Full experiment grid.** To reproduce the paper's sliced and frozen-weight experiments end to end, use the Snakemake workflow in [workflow/tf_classifier](workflow/tf_classifier). It covers dataset construction from peak BEDs, every depth × condition × seed × freeze-method run, a metrics table, and PR/ROC plots.
- `freeze_methods: [none]` gives the sliced runs.
- `[full_freeze, lpft, diff_lr]` gives the frozen ones.

See its [README](workflow/tf_classifier/README.md) for setup. A dry run looks like:
```bash
snakemake -s /path/to/gpn_asb/workflow/tf_classifier/Snakefile --configfile config.yaml --use-conda -n
```

## Citation
[An apicomplexan-specific foundation model improves prediction of regulatory genomic signals in _Plasmodium falciparum_](https://doi.org/10.64898/2026.11.12.766050)
```bibtex
@article {Brown2026.11.12.766050,
	author = {Brown, Alan S. and Yang, Jianyu and Llin{\'a}s, Manuel and Mahony, Shaun},
	title = {An apicomplexan-specific foundation model improves prediction of regulatory genomic signals in Plasmodium falciparum},
	elocation-id = {2026.11.12.766050},
	year = {2026},
	doi = {10.64898/2026.11.12.766050},
	URL = {https://www.biorxiv.org/content/early/2026/11/16/2026.11.12.766050},
	eprint = {https://www.biorxiv.org/content/early/2026/11/16/2026.11.12.766050.full.pdf},
	journal = {bioRxiv}
}
```

[GPN](https://doi.org/10.1073/pnas.2311219120):
```bibtex
@article{benegas2023dna,
  title={DNA language models are powerful predictors of genome-wide variant effects},
  author={Benegas, Gonzalo and Batra, Sanjit Singh and Song, Yun S},
  journal={Proceedings of the National Academy of Sciences},
  volume={120},
  number={44},
  pages={e2311219120},
  year={2023},
  publisher={National Acad Sciences}
}
```
