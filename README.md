# GPN (Genomic Pre-trained Network) modified 
The GPN pretraining code is initially from: [GPN](https://doi.org/10.1073/pnas.2311219120).

It has been extended to allow for the different fine-tuning methods and analyses used in [An apicomplexan-specific foundation model improves prediction of regulatory genomic signals in _Plasmodium falciparum_](https://doi.org/10.64898/2026.11.12.766050).

## Table of contents
- [Installation](#installation)
- [Quick start](#quick-start)
- [GPN](#gpn)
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
```
 
## GPN
Can also be called GPN-SS (single sequence).

### Examples
* Play with the model: `examples/ss/basic_example.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/songlab-cal/gpn/blob/main/examples/ss/basic_example.ipynb)

### Training on your own data
1. [Snakemake workflow to create a dataset](workflow/make_dataset)
    - Can automatically download data from NCBI given a list of accessions, or use your own fasta files.
2. Training
    - Will automatically detect all available GPUs.
    - Track metrics on [Weights & Biases](https://wandb.ai/)
    - Implemented encoders: `convnet` (default), `roformer` (Transformer), `bytenet`
    - Specify config overrides: e.g. `--config_overrides encoder=bytenet,num_hidden_layers=30`
    - The number of steps that you can train without overfitting will be a function of the size and diversity of your dataset
    - Example:
```bash
WANDB_PROJECT=your_project torchrun --nproc_per_node=$(echo $CUDA_VISIBLE_DEVICES | awk -F',' '{print NF}') -m gpn.ss.run_mlm --do_train --do_eval \
    --report_to wandb --prediction_loss_only True --remove_unused_columns False \
    --dataset_name results/dataset --tokenizer_name gonzalobenegas/tokenizer-dna-mlm \
    --soft_masked_loss_weight_train 0.1 --soft_masked_loss_weight_evaluation 0.0 \
    --weight_decay 0.01 --optim adamw_torch \
    --dataloader_num_workers 16 --seed 42 \
    --save_strategy steps --save_steps 10000 --evaluation_strategy steps \
    --eval_steps 10000 --logging_steps 10000 --max_steps 120000 --warmup_steps 1000 \
    --learning_rate 1e-3 --lr_scheduler_type constant_with_warmup \
    --run_name your_run --output_dir your_output_dir --model_type GPN \
    --per_device_train_batch_size 512 --per_device_eval_batch_size 512 --gradient_accumulation_steps 1 --total_batch_size 2048 \ 
    --torch_compile \
    --ddp_find_unused_parameters False \
    --bf16 --bf16_full_eval \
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
