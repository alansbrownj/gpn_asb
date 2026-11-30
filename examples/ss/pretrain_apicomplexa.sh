#!/bin/bash
#SBATCH --time=5-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --mem=512GB
#SBATCH --job-name=gpn_apicomplexa_pretrain
#SBATCH --output=slurm-%x-%j.out
#
# Pretrain the apicomplexan GPN (ConvNet) model as in the paper:
# 10 stages x 200k steps (2M steps total). Each stage builds a freshly jittered
# training set (results/random_seed_dataset/<seed>) with the Snakemake workflow
# and resumes training from the previous stage's last checkpoint.
#
# Run from a directory containing config/ (config.yaml + assemblies.tsv), e.g.
# the gpn_asb repo root, with results/for_making_blacklist/ prepared (see README).
#
#   GPN_ASB=/path/to/gpn_asb bash $GPN_ASB/examples/ss/pretrain_apicomplexa.sh
#   GPN_ASB=/path/to/gpn_asb sbatch $GPN_ASB/examples/ss/pretrain_apicomplexa.sh
#
# Environment variables (all optional):
#   GPN_ASB          path to the gpn_asb clone (default: inferred from this script's location)
#   GPN_CONDA_ENV    conda env to activate first (default: use the current env)
#   OUT              output root (default: apicomplexa_pretrain); stage i -> $OUT/seed_<seed>
#   SEEDS            space-separated dataset seeds, one per stage (default: the paper's 10 seeds)
#   STEP_INC         training steps per stage (default: 200000)
#   START_INDEX      0-based stage to start/restart from (default: 0); resumes from the
#                    previous stage's checkpoint-<START_INDEX*STEP_INC>
#   SNAKEMAKE_CORES  cores for dataset building (default: 4)
#   DRY_RUN=1        print the snakemake/torchrun commands instead of running them

set -euo pipefail
umask 007

if [[ -n "${GPN_CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$GPN_CONDA_ENV"
fi

GPN_ASB="${GPN_ASB:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SNAKEFILE="${GPN_ASB}/workflow/Snakefile"
if [[ ! -f "$SNAKEFILE" ]]; then
    echo "Cannot find $SNAKEFILE; set GPN_ASB=/path/to/gpn_asb" >&2
    exit 2
fi
if [[ ! -f config/config.yaml ]]; then
    echo "Run this from a directory containing config/config.yaml (e.g. the gpn_asb repo root)." >&2
    exit 2
fi

OUT="${OUT:-apicomplexa_pretrain}"
read -r -a SEEDS <<< "${SEEDS:-1111 2324 3387 4198 5687 6323 7789 8112 9123 12178}"
STEP_INC="${STEP_INC:-200000}"
START_INDEX="${START_INDEX:-0}"
SNAKEMAKE_CORES="${SNAKEMAKE_CORES:-4}"
NPROC=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | awk -F',' '{print NF}')

export OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "+ $*"
    else
        "$@"
    fi
}

echo "GPN_ASB=$GPN_ASB  OUT=$OUT  NPROC=$NPROC  STEP_INC=$STEP_INC  START_INDEX=$START_INDEX"
echo "seeds: ${SEEDS[*]}"
date

if (( START_INDEX > 0 )); then
    LAST_RUN="${OUT}/seed_${SEEDS[$((START_INDEX-1))]}"
else
    LAST_RUN=""
fi

for idx in "${!SEEDS[@]}"; do
    if (( idx < START_INDEX )); then
        continue
    fi
    SEED=${SEEDS[$idx]}
    TARGET_STEPS=$(( (idx+1) * STEP_INC ))
    RESUME_STEPS=$(( idx * STEP_INC ))
    DATASET="results/random_seed_dataset/${SEED}"
    OUT_DIR="${OUT}/seed_${SEED}"
    echo "=== stage $idx: seed $SEED, train to step $TARGET_STEPS"

    # 1) Build the jittered dataset for this seed.
    run snakemake -s "$SNAKEFILE" -c "$SNAKEMAKE_CORES" -p \
        "${DATASET}/data/train" "${DATASET}/data/validation" "${DATASET}/data/test"

    # 2) Train (resume from the previous stage if there is one).
    EXTRA_ARGS=()
    if [[ -n "$LAST_RUN" ]]; then
        CKPT="${LAST_RUN}/checkpoint-${RESUME_STEPS}"
        echo "resuming from $CKPT"
        EXTRA_ARGS=( --resume_from_checkpoint "$CKPT" --overwrite_output_dir )
    fi

    run torchrun --nproc_per_node="$NPROC" -m gpn.ss.run_mlm --do_train --do_eval \
        --fp16 --report_to tensorboard --logging_dir "${OUT_DIR}/logs" \
        --prediction_loss_only True --remove_unused_columns False \
        --dataset_name "$DATASET" --tokenizer_name gonzalobenegas/tokenizer-dna-mlm \
        --soft_masked_loss_weight_train 1 --soft_masked_loss_weight_evaluation 0.1 \
        --weight_decay 0.01 --optim adamw_torch \
        --dataloader_num_workers 1 --seed 42 \
        --save_strategy steps --save_steps 1000 --eval_strategy steps \
        --eval_steps 1000 --logging_steps 1000 --max_steps "$TARGET_STEPS" --warmup_steps 1000 \
        --learning_rate 1e-3 --lr_scheduler_type cosine \
        --run_name "gpn_apicomplexa_seed_${SEED}" --model_type ConvNet \
        --output_dir "$OUT_DIR" \
        --per_device_train_batch_size 256 --per_device_eval_batch_size 256 --gradient_accumulation_steps 1 \
        --torch_compile --load_best_model_at_end True --metric_for_best_model eval_loss \
        --greater_is_better False --save_total_limit 25 --ignore_data_skip \
        "${EXTRA_ARGS[@]}"

    LAST_RUN="$OUT_DIR"
    date
done

echo "all stages finished; final model: ${LAST_RUN}"
