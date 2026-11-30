#!/bin/bash
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task 4
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --job-name=Classifier_freeze
#SBATCH --output=slurm-%x-%j.out
#
# Wrapper for `python -m gpn.ss.run_classifier_freeze` (requires gpn_asb to be
# installed in the active Python environment). Used by the tf_classifier
# Snakefile (rule train_gpn_sliced) but can also be run directly / via sbatch.
#
# freeze_method=none reproduces gpn.ss.run_classifier_sliced (no freezing).
#
# Optionally set GPN_CONDA_ENV=<env name> to have this script activate a conda
# environment before running; otherwise the current environment is used.
#
# Required flags:
#   --pretrained-path PATH_OR_None
#   --out-dir DIR
#   --data-dir DIR
#   --datasetname NAME
#   --seed INT
#   --num-conv-layers INT
#   --freeze-method {none,full_freeze,lpft,diff_lr}
#   --classification-head {mean_pooling,lstm}
#   --seq-length INT
#   --learning-rate FLOAT             (head LR; backbone LR is derived in diff_lr/lpft)
#   --weight-decay FLOAT
#   --conv-dropout-p FLOAT
#   --hidden-dropout-prob FLOAT
#   --lstm-pool-size INT
#   --lstm-pool-stride INT
#   --max-steps INT
#   --warmup-steps INT
#   --per-device-train-batch-size INT
#   --per-device-eval-batch-size INT
#   --gradient-accumulation-steps INT
#   --wandb-project NAME
#
# Optional flags:
#   --lpft-unfreeze-step INT          (-1 = auto = max_steps // 2)
#   --differential-lr-ratio FLOAT     (default 0.1)
#   --head-learning-rate FLOAT        (-1 = use --learning-rate as-is)
#   --early-stop-min-step INT         (-1 = auto)
#   --eval-steps INT                  (default 1000)
#   --save-steps INT                  (default 1000)
#   --logging-steps INT               (default 1000)
#   --tokenizer NAME                  (default gonzalobenegas/tokenizer-dna-mlm)

umask 007
date +"%F W%V.%u %T"
if [[ -n "${GPN_CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$GPN_CONDA_ENV"
fi

# ---- Defaults for optional flags ----
LPFT_UNFREEZE_STEP=-1
DIFFERENTIAL_LR_RATIO=0.1
HEAD_LEARNING_RATE=-1
EARLY_STOP_MIN_STEP=-1
EVAL_STEPS=1000
SAVE_STEPS=1000
LOGGING_STEPS=1000
TOKENIZER=gonzalobenegas/tokenizer-dna-mlm

# ---- Parse named flags ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pretrained-path)               PRETRAINED_PATH="$2";        shift 2 ;;
        --out-dir)                       OUT_DIR="$2";                shift 2 ;;
        --data-dir)                      DATA_DIR="$2";               shift 2 ;;
        --datasetname)                   DATASETNAME="$2";            shift 2 ;;
        --seed)                          SEED="$2";                   shift 2 ;;
        --num-conv-layers)               NUM_CONV_LAYERS="$2";        shift 2 ;;
        --freeze-method)                 FREEZE_METHOD="$2";          shift 2 ;;
        --classification-head)           CLASSIFICATION_HEAD="$2";    shift 2 ;;
        --seq-length)                    SEQ_LENGTH="$2";             shift 2 ;;
        --learning-rate)                 LEARNING_RATE="$2";          shift 2 ;;
        --weight-decay)                  WEIGHT_DECAY="$2";           shift 2 ;;
        --conv-dropout-p)                CONV_DROPOUT_P="$2";         shift 2 ;;
        --hidden-dropout-prob)           HIDDEN_DROPOUT_PROB="$2";    shift 2 ;;
        --lstm-pool-size)                LSTM_POOL_SIZE="$2";         shift 2 ;;
        --lstm-pool-stride)              LSTM_POOL_STRIDE="$2";       shift 2 ;;
        --max-steps)                     MAX_STEPS="$2";              shift 2 ;;
        --warmup-steps)                  WARMUP_STEPS="$2";           shift 2 ;;
        --per-device-train-batch-size)   TRAIN_BATCH="$2";            shift 2 ;;
        --per-device-eval-batch-size)    EVAL_BATCH="$2";             shift 2 ;;
        --gradient-accumulation-steps)   GRAD_ACCUM="$2";             shift 2 ;;
        --wandb-project)                 WANDB_PROJECT_NAME="$2";     shift 2 ;;
        --lpft-unfreeze-step)            LPFT_UNFREEZE_STEP="$2";     shift 2 ;;
        --differential-lr-ratio)         DIFFERENTIAL_LR_RATIO="$2";  shift 2 ;;
        --head-learning-rate)            HEAD_LEARNING_RATE="$2";     shift 2 ;;
        --early-stop-min-step)           EARLY_STOP_MIN_STEP="$2";    shift 2 ;;
        --eval-steps)                    EVAL_STEPS="$2";             shift 2 ;;
        --save-steps)                    SAVE_STEPS="$2";             shift 2 ;;
        --logging-steps)                 LOGGING_STEPS="$2";          shift 2 ;;
        --tokenizer)                     TOKENIZER="$2";              shift 2 ;;
        *)
            echo "Unknown flag: $1" >&2
            exit 2
            ;;
    esac
done

: "${PRETRAINED_PATH:?missing --pretrained-path}"
: "${OUT_DIR:?missing --out-dir}"
: "${DATA_DIR:?missing --data-dir}"
: "${DATASETNAME:?missing --datasetname}"
: "${SEED:?missing --seed}"
: "${NUM_CONV_LAYERS:?missing --num-conv-layers}"
: "${FREEZE_METHOD:?missing --freeze-method}"
: "${CLASSIFICATION_HEAD:?missing --classification-head}"
: "${SEQ_LENGTH:?missing --seq-length}"
: "${LEARNING_RATE:?missing --learning-rate}"
: "${WEIGHT_DECAY:?missing --weight-decay}"
: "${CONV_DROPOUT_P:?missing --conv-dropout-p}"
: "${HIDDEN_DROPOUT_PROB:?missing --hidden-dropout-prob}"
: "${LSTM_POOL_SIZE:?missing --lstm-pool-size}"
: "${LSTM_POOL_STRIDE:?missing --lstm-pool-stride}"
: "${MAX_STEPS:?missing --max-steps}"
: "${WARMUP_STEPS:?missing --warmup-steps}"
: "${TRAIN_BATCH:?missing --per-device-train-batch-size}"
: "${EVAL_BATCH:?missing --per-device-eval-batch-size}"
: "${GRAD_ACCUM:?missing --gradient-accumulation-steps}"
: "${WANDB_PROJECT_NAME:?missing --wandb-project}"

mkdir -p "$OUT_DIR/logs"

echo "pretrained path:        $PRETRAINED_PATH"
echo "output dir:             $OUT_DIR"
echo "data dir:               $DATA_DIR"
echo "datasetname:            $DATASETNAME"
echo "seed:                   $SEED"
echo "num_conv_layers:        $NUM_CONV_LAYERS"
echo "freeze_method:          $FREEZE_METHOD"
echo "classification_head:    $CLASSIFICATION_HEAD"
echo "head learning_rate:     $LEARNING_RATE  (overridden by HEAD_LEARNING_RATE if >0 and freeze_method != none)"
echo "head_learning_rate:     $HEAD_LEARNING_RATE"
echo "differential_lr_ratio:  $DIFFERENTIAL_LR_RATIO"
echo "lpft_unfreeze_step:     $LPFT_UNFREEZE_STEP"
echo "early_stop_min_step:    $EARLY_STOP_MIN_STEP"
echo "eval/save/log steps:    $EVAL_STEPS / $SAVE_STEPS / $LOGGING_STEPS"
echo "wandb project:          $WANDB_PROJECT_NAME"
echo "tokenizer:              $TOKENIZER"

export TOKENIZERS_PARALLELISM=false
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

NPROC=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | awk -F',' '{print NF}')

WANDB_PROJECT="$WANDB_PROJECT_NAME" torchrun \
    --standalone \
    --nproc_per_node="$NPROC" \
    -m gpn.ss.run_classifier_freeze \
    --datadir "$DATA_DIR" --fp16 \
    --tokenizer_name "$TOKENIZER" \
    --model_type ConvNet \
    --output_dir "$OUT_DIR" \
    --dataset_name "$DATASETNAME" \
    --seed "$SEED" \
    --num_conv_layers "$NUM_CONV_LAYERS" \
    --pretrained_path "$PRETRAINED_PATH" \
    --freeze_method "$FREEZE_METHOD" \
    --lpft_unfreeze_step "$LPFT_UNFREEZE_STEP" \
    --differential_lr_ratio "$DIFFERENTIAL_LR_RATIO" \
    --head_learning_rate "$HEAD_LEARNING_RATE" \
    --early_stop_min_step "$EARLY_STOP_MIN_STEP" \
    --classification_head "$CLASSIFICATION_HEAD" \
    --max_seq_length "$SEQ_LENGTH" \
    --per_device_train_batch_size "$TRAIN_BATCH" \
    --per_device_eval_batch_size "$EVAL_BATCH" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --dataloader_num_workers 2 \
    --report_to tensorboard \
    --ddp_find_unused_parameters False \
    --save_strategy steps --save_steps "$SAVE_STEPS" --eval_strategy steps \
    --save_total_limit 20 \
    --eval_steps "$EVAL_STEPS" --logging_steps "$LOGGING_STEPS" \
    --warmup_steps "$WARMUP_STEPS" \
    --max_steps "$MAX_STEPS" \
    --overwrite_output_dir \
    --load_best_model_at_end True \
    --metric_for_best_model eval_loss --greater_is_better False \
    --optim adamw_torch --weight_decay "$WEIGHT_DECAY" \
    --lr_scheduler_type linear --learning_rate "$LEARNING_RATE" --use_cyclic_lr False \
    --conv_dropout_p "$CONV_DROPOUT_P" --hidden_dropout_prob "$HIDDEN_DROPOUT_PROB" \
    --lstm_pool_size "$LSTM_POOL_SIZE" --lstm_pool_stride "$LSTM_POOL_STRIDE"

echo "finished"
date +"%F W%V.%u %T"
