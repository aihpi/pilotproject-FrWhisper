#!/bin/bash
# ==============================================================================
# v2 pipeline - largeV3-v2.2: parallel fine-tune on corrected data WITH early
# stopping (patience 3) and best-only checkpointing (save_total_limit=1).
# Same data/hyperparams as v2_train.sbatch; reuses finetune script unmodified.
# Output: FrisperWhisper/largeV3-v2.2. The existing largeV3-v2 run is unaffected.
# ==============================================================================
#SBATCH --job-name=v2.2_whisper_train
#SBATCH --account=aisc
#SBATCH --partition=aisc-batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:h100:4
#SBATCH --mem=400G
#SBATCH --exclude=gx13v1
#SBATCH --time=96:00:00
#SBATCH --output=logs/v2_pipeline/v2.2_train_%j.out
#SBATCH --error=logs/v2_pipeline/v2.2_train_%j.err

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs/v2_pipeline
echo "Job ${SLURM_JOB_ID} on $(hostname); dir=$(pwd); start $(date)"

module load CUDA/11.8 2>/dev/null || true
PYTHON=".venv/bin/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3

DATASET_PATH="${DATASET_PATH:-data/ESLOLangAgeLogMelSpec_v2}"
OUTPUT_DIR="${OUTPUT_DIR:-FrisperWhisper/largeV3-v2.2}"
MODEL_SIZE="${MODEL_SIZE:-large-v3}"
NUM_GPUS="${NUM_GPUS:-4}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-20}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-16}"
LEARNING_RATE="${LEARNING_RATE:-1.5e-5}"
MAX_STEPS="${MAX_STEPS:-10000}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
SAVE_STEPS="${SAVE_STEPS:-500}"
EVAL_STEPS="${EVAL_STEPS:-500}"
LOGGING_STEPS="${LOGGING_STEPS:-50}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-linear}"
# v2.2-specific: early stopping + keep only the best checkpoint
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-3}"
EARLY_STOPPING_THRESHOLD="${EARLY_STOPPING_THRESHOLD:-0.1}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

echo "train v2.2: ${DATASET_PATH} -> ${OUTPUT_DIR} (model ${MODEL_SIZE}, ${NUM_GPUS} GPUs)"
echo "  early stopping: patience=${EARLY_STOPPING_PATIENCE} threshold=${EARLY_STOPPING_THRESHOLD}; save_total_limit=${SAVE_TOTAL_LIMIT}"
TRAIN_ARGS=(
    --dataset_path "$DATASET_PATH"
    --output_dir "$OUTPUT_DIR"
    --model_size "$MODEL_SIZE"
    --num_gpus "$NUM_GPUS"
    --dataloader_num_workers "$DATALOADER_WORKERS"
    --per_device_train_batch_size "$TRAIN_BATCH_SIZE"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION"
    --learning_rate "$LEARNING_RATE"
    --max_steps "$MAX_STEPS"
    --warmup_steps "$WARMUP_STEPS"
    --save_steps "$SAVE_STEPS"
    --eval_steps "$EVAL_STEPS"
    --logging_steps "$LOGGING_STEPS"
    --max_grad_norm 0.5
    --weight_decay "$WEIGHT_DECAY"
    --lr_scheduler_type "$LR_SCHEDULER_TYPE"
    --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
    --early_stopping_threshold "$EARLY_STOPPING_THRESHOLD"
    --save_total_limit "$SAVE_TOTAL_LIMIT"
    --bf16
    --report_to "tensorboard"
)
if [ -n "${RESUME_CHECKPOINT}" ]; then
    TRAIN_ARGS+=(--resume_from_checkpoint "$RESUME_CHECKPOINT")
fi

${PYTHON} scripts/finetune_whisper_from_LogMEL.py "${TRAIN_ARGS[@]}"
echo "Stage v2.2 finished at $(date); exit $?"
