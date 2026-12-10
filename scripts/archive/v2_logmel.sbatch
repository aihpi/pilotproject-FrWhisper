#!/bin/bash
# ==============================================================================
# v2 pipeline — STAGE 2 (CPU): log-mel features from the corrected dataset.
# Reuses scripts/Dataset2LogMelSpecBatch.py unmodified; writes to *_v2 only.
# ==============================================================================
#SBATCH --job-name=v2_logmel
#SBATCH --account=aisc
#SBATCH --partition=aisc-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=100
#SBATCH --mem=800G
#SBATCH --time=24:00:00
#SBATCH --constraint=ARCH:X86
#SBATCH --output=logs/v2_pipeline/v2_logmel_%j.out
#SBATCH --error=logs/v2_pipeline/v2_logmel_%j.err

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs/v2_pipeline
echo "Job ${SLURM_JOB_ID} on $(hostname); dir=$(pwd); start $(date)"

PYTHON=".venv/bin/python"

INPUT_DATASET="${INPUT_DATASET:-data/ESLOLangAgeDataSet_v2}"
OUTPUT_DATASET="${OUTPUT_DATASET:-data/ESLOLangAgeLogMelSpec_v2}"
NUM_CPUS="${NUM_CPUS:-100}"
BATCH_SIZE="${BATCH_SIZE:-400}"
MODEL_SIZE="${MODEL_SIZE:-large-v3}"
WRITER_BATCH_SIZE="${WRITER_BATCH_SIZE:-100}"
MAX_MEMORY_PER_WORKER="${MAX_MEMORY_PER_WORKER:-4.0}"
SHUFFLE_SEED="${SHUFFLE_SEED:-42}"

echo "log-mel: ${INPUT_DATASET} -> ${OUTPUT_DATASET} (model ${MODEL_SIZE})"
${PYTHON} scripts/Dataset2LogMelSpecBatch.py \
    -i "${INPUT_DATASET}" -o "${OUTPUT_DATASET}" \
    --num_cpus "${NUM_CPUS}" --batch_size "${BATCH_SIZE}" \
    --model_size "${MODEL_SIZE}" --writer_batch_size "${WRITER_BATCH_SIZE}" \
    --max_memory_per_worker "${MAX_MEMORY_PER_WORKER}" --shuffle_seed "${SHUFFLE_SEED}"

echo "Stage 2 completed at $(date); exit $?"
