#!/bin/bash

# ==============================
# SLURM Job Configuration for Publication Subset Creation
# ==============================

#SBATCH --job-name=mk_pub_subset
#SBATCH --account=aisc                      # AISC account for resource access
#SBATCH --partition=aisc-batch                    # AISC partition
#SBATCH --nodes=1                           # Single node job
#SBATCH --cpus-per-task=120                 # 120 CPU cores
#SBATCH --mem=512G                         # 1TB memory
#SBATCH --time=24:00:00                     # 24 hours
#SBATCH --constraint=ARCH:X86               # X86 architecture constraint
#SBATCH --output=logs/publication/mk_pub_subset_%j.out
#SBATCH --error=logs/publication/mk_pub_subset_%j.err

# ==============================
# Environment Setup
# ==============================

# Work from the submission directory (project root)
cd "${SLURM_SUBMIT_DIR}"

# Create log directory
mkdir -p logs/publication

# Print job information
echo "===== Publication Subset Job Information ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Working dir: $(pwd)"
echo "CPU Count: ${SLURM_CPUS_PER_TASK}"
echo "Memory: ${SLURM_MEM_PER_NODE}MB"
echo "=============================================="

# Use the project virtual environment's interpreter by explicit path. Relying on
# `source .venv/bin/activate` + `python` is not robust on the compute nodes (the
# bare `python` may resolve to a system interpreter without the project deps).
PYTHON=".venv/bin/python"
echo "Python: ${PYTHON} -> $(${PYTHON} --version 2>&1)"

# Set environment variables for multiprocessing
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# datasets>=4.0 Audio feature needs FFmpeg-7 shared libs (libavutil.so.59) via
# torchcodec. The repo's ffmpeg is a static build, so point the loader at the
# shared FFmpeg-7 libraries available in the enroot environment.
export LD_LIBRARY_PATH=/sc/home/hanno.mueller/.local/share/enroot/mfa/env/lib:${LD_LIBRARY_PATH}

# ==============================
# Configuration with Environment Variables
# ==============================

INPUT_FOLDER="${INPUT_FOLDER:-data/ESLOLangAgeDataSet}"
OUTPUT_FOLDER="${OUTPUT_FOLDER:-publication/FrWhisper-subset}"
ROWS_PER_SHARD="${ROWS_PER_SHARD:-5000}"
READ_BATCH_SIZE="${READ_BATCH_SIZE:-500}"

# ==============================
# Run Subset Creation
# ==============================

echo "Starting publication subset creation..."
echo "  Input folder:     ${INPUT_FOLDER}"
echo "  Output folder:    ${OUTPUT_FOLDER}"
echo "  Rows per shard:   ${ROWS_PER_SHARD}"
echo "  Read batch size:  ${READ_BATCH_SIZE}"
echo "=============================================="

${PYTHON} scripts/make_publication_subset.py \
    -i "${INPUT_FOLDER}" \
    -o "${OUTPUT_FOLDER}" \
    --rows-per-shard "${ROWS_PER_SHARD}" \
    --read-batch-size "${READ_BATCH_SIZE}"

echo "=============================================="
echo "Publication subset creation completed at $(date)"
echo "Output directory contents:"
ls -la "${OUTPUT_FOLDER}/"
ls -la "${OUTPUT_FOLDER}/data/" | head
