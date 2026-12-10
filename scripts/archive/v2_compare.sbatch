#!/bin/bash
# Preliminary WER/CER comparison (base vs old vs new) on a 1000-sample subset of
# the corrected test split. 1 GPU, short job.
#SBATCH --job-name=v2_compare
#SBATCH --account=aisc
#SBATCH --partition=aisc-batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v2_pipeline/v2_compare_%j.out
#SBATCH --error=logs/v2_pipeline/v2_compare_%j.err

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs/v2_pipeline results
echo "Job ${SLURM_JOB_ID} on $(hostname); start $(date)"
module load CUDA/11.8 2>/dev/null || true

.venv/bin/python scripts/compare_models_quick.py \
    --dataset data/ESLOLangAgeDataSet_v2 --split test --n 1000 --seed 42 \
    --batch-size 16 --out results/v2_final_comparison.csv
echo "compare finished at $(date); exit $?"
