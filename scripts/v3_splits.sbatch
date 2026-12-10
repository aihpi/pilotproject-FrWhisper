#!/bin/bash
# =============================================================================
# Title:   V3 stage 4: training, validation and held-out sets
# Purpose: Log-Mel dataset -> <LOGMEL>_split (training and validation) for the fine-tuning;
#          raw dataset -> <RAW>_holdout and <RAW>_validation for the comparison.
#          Validation = the segments of the V2 test split; held-out = the recordings in
#          scripts/v3_holdout_recordings.txt. Runtime: a few hours (copies ~300 GB).
# Cluster: written for the HPI sc cluster (SLURM). Every line marked
#          "# ADJUST:" must be changed for a different SLURM cluster.
# Submit:  from the project root on a cluster login node ->  sbatch scripts/v3_splits.sbatch
# =============================================================================

#SBATCH --job-name=v3_splits                   # drives %x in the log names
#SBATCH --account=aisc                        # ADJUST: cluster account
#SBATCH --qos=aisc                            # ADJUST: QOS for the account
#SBATCH --partition=pot-hpi-aisc-batch        # ADJUST: batch partition
#SBATCH --constraint=ARCH:X86                 # ADJUST: node architecture feature
#SBATCH --nodes=1
#SBATCH --time=12:00:00                        # ADJUST: walltime <= partition ceiling
#SBATCH --cpus-per-task=16                      # ADJUST: CPUs
#SBATCH --mem=256G                              # ADJUST: RAM
#SBATCH --output=logs/%x_%j.out                 # %x=job-name, %j=job-id
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
echo "Node: $(hostname)  Job: ${SLURM_JOB_ID:-?}  GPUs: ${CUDA_VISIBLE_DEVICES:-none}  Start: $(date)"

# The environment is the uv-managed venv of the project; call it by its path.
PYTHON=".venv/bin/python"

RAW="${RAW:-data/ESLOLangAgeDataSet_v3}"
LOGMEL="${LOGMEL:-data/ESLOLangAgeLogMelSpec_v3}"
HOLDOUT="${HOLDOUT:-scripts/v3_holdout_recordings.txt}"

${PYTHON} scripts/make_splits.py -i "${LOGMEL}" --holdout-file "${HOLDOUT}" \
    --out-split "${LOGMEL}_split"
# Raw audio for the comparison: the held-out set and the validation segments.
${PYTHON} scripts/make_splits.py -i "${RAW}" --holdout-file "${HOLDOUT}" \
    --out-holdout "${RAW}_holdout" --out-validation "${RAW}_validation"
echo "Finished at $(date)"
