#!/bin/bash
# =============================================================================
# Title:   V3 stage 4: split variant A and the held-out set
# Purpose: Log-Mel dataset -> variant A (V2 split) for training. Variant B (recording-disjoint)
#          is written only when OUT_B names a folder; V3.2 trains A only;
#          raw dataset -> held-out set and V2 test segments for the comparison. Runtime: a few hours (copies ~300 GB).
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

RAW="${RAW:-data/ESLOLangAgeDataSet_v3.2}"
LOGMEL="${LOGMEL:-data/ESLOLangAgeLogMelSpec_v3.2}"
LISTS=(--holdout-file scripts/v3_holdout_recordings.txt --val-file scripts/v3_val_recordings.txt)

${PYTHON} scripts/make_split_variants.py -i "${LOGMEL}" "${LISTS[@]}" \
    --out-a "${LOGMEL}_A" ${OUT_B:+--out-b "${OUT_B}"}
# Raw audio for the comparison: the held-out set, and the V2 test segments (test split of A).
${PYTHON} scripts/make_split_variants.py -i "${RAW}" "${LISTS[@]}" \
    --out-holdout "${RAW}_holdout" --out-a "${RAW}_A_test" --test-only
echo "Finished at $(date)"
