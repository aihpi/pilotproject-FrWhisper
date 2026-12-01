#!/bin/bash
# =============================================================================
# Title:   V3 stage 1: resample the LangAge originals to 16 kHz mono
# Purpose: data/LangAge -> data/LangAge16kHz_v3 (114 recordings). The old copies of the
#          stereo recordings in data/LangAge16kHz are slowed. Runtime: under 1 hour.
# Cluster: written for the HPI sc cluster (SLURM). Every line marked
#          "# ADJUST:" must be changed for a different SLURM cluster.
# Submit:  from the project root on a cluster login node ->  sbatch scripts/v3_resample.sbatch
# =============================================================================

#SBATCH --job-name=v3_resample                 # drives %x in the log names
#SBATCH --account=aisc                        # ADJUST: cluster account
#SBATCH --qos=aisc                            # ADJUST: QOS for the account
#SBATCH --partition=pot-hpi-aisc-batch        # ADJUST: batch partition
#SBATCH --constraint=ARCH:X86                 # ADJUST: node architecture feature
#SBATCH --nodes=1
#SBATCH --time=02:00:00                        # ADJUST: walltime <= partition ceiling
#SBATCH --cpus-per-task=16                      # ADJUST: one CPU per resampling process
#SBATCH --mem=128G                              # ADJUST: RAM (each process holds one whole recording)
#SBATCH --output=logs/%x_%j.out                 # %x=job-name, %j=job-id
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
echo "Node: $(hostname)  Job: ${SLURM_JOB_ID:-?}  GPUs: ${CUDA_VISIBLE_DEVICES:-none}  Start: $(date)"

# The environment is the uv-managed venv of the project; call it by its path.
PYTHON=".venv/bin/python"

SOURCE="${SOURCE:-data/LangAge}"
DEST="${DEST:-data/LangAge16kHz_v3}"

${PYTHON} scripts/resample_from_source.py -i "${SOURCE}" -o "${DEST}" -p "${SLURM_CPUS_PER_TASK}"
echo "Finished at $(date)"
