#!/bin/bash
# =============================================================================
# Title:   V3 stage 3: log-Mel features (128 bins) from the V3 dataset
# Purpose: data/ESLOLangAgeDataSet_v3.1 -> data/ESLOLangAgeLogMelSpec_v3.1, with the columns
#          path, client_id and segment kept for the split. Runtime: several hours.
# Cluster: written for the HPI sc cluster (SLURM). Every line marked
#          "# ADJUST:" must be changed for a different SLURM cluster.
# Submit:  from the project root on a cluster login node ->  sbatch scripts/v3_logmel.sbatch
# =============================================================================

#SBATCH --job-name=v3_logmel                   # drives %x in the log names
#SBATCH --account=aisc                        # ADJUST: cluster account
#SBATCH --qos=aisc                            # ADJUST: QOS for the account
#SBATCH --partition=pot-hpi-aisc-batch        # ADJUST: batch partition
#SBATCH --constraint=ARCH:X86                 # ADJUST: node architecture feature
#SBATCH --nodes=1
#SBATCH --time=24:00:00                        # ADJUST: walltime <= partition ceiling
#SBATCH --cpus-per-task=100                     # ADJUST: CPUs (aisc nodes: 100-224)
#SBATCH --mem=800G                              # ADJUST: RAM
#SBATCH --output=logs/%x_%j.out                 # %x=job-name, %j=job-id
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
echo "Node: $(hostname)  Job: ${SLURM_JOB_ID:-?}  GPUs: ${CUDA_VISIBLE_DEVICES:-none}  Start: $(date)"

# The environment is the uv-managed venv of the project; call it by its path.
PYTHON=".venv/bin/python"

INPUT_DATASET="${INPUT_DATASET:-data/ESLOLangAgeDataSet_v3.1}"
OUTPUT_DATASET="${OUTPUT_DATASET:-data/ESLOLangAgeLogMelSpec_v3.1}"

${PYTHON} scripts/Dataset2LogMelSpecBatch.py -i "${INPUT_DATASET}" -o "${OUTPUT_DATASET}" \
    --num_cpus "${SLURM_CPUS_PER_TASK}" --batch_size 400 --model_size large-v3 \
    --writer_batch_size 100 --max_memory_per_worker 4.0 --shuffle_seed 42
echo "Finished at $(date)"
