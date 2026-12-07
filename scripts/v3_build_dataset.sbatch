#!/bin/bash
# =============================================================================
# Title:   V3 stage 2: link folder and dataset from the corrected audio
# Purpose: data/ESLO16kHz_v2 + data/LangAge16kHz_v3 -> data/ESLOLangAgeCombined16kHz_v3.2
#          -> data/ESLOLangAgeDataSet_v3.2. Does not touch publication/. Runtime: several hours.
#          V3.2 = V3.1 without overlapping speech and without ESLO1_ENT_65plus_131 (rules in
#          Textgrids2DatasetBatch.py); audio and TextGrids are those of V3.1.
# Cluster: written for the HPI sc cluster (SLURM). Every line marked
#          "# ADJUST:" must be changed for a different SLURM cluster.
# Submit:  from the project root on a cluster login node ->  sbatch scripts/v3_build_dataset.sbatch
# =============================================================================

#SBATCH --job-name=v3_build_dataset            # drives %x in the log names
#SBATCH --account=aisc                        # ADJUST: cluster account
#SBATCH --qos=aisc                            # ADJUST: QOS for the account
#SBATCH --partition=pot-hpi-aisc-batch        # ADJUST: batch partition
#SBATCH --constraint=ARCH:X86                 # ADJUST: node architecture feature
#SBATCH --nodes=1
#SBATCH --time=24:00:00                        # ADJUST: walltime <= partition ceiling
#SBATCH --cpus-per-task=120                     # ADJUST: CPUs (aisc nodes: 100-224)
#SBATCH --mem=768G                              # ADJUST: RAM (the whole dataset is held in memory)
#SBATCH --output=logs/%x_%j.out                 # %x=job-name, %j=job-id
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
echo "Node: $(hostname)  Job: ${SLURM_JOB_ID:-?}  GPUs: ${CUDA_VISIBLE_DEVICES:-none}  Start: $(date)"

# The environment is the uv-managed venv of the project; call it by its path.
PYTHON=".venv/bin/python"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

REFERENCE="${REFERENCE:-data/ESLOLangAgeCombined16kHz}"
ESLO_WAV="${ESLO_WAV:-data/ESLO16kHz_v2}"
LANGAGE_WAV="${LANGAGE_WAV:-data/LangAge16kHz_v3}"
# Corrected TextGrids of 2026-12-03 (a011a, a065a, c026a, c037a); they replace the old ones.
TEXTGRIDS="${TEXTGRIDS:-data/LangAge_TextGrids_2026-12-03}"
COMBINED="${COMBINED:-data/ESLOLangAgeCombined16kHz_v3.2}"
DATASET="${DATASET:-data/ESLOLangAgeDataSet_v3.2}"

${PYTHON} scripts/build_combined_dir.py --reference "${REFERENCE}" \
    --eslo-wav-dir "${ESLO_WAV}" --langage-wav-dir "${LANGAGE_WAV}" \
    --textgrid-dir "${TEXTGRIDS}" -o "${COMBINED}"

${PYTHON} scripts/Textgrids2DatasetBatch.py -f "${COMBINED}" -o "${DATASET}" \
    -n "${SLURM_CPUS_PER_TASK}" --batch_size 500 --audio_batch_processes 8
echo "Finished at $(date)"
