#!/bin/bash
# ==============================================================================
# v2 pipeline — STAGE 1 (CPU): corrected combined dir -> dataset -> publication
# Rebuilds the dataset from the re-resampled ESLO audio (data/ESLO16kHz_v2),
# writing only to *_v2 locations; the original pipeline is left untouched.
# Prereq: scripts/resample_from_source.py has produced data/ESLO16kHz_v2/.
# ==============================================================================
#SBATCH --job-name=v2_build_dataset
#SBATCH --account=aisc
#SBATCH --partition=aisc-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=120
#SBATCH --mem=768G
#SBATCH --time=24:00:00
#SBATCH --constraint=ARCH:X86
#SBATCH --output=logs/v2_pipeline/v2_build_dataset_%j.out
#SBATCH --error=logs/v2_pipeline/v2_build_dataset_%j.err

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs/v2_pipeline
echo "Job ${SLURM_JOB_ID} on $(hostname); dir=$(pwd); start $(date)"

PYTHON=".venv/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# FFmpeg-7 shared libs for the datasets Audio feature (publication step)
export LD_LIBRARY_PATH=/sc/home/hanno.mueller/.local/share/enroot/mfa/env/lib:${LD_LIBRARY_PATH}

SOURCE_ESLO="${SOURCE_ESLO:-data/ESLO}"
ESLO_V2="${ESLO_V2:-data/ESLO16kHz_v2}"
COMBINED_V2="${COMBINED_V2:-data/ESLOLangAgeCombined16kHz_v2}"
DATASET_V2="${DATASET_V2:-data/ESLOLangAgeDataSet_v2}"
PUB_OUT="${PUB_OUT:-publication/FrWhisper-subset}"
NPROC="${NPROC:-120}"
RESAMPLE_PROCS="${RESAMPLE_PROCS:-16}"

echo "== Step 0/4: re-resample ESLO originals -> ${ESLO_V2} (stereo->mono, true SR->16k) =="
${PYTHON} scripts/resample_from_source.py \
    -i "${SOURCE_ESLO}" -o "${ESLO_V2}" -p "${RESAMPLE_PROCS}" || exit 1

echo "== Step 1/4: build corrected combined dir =="
${PYTHON} scripts/build_combined_dir.py \
    --reference data/ESLOLangAgeCombined16kHz \
    --eslo-wav-dir "${ESLO_V2}" \
    -o "${COMBINED_V2}" || exit 1

echo "== Step 2/4: build dataset from corrected combined dir =="
${PYTHON} scripts/Textgrids2DatasetBatch.py \
    -f "${COMBINED_V2}" \
    -o "${DATASET_V2}" \
    -n "${NPROC}" --batch_size 500 --audio_batch_processes 8 || exit 1

echo "== Step 3/4: rebuild publication subset from corrected dataset =="
${PYTHON} scripts/make_publication_subset.py \
    -i "${DATASET_V2}" \
    -o "${PUB_OUT}" || exit 1

echo "Stage 1 completed at $(date)"
