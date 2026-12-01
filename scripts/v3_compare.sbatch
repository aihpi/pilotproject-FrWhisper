#!/bin/bash
# =============================================================================
# Title:   V3 stage 6: WER and CER of all model versions on one dataset
# Purpose: V3_A and V3_B name the selected checkpoints. Default: the complete held-out set:
#          sbatch --export=ALL,V3_A=<checkpoint>,V3_B=<checkpoint> scripts/v3_compare.sbatch
#          For 1 000 of the V2 test segments (variant B trained on a part of them), add:
#          DATASET=data/ESLOLangAgeDataSet_v3_A_test,N=1000,OUT=results/v3_comparison_v2test.csv
#          MODELS overrides the model list (NAME=PATH, separated by spaces). Runtime: 1-3 hours.
# Cluster: written for the HPI sc cluster (SLURM). Every line marked
#          "# ADJUST:" must be changed for a different SLURM cluster.
# Submit:  from the project root on a cluster login node ->  sbatch scripts/v3_compare.sbatch
# =============================================================================

#SBATCH --job-name=v3_compare                  # drives %x in the log names
#SBATCH --account=aisc                        # ADJUST: cluster account
#SBATCH --qos=aisc                            # ADJUST: QOS for the account
#SBATCH --partition=pot-hpi-aisc-batch        # ADJUST: batch partition
#SBATCH --constraint=ARCH:X86                 # ADJUST: node architecture feature
#SBATCH --nodes=1
#SBATCH --time=08:00:00                        # ADJUST: walltime <= partition ceiling
#SBATCH --gres=gpu:h100:1                       # ADJUST: gpu:<type>:<count> valid for the partition
#SBATCH --cpus-per-task=8                       # ADJUST: CPUs
#SBATCH --mem=128G                              # ADJUST: RAM (the audio of the evaluation set is held in memory)
#SBATCH --output=logs/%x_%j.out                 # %x=job-name, %j=job-id
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
echo "Node: $(hostname)  Job: ${SLURM_JOB_ID:-?}  GPUs: ${CUDA_VISIBLE_DEVICES:-none}  Start: $(date)"

# The environment is the uv-managed venv of the project; call it by its path.
PYTHON=".venv/bin/python"

mkdir -p results
DATASET="${DATASET:-data/ESLOLangAgeDataSet_v3_holdout}"
N="${N:-0}"
OUT="${OUT:-results/v3_comparison_holdout.csv}"
# V3_A and V3_B must name the selected checkpoints, for example
# V3_A=FrisperWhisper/largeV3-v3-A/checkpoint-2500
MODELS="${MODELS:-large-v3=openai/whisper-large-v3 v1=FrisperWhisper/ESLOLangAgeCombined v2=FrisperWhisper/largeV3-v2.2/checkpoint-2500 v3-A=${V3_A:?set V3_A} v3-B=${V3_B:?set V3_B}}"

MODEL_ARGS=()
for model in ${MODELS}; do MODEL_ARGS+=(--model "${model}"); done

${PYTHON} scripts/compare_models_quick.py --dataset "${DATASET}" --split test \
    --n "${N}" --seed 42 --batch-size 16 --out "${OUT}" "${MODEL_ARGS[@]}"
echo "Finished at $(date)"
