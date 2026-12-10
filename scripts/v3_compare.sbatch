#!/bin/bash
# =============================================================================
# Title:   V3 stage 6: WER of all model versions on one dataset
# Purpose: Default: the complete held-out set, with the V3 checkpoint of the lowest
#          evaluation loss (V3 overrides the checkpoint). No token sequence is written
#          more than MAX_REPEATS times in a row (default 8; 0 = no limit).
#          For 1 000 of the validation segments:
#          sbatch --export=ALL,DATASET=data/ESLOLangAgeDataSet_v3_validation,N=1000,OUT=results/v3_comparison_validation.csv scripts/v3_compare.sbatch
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

best_checkpoint() {  # run folder -> the best checkpoint that the trainer recorded
    ${PYTHON} - "$1" <<'PY'
import glob, json, os, re, sys
checkpoints = sorted(glob.glob(sys.argv[1] + "/checkpoint-*"),
                     key=lambda p: int(re.search(r"(\d+)$", p).group(1)))
best = json.load(open(checkpoints[-1] + "/trainer_state.json"))["best_model_checkpoint"]
# Only the folder name: the recorded path is wrong after the run folder was renamed.
print(os.path.join(sys.argv[1], os.path.basename(best)))
PY
}
# Without MODELS and V3 the best checkpoint (lowest evaluation loss) of the run is taken.
if [ -z "${MODELS:-}" ]; then
    V3="${V3:-$(best_checkpoint FrisperWhisper/largeV3-v3)}"
    echo "V3: ${V3}"
    MODELS="large-v3=openai/whisper-large-v3 v1=FrisperWhisper/ESLOLangAgeCombined v2=FrisperWhisper/largeV3-v2.2/checkpoint-2500 v3=${V3}"
fi

MODEL_ARGS=()
for model in ${MODELS}; do MODEL_ARGS+=(--model "${model}"); done

${PYTHON} scripts/compare_models_quick.py --dataset "${DATASET}" --split test \
    --n "${N}" --seed 42 --batch-size 16 --max-repeats "${MAX_REPEATS:-8}" \
    --out "${OUT}" "${MODEL_ARGS[@]}"
echo "Finished at $(date)"
