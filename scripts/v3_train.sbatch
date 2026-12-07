#!/bin/bash
# =============================================================================
# Title:   V3 stage 5: fine-tune Whisper Large V3 on one split variant
# Purpose: data/ESLOLangAgeLogMelSpec_v3.2_<VARIANT> -> FrisperWhisper/largeV3-v3.2-<VARIANT>.
#          VARIANT is A (default) or B:  sbatch --export=ALL,VARIANT=B --job-name=v3_train_b scripts/v3_train.sbatch
#          V2.2 hyperparameters; early stopping and best checkpoint on the evaluation
#          loss; every evaluated checkpoint is kept. Patience 12 with one evaluation every
#          500 steps: the run cannot stop before step 6500 (V3.1 used patience 3). Runtime: about 1-2 days.
#          2 GPUs x accumulation 32 = 64 segments per step. With another GPU count,
#          change --gres, --num_gpus and GRAD_ACCUM together. On 4 H100 the job failed
#          twice at step 0 (NCCL Error 1 in DataParallel, December 2026); 2 H100 work.
#          The job can be requeued at any time: it resumes from the latest checkpoint.
# Cluster: written for the HPI sc cluster (SLURM). Every line marked
#          "# ADJUST:" must be changed for a different SLURM cluster.
# Submit:  from the project root on a cluster login node ->  sbatch scripts/v3_train.sbatch
# =============================================================================

#SBATCH --job-name=v3_train                    # drives %x in the log names
#SBATCH --account=aisc                        # ADJUST: cluster account
#SBATCH --qos=aisc                            # ADJUST: QOS for the account
#SBATCH --partition=pot-hpi-aisc-batch        # ADJUST: batch partition
#SBATCH --constraint=ARCH:X86                 # ADJUST: node architecture feature
#SBATCH --nodes=1
#SBATCH --exclude=gx13v1                       # ADJUST: node kept out of the V2 runs too (4 H100, shared with other jobs)
#SBATCH --requeue                              # a preempted job goes back to the queue and resumes
#SBATCH --time=96:00:00                        # ADJUST: walltime <= partition ceiling
#SBATCH --gres=gpu:h100:2                       # ADJUST: gpu:<type>:<count> valid for the partition
#SBATCH --cpus-per-task=24                      # ADJUST: CPUs (20 data loader workers)
#SBATCH --mem=400G                              # ADJUST: RAM
#SBATCH --output=logs/%x_%j.out                 # %x=job-name, %j=job-id
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
echo "Node: $(hostname)  Job: ${SLURM_JOB_ID:-?}  GPUs: ${CUDA_VISIBLE_DEVICES:-none}  Start: $(date)"

# The environment is the uv-managed venv of the project; call it by its path.
PYTHON=".venv/bin/python"

VARIANT="${VARIANT:-A}"
DATASET_PATH="${DATASET_PATH:-data/ESLOLangAgeLogMelSpec_v3.2_${VARIANT}}"
OUTPUT_DIR="${OUTPUT_DIR:-FrisperWhisper/largeV3-v3.2-${VARIANT}}"

TRAIN_ARGS=(
    --dataset_path "${DATASET_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --model_size large-v3
    --num_gpus 2
    --dataloader_num_workers 20
    --per_device_train_batch_size 1
    --gradient_accumulation_steps "${GRAD_ACCUM:-32}"
    --learning_rate 1.5e-5
    --max_steps "${MAX_STEPS:-10000}"
    --warmup_steps 1000
    --save_steps "${EVAL_STEPS:-500}"
    --eval_steps "${EVAL_STEPS:-500}"
    --logging_steps 50
    --max_grad_norm 0.5
    --weight_decay 0.05
    --lr_scheduler_type linear
    --metric_for_best_model loss
    --early_stopping_patience "${EARLY_STOPPING_PATIENCE:-12}"
    --early_stopping_threshold 0.0
    --save_total_limit 0
    --bf16
    --report_to tensorboard
)
# After a requeue the output folder holds checkpoints: continue from the latest one.
if compgen -G "${OUTPUT_DIR}/checkpoint-*" > /dev/null; then
    TRAIN_ARGS+=(--resume_from_checkpoint True)
fi

${PYTHON} scripts/finetune_whisper_from_LogMEL.py "${TRAIN_ARGS[@]}"
echo "Finished at $(date)"
