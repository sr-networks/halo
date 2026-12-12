#!/bin/bash
#SBATCH --job-name=halo-std2x2-4g
# Pass --account=<SLURM_ACCOUNT> on the sbatch CLI.
#SBATCH --partition=common
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=03:55:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -euo pipefail
ENV_FILE="${HALO_ENV_FILE:-.env}"
if [ -f "$ENV_FILE" ]; then
  source "$ENV_FILE"
fi

BASE="${HALO_SLURM_BASE:-$PWD}"
VENV="$BASE/venv_cu126"
export HF_HOME="${HF_HOME:-$BASE/cache/huggingface}"
export PYTHONPATH="$BASE/repo"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT="${WANDB_PROJECT:-halo-hybrid-grpo}"

TASK="${TASK:-std_2x2_ep5_to_8}"
ARM_NAME="${ARM_NAME:-std_2x2_iterative}"
DATA_DIR="${DATA_DIR:-$BASE/data_synth_120}"
WORK_DIR="${WORK_DIR:-$BASE/runs/ablation-think-qwen3-8b-120t-off-vs-on}"
ADAPTERS_DIR="${ADAPTERS_DIR:-$BASE/modal_adapters}"
WANDB_RUN_ID="${WANDB_RUN_ID-c283dfde5b6f}"
ROUNDS="${ROUNDS:-5}"
PHASE="${PHASE:-all}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-48}"
LEARNING_RATE="${LEARNING_RATE:-6.0e-5}"
KL_BETA="${KL_BETA:-0.005}"
PG_FORMULATION="${PG_FORMULATION:-reinforce}"
PPO_CLIP_LOW="${PPO_CLIP_LOW:-0.2}"
PPO_CLIP_HIGH="${PPO_CLIP_HIGH:-0.28}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

cd "$BASE/repo"
echo "[$(date -u +%FT%TZ)] Task=$TASK Arm=$ARM_NAME Rounds=$ROUNDS Phase=$PHASE Batch=$GEN_BATCH_SIZE lr=$LEARNING_RATE kl=$KL_BETA pg=$PG_FORMULATION clip=$PPO_CLIP_LOW/$PPO_CLIP_HIGH GPUs=${CUDA_VISIBLE_DEVICES:-unset} Host=$(hostname)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

# shellcheck disable=SC2086
"$VENV/bin/python" -u scripts/training/grpo/run_std_2x2_ext.py \
  --task "$TASK" \
  --arm-name "$ARM_NAME" \
  --data-dir "$DATA_DIR" \
  --work-dir "$WORK_DIR" \
  --adapters-dir "$ADAPTERS_DIR" \
  --wandb-run-id "$WANDB_RUN_ID" \
  --rounds "$ROUNDS" \
  --phase "$PHASE" \
  --gen-batch-size "$GEN_BATCH_SIZE" \
  --learning-rate "$LEARNING_RATE" \
  --kl-beta "$KL_BETA" \
  --policy-gradient-formulation "$PG_FORMULATION" \
  --ppo-clip-low "$PPO_CLIP_LOW" \
  --ppo-clip-high "$PPO_CLIP_HIGH" \
  $EXTRA_FLAGS
