#!/bin/bash
#SBATCH --job-name=halo-hybv2-4g
#SBATCH --account=ehpc-aif-2026pg01-1878
#SBATCH --partition=common
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=03:55:00
#SBATCH --output=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo/slurm_logs/%x_%j.out
#SBATCH --error=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo/slurm_logs/%x_%j.err

set -euo pipefail
source "$HOME/.config/subsumption-plus/credentials.env"

BASE=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo
VENV="$BASE/venv_cu126"
export HF_HOME=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/plus_smoke/cache/huggingface
export PYTHONPATH="$BASE/repo"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT="${WANDB_PROJECT:-halo-hybrid-grpo}"

ARM_NAME="${ARM_NAME:-hybrid_v2_replay_k2}"
FRESH_K="${FRESH_K:-2}"
POOL_SIZE="${POOL_SIZE:-6}"
START_EP="${START_EP:-1}"
END_EP="${END_EP:-4}"
UNMASTERED_WEIGHT="${UNMASTERED_WEIGHT:-1.5}"
MASTERED_WEIGHT="${MASTERED_WEIGHT:-0.4}"
KL_REFRESH_THRESHOLD="${KL_REFRESH_THRESHOLD:-0.15}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-48}"

DATA_DIR="${DATA_DIR:-$BASE/data_synth_120}"
WORK_DIR="${WORK_DIR:-$BASE/runs/ablation-think-qwen3-8b-120t-off-vs-on}"
SHARED_EP0="${SHARED_EP0:-$BASE/modal_adapters/shared_ep0}"
SEED_EVAL="${SEED_EVAL:-$BASE/modal_adapters/seed_eval}"

cd "$BASE/repo"
echo "[$(date -u +%FT%TZ)] HybridV2 Arm=$ARM_NAME k=$FRESH_K ep=$START_EP..$END_EP kl_gate=$KL_REFRESH_THRESHOLD GPUs=${CUDA_VISIBLE_DEVICES:-unset} Host=$(hostname)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

"$VENV/bin/python" -u scripts/training/grpo/run_hybrid_v2_replay.py \
  --arm-name "$ARM_NAME" \
  --fresh-k "$FRESH_K" \
  --pool-size "$POOL_SIZE" \
  --unmastered-weight "$UNMASTERED_WEIGHT" \
  --mastered-weight "$MASTERED_WEIGHT" \
  --kl-refresh-threshold "$KL_REFRESH_THRESHOLD" \
  --start-epoch "$START_EP" \
  --end-epoch "$END_EP" \
  --gen-batch-size "$GEN_BATCH_SIZE" \
  --data-dir "$DATA_DIR" \
  --work-dir "$WORK_DIR" \
  --shared-epoch0-dir "$SHARED_EP0" \
  --seed-eval-dir "$SEED_EVAL"
