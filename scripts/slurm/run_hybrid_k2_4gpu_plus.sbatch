#!/bin/bash
#SBATCH --job-name=halo-hybk2-4g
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

ARM_NAME="${ARM_NAME:-hybrid_k2}"
PROBE_K="${PROBE_K:-2}"
START_EP="${START_EP:-1}"
END_EP="${END_EP:-4}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-48}"
LEARNING_RATE="${LEARNING_RATE:-6.0e-5}"
KL_BETA="${KL_BETA:-0.005}"
MIN_LOG_PROB="${MIN_LOG_PROB:--3.0}"
PG_FORMULATION="${PG_FORMULATION:-reinforce}"
PPO_CLIP_LOW="${PPO_CLIP_LOW:-0.2}"
PPO_CLIP_HIGH="${PPO_CLIP_HIGH:-0.28}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

DATA_DIR="${DATA_DIR:-$BASE/data_synth_120}"
WORK_DIR="${WORK_DIR:-$BASE/runs/ablation-think-qwen3-8b-120t-off-vs-on}"
SHARED_EP0="${SHARED_EP0:-$BASE/modal_adapters/shared_ep0}"
SEED_EVAL="${SEED_EVAL:-$BASE/modal_adapters/seed_eval}"

cd "$BASE/repo"
echo "[$(date -u +%FT%TZ)] Hybrid k=$PROBE_K Arm=$ARM_NAME ep=$START_EP..$END_EP lr=$LEARNING_RATE kl=$KL_BETA mlp=$MIN_LOG_PROB pg=$PG_FORMULATION clip=$PPO_CLIP_LOW/$PPO_CLIP_HIGH GPUs=${CUDA_VISIBLE_DEVICES:-unset} Host=$(hostname)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

# shellcheck disable=SC2086
"$VENV/bin/python" -u scripts/training/grpo/run_hybrid_ep1_to_8.py \
  --arm-name "$ARM_NAME" \
  --probe-rollouts "$PROBE_K" \
  --start-epoch "$START_EP" \
  --end-epoch "$END_EP" \
  --gen-batch-size "$GEN_BATCH_SIZE" \
  --learning-rate "$LEARNING_RATE" \
  --kl-beta "$KL_BETA" \
  --min-log-prob "$MIN_LOG_PROB" \
  --policy-gradient-formulation "$PG_FORMULATION" \
  --ppo-clip-low "$PPO_CLIP_LOW" \
  --ppo-clip-high "$PPO_CLIP_HIGH" \
  --data-dir "$DATA_DIR" \
  --work-dir "$WORK_DIR" \
  --shared-epoch0-dir "$SHARED_EP0" \
  --seed-eval-dir "$SEED_EVAL" \
  $EXTRA_FLAGS
