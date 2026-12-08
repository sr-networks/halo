#!/bin/bash
#SBATCH --job-name=halo-hybrid-ext
#SBATCH --account=ehpc-aif-2026pg01-1878
#SBATCH --partition=common
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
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

ARM_NAME="${ARM_NAME:-hybrid_k1}"
PROBE_K="${PROBE_K:-1}"
KEEP_PITFALLS="${KEEP_PITFALLS:-0}"
START_EP="${START_EP:-1}"
END_EP="${END_EP:-3}"

EXTRA=()
if [ "$KEEP_PITFALLS" = "1" ]; then
  EXTRA+=(--never-prune-pitfalls)
fi

cd "$BASE/repo"
echo "[$(date -u +%FT%TZ)] Arm=$ARM_NAME k=$PROBE_K keep_pitfalls=$KEEP_PITFALLS eps=${START_EP}..${END_EP} Host=$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

"$VENV/bin/python" -u scripts/training/grpo/run_hybrid_ep1_to_8.py \
  --arm-name "$ARM_NAME" \
  --probe-rollouts "$PROBE_K" \
  --start-epoch "$START_EP" \
  --end-epoch "$END_EP" \
  --data-dir "$BASE/data_synth_120" \
  --work-dir "$BASE/runs/ablation-think-qwen3-8b-120t-off-vs-on" \
  --shared-epoch0-dir "$BASE/modal_adapters/shared_ep0" \
  --seed-eval-dir "$BASE/modal_adapters/seed_eval" \
  "${EXTRA[@]}"
