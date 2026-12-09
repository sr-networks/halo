#!/bin/bash
#SBATCH --job-name=halo-hyb-68-4g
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
LOGDIR="$BASE/slurm_logs"
export HF_HOME=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/plus_smoke/cache/huggingface
export PYTHONPATH="$BASE/repo"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT="${WANDB_PROJECT:-halo-hybrid-grpo}"

DATA_DIR="${DATA_DIR:-$BASE/data_synth_120}"
WORK_DIR="${WORK_DIR:-$BASE/runs/ablation-think-qwen3-8b-120t-off-vs-on}"
SHARED_EP0="${SHARED_EP0:-$BASE/modal_adapters/shared_ep0}"
SEED_EVAL="${SEED_EVAL:-$BASE/modal_adapters/seed_eval}"
START_EP="${START_EP:-6}"
END_EP="${END_EP:-8}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-48}"

cd "$BASE/repo"
echo "[$(date -u +%FT%TZ)] Packed 4-GPU hybrid ep${START_EP}..${END_EP} (GPUs=${CUDA_VISIBLE_DEVICES:-unset}) Host=$(hostname)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

IFS=',' read -ra DEV_ARR <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
GPU0="${DEV_ARR[0]:-0}"
GPU1="${DEV_ARR[1]:-1}"
GPU2="${DEV_ARR[2]:-2}"
GPU3="${DEV_ARR[3]:-3}"
echo "Mapped hybrid workers: hybrid_k1=($GPU0,$GPU1) hybrid_k1_keep_pitfalls=($GPU2,$GPU3)"

(
  export CUDA_VISIBLE_DEVICES="${GPU0},${GPU1}"
  "$VENV/bin/python" -u scripts/training/grpo/run_hybrid_ep1_to_8.py \
    --arm-name hybrid_k1 \
    --probe-rollouts 1 \
    --start-epoch "$START_EP" \
    --end-epoch "$END_EP" \
    --gen-batch-size "$GEN_BATCH_SIZE" \
    --data-dir "$DATA_DIR" \
    --work-dir "$WORK_DIR" \
    --shared-epoch0-dir "$SHARED_EP0" \
    --seed-eval-dir "$SEED_EVAL"
) > "$LOGDIR/hybpack_${SLURM_JOB_ID}_k1.out" 2> "$LOGDIR/hybpack_${SLURM_JOB_ID}_k1.err" &
PID0=$!

(
  export CUDA_VISIBLE_DEVICES="${GPU2},${GPU3}"
  "$VENV/bin/python" -u scripts/training/grpo/run_hybrid_ep1_to_8.py \
    --arm-name hybrid_k1_keep_pitfalls \
    --probe-rollouts 1 \
    --never-prune-pitfalls \
    --start-epoch "$START_EP" \
    --end-epoch "$END_EP" \
    --gen-batch-size "$GEN_BATCH_SIZE" \
    --data-dir "$DATA_DIR" \
    --work-dir "$WORK_DIR" \
    --shared-epoch0-dir "$SHARED_EP0" \
    --seed-eval-dir "$SEED_EVAL"
) > "$LOGDIR/hybpack_${SLURM_JOB_ID}_kp.out" 2> "$LOGDIR/hybpack_${SLURM_JOB_ID}_kp.err" &
PID1=$!

echo "[$(date -u +%FT%TZ)] Launched hybrid_k1 PID=$PID0 and hybrid_k1_keep_pitfalls PID=$PID1"
STATUS=0
wait "$PID0" || STATUS=1
wait "$PID1" || STATUS=1
echo "[$(date -u +%FT%TZ)] Packed 4-GPU hybrid job finished (status=$STATUS)."
exit "$STATUS"
