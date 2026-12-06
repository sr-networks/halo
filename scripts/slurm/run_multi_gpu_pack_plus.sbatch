#!/bin/bash
#SBATCH --job-name=halo-pack-3gpu
#SBATCH --account=ehpc-aif-2026pg01-1878
#SBATCH --partition=common
#SBATCH --gres=gpu:3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=256G
#SBATCH --time=03:55:00
#SBATCH --output=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo/slurm_logs/%x_%j.out
#SBATCH --error=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo/slurm_logs/%x_%j.err

set -euo pipefail
BASE=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo
SB="$BASE/repo/scripts/slurm/run_hybrid_grpo_plus.sbatch"
LOGDIR="$BASE/slurm_logs"

echo "[$(date -u +%FT%TZ)] Starting 3-GPU packed Halo Hybrid GRPO job on $(hostname) (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
IFS=',' read -ra DEV_ARR <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
GPU0="${DEV_ARR[0]:-0}"
GPU1="${DEV_ARR[1]:-1}"
GPU2="${DEV_ARR[2]:-2}"
echo "Mapped worker GPUs: GPU0=$GPU0 GPU1=$GPU1 GPU2=$GPU2"

# GPU 0: Parallel off_policy + hybrid_k1 + hybrid_k2 + evals for 8B 6-epoch (lr=1e-4)
(
  export CUDA_VISIBLE_DEVICES="$GPU0"
  export CAMPAIGN_ID=attn-qwen3-8b-synth-4k-6ep
  export MODEL=Qwen/Qwen3-8B
  export EPOCHS=6
  export NUM_ROLLOUTS=8
  export PROBE_LIST=1:2
  export RUN_ARMS=off_policy:hybrid
  export MAX_NEW_TOKENS=4096
  export GEN_BATCH_SIZE=32
  export LR=1.0e-4
  export KL_BETA=0.0
  export LORA_SCOPE=attention
  export LOSS_TYPE=dr_grpo
  export MIN_SPREAD=0.04
  export EVAL_TASKS=30
  export EVAL_SAMPLES=2
  bash "$SB"
) > "$LOGDIR/pack_${SLURM_JOB_ID}_gpu0_8b6ep_hyb.out" 2> "$LOGDIR/pack_${SLURM_JOB_ID}_gpu0_8b6ep_hyb.err" &
PID0=$!

# GPU 1: Parallel off_policy + hybrid_k1 + hybrid_k2 + evals for 8B 4-epoch (lr=2e-4)
(
  export CUDA_VISIBLE_DEVICES="$GPU1"
  export CAMPAIGN_ID=attn-qwen3-8b-synth-4k-lr2e4
  export MODEL=Qwen/Qwen3-8B
  export EPOCHS=4
  export NUM_ROLLOUTS=8
  export PROBE_LIST=1:2
  export RUN_ARMS=off_policy:hybrid
  export MAX_NEW_TOKENS=4096
  export GEN_BATCH_SIZE=32
  export LR=2.0e-4
  export KL_BETA=0.0
  export LORA_SCOPE=attention
  export LOSS_TYPE=dr_grpo
  export MIN_SPREAD=0.04
  export EVAL_TASKS=30
  export EVAL_SAMPLES=2
  bash "$SB"
) > "$LOGDIR/pack_${SLURM_JOB_ID}_gpu1_8blr2_hyb.out" 2> "$LOGDIR/pack_${SLURM_JOB_ID}_gpu1_8blr2_hyb.err" &
PID1=$!

# GPU 2: Qwen/Qwen3-14B (3rd model scale: 4B / 8B / 14B)
(
  export CUDA_VISIBLE_DEVICES="$GPU2"
  export CAMPAIGN_ID=attn-qwen3-14b-synth-4k-4ep
  export MODEL=Qwen/Qwen3-14B
  export EPOCHS=4
  export NUM_ROLLOUTS=8
  export PROBE_LIST=2
  export RUN_ARMS=standard:off_policy:hybrid
  export MAX_NEW_TOKENS=4096
  export GEN_BATCH_SIZE=24
  export LR=8.0e-5
  export KL_BETA=0.0
  export LORA_SCOPE=attention
  export LOSS_TYPE=dr_grpo
  export MIN_SPREAD=0.04
  export EVAL_TASKS=30
  export EVAL_SAMPLES=2
  bash "$SB"
) > "$LOGDIR/pack_${SLURM_JOB_ID}_gpu2_14b.out" 2> "$LOGDIR/pack_${SLURM_JOB_ID}_gpu2_14b.err" &
PID2=$!

echo "[$(date -u +%FT%TZ)] Launched workers PID0=$PID0 PID1=$PID1 PID2=$PID2"
STATUS=0
wait "$PID0" || STATUS=1
wait "$PID1" || STATUS=1
wait "$PID2" || STATUS=1
echo "[$(date -u +%FT%TZ)] All 3 GPU workers finished (status=$STATUS)."
exit "$STATUS"
