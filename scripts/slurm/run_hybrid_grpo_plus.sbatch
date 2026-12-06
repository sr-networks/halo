#!/bin/bash
#SBATCH --job-name=halo-hybrid-grpo
#SBATCH --account=ehpc-aif-2026pg01-1878
#SBATCH --partition=common
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:45:00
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

CAMPAIGN_ID="${CAMPAIGN_ID:-qwen3-8b-synth-6ep}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
DATA_DIR="${DATA_DIR:-$BASE/data_synth}"
EPOCHS="${EPOCHS:-4}"
NUM_ROLLOUTS="${NUM_ROLLOUTS:-8}"
PROBE_LIST="${PROBE_LIST:-2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1536}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-32}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-1.0e-4}"
KL_BETA="${KL_BETA:-0.0}"
LORA_SCOPE="${LORA_SCOPE:-attention}"
ADV_METHOD="${ADV_METHOD:-z_norm}"
LOSS_TYPE="${LOSS_TYPE:-dr_grpo}"
PG_FORM="${PG_FORM:-prob_weighted}"
MIN_SPREAD="${MIN_SPREAD:-0.04}"
ENABLE_THINKING="${ENABLE_THINKING:-0}"
EVAL_TASKS="${EVAL_TASKS:-30}"
EVAL_SAMPLES="${EVAL_SAMPLES:-2}"
SEED="${SEED:-42}"
RUN_ARMS="${RUN_ARMS:-standard:off_policy:hybrid}"

CAMPAIGN_DIR="$BASE/runs/$CAMPAIGN_ID"
SHARED_EP0="$CAMPAIGN_DIR/shared_epoch0"
EVAL_DIR="$CAMPAIGN_DIR/heldout_eval"
mkdir -p "$CAMPAIGN_DIR" "$EVAL_DIR"

cd "$BASE/repo"
echo "[$(date -u +%FT%TZ)] Campaign=$CAMPAIGN_ID Model=$MODEL Host=$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

if ! "$VENV/bin/python" -c "from fla import backends" 2>/dev/null; then
  flock "$BASE/venv_cu126.lock" bash -c "
    if ! '$VENV/bin/python' -c 'from fla import backends' 2>/dev/null; then
      export PATH=\"\$HOME/.local/bin:\$PATH\"
      export UV_CACHE_DIR='/tmp/uv_cache_${SLURM_JOB_ID}'
      uv pip install --python '$VENV/bin/python' --no-deps 'fla-core>=0.6.0,<0.7.0' 'flash-linear-attention>=0.6.0,<0.7.0' einops
      rm -rf \"\$UV_CACHE_DIR\"
    fi
  "
fi

"$VENV/bin/python" -c "import torch, halo; from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer; assert torch.cuda.is_available(); print('Halo OK on', torch.cuda.get_device_name(0))"
"$VENV/bin/pytest" -q tests/cpu/rewards/test_rubric_adaptive.py tests/cpu/conventions/test_import_layering.py

run_arm() {
  local mode="$1"
  local arm_name="$2"
  local probe_k="$3"
  local arm_dir="$CAMPAIGN_DIR/$arm_name"
  local extra_flags=()
  if [ "$ENABLE_THINKING" = "1" ]; then
    extra_flags+=(--enable-thinking)
  fi
  echo "[$(date -u +%FT%TZ)] === Running arm=$arm_name (mode=$mode, probe_k=$probe_k, lora=$LORA_SCOPE, loss=$LOSS_TYPE) ==="
  "$VENV/bin/python" -u scripts/training/grpo/hybrid_rubric.py \
    --mode "$mode" \
    --model "$MODEL" \
    --tasks-jsonl "$DATA_DIR/zjs_train_tasks.jsonl" \
    --output-dir "$arm_dir" \
    --shared-epoch0-dir "$SHARED_EP0" \
    --epochs "$EPOCHS" \
    --num-rollouts "$NUM_ROLLOUTS" \
    --probe-rollouts "$probe_k" \
    --min-active-rubric-items 0 \
    --holistic-weight 0.0 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --max-completion-length "$((MAX_NEW_TOKENS + 64))" \
    --gen-batch-size "$GEN_BATCH_SIZE" \
    --cuda-graph-rollouts \
    --per-device-batch-size "$PER_DEVICE_BATCH" \
    --grad-accum-steps "$GRAD_ACCUM" \
    --learning-rate "$LR" \
    --kl-beta "$KL_BETA" \
    --lora-target-scope "$LORA_SCOPE" \
    --advantage-method "$ADV_METHOD" \
    --loss-type "$LOSS_TYPE" \
    --policy-gradient-formulation "$PG_FORM" \
    --min-group-spread "$MIN_SPREAD" \
    --judge-concurrency 12 \
    --seed "$SEED" \
    --run-name "${CAMPAIGN_ID}-${arm_name}" \
    "${extra_flags[@]}"
}

eval_ckpt() {
  local label="$1"
  local adapter="$2"
  local samples="$3"
  local out_summary="$EVAL_DIR/heldout_${label}_summary.json"
  if [ -f "$out_summary" ]; then
    echo "[$(date -u +%FT%TZ)] Eval already complete: $label"
    return
  fi
  echo "[$(date -u +%FT%TZ)] === Evaluating $label (samples=$samples, adapter=${adapter:-base}) ==="
  local extra=()
  if [ -n "$adapter" ]; then
    extra+=(--adapter "$adapter")
  fi
  if [ "$ENABLE_THINKING" = "1" ]; then
    extra+=(--enable-thinking)
  fi
  "$VENV/bin/python" -u scripts/eval/eval_heldout_rubric.py \
    --model "$MODEL" \
    --tasks-jsonl "$DATA_DIR/zjs_heldout_eval.jsonl" \
    --out-dir "$EVAL_DIR" \
    --label "$label" \
    --max-tasks "$EVAL_TASKS" \
    --samples "$samples" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --batch-size "$GEN_BATCH_SIZE" \
    --cuda-graph-rollouts \
    --holistic-weight 0.0 \
    --judge-concurrency 12 \
    --seed "$SEED" \
    "${extra[@]}"
}

# Baseline held-out eval first (gives immediate visibility into model baseline!).
eval_ckpt "base" "" "$EVAL_SAMPLES"

IFS=':' read -ra ARMS <<< "$RUN_ARMS"
for arm in "${ARMS[@]}"; do
  if [ "$arm" = "hybrid" ]; then
    IFS=':' read -ra PROBES <<< "$PROBE_LIST"
    for k in "${PROBES[@]}"; do
      if [ "${#PROBES[@]}" -eq 1 ]; then
        run_arm "hybrid" "hybrid" "$k"
      else
        run_arm "hybrid" "hybrid_k${k}" "$k"
      fi
    done
  else
    run_arm "$arm" "$arm" 2
  fi
done

# Evaluate shared epoch 0 + intermediate + final checkpoints across all arms.
if [ -d "$SHARED_EP0/adapter" ]; then
  eval_ckpt "shared_ep0" "$SHARED_EP0/adapter" 1
fi

for arm_dir in "$CAMPAIGN_DIR"/standard "$CAMPAIGN_DIR"/off_policy "$CAMPAIGN_DIR"/hybrid "$CAMPAIGN_DIR"/hybrid_k*; do
  [ -d "$arm_dir" ] || continue
  arm_name="$(basename "$arm_dir")"
  last_ep=$((EPOCHS - 1))
  for ep in $(seq 1 $((last_ep - 1))); do
    if [ -d "$arm_dir/epoch_${ep}/adapter" ]; then
      eval_ckpt "${arm_name}_ep${ep}" "$arm_dir/epoch_${ep}/adapter" 1
    fi
  done
  if [ -d "$arm_dir/epoch_${last_ep}/adapter" ]; then
    eval_ckpt "$arm_name" "$arm_dir/epoch_${last_ep}/adapter" "$EVAL_SAMPLES"
  fi
done

# Assemble unified campaign_report.json
"$VENV/bin/python" - << PY
import json
from pathlib import Path

campaign_dir = Path("$CAMPAIGN_DIR")
eval_dir = Path("$EVAL_DIR")
arms = {}
for p in sorted(campaign_dir.glob("*/run_summary.json")):
    arms[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
evals = {}
for p in sorted(eval_dir.glob("heldout_*_summary.json")):
    label = p.name.removeprefix("heldout_").removesuffix("_summary.json")
    evals[label] = json.loads(p.read_text(encoding="utf-8"))
report = {
    "campaign_id": "$CAMPAIGN_ID",
    "model": "$MODEL",
    "epochs": int("$EPOCHS"),
    "num_rollouts": int("$NUM_ROLLOUTS"),
    "learning_rate": float("$LR"),
    "kl_beta": float("$KL_BETA"),
    "advantage_method": "$ADV_METHOD",
    "loss_type": "$LOSS_TYPE",
    "policy_gradient_formulation": "$PG_FORM",
    "holistic_weight": 0.0,
    "min_active_rubric_items": 0,
    "arms": arms,
    "heldout_eval": evals,
}
(campaign_dir / "campaign_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print("=== FINAL CAMPAIGN SUMMARY ===")
for label, ev in evals.items():
    arm = arms.get(label, {})
    print(f"{label:16s} | rubric={ev['mean_rubric_reward']:.4f} median={ev['median_rubric_reward']:.4f} items_frac={ev['mean_items_frac']:.4f} pit={ev['mean_pitfalls_hit']:.3f} | rollouts={arm.get('total_rollouts_generated', 0)} judge_cost=\${arm.get('total_judge_cost_usd', 0.0):.3f}")
PY

echo "[$(date -u +%FT%TZ)] Campaign $CAMPAIGN_ID complete."
