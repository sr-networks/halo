# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-8B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `openrouter`
- Team lead: @sr-networks
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built a rubric-adaptive hybrid on/off-policy GRPO workflow on top of Halo's `OfflineGRPOTrainer` in `halo/rewards/rubric_adaptive.py` and `scripts/training/grpo/hybrid_rubric.py`, along with multi-GPU sharded rollout generation (`scripts/training/grpo/sharded_rollouts.py`), held-out rubric evaluation (`scripts/eval/eval_heldout_rubric.py`), paired statistical analysis (`scripts/eval/analyze_campaign_n120.py`), and Modal/Slurm runners. Rather than regenerating full rollout pools every epoch, the workflow compares standard on-policy GRPO, off-policy GRPO, iterative multi-pass GRPO (`std_2x2_iterative`), and rubric-adaptive hybrid GRPO (`k=1` probe rollouts per epoch to prune mastered checklist items and re-score initial rollouts).

## Result

Measured on `Qwen/Qwen3-8B` (thinking mode) trained with Halo `OfflineGRPOTrainer` (LoRA `r=32`, `alpha=64`, `lr=6e-5`, `kl_beta=0.005`, `advantage_method=z_norm`, `loss_type=dr_grpo`, `reinforce`, seed `42`) on 120 German legal rubric tasks (`n=6` rollouts), graded with `meta/muse-spark-1.3-contributor`.

Primary held-out evaluation on 40 disjoint cases × 3 samples (`N=120`):
- Base `Qwen/Qwen3-8B`: `0.1556`
- Standard GRPO ep4: `0.2170`
- Off-Policy GRPO ep4: `0.2300`

Trajectory checkpoints on 30 held-out cases × 2 samples (`N=60`, ep1–ep6):
- Hybrid `k=1`: `0.2020`, `0.2427`, `0.2240`, `0.2328`, `0.2206`, `0.1967`
- Hybrid `k=1` keep-pitfalls: `0.2177`, `0.2449`, `0.2189`, `0.2150`, `0.2066`, `0.2208`
- `std_2x2_iterative`: ep5 `0.2205`, ep6 `0.2421`

## How to reproduce

Single-epoch Halo offline GRPO step (`run.command`):
```bash
python scripts/training/grpo/offline.py examples/grpo/offline/qwen3/offline-grpo-qwen3-8b-legal-hybrid.yaml \
  --output_dir=/tmp/halo_qwen3_8b_grpo_out --report_to=none
```

Multi-epoch training (`finetune.command`) and held-out evaluation (`finetune.eval_command`):
```bash
python scripts/training/grpo/hybrid_rubric.py --mode off_policy --model Qwen/Qwen3-8B \
  --tasks-jsonl <train_tasks.jsonl> --output-dir /tmp/halo_qwen3_8b_grpo \
  --epochs 5 --num-rollouts 6 --learning-rate 6e-5 --kl-beta 0.005 \
  --advantage-method z_norm --loss-type dr_grpo --policy-gradient-formulation reinforce \
  --enable-thinking --seed 42 --report-to none

python scripts/eval/eval_heldout_rubric.py --model Qwen/Qwen3-8B \
  --tasks-jsonl <eval_tasks.jsonl> --out-dir /tmp/halo_eval_out \
  --label eval --samples 3 --enable-thinking --seed 42
```

## What it builds on

Halo (`whitecircle/halo`) and `Qwen/Qwen3-8B`, plus German legal rubric tasks graded via `meta/muse-spark-1.3-contributor`.

## Limits

Pure off-policy GRPO degrades in late epochs as KL diverges from the frozen initial rollout pool. The `N=60` trajectory checkpoints (`ep1`–`ep6`) await final `N=120` evaluation (`40x3`). Public HuggingFace checkpoint/dataset repositories, the public writeup, and the X post remain to be published before setting `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @sr-networks, 2026-12-03.
