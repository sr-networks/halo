# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-1.7B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `openrouter`
- Team lead: @sr-networks
- Branch of the public fork that holds the final code: `work`

## What changed and why

We added a rubric-adaptive hybrid on/off-policy GRPO variant on top of Halo's `OfflineGRPOTrainer` in `halo/rewards/rubric_adaptive.py` and `scripts/training/grpo/hybrid_rubric.py`, together with a Halo Modal runner (`scripts/modal/run_hybrid_grpo_modal.py`) and a held-out task-specific rubric evaluator (`scripts/eval/eval_heldout_rubric.py`). Instead of regenerating `n` on-policy rollouts every epoch, the hybrid method generates `n` rollouts once from the initial policy, runs only `k` (`k=2`) probe rollouts per epoch, asks a judge LLM (`meta/muse-spark-1.3-contributor`) to prune rubric items already addressed by the probes, and re-scores the initial rollouts on the updated rubric so training focuses on uncorrected errors.

## Result

Measured on 1x Modal H100 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `Qwen/Qwen3-1.7B` warm-started with Halo SFT on 238 disjoint ZJS cases, then trained for 4 epochs of Halo `OfflineGRPOTrainer` (LoRA `r=32`, `lr=5e-5`, `kl_beta=0.02`, seed `42`) on 24 domain-balanced ZJS cases (`n=8`, `probe_k=2`). Evaluated on 30 disjoint held-out lockbox ZJS cases × 2 samples (`N=60`) using each case's task-specific Muse checklist (70% weighted checklist + 30% holistic score):

- Base SFT (`pi_0`, 0 rollouts): combined `0.0085` (checklist `0.0039`, holistic `1.92/100`)
- Standard GRPO ep3 (`768` rollouts, `$0.531` judge): combined `0.0112` (checklist `0.0025`, holistic `3.22/100`)
- Off-Policy GRPO ep3 (`192` rollouts, `-75%`, `$0.133` judge): combined `0.0107` (checklist `0.0033`, holistic `2.80/100`)
- Hybrid Rubric GRPO ep2 peak (`288` rollouts): combined `0.0111` (checklist `0.0039`, holistic `2.80/100`)
- Hybrid Rubric GRPO ep3 (`336` rollouts, `-56%`, `$0.557` judge): combined `0.0088` (checklist `0.0022`, holistic `2.40/100`)

## How to reproduce

```bash
python scripts/training/grpo/hybrid_rubric.py --mode hybrid --model Qwen/Qwen3-1.7B \
  --tasks-jsonl /mnt/halo/data/zjs_train_tasks.jsonl --output-dir /tmp/halo_hybrid_out \
  --epochs 4 --num-rollouts 8 --probe-rollouts 2 --learning-rate 5e-5 --kl-beta 0.02 --report-to none
```

Runs on 1x H100 (~177 min for the full 3-arm campaign + 11-checkpoint held-out evaluation suite on Modal via `scripts/modal/run_hybrid_grpo_modal.py`).

## What it builds on

Nothing beyond Halo (`whitecircle/halo`) and the team's ZJS Muse rubrics and checklists.

## Limits

`Qwen/Qwen3-1.7B` sits near the capacity floor on closed-book German 1st Staatsexamen law (strict checklist `~0.003`, holistic `1.9–3.2/100`), so substantive `Essential`/`Important` items were rarely mastered during 4 epochs and only 14 `Pitfall` items were pruned across 24 cases (`15.08 -> 14.50` active items). Re-scoring old rollouts on nearly unchanged rubrics therefore added judge variance without strong rubric adaptation; protecting `Pitfall` items from pruning and testing a higher-baseline model/task regime are the immediate next steps.

## Acknowledgment

- Rules read and accepted by: @sr-networks, 2026-12-03.
