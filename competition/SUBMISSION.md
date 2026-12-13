# Making Qwen3-8B Beat Qwen3-32B on German Law with Halo Offline GRPO

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-8B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `openrouter`
- Team lead: @sr-networks
- Branch of the public fork that holds the final code: `work`
- Writeup: https://huggingface.co/spaces/StenRuediger/qwen3-8b-german-law-halo-grpo
- X post: https://x.com/StenRuediger/status/2132225369860444163
- Model checkpoint: https://huggingface.co/StenRuediger/qwen3-8b-german-law-halo-grpo
- Training dataset (120 cases): https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-train-120
- Held-out eval dataset (40 disjoint cases): https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-eval-40

## What changed and why

We post-trained `Qwen/Qwen3-8B` (thinking mode, LoRA `r=32`, `alpha=64`) on 120 German legal case-analysis rubric tasks using Halo's `OfflineGRPOTrainer`. We added:

- Iterative multi-pass rollout-refresh drivers (`scripts/training/grpo/hybrid_rubric.py`, `run_std_2x2_ext.py`, `run_hybrid_ep1_to_8.py`, `sharded_rollouts.py`) and checklist rubric grading/pruning (`halo/rewards/rubric_adaptive.py`).
- Importance-ratio clipping (`policy_gradient_formulation: ppo_clip`) directly in Halo's offline GRPO trainer (`halo/configs/grpo_offline.py`, `halo/trainers/grpo/objective/offline_loss.py`, `halo/trainers/grpo/offline/trainer.py`) with unit tests (`tests/cpu/grpo/test_offline_grpo_ppo_clip.py`).
- Paired statistical evaluation and LoRA-geometry forensics (`scripts/eval/eval_heldout_rubric.py`, `analyze_campaign_n120.py`, `forensics_modal.py`).

Across 15 N=120 arms, LoRA-geometry forensics showed why static off-policy and rubric-pruning arms peak early (coherent multi-pass updates) but collapse universally past KL ~0.50, while `ppo_clip` prevents collapse at the cost of dampening learning. Refreshing rollouts every 2 passes (`std_2x2_iterative`) keeps KL low (`0.0604` at ep8) while retaining intra-round gradient coherence, reaching the top score at the same 3,600-rollout budget as 1-pass standard on-policy GRPO.

## Result

Evaluated on 40 disjoint German legal held-out cases × 3 samples (`N=120`, `max_tokens=6144`, `temp=0.6`, `top_p=0.95`), graded by `meta/muse-spark-1.3-contributor` (`holistic_weight=0.0`, seed `42`):

- Base `Qwen/Qwen3-8B`: `0.1556`
- `std_2x2_iterative` ep8 (3,600 rollouts): **`0.2722`** (`+74.9%`, paired `t=+5.19`, 31/40 cases; Strafrecht `0.2605`, Zivilrecht `0.2839`; 635 words vs. 658 base)
- `off_policy` ep4 (720 rollouts): `0.2300` (`+47.8%`)
- `standard` on-policy ep4 (3,600 rollouts): `0.2170` (`+39.5%`; `std_2x2_iterative` ep8 beats it by `+0.0551`, `t=+2.25`, 31/40 cases)
- Stabilized static-pool & clipped arms (ep4 / ep8): `hybrid_k1_minlogp1` `0.2054` / `0.1510`, `hybrid_k1_prob_weighted` `0.1957` / `0.1074`, `hybrid_k1_ppo_clip_wide` `0.1945` / `0.1459`, `hybrid_k1_ppo_clip` `0.1685` / `0.1681`, `std_2x2_ppo_clip` ep8 `0.1844`; unstabilized static hybrid ep8 collapsed (`hybrid_k1` `0.0895`, `hybrid_k2` `0.0144`, `hybrid_k1_keep_pitfalls` `0.0095`).

Comparison against larger reference base models on the exact same 40×3 held-out set and judge via OpenRouter:

- `openai/gpt-oss-20b`: `0.1398` (our 8B: `+0.1324`, `t=+4.90`)
- `qwen/qwen3-30b-a3b`: `0.1973` (our 8B: `+0.0749`, `t=+2.82`)
- `qwen/qwen3-32b`: `0.2150` (our 8B: `+0.0571`, `t=+2.04`)
- `qwen/qwen3-14b`: `0.2267` (our 8B: `+0.0455`, `t=+1.48`)
- `thinkingmachines/inkling-2-mini` (no-think): `0.2987` (our 8B: `-0.0266`, `t=-0.81`, statistical parity)
- Newer 2026 26B–35B generation: `google/gemma-4-26b-a4b-it` `0.3733`, `qwen/qwen4-35b-a3b` (no-think) `0.4968`, `google/gemma-4-31b-it` `0.5093`, `meta/muse-glimmer-30b` `0.5105`.

## How to reproduce

Single-epoch Halo offline GRPO step (`run.command`):
```bash
python scripts/training/grpo/offline.py examples/grpo/offline/qwen3/offline-grpo-qwen3-8b-legal-hybrid.yaml \
  --output_dir=/tmp/halo_qwen3_8b_grpo_out --report_to=none
```

Iterative 2-pass training (`finetune.command`) and held-out N=120 evaluation (`finetune.eval_command`):
```bash
python scripts/training/grpo/run_std_2x2_ext.py --task std_2x2_ep5_to_8 \
  --data-dir <data_dir> --work-dir /tmp/halo_qwen3_8b_grpo --adapters-dir <adapters_dir> --rounds 5,7 --phase all

python scripts/eval/eval_heldout_rubric.py --model Qwen/Qwen3-8B --adapter StenRuediger/qwen3-8b-german-law-halo-grpo \
  --tasks-jsonl test.jsonl --out-dir /tmp/halo_eval_out --label eval \
  --max-tasks 40 --samples 3 --max-new-tokens 6144 --enable-thinking --seed 42
```

## What it builds on

Halo (`whitecircle/halo`), `Qwen/Qwen3-8B`, and German legal case-analysis rubric tasks graded with `meta/muse-spark-1.3-contributor` via OpenRouter.

## Limits

Tested on one model (`Qwen/Qwen3-8B`) and one domain (German legal case analysis). Training and eval share the same judge model (though checklists are binary case-specific items on disjoint cases and word length does not grow). At equal 3,600-rollout budget, `standard` ran 5 epochs while `std_2x2_iterative` ran 9 epochs with per-epoch optimizer resets. `qwen4-35b-a3b` and `inkling-2-mini` ran no-think on OpenRouter to fit the 6,144-token cap.

## Acknowledgment

- Rules read and accepted by: @sr-networks, 2026-12-03.
