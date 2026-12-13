# Making Qwen3-8B Beat Qwen3-32B on German Law with Halo Offline GRPO

Team lead: @sr-networks  
Track: `ft-hf` · Best-use tracks: `modal`, `openrouter`  
Base model: `Qwen/Qwen3-8B` (thinking mode) · Framework: Halo (`whitecircle/halo`, commit `f954f04c`)

## Summary

In regulated domains like law, client case files and confidential legal reasoning often cannot leave a firm's own hardware. Frontier cloud APIs are convenient, yet many legal teams need models small enough to run locally on a private laptop. Post-training a compact 8B model for a specialized legal domain is a practical path toward that goal, provided the model closes the gap to much larger general-purpose models without inflating output length or memorising training cases.

In this project, we post-trained `Qwen/Qwen3-8B` in thinking mode using attention-only LoRA (`r=32`, `alpha=64`) on 120 German legal case-analysis tasks (*Gutachtenstil* across civil and criminal law). Training used Halo's `OfflineGRPOTrainer` with task-specific binary checklists graded by `meta/muse-spark-1.3-contributor`. On 40 disjoint held-out cases with 3 samples each (`N=120`, `max_tokens=6144`, `temp=0.6`, `top_p=0.95`), our best 8B recipe (`std_2x2_iterative`, epoch 8) raises held-out rubric reward from 0.1556 to **0.2722**. That is a +74.9% gain with a paired `t = +5.19` across 40 cases, winning on 31 cases, tying on 1, and losing on 8. Gains hold evenly across criminal law (`0.1454 -> 0.2605`) and civil law (`0.1659 -> 0.2839`), while average answer length stays flat at 635 words versus 658 words for the base model.

On the same 40×3 held-out set and judge, this post-trained 8B model outperforms four larger untrained base models: `openai/gpt-oss-20b` at 0.1398 (`t = +4.90`), `qwen/qwen3-30b-a3b` at 0.1973 (`t = +2.82`), the 4× larger dense `qwen/qwen3-32b` at 0.2150 (`t = +2.04`), and `qwen/qwen3-14b` at 0.2267 (`t = +1.48`). It also reaches statistical parity with `thinkingmachines/inkling-2-mini` at 0.2987 (`t = -0.81`).

![Held-out N=120 Rubric Reward Comparison](assets/heldout_n120_bar_chart.png)

## Why legal rubric RL is hard and what we built in Halo

Reinforcement learning with verifiable rewards works cleanly on math and code because a parser or unit test produces an exact binary score. German legal case analysis (*Gutachtenstil*) does not have a single scalar answer. A sound opinion must identify the right statutory claims, apply definitions to specific case facts (*Subsumtion*), and avoid doctrinal traps. Following Rubrics as Rewards (Gunjal et al., 2025), we score each completion against a case-specific checklist of weighted `Essential`, `Important`, `Optional`, and negative `Pitfall` criteria.

The main practical bottleneck is rollout generation. In thinking mode, `Qwen/Qwen3-8B` outputs around 2,500 tokens of reasoning and legal prose per answer, capped at 6,144 tokens. Generating `n = 6` rollouts across 120 tasks means 720 long generations and 720 LLM judge calls per epoch. That cost motivated our starting question: how should we balance rollout freshness against gradient reuse inside Halo's `OfflineGRPOTrainer`?

To compare the main design choices inside Halo, we implemented three additions:

1. Asymmetric PPO ratio clipping in Halo core: added `policy_gradient_formulation: ppo_clip` with asymmetric clip bounds `ppo_clip_low` and `ppo_clip_high` following DAPO in `halo/configs/grpo_offline.py`, `halo/trainers/grpo/objective/offline_loss.py`, and `halo/trainers/grpo/offline/trainer.py`, with CPU unit tests in `tests/cpu/grpo/test_offline_grpo_ppo_clip.py`.
2. Checklist reward and adaptive rubric pruning: implemented structured rubric grading and iterative checklist pruning in `halo/rewards/rubric_adaptive.py`, with unit tests in `tests/cpu/rewards/test_rubric_adaptive.py` and `test_rubric_adaptive_v2.py`.
3. Multi-pass training, multi-GPU rollout sharding, and forensics: added `scripts/training/grpo/hybrid_rubric.py`, `run_std_2x2_ext.py`, `run_hybrid_ep1_to_8.py`, `sharded_rollouts.py`, held-out evaluation in `scripts/eval/eval_heldout_rubric.py` and `analyze_campaign_n120.py`, and low-rank LoRA weight-geometry forensics in `scripts/eval/forensics_modal.py`.

## Understanding the two core mechanisms

Every training arm in our study starts from the same `shared_epoch0` LoRA adapter trained with `LoRA r=32`, `alpha=64`, `lr=6e-5` with `0.9/epoch` decay, `kl_beta=0.005`, `advantage_method=z_norm`, `loss_type=dr_grpo`, `min_log_prob=-3.0`, and `n=6` rollouts per task. From epoch 1 onward, the arms test two distinct ways to use rollouts more effectively.

### Rubric-adaptive pruning (`hybrid_k1`, `hybrid_k2`, `hybrid_k1_keep_pitfalls`)

If regenerating 720 rollouts every epoch is slow, can we keep the initial `epoch_0` rollout pool and update only the grading rubric as the model improves? In each hybrid epoch, the policy generates just `k = 1` or `k = 2` probe rollouts per task, or 120 to 240 completions instead of 720. The judge compares each probe answer against the task's current checklist and marks solved criteria, along with reliably avoided pitfalls, as `addressed: true`.

Solved items drop out of the active checklist. We then re-score the stored `epoch_0` rollout pool on the shorter checklist, only for tasks whose rubric changed, reusing cached rewards everywhere else. In `hybrid_k1`, epoch 1 pruned 167 pitfall items right away, so we also tested `hybrid_k1_keep_pitfalls` with `--never-prune-pitfalls`, which keeps every negative pitfall check active while pruning mastered positive items. The goal is to cut rollout generation by 6× while focusing the reward signal on remaining legal weaknesses.

### Iterative multi-pass refresh (`std_2x2_iterative`)

Standard 1-pass on-policy GRPO (`standard`, `μ = 1`) generates 720 fresh rollouts each epoch, takes one pass over them, and discards them. Pure off-policy GRPO (`off_policy`) keeps the single `epoch_0` pool across all epochs. Our `std_2x2_iterative` loop sits directly between those two choices. It runs **`μ = 2` consecutive training epochs on each fresh 720-rollout batch**, then refreshes all 720 rollouts from the updated policy every two epochs at epochs 0, 1, 3, 5, and 7. Over 9 epochs (`ep0` through `ep8`), this uses the same 3,600 rollouts and 3,600 judge calls as 5 epochs of 1-pass `standard` on-policy GRPO.

To see why two passes help on long legal essays, consider what changes across fresh rollout batches. Even on the same legal case, two independently sampled 2,500-token answers differ widely in wording, structure, and `<think>` trace. In a 30M-parameter LoRA space, taking one gradient pass over fresh rollouts and resetting optimizer state between epochs produces consecutive weight updates that are almost perpendicular, with `cos_prev_step` between `-0.03` and `+0.02`. Taking a second pass over the same graded contrasts aligns the update (`cos_prev_step` between `+0.50` and `+0.64`) so the legal pattern consolidates. Refreshing the entire rollout pool every two epochs then resets distribution shift before KL divergence can run away, keeping KL at `0.0604` by epoch 8.

## Experimental results across 15 arms

We evaluated all 15 Qwen3-8B training arms and 9 larger OpenRouter reference models on the same 40 disjoint held-out cases (`N=120` graded answers per model). Reporting every arm, including the collapsed runs, makes the failure modes clear.

### All 15 Qwen3-8B N=120 arms

| Arm & Epoch | Rollouts Used | Reward (N=120) | Δ vs. Base | Items | Words | Paired `t` (n=40) | W / T / L |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`std_2x2_iterative` ep8** | **3,600** | **0.2722** | **+0.1166 (+74.9%)** | **31.2%** | **635** | **+5.19** | **31 / 1 / 8** |
| `off_policy` ep4 | 720 | 0.2300 | +0.0744 (+47.8%) | 26.0% | 655 | +3.81 | 29 / 1 / 10 |
| `standard` on-policy ep4 | 3,600 | 0.2170 | +0.0614 (+39.5%) | 25.3% | 635 | +2.61 | 27 / 3 / 10 |
| `hybrid_k1_minlogp1` ep4 | 1,200 | 0.2054 | +0.0498 (+32.0%) | 23.6% | 641 | +3.34 | 28 / 1 / 11 |
| `hybrid_k1_prob_weighted` ep4 | 1,200 | 0.1957 | +0.0401 (+25.7%) | 23.5% | 673 | +2.72 | 25 / 2 / 13 |
| `hybrid_k1_ppo_clip_wide` ep4 | 1,200 | 0.1945 | +0.0388 (+24.9%) | 22.9% | 646 | +2.17 | 24 / 1 / 15 |
| `std_2x2_ppo_clip` ep8 | 3,600 | 0.1844 | +0.0288 (+18.5%) | 21.9% | 630 | +1.75 | 24 / 3 / 13 |
| `hybrid_k1_ppo_clip` ep4 / ep8 | 1,200 / 1,680 | 0.1685 / 0.1681 | +8.3% / +8.0% | 20.3% | 643 | +0.91 / +0.93 | 20 / 1 / 19 |
| **Base `Qwen/Qwen3-8B`** | 0 | **0.1556** | 0.0000 | 19.1% | 658 | — | — |
| `hybrid_k1_minlogp1` ep8 | 1,680 | 0.1510 | −0.0047 (−3.0%) | 18.1% | 702 | −0.30 | 19 / 1 / 20 |
| `hybrid_k1_ppo_clip_wide` ep8 | 1,680 | 0.1459 | −0.0097 (−6.2%) | 17.8% | 734 | −0.51 | 15 / 3 / 22 |
| `hybrid_k1_prob_weighted` ep8 | 1,680 | 0.1074 | −0.0483 (−31.0%) | 12.8% | 775 | −2.13 | 9 / 6 / 25 |
| `hybrid_k1` ep8 | 1,680 | 0.0895 | −0.0661 (−42.5%) | 10.9% | 586 | −2.97 | 11 / 1 / 28 |
| `hybrid_k2` ep8 | 2,640 | 0.0144 | −0.1413 (−90.8%) | 2.1% | 348 | −8.74 | 1 / 2 / 37 |
| `hybrid_k1_keep_pitfalls` ep8 | 1,680 | 0.0095 | −0.1461 (−93.9%) | 1.1% | 236 | −8.11 | 2 / 3 / 35 |

### Four lessons from forensics and ablations

Combining LoRA weight-space geometry (`forensics_off_vs_on_policy.json`) with our causal ablations (`ablation_report_off_vs_on.json`) explains why the arms separated this way:

1. Update alignment, not learning rate, explains early multi-pass gains. Raising the learning rate 3× on 1-pass fresh batches (`std_4batches_lr3x`, LR `1.8e-4`) expanded the LoRA weight norm 2.5× from 2.39 to 6.13, yet consecutive epochs stayed orthogonal (`cos ≈ 0`) and held-out reward did not improve at 0.2272 versus 0.2301 on `N=60`. Repeating passes on the same pool aligned consecutive updates, with `cos_prev_step` between `+0.59` and `+0.62` and coherence between `0.77` and `0.90`.
2. Static rollout pools collapse once KL crosses about 0.50, even with adaptive rubric pruning. Continuing pure `off_policy` past epoch 4 pushed KL from 0.24 at ep5 to 0.48 at ep6, 4.27 at ep7, and 7.79 at ep8, dropping reward from 0.232 to 0.032. Every unclipped static-pool hybrid arm (`hybrid_k1`, `hybrid_k2`, `hybrid_k1_keep_pitfalls`) peaked around epochs 1–2 and collapsed by epoch 8 because re-scoring stale `epoch_0` completions never refreshes the underlying policy samples.
3. Loss stabilizers stop collapse at the cost of learning speed. Tightening `min_log_prob=-1.0` or applying probability weighting only delayed static-pool degradation to epochs 7–8. Adding asymmetric `ppo_clip` (`0.2/0.28`) to Halo stopped collapse at 0.1681 by ep8, yet it damped useful updates even with 2-pass refresh: `std_2x2_ppo_clip` reached 0.1844 at ep8 versus 0.2722 unclipped (`t = -4.09`).
4. Periodic 2-pass refresh balances stability and coherence. Refreshing rollouts every two epochs keeps KL small (`0.004` at ep0, `0.021` at ep4, `0.0604` at ep8) while keeping second-pass update alignment intact. At the same 3,600-rollout budget as 5-epoch 1-pass `standard` GRPO, `std_2x2_iterative` ep8 beats `standard` ep4 by +0.0551 (`t = +2.25`, 31 wins / 0 ties / 9 losses).

### Comparison against larger reference base models

| Model | Parameters | Reward (N=120) | Items | Words | Our 8B − Ref | Paired `t` (n=40) | W / T / L |
|---|---:|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-20b` | 20B MoE | 0.1398 | 16.9% | 589 | **+0.1324** | **+4.90** | 31 / 0 / 9 |
| `Qwen/Qwen3-8B` (Base) | 8B | 0.1556 | 19.1% | 658 | **+0.1166** | **+5.19** | 31 / 1 / 8 |
| `qwen/qwen3-30b-a3b` | 30B MoE | 0.1973 | 23.7% | 633 | **+0.0749** | **+2.82** | 26 / 1 / 13 |
| `qwen/qwen3-32b` | 32B | 0.2150 | 25.3% | 613 | **+0.0571** | **+2.04** | 27 / 2 / 11 |
| `qwen/qwen3-14b` | 14B | 0.2267 | 26.5% | 654 | **+0.0455** | +1.48 | 24 / 0 / 16 |
| **Post-trained `Qwen/Qwen3-8B` (Ours)** | **8B LoRA** | **0.2722** | **31.2%** | **635** | — | — | — |
| `thinkingmachines/inkling-2-mini` (no-think) | — | 0.2987 | 33.4% | 1010 | −0.0266 | −0.81 | 19 / 1 / 20 |
| `google/gemma-4-26b-a4b-it` | 26B MoE | 0.3733 | 40.8% | 877 | −0.1011 | −3.17 | 12 / 0 / 28 |
| `qwen/qwen4-35b-a3b` (no-think) | 35B MoE | 0.4968 | 52.7% | 1752 | −0.2246 | −6.18 | 5 / 1 / 34 |
| `google/gemma-4-31b-it` | 31B | 0.5093 | 53.9% | 779 | −0.2371 | −6.37 | 6 / 1 / 33 |
| `meta/muse-glimmer-30b` | 30B | 0.5105 | 53.8% | 604 | −0.2383 | −5.49 | 7 / 0 / 33 |

The newer 2026 26B–35B models (`gemma-4-31b-it`, `qwen4-35b-a3b`, `muse-glimmer-30b`) score around 0.50 on this benchmark, showing how much headroom remains. Applying this lightweight 2-pass Halo Offline GRPO loop to stronger compact base models is a direct next step.

## How to reproduce

```bash
# 1. Single-epoch Halo OfflineGRPOTrainer step
python scripts/training/grpo/offline.py \
  examples/grpo/offline/qwen3/offline-grpo-qwen3-8b-legal-hybrid.yaml \
  --output_dir=/tmp/halo_qwen3_8b_grpo_out --report_to=none

# 2. Evaluate the published LoRA adapter on the 40 disjoint held-out cases (N=120)
python scripts/eval/eval_heldout_rubric.py \
  --model Qwen/Qwen3-8B \
  --adapter StenRuediger/qwen3-8b-german-law-halo-grpo \
  --tasks-jsonl test.jsonl \
  --out-dir /tmp/halo_eval_out \
  --label eval --max-tasks 40 --samples 3 --max-new-tokens 6144 \
  --enable-thinking --seed 42
```

## Third-party models, datasets, and provenance

- Base model: `Qwen/Qwen3-8B`, Apache-2.0.
- Judge model: `meta/muse-spark-1.3-contributor` via OpenRouter.
- Reference models via OpenRouter: `openai/gpt-oss-20b`, `qwen/qwen3-14b`, `qwen/qwen3-30b-a3b`, `qwen/qwen3-32b`, `thinkingmachines/inkling-2-mini`, `google/gemma-4-26b-a4b-it`, `google/gemma-4-31b-it`, `qwen/qwen4-35b-a3b`, `meta/muse-glimmer-30b`.
- Datasets and provenance: 120 synthetic German legal rubric training tasks across 97 Zivilrecht and 23 Strafrecht cases in [`StenRuediger/german-law-rubric-grpo-train-120`](https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-train-120), plus 40 disjoint held-out evaluation tasks across 20 Zivilrecht and 20 Strafrecht cases in [`StenRuediger/german-law-rubric-grpo-eval-40`](https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-eval-40). Both splits were prepared with `scripts/before_training/prepare_zjs_hybrid_data.py --source synth` with verified zero case overlap. All 160 tasks (`SYN_*` IDs) are synthetic exam-style *Sachverhalte* derived from public-domain German Federal Court of Justice (Bundesgerichtshof, BGH) decisions under § 5 Abs. 1 UrhG from [juris.bundesgerichtshof.de](https://juris.bundesgerichtshof.de) and [rechtsprechung-im-internet.de](https://www.rechtsprechung-im-internet.de), paired with weighted binary checklists generated with `qwen3.8-27b`. No copyrighted ZJS exam texts are included; the `zjs_` prefix in script and file names is legacy naming from the multi-source prep script.
- Released checkpoint: [`StenRuediger/qwen3-8b-german-law-halo-grpo`](https://huggingface.co/StenRuediger/qwen3-8b-german-law-halo-grpo), the `std_2x2_iterative` epoch 8 LoRA adapter.

## Platforms used

- Modal: Ran 1× H200 jobs on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`scripts/modal/run_hybrid_grpo_modal.py`, `scripts/modal/run_causal_ablations_modal.py`, `scripts/eval/forensics_modal.py`) for the 120-task 5-epoch standard vs. off-policy campaign, all 4 causal ablations (`std_ep1_4pass`, `std_4batches_lr3x`, `off_policy_ep5_to_8`, `std_2x2_iterative` ep0–4), LoRA-geometry forensics, and initial N=120 held-out evaluations, totaling about 15–20 H200 GPU-hours.
- OpenRouter: Served `meta/muse-spark-1.3-contributor` for all checklist rubric grading during rollout scoring and 15+ N=120 held-out evaluations, around $15–20 total API usage across campaigns and ablations, plus N=120 held-out inference and grading of all 9 larger reference models for about $2.14 combined.
- Academic Slurm cluster (H200): Ran the ep5–8 extensions (`std_2x2_iterative`, `std_2x2_ppo_clip`, and 7 static-pool hybrid stabilization arms) using the same Halo code and OpenRouter judge.

## Limitations

- Single model family (`Qwen/Qwen3-8B`) and single domain (German legal case analysis).
- Training rewards and held-out evaluations share the same judge (`meta/muse-spark-1.3-contributor`), mitigated by binary case-specific legal checklists on disjoint cases and constant response length at 658 versus 635 words.
- At equal 3,600-rollout budgets, `standard` ran 5 epochs while `std_2x2_iterative` ran 9 epochs with per-epoch optimizer resets; `standard` was not extended to 9 epochs (6,480 rollouts).
- On OpenRouter, `qwen4-35b-a3b` and `inkling-2-mini` ran with reasoning disabled because unconstrained reasoning exceeded the 6,144-token cap.

## References

1. GRPO: Z. Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
2. Dr. GRPO: Z. Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*, 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
3. DAPO: Q. Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
4. Rubrics as Rewards: A. Gunjal et al., *Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains*, 2025. [arXiv:2507.17746](https://arxiv.org/abs/2507.17746)
5. PPO: J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
6. REINFORCE: R. J. Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning 8(3–4):229–256, 1992.
7. LoRA: E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
8. Qwen3: A. Yang et al., *Qwen3 Technical Report*, 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
