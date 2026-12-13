# Making Qwen3-8B Beat Qwen3-32B on German Law with Halo Offline GRPO

Team lead: @sr-networks  
Track: `ft-hf` · Best-use tracks: `modal`, `openrouter`  
Base model: `Qwen/Qwen3-8B` (thinking mode) · Framework: Halo (`whitecircle/halo`, commit `f954f04c`)

## Summary

We post-trained `Qwen/Qwen3-8B` (thinking mode, LoRA `r=32`, `alpha=64`) on 120 German legal case-analysis tasks (*Gutachtenstil* across criminal and civil law) using Halo's `OfflineGRPOTrainer` and task-specific binary legal checklists graded by `meta/muse-spark-1.3-contributor`.

On 40 disjoint held-out cases × 3 samples (`N=120`, `max_tokens=6144`, `temp=0.6`, `top_p=0.95`):

- **Base `Qwen/Qwen3-8B`:** `0.1556` (`19.1%` checklist items passed, 658 words)
- **Post-trained `Qwen/Qwen3-8B` (`std_2x2_iterative` ep8):** **`0.2722`** (`31.2%` items passed, 635 words) — **+0.1166 (+74.9%)**, paired `t = +5.19` across 40 cases (**31 wins / 1 tie / 8 losses**), balanced across Strafrecht (`0.1454 -> 0.2605`) and Zivilrecht (`0.1659 -> 0.2839`) with zero length inflation.
- **Outperforms larger base models on the exact same 40×3 held-out set and judge:** beats `openai/gpt-oss-20b` (`0.1398`, `t = +4.90`), `qwen/qwen3-30b-a3b` (`0.1973`, `t = +2.82`), the 4× larger dense `qwen/qwen3-32b` (`0.2150`, `t = +2.04`), and `qwen/qwen3-14b` (`0.2267`, `t = +1.48`), and reaches statistical parity with `thinkingmachines/inkling-2-mini` (`0.2987`, `t = -0.81`, 19W/1T/20L).

## Motivation & What We Built in Halo

LLM-as-a-judge rubric RL on long-form legal reasoning is bottlenecked by rollout generation (~6,000 thinking+answer tokens) and judge calls. We originally asked whether we could cut rollout cost by reusing an initial rollout pool across epochs while pruning mastered checklist items with lightweight probe rollouts (`hybrid_k1`, `hybrid_k2`).

To test this rigorously on Halo, we built:

1. **Halo core offline PPO clipping:** added `policy_gradient_formulation: ppo_clip` with asymmetric bounds (`ppo_clip_low`, `ppo_clip_high`) in `halo/configs/grpo_offline.py`, `halo/trainers/grpo/objective/offline_loss.py`, and `halo/trainers/grpo/offline/trainer.py`, with CPU tests in `tests/cpu/grpo/test_offline_grpo_ppo_clip.py`.
2. **Rubric checklist reward & adaptive pruning module:** `halo/rewards/rubric_adaptive.py` (with unit tests `tests/cpu/rewards/test_rubric_adaptive.py` and `test_rubric_adaptive_v2.py`).
3. **Iterative multi-pass & multi-GPU rollout/eval drivers:** `scripts/training/grpo/hybrid_rubric.py`, `run_std_2x2_ext.py`, `run_hybrid_ep1_to_8.py`, `sharded_rollouts.py`, plus held-out evaluation and LoRA-geometry forensics (`scripts/eval/eval_heldout_rubric.py`, `analyze_campaign_n120.py`, `forensics_modal.py`).

## Method & Key Findings (15-Arm Stability Study)

All arms started from the exact same `shared_epoch0` adapter trained with Halo `OfflineGRPOTrainer` (`LoRA r=32`, `alpha=64`, `lr=6e-5` with `0.9/epoch` decay, `kl_beta=0.005`, `advantage_method=z_norm`, `loss_type=dr_grpo`, `min_log_prob=-3.0`, `n=6` rollouts per task).

### How the Two Mechanisms Work

- **Rubric-Adaptive Pruning (`hybrid_k1`, `hybrid_k2`, `hybrid_k1_keep_pitfalls`):** Instead of regenerating all `n = 6` rollouts per task every epoch (720 long thinking rollouts), each hybrid epoch generates only `k = 1` (or `k = 2`) lightweight probe rollouts from the current policy (`120` or `240` rollouts). The judge inspects each task's checklist (`Essential`, `Important`, `Optional`, and `Pitfall` items) alongside the probe answer(s) and marks already-mastered criteria — and avoided pitfalls — as `addressed: true`. Those solved items are pruned from the task's active checklist, and the original `epoch_0` rollout pool is re-scored on the shortened rubric **only for tasks whose checklist changed** (reusing cached rewards elsewhere). In `hybrid_k1_keep_pitfalls` (`--never-prune-pitfalls`), negative `Pitfall` checks are never removed so the policy cannot drift back into penalized mistakes. The goal is to cut rollout cost by ~6× while keeping reward signal focused on remaining weaknesses.
- **Iterative Multi-Pass Refresh (`std_2x2_iterative`):** Rather than doing either `1` gradient pass on fresh rollouts every epoch (`standard`, `μ = 1`) or `9` passes on one frozen `epoch_0` pool (`off_policy`), `std_2x2_iterative` runs **`μ = 2` consecutive training epochs on each fresh 720-rollout batch**, then refreshes all 720 rollouts from the updated policy every 2 epochs (refreshes at `ep0`, `ep1`, `ep3`, `ep5`, `ep7`; total 3,600 rollouts over 9 epochs). Because long 2,500-token `<think>` + legal-essay completions vary heavily in phrasing across draws, a single pass (`μ = 1`) yields nearly orthogonal per-epoch LoRA steps (`cos ≈ 0`), whereas a second pass (`μ = 2`) on the same graded contrasts aligns the step (`cos ≈ +0.50..+0.64`) so the legal lesson consolidates — while refreshing every 2 passes resets distribution shift before static-pool KL runaway can occur (`KL = 0.0604` at `ep8`).

![Held-out N=120 Rubric Reward Comparison](assets/heldout_n120_bar_chart.png)

### 1. All 15 Qwen3-8B N=120 Arms (40 Disjoint Cases × 3 Samples)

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

### 2. Why Iterative 2-Pass Refresh Beats Both 1-Pass On-Policy and Static Off-Policy/Hybrid

LoRA-weight geometry forensics (`forensics_off_vs_on_policy.json`) and causal ablations (`ablation_report_off_vs_on.json`) isolate the mechanism:

1. **Multi-pass coherence drives early off-policy gains, not LR:** 1-pass on-policy (`standard`) makes near-orthogonal steps each epoch (`cos_prev_step` `-0.03..+0.02`, coherence drops to `0.46`). Repeated passes over the same pool produce aligned updates (`cos_prev_step` `+0.59..+0.62`, coherence `0.77–0.90`). Raising LR 3× on 1-pass fresh batches (`std_4batches_lr3x`, LR `1.8e-4`) increased LoRA norm `2.5×` (`6.13` vs. `2.39`) but kept updates orthogonal (`cos ≈ 0`) and did not improve held-out reward (`0.2272` vs. `0.2301` on N=60).
2. **Static pools collapse universally past `KL ≈ 0.50`:** Continuing pure `off_policy` past ep4 drove KL from `0.24` (ep5) → `0.48` (ep6) → `4.27` (ep7) → `7.79` (ep8), collapsing reward from `0.232` to `0.032`. Every unclipped static-pool hybrid variant (`hybrid_k1`, `hybrid_k2`, `keep_pitfalls`) peaked early (ep1–2 around `0.23–0.25` on N=60) and collapsed by ep8.
3. **Loss stabilizers do not replace fresh rollouts:** `min_log_prob=-1.0` and `prob_weighted` only delayed collapse to ep7–8. Halo `ppo_clip` (`0.2/0.28`) completely prevented collapse (`0.1681` at ep8) but over-damped learning even when paired with 2-pass refresh (`std_2x2_ppo_clip` ep8: `0.1844` vs. `0.2722` unclipped, `t = -4.09`).
4. **Periodic 2-pass refresh (`std_2x2_iterative`) resolves the trade-off:** Refreshing the 720-rollout pool every 2 epochs keeps KL tiny (`0.004 -> 0.021` at ep4 -> `0.0604` at ep8) while preserving second-pass coherence (`cos_prev_step = +0.50..+0.64`). At the **exact same 3,600-rollout / 3,600-judge-call budget** as 5-epoch `standard` on-policy, `std_2x2_iterative` ep8 outperforms `standard` ep4 by **+0.0551** (`t = +2.25`, 31W/0T/9L).

### 3. Comparison Against Larger Reference Base Models (Same 40×3 Held-Out Set & Judge)

| Model | Params | Reward (N=120) | Items | Words | Our 8B − Ref | Paired `t` (n=40) | W / T / L |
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

## How to Reproduce

```bash
# 1. Single-epoch Halo OfflineGRPOTrainer step
python scripts/training/grpo/offline.py \
  examples/grpo/offline/qwen3/offline-grpo-qwen3-8b-legal-hybrid.yaml \
  --output_dir=/tmp/halo_qwen3_8b_grpo_out --report_to=none

# 2. Evaluate base or published LoRA adapter on the 40 disjoint held-out cases (N=120)
python scripts/eval/eval_heldout_rubric.py \
  --model Qwen/Qwen3-8B \
  --adapter StenRuediger/qwen3-8b-german-law-halo-grpo \
  --tasks-jsonl test.jsonl \
  --out-dir /tmp/halo_eval_out \
  --label eval --max-tasks 40 --samples 3 --max-new-tokens 6144 \
  --enable-thinking --seed 42
```

## Third-Party Models & Datasets

- **Base model:** `Qwen/Qwen3-8B` (Apache-2.0)
- **Judge model:** `meta/muse-spark-1.3-contributor` via OpenRouter
- **Reference models (OpenRouter):** `openai/gpt-oss-20b`, `qwen/qwen3-14b`, `qwen/qwen3-30b-a3b`, `qwen/qwen3-32b`, `thinkingmachines/inkling-2-mini`, `google/gemma-4-26b-a4b-it`, `google/gemma-4-31b-it`, `qwen/qwen4-35b-a3b`, `meta/muse-glimmer-30b`
- **Datasets & Provenance:** 120 synthetic German legal rubric training tasks (97 Zivilrecht, 23 Strafrecht; [`StenRuediger/german-law-rubric-grpo-train-120`](https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-train-120)) and 40 disjoint held-out evaluation tasks (20 Zivilrecht, 20 Strafrecht; [`StenRuediger/german-law-rubric-grpo-eval-40`](https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-eval-40)), prepared with `scripts/before_training/prepare_zjs_hybrid_data.py --source synth` (verified zero case overlap). All 160 tasks (`SYN_*` IDs) are synthetic exam-style *Sachverhalte* derived from public-domain German Federal Court of Justice (Bundesgerichtshof, BGH) decisions (§ 5 Abs. 1 UrhG, published at [juris.bundesgerichtshof.de](https://juris.bundesgerichtshof.de) / [rechtsprechung-im-internet.de](https://www.rechtsprechung-im-internet.de)), paired with weighted binary legal checklists generated with `qwen3.8-27b`. No copyrighted ZJS exam texts are included (`zjs_` in script/file names is legacy naming from the multi-source prep script).
- **Released checkpoint:** [`StenRuediger/qwen3-8b-german-law-halo-grpo`](https://huggingface.co/StenRuediger/qwen3-8b-german-law-halo-grpo) (`std_2x2_iterative` epoch 8 LoRA adapter)

## Platforms used

- **Modal:** Ran 1× H200 jobs on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`scripts/modal/run_hybrid_grpo_modal.py`, `scripts/modal/run_causal_ablations_modal.py`, `scripts/eval/forensics_modal.py`) for the 120-task 5-epoch standard vs. off-policy campaign, all 4 causal ablations (`std_ep1_4pass`, `std_4batches_lr3x`, `off_policy_ep5_to_8`, `std_2x2_iterative` ep0–4), LoRA-geometry forensics, and initial N=120 held-out evaluations (~15–20 H200 GPU-hours).
- **OpenRouter:** Served `meta/muse-spark-1.3-contributor` for all checklist rubric grading during rollout scoring and 15+ N=120 held-out evaluations (~$15–20 total API spend across campaigns and ablations), plus N=120 held-out inference and grading of all 9 larger reference models (~$2.14 total for all 9 reference benchmarks combined).
- **Academic Slurm cluster (H200):** Ran the ep5–8 extensions (`std_2x2_iterative`, `std_2x2_ppo_clip`, and 7 static-pool hybrid stabilization arms) using the same Halo code and OpenRouter judge.

## Limitations

- Single model family (`Qwen/Qwen3-8B`) and single domain (German legal case analysis).
- Training rewards and held-out evaluations share the same judge (`meta/muse-spark-1.3-contributor`), mitigated by binary case-specific legal checklists on disjoint cases and constant response length (658 vs. 635 words).
- At equal 3,600-rollout budget, `standard` ran 5 epochs while `std_2x2_iterative` ran 9 epochs (twice as many gradient steps, with per-epoch optimizer resets); `standard` was not extended to 9 epochs (6,480 rollouts).
- On OpenRouter, `qwen4-35b-a3b` and `inkling-2-mini` were evaluated with reasoning disabled because unconstrained reasoning exceeded the 6,144-token cap.

## References

1. **GRPO:** Z. Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
2. **Dr. GRPO:** Z. Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*, 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
3. **DAPO (Asymmetric Clipping):** Q. Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
4. **Rubrics as Rewards (RaR):** A. Gunjal et al., *Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains*, 2025. [arXiv:2507.17746](https://arxiv.org/abs/2507.17746)
5. **PPO:** J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
6. **REINFORCE:** R. J. Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning 8(3–4):229–256, 1992.
7. **LoRA:** E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
8. **Qwen3:** A. Yang et al., *Qwen3 Technical Report*, 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
