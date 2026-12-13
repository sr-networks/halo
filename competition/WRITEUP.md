# Making Qwen3-8B Beat Qwen3-32B on German Law with Halo Offline GRPO

Team lead: @sr-networks  
Track: ft-hf · Best-use tracks: modal, openrouter  
Starting checkpoint: Qwen/Qwen3-8B (instruction-tuned, thinking enabled) · Framework: Halo (whitecircle/halo, commit f954f04c)

## Summary

In a regulated profession like law, even a search query can reveal confidential client details. A small model specialized in German law could let lawyers search local copies of statutes and court decisions on their own laptops, keeping queries and case files on the device.

How much can we improve an 8-billion-parameter model with 120 synthetic German legal cases? We started with the instruction-tuned [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and used Halo’s offline implementation of Group Relative Policy Optimization (GRPO) to fit a LoRA adapter on the attention layers.

On 40 held-out cases, the model's average checklist score increased from **0.1556 to 0.2722**, a **74.9% relative gain**. It improved on 31 cases, tied on one, and scored lower on eight. Average answer length fell slightly, from 658 to 635 words.

![Inkling 2 Mini scored 0.2987, Qwen3-8B with two-pass GRPO scored 0.2722, and the original instruction-tuned Qwen3-32B and Qwen3-8B scored 0.2150 and 0.1556.](assets/heldout_n120_bar_chart.png)

The adapted 8B model scored higher than the instruction-tuned [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) on 27 of the 40 cases (0.2722 vs. 0.2150). Inkling 2 Mini, evaluated with reasoning disabled, had the higher mean at 0.2987. In that comparison, our model won 19 cases, tied one, and lost 20.

## How do we grade a legal answer?

Suppose a student cites the right statute but never explains how it applies to the facts. How much credit should that answer receive?

A checklist lets us separate these two skills. One item might ask whether the student identified the relevant statute. Another might ask whether the student explained how a particular fact satisfies a condition in that statute. German lawyers call this second step *Subsumtion*.

Following [*Rubrics as Rewards*](https://arxiv.org/abs/2507.17746), we gave each case its own checklist. Each item received a yes or no grade. An essential item was worth one point, an important item 0.7, and an optional item 0.3. We deducted half a point for each listed mistake, divided by the total points available, and set any negative score to zero.

## How often do we need fresh rollouts?

For each training case, we asked the model to write six solutions. Each generated solution is a *rollout*. A judge grades all six against the same checklist. GRPO compares each score with the others in the group. The model learns to favor the answers that scored relatively well.

Generating an answer in thinking mode took about 2,500 tokens on average. Once we’ve paid to generate and grade all six answers, why use them only once?

Reusing a batch for several updates is standard practice in [PPO](https://arxiv.org/abs/1707.06347). The original [GRPO algorithm](https://arxiv.org/pdf/2402.03300#page=14) also includes a loop for repeated updates. We wanted to find out how often to refresh the answers when training on long German legal analyses.

With 120 cases and six answers per case, each batch contains **720 rollouts**. All three runs started with one pass over the same batch. After that, we tried three schedules.

| Schedule | Fresh batches | Fresh rollouts | Training passes | Held-out score |
|---|---:|---:|---:|---:|
| Generate a new batch for every pass | 5 | 3,600 | 5 | 0.2170 |
| Reuse the first batch for all five passes | 1 | 720 | 5 | 0.2300 |
| After the first pass, use each new batch twice | 5 | 3,600 | 9 | **0.2722** |

Let's unpack the last row. We used one batch for the initial pass, then generated four more batches and trained on each of them twice. That gave us **nine training passes from five batches**. In the code, std_2x2_iterative generates answers at epochs 0, 1, 3, 5 and 7.

What would nine passes cost if we generated new answers every time? Nine batches of 720 would require 6,480 rollouts. We used 3,600, or **44% fewer fresh rollouts** than this hypothetical nine-pass run.

In the experiment, we held the number of generated and graded answers fixed at 3,600. We completed five passes in the one-pass run and nine in the two-pass run. The two-pass run scored 0.0551 higher and won 31 of the 40 cases (paired t = 2.25). The 44% figure applies to fresh rollouts alone. We didn’t measure an equivalent reduction in GPU time.

### Why generate new answers at all?

After five passes, the model trained on a single batch was ahead, with a score of 0.2300 compared with 0.2170. The problem showed up when we kept training. In a separate check on 30 cases, the fixed-batch score fell from 0.2324 at epoch 5 to 0.0320 at epoch 8. We sampled one answer per case at epoch 5 and two at epoch 8. As the model changed, the original answers became less representative of what it would now generate.

The two-pass schedule gave the model a second look at the same graded examples and then collected new answers from the updated model. We also measured how the direction of the LoRA updates changed. Successive updates on fresh batches were nearly perpendicular, with cosine similarities between −0.03 and 0.02. On the second pass over a batch, the similarities ranged from 0.50 to 0.64. This tells us how closely the updates aligned. It does not establish why the score improved.

![Held-out reward vs. rollouts generated](assets/reward_vs_rollouts.png)

## How we evaluated the models

We held out 20 civil law cases and 20 criminal law cases. Each model generated three answers per case, giving us 120 answers per model. Muse Spark 1.3 Contributor scored each answer against a weighted checklist, with penalties for specific mistakes. We averaged the three scores for each case before comparing models. We used those 40 pairs for the two-sided paired t-tests below.

The 8B model improved in both areas. Its criminal law score rose from 0.1454 to 0.2605, and its civil law score rose from 0.1659 to 0.2839. We used these same 40 cases to compare training variants, so the score of our best run may be optimistic. The [appendix](#appendix-training-runs) lists the full results.

### How the other models scored

| Model | Parameters | Reward (N=120) | Items | Words | Our 8B − Ref | Paired t (n=40) | W / T / L |
|---|---:|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-20b | 20B MoE | 0.1398 | 16.9% | 589 | **+0.1324** | **+4.90** | 31 / 0 / 9 |
| Qwen/Qwen3-8B (instruction-tuned) | 8B | 0.1556 | 19.1% | 658 | **+0.1166** | **+5.19** | 31 / 1 / 8 |
| qwen/qwen3-30b-a3b | 30B MoE | 0.1973 | 23.7% | 633 | **+0.0749** | **+2.82** | 26 / 1 / 13 |
| qwen/qwen3-32b (instruction-tuned) | 32B | 0.2150 | 25.3% | 613 | **+0.0571** | **+2.04** | 27 / 2 / 11 |
| qwen/qwen3-14b (instruction-tuned) | 14B | 0.2267 | 26.5% | 654 | **+0.0455** | +1.48 | 24 / 0 / 16 |
| **Post-trained Qwen/Qwen3-8B (Ours)** | **8B LoRA** | **0.2722** | **31.2%** | **635** | — | — | — |
| thinkingmachines/inkling-2-mini (no-think) | — | 0.2987 | 33.4% | 1010 | −0.0266 | −0.81 | 19 / 1 / 20 |
| google/gemma-4-26b-a4b-it | 26B MoE | 0.3733 | 40.8% | 877 | −0.1011 | −3.17 | 12 / 0 / 28 |
| qwen/qwen4-35b-a3b (no-think) | 35B MoE | 0.4968 | 52.7% | 1752 | −0.2246 | −6.18 | 5 / 1 / 34 |
| google/gemma-4-31b-it | 31B | 0.5093 | 53.9% | 779 | −0.2371 | −6.37 | 6 / 1 / 33 |
| meta/muse-glimmer-30b | 30B | 0.5105 | 53.8% | 604 | −0.2383 | −5.49 | 7 / 0 / 33 |

Several newer models scored around 0.50. An open question is how much a newer 8B model would gain from the same training schedule.

## How to run one training epoch and evaluate the published adapter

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

- **Starting model.** We used the instruction-tuned Qwen/Qwen3-8B (Apache-2.0).
- Judge model: meta/muse-spark-1.3-contributor via OpenRouter.
- Reference models via OpenRouter: openai/gpt-oss-20b, qwen/qwen3-14b, qwen/qwen3-30b-a3b, qwen/qwen3-32b, thinkingmachines/inkling-2-mini, google/gemma-4-26b-a4b-it, google/gemma-4-31b-it, qwen/qwen4-35b-a3b, meta/muse-glimmer-30b.
- Datasets and provenance: 120 synthetic German legal rubric training tasks across 97 Zivilrecht and 23 Strafrecht cases in [StenRuediger/german-law-rubric-grpo-train-120](https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-train-120), plus 40 disjoint held-out evaluation tasks across 20 Zivilrecht and 20 Strafrecht cases in [StenRuediger/german-law-rubric-grpo-eval-40](https://huggingface.co/datasets/StenRuediger/german-law-rubric-grpo-eval-40). Both splits were prepared with scripts/before_training/prepare_zjs_hybrid_data.py (--source synth) with verified zero case overlap. All 160 tasks (SYN_* IDs) are synthetic exam-style *Sachverhalte* derived from public-domain German Federal Court of Justice (Bundesgerichtshof, BGH) decisions under § 5 Abs. 1 UrhG from [juris.bundesgerichtshof.de](https://juris.bundesgerichtshof.de) and [rechtsprechung-im-internet.de](https://www.rechtsprechung-im-internet.de). Weighted binary checklists were produced using qwen3.8-27b together with meta/muse-spark-1.3-contributor (used to build, validate, and grade rubrics), then filtered to keep only tasks with at least 5 non-pitfall items and a baseline mean item pass rate of at least 0.15 so degenerate floor-zero tasks do not waste RL signal. No copyrighted ZJS exam texts are included. The zjs_ prefix in script and file names is legacy naming from the multi-source prep script.
- Released checkpoint: [StenRuediger/qwen3-8b-german-law-halo-grpo](https://huggingface.co/StenRuediger/qwen3-8b-german-law-halo-grpo), the std_2x2_iterative epoch 8 LoRA adapter.

## Platforms used

- Modal: Ran 1× H200 jobs on public.ecr.aws/whitecircle/halo:hopper-1.3.0 (scripts/modal/run_hybrid_grpo_modal.py, scripts/modal/run_causal_ablations_modal.py, scripts/eval/forensics_modal.py) for the 120-task 5-epoch standard vs. off-policy campaign, all 4 causal ablations (std_ep1_4pass, std_4batches_lr3x, off_policy_ep5_to_8, std_2x2_iterative ep0–4), LoRA-geometry forensics, and initial N=120 held-out evaluations, totaling about 15–20 H200 GPU-hours.
- OpenRouter: Served meta/muse-spark-1.3-contributor for all checklist rubric grading during rollout scoring and 15+ N=120 held-out evaluations, around $15–20 total API usage across campaigns and ablations, plus N=120 held-out inference and grading of all 9 larger reference models for about $2.14 combined.
- Academic Slurm cluster (H200): Ran the ep5–8 extensions (std_2x2_iterative, std_2x2_ppo_clip, and 7 static-pool hybrid stabilization arms) using the same Halo code and OpenRouter judge.

## Limitations

- We trained one model on German legal case analysis. We have yet to test legal research on a laptop or measure the memory and latency requirements of that workflow.
- The same judge evaluated the training and held-out answers, so the results could reflect its preferences. We used disjoint cases and a different checklist for each case.
- At the same rollout budget, the one-pass run completed five epochs and the two-pass run completed nine. Both reset the optimizer each epoch.
- On OpenRouter, qwen4-35b-a3b and inkling-2-mini ran with reasoning disabled because unconstrained reasoning exceeded the 6,144-token cap.

## References

1. GRPO: Z. Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
2. Dr. GRPO: Z. Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*, 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
3. DAPO: Q. Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
4. Rubrics as Rewards: A. Gunjal et al., *Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains*, 2025. [arXiv:2507.17746](https://arxiv.org/abs/2507.17746)
5. PPO: J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
6. REINFORCE: R. J. Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning 8(3–4):229–256, 1992.
7. LoRA: E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
8. Qwen3: A. Yang et al., *Qwen3 Technical Report*, 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

## Appendix. Training runs

Epoch numbering starts at zero. Epoch 4 is the fifth pass, and epoch 8 is the ninth. The table reports 15 trained checkpoints and the original instruction-tuned model. The Items column gives the weighted share of checklist criteria satisfied before penalties. Wins, ties and losses compare each run with the original 8B model across 40 cases. We set the holistic grading weight to zero.

| Arm & Epoch | Rollouts Used | Reward (N=120) | Change from original 8B | Items | Words | Paired t (n=40) | W / T / L |
|---|---:|---:|---:|---:|---:|---:|---:|
| **std_2x2_iterative ep8** | **3,600** | **0.2722** | **+0.1166 (+74.9%)** | **31.2%** | **635** | **+5.19** | **31 / 1 / 8** |
| off_policy ep4 | 720 | 0.2300 | +0.0744 (+47.8%) | 26.0% | 655 | +3.81 | 29 / 1 / 10 |
| standard on-policy ep4 | 3,600 | 0.2170 | +0.0614 (+39.5%) | 25.3% | 635 | +2.61 | 27 / 3 / 10 |
| hybrid_k1_minlogp1 ep4 | 1,200 | 0.2054 | +0.0498 (+32.0%) | 23.6% | 641 | +3.34 | 28 / 1 / 11 |
| hybrid_k1_prob_weighted ep4 | 1,200 | 0.1957 | +0.0401 (+25.7%) | 23.5% | 673 | +2.72 | 25 / 2 / 13 |
| hybrid_k1_ppo_clip_wide ep4 | 1,200 | 0.1945 | +0.0388 (+24.9%) | 22.9% | 646 | +2.17 | 24 / 1 / 15 |
| std_2x2_ppo_clip ep8 | 3,600 | 0.1844 | +0.0288 (+18.5%) | 21.9% | 630 | +1.75 | 24 / 3 / 13 |
| hybrid_k1_ppo_clip ep4 / ep8 | 1,200 / 1,680 | 0.1685 / 0.1681 | +8.3% / +8.0% | 20.3% | 643 | +0.91 / +0.93 | 20 / 1 / 19 |
| **Original instruction-tuned Qwen/Qwen3-8B** | 0 | **0.1556** | 0.0000 | 19.1% | 658 | — | — |
| hybrid_k1_minlogp1 ep8 | 1,680 | 0.1510 | −0.0047 (−3.0%) | 18.1% | 702 | −0.30 | 19 / 1 / 20 |
| hybrid_k1_ppo_clip_wide ep8 | 1,680 | 0.1459 | −0.0097 (−6.2%) | 17.8% | 734 | −0.51 | 15 / 3 / 22 |
| hybrid_k1_prob_weighted ep8 | 1,680 | 0.1074 | −0.0483 (−31.0%) | 12.8% | 775 | −2.13 | 9 / 6 / 25 |
| hybrid_k1 ep8 | 1,680 | 0.0895 | −0.0661 (−42.5%) | 10.9% | 586 | −2.97 | 11 / 1 / 28 |
| hybrid_k2 ep8 | 2,640 | 0.0144 | −0.1413 (−90.8%) | 2.1% | 348 | −8.74 | 1 / 2 / 37 |
| hybrid_k1_keep_pitfalls ep8 | 1,680 | 0.0095 | −0.1461 (−93.9%) | 1.1% | 236 | −8.11 | 2 / 3 / 35 |

### What else did we try?

We tripled the learning rate in the one-pass run. On a smaller comparison with 60 answers, the mean score changed from 0.2301 to 0.2272. The LoRA weight norm grew from 2.39 to 6.13.

We also tried pruning checklist items as the model mastered them, while keeping the original training answers. The three original pruning variants all scored below 0.10 at epoch 8. In the fixed-batch run, the measured KL divergence increased from 0.24 at epoch 5 to 7.79 at epoch 8. These observations give us little basis for picking a universal KL threshold.

With asymmetric PPO clipping, the one-probe variant scored 0.1685 at epoch 4 and 0.1681 at epoch 8. Adding the same clipping to the two-pass schedule reduced the score from 0.2722 to 0.1844.

### Implementation in Halo

We made three changes to Halo for these experiments.

1. We added a ppo_clip policy-gradient formulation with asymmetric clip bounds (ppo_clip_low and ppo_clip_high, following DAPO) in halo/configs/grpo_offline.py, halo/trainers/grpo/objective/offline_loss.py, and halo/trainers/grpo/offline/trainer.py, with CPU unit tests in tests/cpu/grpo/test_offline_grpo_ppo_clip.py.
2. We implemented structured rubric grading and iterative checklist pruning in halo/rewards/rubric_adaptive.py, with unit tests in tests/cpu/rewards/test_rubric_adaptive.py and test_rubric_adaptive_v2.py.
3. We implemented multi-pass training and multi-GPU rollout generation in scripts/training/grpo/ using hybrid_rubric.py, run_std_2x2_ext.py, run_hybrid_ep1_to_8.py and sharded_rollouts.py. We evaluated the answers with scripts/eval/eval_heldout_rubric.py and analyze_campaign_n120.py. We measured the alignment of the LoRA updates with scripts/eval/forensics_modal.py.

### Shared training settings

Every training arm in our study starts from the same shared epoch-0 LoRA checkpoint trained with Halo's OfflineGRPOTrainer using z-normalized advantages, Dr. GRPO loss normalization, light KL regularization, and 6 rollouts per task (see the model card for the full settings). From epoch 1 onward, the arms test two distinct ways to use rollouts more effectively.

### Rubric-adaptive pruning (hybrid_k1, hybrid_k2, hybrid_k1_keep_pitfalls)

If regenerating 720 rollouts every epoch is slow, can we keep the initial epoch-0 rollout pool and update only the grading rubric as the model improves? In each hybrid epoch, the policy generates just k = 1 or k = 2 probe rollouts per task, or 120 to 240 completions instead of 720. The judge compares each probe answer against the task's current checklist and marks solved criteria, along with reliably avoided pitfalls, as addressed.

Solved items drop out of the active checklist. We then re-score the stored epoch-0 rollout pool on the shorter checklist, only for tasks whose rubric changed, reusing cached rewards everywhere else. In hybrid_k1, epoch 1 pruned 167 pitfall items right away, so we also tested hybrid_k1_keep_pitfalls (with never-prune-pitfalls enabled), which keeps every negative pitfall check active while pruning mastered positive items. With one probe per case, we needed 120 fresh answers per epoch. With two probes, we needed 240. Neither variant sustained its early gains.
