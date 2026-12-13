# X Post Drafts — Halo Competition (`ft-hf`)

Attach `competition/assets/heldout_n120_bar_chart.png` (16:9, 5 headline numbers) as the post image, replace `<WRITEUP_URL>` with your public HuggingFace Space or Lovable writeup URL, post from your X account, and paste the live X post URL into `competition/submission.yaml` under `finetune.post`.

## Option 1: Single Post (standard 280-char limit + attached chart)

```text
In regulated fields like law, confidential case files often cannot leave a firm's hardware.

We post-trained Qwen3-8B with Halo Offline GRPO on German law to beat the 4x larger Qwen3-32B (+75%, t=+5.19 on 40 disjoint cases x 3).

Writeup, checkpoint, datasets & code: <WRITEUP_URL>
```

## Option 2: Longer Post (X Premium / Thread + attached chart)

```text
Making Qwen3-8B beat Qwen3-32B on German law with Halo Offline GRPO.

In regulated domains like law, running strong small models locally on a private laptop matters because client facts often cannot be sent to cloud APIs. For the White Circle Halo Competition, we post-trained Qwen3-8B (thinking mode, attention-only LoRA r=32) on 120 synthetic BGH-derived German legal tasks using Halo on Modal (H200) + Slurm and binary checklist grading via OpenRouter (Muse Spark).

On 40 disjoint held-out cases x 3 samples (N=120, same judge, no length inflation: 635 vs 658 words), our 8B model climbs from 0.1556 to 0.2722 (+74.9%, t=+5.19, 31/40 cases) — beating Qwen3-32B (0.2150, t=+2.04) and 1-pass on-policy GRPO (0.2170, t=+2.25) at the same 3,600-rollout budget (chart attached).

Three takeaways from our 15-arm study and LoRA-geometry forensics:
- Static off-policy and rubric-pruning arms peak early, then collapse past KL ~0.50.
- Asymmetric PPO clipping in Halo's OfflineGRPOTrainer stops collapse, but over-damps learning (0.1844 vs 0.2722).
- Simple 2-pass periodic rollout refresh keeps KL low (0.06) while preserving multi-pass update alignment.

Full writeup, checkpoint, datasets, and code: <WRITEUP_URL>
```
