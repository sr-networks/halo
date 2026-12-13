# X Post Drafts — Halo Competition (`ft-hf`)

Replace `<WRITEUP_URL>` with the public HuggingFace Space or Lovable writeup URL before posting, and record the final X post URL in `competition/submission.yaml` under `finetune.post`.

## Option 1: Single Post (fits standard 280-character limit incl. 23-char t.co URL)

```text
We post-trained Qwen3-8B on German law with Halo Offline GRPO to beat Qwen3-32B (4x larger).

40 disjoint cases x 3 (N=120):
- Qwen3-8B base: 0.1556
- Qwen3-32B base: 0.2150
- Ours (8B LoRA): 0.2722 (+75%, t=+5.19)

Writeup, 15-arm study & code: <WRITEUP_URL>
```

## Option 2: Full Post (X Premium / Thread)

```text
Making Qwen3-8B beat Qwen3-32B on German law with Halo Offline GRPO.

For the White Circle Halo Competition, we post-trained Qwen3-8B (thinking mode, LoRA r=32) on 120 German legal case-analysis tasks graded with binary legal checklists via OpenRouter (Muse Spark) and trained on Modal (H200) + Slurm.

On 40 disjoint held-out cases x 3 samples (N=120), same judge, no length inflation (635 vs 658 words):
- GPT-OSS-20B: 0.1398
- Qwen3-8B base: 0.1556
- Qwen3-30B-A3B: 0.1973
- Qwen3-32B base: 0.2150
- Qwen3-14B base: 0.2267
- Ours (Qwen3-8B LoRA, 2-pass refresh): 0.2722 (+74.9%, t=+5.19, 31/40 cases)
- Inkling-2-Mini (no-think): 0.2987 (statistical parity, t=-0.81)

What surprised us across 15 N=120 arms and LoRA-geometry forensics:
- Static off-policy and rubric-pruning arms peak early, then collapse past KL ~0.50.
- Adding PPO ratio clipping to Halo's OfflineGRPOTrainer stops collapse, but over-damps learning (0.1844 vs 0.2722).
- Simple 2-pass periodic rollout refresh beats 1-pass on-policy (0.2722 vs 0.2170, t=+2.25) at the exact same 3,600-rollout budget.

Full writeup, checkpoint, datasets, and code: <WRITEUP_URL>
```
