# X Post Drafts — Halo Competition (`ft-hf`)

Attach `competition/assets/heldout_n120_bar_chart.png` (16:9, seven scores) as the post image, replace `https://huggingface.co/spaces/StenRuediger/qwen3-8b-german-law-halo-grpo` with your public HuggingFace Space or Lovable writeup URL, post from your X account, and paste the live X post URL into `competition/submission.yaml` under `finetune.post`.

## Option 1: Single Post (standard 280-char limit + attached chart)

```text
Making Qwen3-8B Beat Qwen3-32B on German Law with Halo Offline GRPO

Could lawyers research on their own laptops? We trained Qwen3-8B on 120 German legal cases: its score on 40 held-out cases rose 74.9% (0.1556 to 0.2722), beating Qwen3-32B (0.2150).

https://huggingface.co/spaces/StenRuediger/qwen3-8b-german-law-halo-grpo
```

## Option 2: Longer Post (X Premium / Thread + attached chart)

```text
Making Qwen3-8B Beat Qwen3-32B on German Law with Halo Offline GRPO

How many times should you train a language model on the same answers?

We explored this question for the White Circle Halo Competition. We chose German law because even a research question can reveal confidential client details. Small, specialized models could help lawyers work on their own laptops.

We used Halo GRPO to train an attention-only LoRA adapter for the instruction-tuned Qwen3-8B. For each of 120 synthetic cases based on German court decisions, we generated six answers and graded them against a checklist. That gave us 720 rollouts per batch.

Reusing a batch is standard practice in PPO and GRPO. We tested how often to replace it. Starting with one shared pass, we trained twice on each of four new batches. That gave us nine training passes from 3,600 fresh answers. Generating new answers for every pass would have required 6,480.

We also ran a one-pass comparison. Both schedules generated and graded 3,600 answers. The one-pass run completed five training passes and scored 0.2170. The two-pass run completed nine and scored 0.2722.

On 40 held-out cases with three answers each, our 8B model improved 74.9% over its original score of 0.1556. The original instruction-tuned Qwen3-32B scored 0.2150. Inkling 2 Mini scored 0.2987 with reasoning disabled.

The writeup includes the code, checkpoint, datasets and results for all 15 checkpoints.

https://huggingface.co/spaces/StenRuediger/qwen3-8b-german-law-halo-grpo
```
