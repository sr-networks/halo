# Two-pass offline GRPO for German legal cases

Team lead: @sr-networks
We entered `ft-hf` with `Qwen/Qwen3-8B` and the Modal and OpenRouter partner tracks.
The final branch is [work](https://github.com/sr-networks/halo/tree/work).
The [writeup](https://huggingface.co/spaces/StenRuediger/qwen3-8b-german-law-halo-grpo) and [X post](https://x.com/StenRuediger/status/2132225369860444163) link the public work.

## Method and result

We wanted to get more use from each graded answer. We trained an attention LoRA with Halo’s
`OfflineGRPOTrainer` on 120 synthetic German legal problems. After one initial pass, we
refreshed the answers every two passes. This used 3,600 rollouts across nine epochs.
At the same rollout budget, refreshing every pass scored 0.2170.

On 40 held-out cases the mean rubric score rose from **0.1556 to 0.2722**.
The adapter won 31 cases, tied one and lost eight. Each model generated three answers per
case in thinking mode under seed 42. The comparisons use the case means. We used the
same cases to select variants and the same Muse Spark judge during training and evaluation.
We did not measure variability across independent seeds.

## Reproduction

Run these commands from the submitted checkout in the Halo 1.3.0 Hopper image.

```bash
python -m competition.reproduce verify
python -m competition.reproduce train
python -m competition.reproduce eval --base --seed 42
python -m competition.reproduce eval --seed 42
```

The first command rebuilds both splits, checks all batches and rescores the saved grades.
The manifest’s shorter `run.command` checks the arithmetic on either code revision.
Training starts from public weights and uses the original scored batches on one H200.
For a fresh paired comparison, run `python -m competition.reproduce eval --both --seeds 42 43 44`.
All live evaluations require `OPENROUTER_API_KEY` and incur judge usage.
The [manifest](submission.yaml) lists the model, datasets and reused work, including
Dr. GRPO, Rubrics as Rewards and our earlier synthesis from published BGH decisions.

## Acknowledgment

- Rules read and accepted by: @sr-networks, 2026-12-03.
