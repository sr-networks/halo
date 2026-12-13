#!/usr/bin/env python
"""Evaluate a base model or Halo LoRA adapter on held-out tasks with their task-specific checklists."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, CompileConfig

from halo.rewards.rubric_adaptive import (
    DEFAULT_OPENROUTER_URL,
    DEFAULT_RUBRIC_JUDGE_MODEL,
    score_many_completions,
    strip_thinking,
)

logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def render_prompt(tokenizer: Any, messages: list[dict[str, str]], *, enable_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_answers(
    *,
    model_name: str,
    adapter_path: Path | None,
    tasks: list[dict[str, Any]],
    samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    batch_size: int,
    seed: int,
    enable_thinking: bool,
    cuda_graph_rollouts: bool = True,
) -> list[tuple[dict[str, Any], int, str]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path)).merge_and_unload()
    model.eval()
    model.config.use_cache = True

    gen_kwargs: dict[str, Any] = {}
    if cuda_graph_rollouts and torch.cuda.is_available():
        gen_kwargs["cache_implementation"] = "static"
        gen_kwargs["compile_config"] = CompileConfig(mode="reduce-overhead")

    work = [
        (task, sample_idx, render_prompt(tokenizer, task["messages"], enable_thinking=enable_thinking))
        for task in tasks
        for sample_idx in range(samples)
    ]
    outputs: list[tuple[dict[str, Any], int, str]] = []
    t0 = time.time()
    n_hit_cap = 0
    with torch.inference_mode():
        for start in range(0, len(work), batch_size):
            chunk = work[start : start + batch_size]
            encoded = tokenizer(
                [text for _, _, text in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4608,
            )
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            prompt_len = encoded["input_ids"].shape[1]
            sample_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "temperature": temperature if temperature > 0.0 else None,
                "top_p": top_p if temperature > 0.0 else None,
                "top_k": top_k if temperature > 0.0 and top_k > 0 else None,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            try:
                gen = model.generate(**encoded, **sample_kwargs, **gen_kwargs)
            except Exception as exc:  # noqa: BLE001
                if not gen_kwargs:
                    raise
                logger.warning("CUDA-graph static eval decode failed (%s); falling back to eager SDPA.", exc)
                gen_kwargs = {}
                gen = model.generate(**encoded, **sample_kwargs)
            new_tokens = gen[:, prompt_len:]
            eos_ids = tokenizer.eos_token_id
            eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else ({eos_ids} if eos_ids is not None else set())
            pad_id = tokenizer.pad_token_id
            for row_toks in new_tokens:
                non_pad = int((row_toks != pad_id).sum().item()) if pad_id is not None else int(row_toks.numel())
                has_eos = any(int(t) in eos_set for t in row_toks.tolist())
                if non_pad >= max_new_tokens and not has_eos:
                    n_hit_cap += 1
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for (task, sample_idx, _), text in zip(chunk, decoded, strict=True):
                outputs.append((task, sample_idx, strip_thinking(text)))

    logger.info(
        "Generated %d held-out answers in %.1fs (adapter=%s, cuda_graph=%s, truncated=%d/%d)",
        len(outputs),
        time.time() - t0,
        adapter_path or "base",
        bool(gen_kwargs),
        n_hit_cap,
        len(outputs),
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--tasks-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", default="model")
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cuda-graph-rollouts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--judge-model", default=DEFAULT_RUBRIC_JUDGE_MODEL)
    parser.add_argument("--judge-url", default=DEFAULT_OPENROUTER_URL)
    parser.add_argument("--judge-concurrency", type=int, default=8)
    parser.add_argument("--judge-reasoning-effort", default="low")
    parser.add_argument("--holistic-weight", type=float, default=0.0)
    args = parser.parse_args()
    if args.temperature is None:
        args.temperature = 0.6 if args.enable_thinking else 0.7
    if args.top_p is None:
        args.top_p = 0.95 if args.enable_thinking else 0.8

    tasks = load_jsonl(args.tasks_jsonl)
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    generated = generate_answers(
        model_name=args.model,
        adapter_path=args.adapter,
        tasks=tasks,
        samples=args.samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        batch_size=args.batch_size,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
        cuda_graph_rollouts=args.cuda_graph_rollouts,
    )

    judge_items = [(task["sachverhalt"], task["checklist"], ans) for task, _, ans in generated]
    judged = asyncio.run(
        score_many_completions(
            judge_items,
            model=args.judge_model,
            url=args.judge_url,
            concurrency=args.judge_concurrency,
            reasoning_effort=args.judge_reasoning_effort,
            holistic_weight=args.holistic_weight,
        )
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for (task, sample_idx, ans), (reward, detail) in zip(generated, judged, strict=True):
        records.append(
            {
                "label": args.label,
                "seed": args.seed,
                "row_id": task["row_id"],
                "domain": task.get("domain", ""),
                "sample": sample_idx,
                "rubric_reward": float(detail.get("checklist_reward", reward)),
                "combined_reward": float(reward),
                "items_frac": float(detail.get("items_frac", 0.0)),
                "pitfalls_hit": int(detail.get("pitfalls_hit", 0)),
                "holistic_score": detail.get("holistic_score"),
                "valid": bool(detail.get("valid", False)),
                "words": int(detail.get("words", len(ans.split()))),
                "judge_cost_usd": float(detail.get("usage", {}).get("cost", 0.0) or 0.0),
                "verdict": detail.get("verdict", {}),
                "answer": ans,
            }
        )

    out_jsonl = args.out_dir / f"heldout_{args.label}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    valid = [r for r in records if r["valid"]]
    rewards = [r["rubric_reward"] for r in valid]
    combined = [r["combined_reward"] for r in valid]
    holistics = [float(r["holistic_score"]) for r in valid if r.get("holistic_score") is not None]
    by_case: dict[str, list[float]] = {}
    by_domain: dict[str, list[float]] = {}
    for rec in valid:
        by_case.setdefault(rec["row_id"], []).append(rec["rubric_reward"])
        by_domain.setdefault(rec["domain"], []).append(rec["rubric_reward"])

    summary = {
        "label": args.label,
        "seed": args.seed,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "judge_model": args.judge_model,
        "num_cases": len(tasks),
        "samples_per_case": args.samples,
        "total_answers": len(records),
        "valid_judged": len(valid),
        "mean_rubric_reward": statistics.mean(rewards) if rewards else 0.0,
        "median_rubric_reward": statistics.median(rewards) if rewards else 0.0,
        "stdev_rubric_reward": statistics.stdev(rewards) if len(rewards) > 1 else 0.0,
        "mean_combined_reward": statistics.mean(combined) if combined else 0.0,
        "mean_items_frac": statistics.mean(r["items_frac"] for r in valid) if valid else 0.0,
        "mean_holistic_score": statistics.mean(holistics) if holistics else None,
        "mean_pitfalls_hit": statistics.mean(r["pitfalls_hit"] for r in valid) if valid else 0.0,
        "mean_words": statistics.mean(r["words"] for r in valid) if valid else 0.0,
        "judge_cost_usd": sum(r["judge_cost_usd"] for r in records),
        "domain_means": {dom: statistics.mean(vals) for dom, vals in sorted(by_domain.items())},
        "case_means": {cid: statistics.mean(vals) for cid, vals in sorted(by_case.items())},
    }
    summary_path = args.out_dir / f"heldout_{args.label}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[%s] Held-out (%d cases x %d) rubric_reward=%.4f (median=%.4f, holistic=%s, words=%.0f, cost=$%.4f)",
        args.label,
        len(tasks),
        args.samples,
        summary["mean_rubric_reward"],
        summary["median_rubric_reward"],
        f"{summary['mean_holistic_score']:.1f}" if summary["mean_holistic_score"] is not None else "n/a",
        summary["mean_words"],
        summary["judge_cost_usd"],
    )


if __name__ == "__main__":
    main()
