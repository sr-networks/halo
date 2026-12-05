#!/usr/bin/env python
"""Evaluate a base model or Halo LoRA adapter on the 15 Benchathon cases with the 10-dimension BenGER rubric."""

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
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.rewards.rubric_adaptive import (
    BENGER_DIMENSIONS,
    DEFAULT_BENGER_JUDGE_MODEL,
    DEFAULT_OPENROUTER_URL,
    score_many_benger,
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
    rows: list[dict[str, Any]],
    samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    seed: int,
    enable_thinking: bool,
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
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    model.config.use_cache = True

    work = [
        (row, sample_idx, render_prompt(tokenizer, row["messages"], enable_thinking=enable_thinking))
        for row in rows
        for sample_idx in range(samples)
    ]
    outputs: list[tuple[dict[str, Any], int, str]] = []
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(work), batch_size):
            chunk = work[start : start + batch_size]
            encoded = tokenizer(
                [text for _, _, text in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3584,
            )
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            prompt_len = encoded["input_ids"].shape[1]
            gen = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=top_p if temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            decoded = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
            for (row, sample_idx, _), text in zip(chunk, decoded, strict=True):
                outputs.append((row, sample_idx, strip_thinking(text)))

    logger.info("Generated %d Benchathon answers in %.1fs (adapter=%s)", len(outputs), time.time() - t0, adapter_path or "base")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--rows-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", default="model")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--judge-model", default=DEFAULT_BENGER_JUDGE_MODEL)
    parser.add_argument("--judge-url", default=DEFAULT_OPENROUTER_URL)
    parser.add_argument("--judge-concurrency", type=int, default=8)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-reasoning-effort", default="off")
    args = parser.parse_args()

    rows = load_jsonl(args.rows_jsonl)
    generated = generate_answers(
        model_name=args.model,
        adapter_path=args.adapter,
        rows=rows,
        samples=args.samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
    )

    judge_items = [
        (row["ground_truth"]["sachverhalt"], row["ground_truth"]["musterloesung"], ans)
        for row, _, ans in generated
    ]
    judged = asyncio.run(
        score_many_benger(
            judge_items,
            model=args.judge_model,
            url=args.judge_url,
            concurrency=args.judge_concurrency,
            temperature=args.judge_temperature,
            reasoning_effort=None if args.judge_reasoning_effort == "off" else args.judge_reasoning_effort,
        )
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for (row, sample_idx, ans), (score, dims, meta) in zip(generated, judged, strict=True):
        records.append(
            {
                "label": args.label,
                "row_id": row["input_metadata"]["row_id"],
                "domain": row["input_metadata"].get("dataset_info", {}).get("bereich", ""),
                "sample": sample_idx,
                "score": score,
                "dims": dims,
                "valid": bool(meta.get("valid", False)),
                "words": int(meta.get("words", len(ans.split()))),
                "passed": score >= 50.0,
                "judge_cost_usd": float(meta.get("usage", {}).get("cost", 0.0) or 0.0),
                "overall_assessment": meta.get("overall_assessment", ""),
                "answer": ans,
            }
        )

    out_jsonl = args.out_dir / f"benchathon_{args.label}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    valid = [r for r in records if r["valid"]]
    scores = [r["score"] for r in valid]
    dim_means = {
        dim: statistics.mean(r["dims"][dim] for r in valid if dim in r["dims"])
        for dim in BENGER_DIMENSIONS
        if any(dim in r["dims"] for r in valid)
    }
    by_case: dict[str, list[float]] = {}
    for rec in valid:
        by_case.setdefault(rec["row_id"], []).append(rec["score"])
    case_means = {cid: statistics.mean(vals) for cid, vals in sorted(by_case.items())}

    summary = {
        "label": args.label,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "judge_model": args.judge_model,
        "samples_per_case": args.samples,
        "total_answers": len(records),
        "valid_judged": len(valid),
        "mean_score": statistics.mean(scores) if scores else 0.0,
        "median_score": statistics.median(scores) if scores else 0.0,
        "stdev_score": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        "pass_rate": sum(s >= 50.0 for s in scores) / len(scores) if scores else 0.0,
        "mean_words": statistics.mean(r["words"] for r in valid) if valid else 0.0,
        "judge_cost_usd": sum(r["judge_cost_usd"] for r in records),
        "dim_means": dim_means,
        "case_means": case_means,
    }
    summary_path = args.out_dir / f"benchathon_{args.label}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[%s] Benchathon 15-case mean=%.2f median=%.2f pass_rate=%.1f%% words=%.0f cost=$%.4f",
        args.label,
        summary["mean_score"],
        summary["median_score"],
        100.0 * summary["pass_rate"],
        summary["mean_words"],
        summary["judge_cost_usd"],
    )


if __name__ == "__main__":
    main()
