#!/usr/bin/env python
"""Multi-GPU data-parallel rollout generation via independent per-GPU worker subprocesses.

Shards remaining (uncheckpointed) prompts round-robin across visible GPUs, resumes cleanly from a
single-GPU ``rollouts_partial.json`` checkpoint, checkpoints each shard atomically after every chunk,
and merges completions back in deterministic global prompt order.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def resolve_visible_gpus() -> list[str]:
    """Return the physical GPU IDs allocated to this process."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        gpus = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if gpus:
            return gpus
    return ["0"]


def load_partial_checkpoint(
    checkpoint_path: Path | None,
    *,
    num_tasks: int,
    total_prompts: int,
) -> tuple[int, list[list[str]]]:
    """Load a compatible single-GPU ``rollouts_partial.json`` checkpoint if present."""
    results: list[list[str]] = [[] for _ in range(num_tasks)]
    if checkpoint_path is None or not checkpoint_path.exists():
        return 0, results
    ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    saved_results = ckpt.get("results")
    saved_done = int(ckpt.get("done_prompts", 0))
    if isinstance(saved_results, list) and len(saved_results) == num_tasks and 0 < saved_done <= total_prompts:
        return saved_done, saved_results
    return 0, results


def build_remaining_shards(
    *,
    tasks: list[dict[str, Any]],
    num_samples: int,
    start_offset: int,
    num_workers: int,
) -> list[list[dict[str, Any]]]:
    """Partition remaining expanded prompt slots round-robin across ``num_workers`` shards."""
    expanded: list[dict[str, Any]] = [
        {"global_idx": task_idx * num_samples + sample_idx, "task_idx": task_idx, "messages": task["messages"]}
        for task_idx, task in enumerate(tasks)
        for sample_idx in range(num_samples)
    ]
    remaining = expanded[start_offset:]
    if not remaining:
        return []
    worker_count = min(max(1, num_workers), len(remaining))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(worker_count)]
    for pos, item in enumerate(remaining):
        shards[pos % worker_count].append(item)
    return shards


def merge_shard_outputs(
    *,
    base_results: list[list[str]],
    shard_records: list[dict[str, Any]],
    num_samples: int,
) -> list[list[str]]:
    """Merge worker completions into ``base_results`` ordered by ``global_idx`` and validate counts."""
    merged = [list(row) for row in base_results]
    for rec in sorted(shard_records, key=lambda r: int(r["global_idx"])):
        merged[int(rec["task_idx"])].append(str(rec["answer"]).strip())
    bad = [(idx, len(row)) for idx, row in enumerate(merged) if len(row) != num_samples]
    if bad:
        raise RuntimeError(f"Merged rollout count mismatch (expected {num_samples} per task): {bad[:5]}")
    return merged


def generate_rollouts_sharded(
    *,
    model_name_or_path: str,
    adapter_path: Path | None,
    tasks: list[dict[str, Any]],
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    batch_size: int,
    seed: int,
    enable_thinking: bool,
    cuda_graph_rollouts: bool = True,
    checkpoint_path: Path | None = None,
    gpu_ids: list[str] | None = None,
) -> list[list[str]]:
    """Generate rollouts across multiple GPUs using one isolated subprocess per GPU."""
    gpus = gpu_ids if gpu_ids is not None else resolve_visible_gpus()
    total_prompts = len(tasks) * num_samples
    start_offset, base_results = load_partial_checkpoint(
        checkpoint_path,
        num_tasks=len(tasks),
        total_prompts=total_prompts,
    )
    if start_offset > 0:
        logger.info(
            "Resuming sharded rollout generation from %d/%d prompts (%s)",
            start_offset,
            total_prompts,
            checkpoint_path,
        )
    if start_offset >= total_prompts:
        return merge_shard_outputs(base_results=base_results, shard_records=[], num_samples=num_samples)

    shards = build_remaining_shards(
        tasks=tasks,
        num_samples=num_samples,
        start_offset=start_offset,
        num_workers=len(gpus),
    )
    shard_dir = (
        checkpoint_path.parent / f"{checkpoint_path.stem}_shards"
        if checkpoint_path is not None
        else Path("/tmp") / f"halo_rollout_shards_{os.getpid()}"
    )
    shard_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    procs: list[tuple[int, str, subprocess.Popen[bytes], Path]] = []
    done_files: list[Path] = []

    for shard_idx, items in enumerate(shards):
        manifest_path = shard_dir / f"shard_{shard_idx}_manifest.json"
        done_path = shard_dir / f"shard_{shard_idx}_done.json"
        partial_path = shard_dir / f"shard_{shard_idx}_partial.json"
        done_files.append(done_path)

        if done_path.exists():
            existing = json.loads(done_path.read_text(encoding="utf-8"))
            if isinstance(existing, list) and len(existing) == len(items):
                logger.info("Reusing completed shard %d/%d (%d prompts)", shard_idx + 1, len(shards), len(items))
                continue

        manifest_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        gpu_id = gpus[shard_idx]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            "--manifest",
            str(manifest_path),
            "--partial-out",
            str(partial_path),
            "--done-out",
            str(done_path),
            "--model",
            model_name_or_path,
            "--max-new-tokens",
            str(max_new_tokens),
            "--temperature",
            str(temperature),
            "--top-p",
            str(top_p),
            "--top-k",
            str(top_k),
            "--batch-size",
            str(batch_size),
            "--seed",
            str(seed + shard_idx * 1009),
            "--shard-label",
            f"gpu{gpu_id}-s{shard_idx + 1}/{len(shards)}",
        ]
        if adapter_path is not None:
            cmd.extend(["--adapter", str(adapter_path)])
        if enable_thinking:
            cmd.append("--enable-thinking")
        if not cuda_graph_rollouts:
            cmd.append("--no-cuda-graph-rollouts")

        logger.info(
            "Launching rollout worker %d/%d on GPU %s (%d prompts, batch_size=%d)",
            shard_idx + 1,
            len(shards),
            gpu_id,
            len(items),
            batch_size,
        )
        procs.append((shard_idx, gpu_id, subprocess.Popen(cmd, env=env), done_path))

    failed: list[str] = []
    for shard_idx, gpu_id, proc, _ in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append(f"shard {shard_idx} (GPU {gpu_id}) exited with code {rc}")
    if failed:
        raise RuntimeError("Sharded rollout generation failed: " + "; ".join(failed))

    all_records: list[dict[str, Any]] = []
    for done_path in done_files:
        all_records.extend(json.loads(done_path.read_text(encoding="utf-8")))

    merged = merge_shard_outputs(base_results=base_results, shard_records=all_records, num_samples=num_samples)
    logger.info(
        "Completed sharded rollout generation: %d new prompts across %d GPUs in %.1fs (total=%d/%d)",
        len(all_records),
        len(shards),
        time.time() - t0,
        total_prompts,
        total_prompts,
    )
    shutil.rmtree(shard_dir, ignore_errors=True)
    return merged


def _run_worker(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, CompileConfig  # noqa: PLC0415

    from scripts.training.grpo.hybrid_rubric import render_prompt_text  # noqa: PLC0415

    items: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    start_idx = 0
    if args.partial_out.exists():
        saved = json.loads(args.partial_out.read_text(encoding="utf-8"))
        if isinstance(saved, list) and 0 < len(saved) <= len(items):
            records = saved
            start_idx = len(saved)
            logger.info("[%s] Resuming shard from %d/%d prompts", args.shard_label, start_idx, len(items))

    if start_idx >= len(items):
        tmp = args.done_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        tmp.replace(args.done_out)
        return

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    model.eval()
    model.config.use_cache = True

    gen_kwargs: dict[str, Any] = {}
    if not args.no_cuda_graph_rollouts and torch.cuda.is_available():
        gen_kwargs["cache_implementation"] = "static"
        gen_kwargs["compile_config"] = CompileConfig(mode="reduce-overhead")

    rendered = [render_prompt_text(tokenizer, item["messages"], enable_thinking=args.enable_thinking) for item in items]
    t0 = time.time()
    n_hit_cap = 0
    total_chunks = (len(items) + args.batch_size - 1) // args.batch_size

    with torch.inference_mode():
        for start in range(start_idx, len(items), args.batch_size):
            chunk_t0 = time.time()
            chunk_items = items[start : start + args.batch_size]
            batch_texts = rendered[start : start + args.batch_size]
            encoded = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=4608)
            encoded = {key: val.to(model.device) for key, val in encoded.items()}
            prompt_len = encoded["input_ids"].shape[1]
            sample_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0.0,
                "temperature": args.temperature if args.temperature > 0.0 else None,
                "top_p": args.top_p if args.temperature > 0.0 else None,
                "top_k": args.top_k if args.temperature > 0.0 and args.top_k > 0 else None,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            try:
                generated = model.generate(**encoded, **sample_kwargs, **gen_kwargs)
            except Exception as exc:  # noqa: BLE001
                if not gen_kwargs:
                    raise
                logger.warning("[%s] CUDA-graph decode failed (%s); falling back to eager SDPA.", args.shard_label, exc)
                gen_kwargs = {}
                generated = model.generate(**encoded, **sample_kwargs)

            new_tokens = generated[:, prompt_len:]
            eos_ids = tokenizer.eos_token_id
            eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else ({eos_ids} if eos_ids is not None else set())
            pad_id = tokenizer.pad_token_id
            for row_toks in new_tokens:
                non_pad = int((row_toks != pad_id).sum().item()) if pad_id is not None else int(row_toks.numel())
                has_eos = any(int(t) in eos_set for t in row_toks.tolist())
                if non_pad >= args.max_new_tokens and not has_eos:
                    n_hit_cap += 1
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for item, answer in zip(chunk_items, decoded, strict=True):
                records.append(
                    {
                        "global_idx": item["global_idx"],
                        "task_idx": item["task_idx"],
                        "answer": answer.strip(),
                    }
                )
            done = start + len(chunk_items)
            chunk_idx = (done + args.batch_size - 1) // args.batch_size
            logger.info(
                "[%s] chunk %d/%d (%d/%d prompts) finished in %.1fs (elapsed=%.1fs)",
                args.shard_label,
                chunk_idx,
                total_chunks,
                done,
                len(items),
                time.time() - chunk_t0,
                time.time() - t0,
            )
            tmp = args.partial_out.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            tmp.replace(args.partial_out)

    tmp_done = args.done_out.with_suffix(".tmp")
    tmp_done.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    tmp_done.replace(args.done_out)
    logger.info(
        "[%s] Done: %d prompts in %.1fs (cuda_graph=%s, truncated=%d/%d)",
        args.shard_label,
        len(items),
        time.time() - t0,
        bool(gen_kwargs),
        n_hit_cap,
        len(items),
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", action="store_true", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--partial-out", type=Path, required=True)
    p.add_argument("--done-out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--max-new-tokens", type=int, default=6144)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--no-cuda-graph-rollouts", action="store_true")
    p.add_argument("--shard-label", default="worker")
    _run_worker(p.parse_args())


if __name__ == "__main__":
    main()
