#!/usr/bin/env python
"""Iterative rubric-adaptive GRPO driver built on Halo's OfflineGRPOTrainer.

Supports three experimental arms over identical tasks, model, seed, and Halo GRPO updates:
  - standard:   every epoch generates n fresh rollouts from the live policy and grades them on the full rubric.
  - off_policy: generates n rollouts once from the base policy and reuses them with static rewards every epoch.
  - hybrid:     generates n initial rollouts from the base policy; each subsequent epoch runs k (1-2) probe
                rollouts from the current policy, asks the judge LLM to prune rubric items already addressed,
                re-scores the initial off-policy rollouts on the updated rubric, and trains on the updated signal.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import importlib
import json
import logging
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import datasets
import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, CompileConfig, TrainerCallback

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.rewards.rubric_adaptive import (
    DEFAULT_OPENROUTER_URL,
    DEFAULT_RUBRIC_JUDGE_MODEL,
    score_many_completions,
    update_many_rubrics,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from scripts.training.grpo.sharded_rollouts import generate_rollouts_sharded

logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


_STEP_METRIC_MAP: tuple[tuple[str, str], ...] = (
    ("loss", "step/loss"),
    ("grad_norm", "step/grad_norm"),
    ("learning_rate", "step/learning_rate"),
    ("positive/kl_mean", "step/positive_kl_mean"),
    ("positive/kl_max", "step/positive_kl_max"),
    ("negative/kl_mean", "step/negative_kl_mean"),
    ("positive/logps_mean", "step/positive_logps_mean"),
    ("negative/logps_mean", "step/negative_logps_mean"),
    ("positive/pg_objective_mean", "step/positive_pg_objective_mean"),
    ("negative/pg_objective_mean", "step/negative_pg_objective_mean"),
    ("num_unmasked_output_tokens_seen", "step/unmasked_output_tokens"),
)


def _resolve_wandb_run_id(run_dir: Path) -> tuple[str, bool]:
    """Return ``(run_id, created_now)`` persisted at ``run_dir/wandb_run_id.txt`` so all epochs share one W&B run."""
    id_file = run_dir / "wandb_run_id.txt"
    if id_file.exists():
        existing = id_file.read_text(encoding="utf-8").strip()
        if existing:
            return existing, False
    run_id = uuid.uuid4().hex[:12]
    run_dir.mkdir(parents=True, exist_ok=True)
    id_file.write_text(f"{run_id}\n", encoding="utf-8")
    return run_id, True


def _step_log_to_wandb_payload(
    entry: dict[str, Any],
    *,
    epoch: int,
    step_offset: int,
    fallback_step: int | None = None,
) -> dict[str, Any] | None:
    """Convert one HF/Halo trainer log record into a monotonic W&B ``step/*`` payload."""
    if "loss" not in entry and "grad_norm" not in entry:
        return None
    raw_step = entry.get("step", fallback_step)
    if raw_step is None:
        return None
    payload: dict[str, Any] = {
        "train_step": step_offset + int(raw_step),
        "step/epoch": epoch,
    }
    for src_key, dst_key in _STEP_METRIC_MAP:
        val = entry.get(src_key)
        if isinstance(val, (int, float)) and not math.isnan(val) and not math.isinf(val):
            payload[dst_key] = float(val)
    return payload


def _init_live_wandb(
    *,
    enabled: bool,
    entity: str,
    project: str,
    campaign: str,
    arm: str,
    run_id: str,
    config: dict[str, Any] | None = None,
) -> Any | None:
    """Open or resume the single live W&B run for ``<campaign>/<arm>``; never raises on W&B errors."""
    if not enabled or not run_id or not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        wandb = importlib.import_module("wandb")

        run = wandb.init(
            entity=entity,
            project=project,
            id=run_id,
            name=f"{campaign}/{arm}",
            group=campaign,
            job_type=arm,
            tags=["live-sync", campaign, arm],
            config=config or {"campaign": campaign, "arm": arm},
            resume="allow",
            reinit="finish_previous",
        )
        wandb.define_metric("train_step")
        wandb.define_metric("step/*", step_metric="train_step")
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("rubric/*", step_metric="epoch")
        wandb.define_metric("cumulative/*", step_metric="epoch")
        wandb.define_metric("heldout/*", step_metric="epoch")
        return run
    except Exception as exc:
        logger.warning("Live W&B init failed (continuing without live logging): %s", exc)
        return None


def _log_live_wandb_records(
    *,
    enabled: bool,
    entity: str,
    project: str,
    campaign: str,
    arm: str,
    run_id: str,
    records: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> None:
    if not records:
        return
    run = _init_live_wandb(
        enabled=enabled,
        entity=entity,
        project=project,
        campaign=campaign,
        arm=arm,
        run_id=run_id,
        config=config,
    )
    if run is None:
        return
    try:
        for rec in records:
            run.log(rec)
    except Exception as exc:
        logger.warning("Live W&B log failed (continuing): %s", exc)
    finally:
        try:
            run.finish()
        except Exception as exc:
            logger.warning("Live W&B finish failed: %s", exc)


class _LiveWandbStepCallback(TrainerCallback):
    """Stream every optimizer step's loss, grad norm, KL, and log-probs live to W&B."""

    def __init__(self, wb_run: Any, *, epoch: int, step_offset: int) -> None:
        self.wb_run = wb_run
        self.epoch = epoch
        self.step_offset = step_offset

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs or self.wb_run is None:
            return
        payload = _step_log_to_wandb_payload(
            logs,
            epoch=self.epoch,
            step_offset=self.step_offset,
            fallback_step=int(state.global_step),
        )
        if payload is None:
            return
        try:
            self.wb_run.log(payload)
        except Exception as exc:
            logger.warning("Live W&B step log failed at step %s: %s", state.global_step, exc)


def render_prompt_text(tokenizer: Any, messages: list[dict[str, str]], *, enable_thinking: bool = False) -> str:
    """Render a conversation prompt with deterministic thinking toggle for Qwen3-family templates."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def generate_rollouts(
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
) -> list[list[str]]:
    """Generate ``num_samples`` completions per task on GPU using the base model plus optional LoRA adapter."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    )
    if adapter_path is not None:
        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        # Merge LoRA into base weights for inference so CUDA graphs capture a single fused decode graph.
        model = peft_model.merge_and_unload()
    model.eval()
    model.config.use_cache = True

    use_cuda_graphs = cuda_graph_rollouts and torch.cuda.is_available()
    gen_kwargs: dict[str, Any] = {}
    if use_cuda_graphs:
        gen_kwargs["cache_implementation"] = "static"
        gen_kwargs["compile_config"] = CompileConfig(mode="reduce-overhead")

    prompts = [render_prompt_text(tokenizer, task["messages"], enable_thinking=enable_thinking) for task in tasks]
    expanded_prompts: list[tuple[int, str]] = [
        (task_idx, prompt_text) for task_idx, prompt_text in enumerate(prompts) for _ in range(num_samples)
    ]
    results: list[list[str]] = [[] for _ in tasks]
    start_offset = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        saved_results = ckpt.get("results")
        saved_done = int(ckpt.get("done_prompts", 0))
        if isinstance(saved_results, list) and len(saved_results) == len(tasks) and 0 < saved_done <= len(expanded_prompts):
            results = saved_results
            start_offset = saved_done
            logger.info("Resuming rollout generation from %d/%d prompts (%s)", start_offset, len(expanded_prompts), checkpoint_path)

    t0 = time.time()
    n_hit_cap = 0
    total_chunks = (len(expanded_prompts) + batch_size - 1) // batch_size
    with torch.inference_mode():
        for start in range(start_offset, len(expanded_prompts), batch_size):
            chunk_t0 = time.time()
            chunk = expanded_prompts[start : start + batch_size]
            batch_texts = [text for _, text in chunk]
            encoded = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=4608)
            encoded = {key: val.to(model.device) for key, val in encoded.items()}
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
                generated = model.generate(**encoded, **sample_kwargs, **gen_kwargs)
            except Exception as exc:  # noqa: BLE001
                if not gen_kwargs:
                    raise
                logger.warning("CUDA-graph static decode failed (%s); falling back to eager SDPA.", exc)
                gen_kwargs = {}
                generated = model.generate(**encoded, **sample_kwargs)
            new_tokens = generated[:, prompt_len:]
            eos_ids = tokenizer.eos_token_id
            eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else ({eos_ids} if eos_ids is not None else set())
            pad_id = tokenizer.pad_token_id
            for row_toks in new_tokens:
                non_pad = int((row_toks != pad_id).sum().item()) if pad_id is not None else int(row_toks.numel())
                has_eos = any(int(t) in eos_set for t in row_toks.tolist())
                if non_pad >= max_new_tokens and not has_eos:
                    n_hit_cap += 1
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for (task_idx, _), answer in zip(chunk, decoded, strict=True):
                # Keep full completion (including any <think>...</think> block) for exact policy log-prob training;
                # rubric_adaptive strips thinking blocks before sending answers to the judge.
                results[task_idx].append(answer.strip())
            done_prompts = start + len(chunk)
            chunk_idx = (done_prompts + batch_size - 1) // batch_size
            logger.info(
                "Rollout chunk %d/%d (%d/%d prompts) finished in %.1fs (elapsed=%.1fs)",
                chunk_idx,
                total_chunks,
                done_prompts,
                len(expanded_prompts),
                time.time() - chunk_t0,
                time.time() - t0,
            )
            if checkpoint_path is not None:
                tmp = checkpoint_path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps({"done_prompts": done_prompts, "results": results}, ensure_ascii=False),
                    encoding="utf-8",
                )
                tmp.replace(checkpoint_path)

    elapsed = time.time() - t0
    logger.info(
        "Generated %d rollouts (%d tasks x %d) in %.1fs (adapter=%s, cuda_graph=%s, truncated=%d/%d)",
        len(expanded_prompts),
        len(tasks),
        num_samples,
        elapsed,
        adapter_path or "base",
        bool(gen_kwargs),
        n_hit_cap,
        len(expanded_prompts),
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def train_one_halo_epoch(
    *,
    model_name_or_path: str,
    prev_adapter_path: Path | None,
    dataset_jsonl: Path,
    output_dir: Path,
    learning_rate: float,
    kl_beta: float,
    warmup_ratio: float,
    max_grad_norm: float,
    lora_r: int,
    lora_alpha: int,
    lora_target_scope: str,
    per_device_batch_size: int,
    grad_accum_steps: int,
    max_prompt_length: int,
    max_completion_length: int,
    advantage_method: str,
    loss_type: str,
    policy_gradient_formulation: str,
    min_log_prob: float,
    min_group_spread: float,
    seed: int,
    enable_thinking: bool,
    report_to: str,
    run_name: str,
    ppo_clip_low: float = 0.2,
    ppo_clip_high: float = 0.28,
    wandb_live: bool = False,
    wandb_entity: str | None = None,
    wandb_project: str = "halo-hybrid-grpo",
    wandb_campaign: str = "",
    wandb_arm: str = "",
    wandb_run_id: str = "",
    wandb_step_offset: int = 0,
    wandb_epoch: int = 0,
) -> dict[str, Any]:
    """Run one epoch of Halo's OfflineGRPOTrainer over ``dataset_jsonl`` and save the updated LoRA adapter."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = load_jsonl(dataset_jsonl)
    rendered_rows = []
    eos = tokenizer.eos_token or ""
    for row in raw_rows:
        prompt_text = render_prompt_text(tokenizer, row["prompt"], enable_thinking=enable_thinking)
        completions_text = [f"{text}{eos}" for text in row["completions"]]
        rendered_rows.append(
            {
                "prompt": prompt_text,
                "completions": completions_text,
                "rewards": [float(r) for r in row["rewards"]],
            }
        )

    non_degenerate = sum(
        1 for row in rendered_rows if len(row["rewards"]) >= 2 and max(row["rewards"]) > min(row["rewards"])
    )
    if min_group_spread > 0.0:
        high_spread = [
            row
            for row in rendered_rows
            if len(row["rewards"]) >= 2 and (max(row["rewards"]) - min(row["rewards"])) >= min_group_spread
        ]
        if high_spread:
            logger.info(
                "Filtered groups by min_group_spread>=%.3f: kept %d/%d groups",
                min_group_spread,
                len(high_spread),
                len(rendered_rows),
            )
            rendered_rows = high_spread
            non_degenerate = len(rendered_rows)
    logger.info(
        "Epoch dataset ready: %d groups (%d non-degenerate), rewards=%s",
        len(rendered_rows),
        non_degenerate,
        [[round(r, 3) for r in row["rewards"]] for row in rendered_rows[:4]],
    )
    drop_degenerate = non_degenerate > 0

    train_dataset = datasets.Dataset.from_list(rendered_rows)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
    )

    target_modules = (
        ["q_proj", "k_proj", "v_proj", "o_proj"]
        if lora_target_scope == "attention"
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    if prev_adapter_path is not None:
        base_model.enable_input_require_grads()
        model: Any = PeftModel.from_pretrained(base_model, str(prev_adapter_path), is_trainable=True)
        peft_config = None
    else:
        model = base_model
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )

    total_completions = sum(len(row["completions"]) for row in rendered_rows)
    est_steps = max(1, math.ceil(total_completions / max(1, per_device_batch_size * grad_accum_steps)))
    warmup_steps = max(1, round(est_steps * warmup_ratio)) if warmup_ratio > 0.0 else 0
    lr_scheduler_type = "constant_with_warmup" if warmup_steps > 0 else "constant"

    training_args = OfflineGRPOConfig(
        output_dir=str(output_dir / "trainer_out"),
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        num_train_epochs=1.0,
        learning_rate=learning_rate,
        weight_decay=0.01,
        lr_scheduler_type=lr_scheduler_type,
        warmup_steps=warmup_steps,
        max_grad_norm=max_grad_norm,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        kl_beta=kl_beta,
        advantage_method=advantage_method,
        loss_type=loss_type,
        policy_gradient_formulation=policy_gradient_formulation,
        ppo_clip_low=ppo_clip_low,
        ppo_clip_high=ppo_clip_high,
        min_log_prob=min_log_prob,
        use_chunked_grpo_logprobs=True,
        drop_degenerate_groups=drop_degenerate,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        eval_strategy="no",
        report_to=report_to,
        run_name=run_name,
        remove_unused_columns=False,
        dataloader_drop_last=False,
        seed=seed,
        dataset_num_proc=1,
    )

    t0 = time.time()
    wb_run = _init_live_wandb(
        enabled=wandb_live,
        entity=wandb_entity,
        project=wandb_project,
        campaign=wandb_campaign or output_dir.parent.parent.name,
        arm=wandb_arm or output_dir.parent.name,
        run_id=wandb_run_id,
        config={
            "campaign": wandb_campaign or output_dir.parent.parent.name,
            "arm": wandb_arm or output_dir.parent.name,
            "model": model_name_or_path,
            "kl_beta": kl_beta,
            "loss_type": loss_type,
            "policy_gradient_formulation": policy_gradient_formulation,
            "enable_thinking": enable_thinking,
        },
    )
    callbacks: list[TrainerCallback] = (
        [_LiveWandbStepCallback(wb_run, epoch=wandb_epoch, step_offset=wandb_step_offset)] if wb_run is not None else []
    )
    trainer = OfflineGRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=peft_config,
        parallelism_config=ParallelismConfig(),
        callbacks=callbacks,
    )
    try:
        train_result = trainer.train()
    finally:
        if wb_run is not None:
            try:
                wb_run.finish()
            except Exception as exc:
                logger.warning("Live W&B finish failed after epoch %d: %s", wandb_epoch, exc)
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    elapsed = time.time() - t0

    metrics = {
        "train_loss": float(train_result.training_loss),
        "global_step": int(train_result.global_step),
        "train_seconds": elapsed,
        "log_history": trainer.state.log_history,
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(
        "Halo OfflineGRPOTrainer epoch finished: loss=%.4f steps=%d elapsed=%.1fs -> %s",
        metrics["train_loss"],
        metrics["global_step"],
        elapsed,
        adapter_dir,
    )
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def _run_train_subprocess(
    args: argparse.Namespace,
    *,
    epoch: int,
    prev_adapter: Path | None,
    dataset_path: Path,
    epoch_dir: Path,
    wandb_run_id: str = "",
    wandb_step_offset: int = 0,
) -> dict[str, Any]:
    """Run one Halo OfflineGRPOTrainer epoch in a clean subprocess so GPU memory and Accelerate state reset cleanly."""
    epoch_lr = args.learning_rate * (args.epoch_lr_decay**epoch)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--subcommand",
        "train_epoch",
        "--model",
        args.model,
        "--dataset-jsonl",
        str(dataset_path),
        "--epoch-dir",
        str(epoch_dir),
        "--learning-rate",
        str(epoch_lr),
        "--kl-beta",
        str(args.kl_beta),
        "--warmup-ratio",
        str(args.warmup_ratio),
        "--max-grad-norm",
        str(args.max_grad_norm),
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-target-scope",
        args.lora_target_scope,
        "--per-device-batch-size",
        str(args.per_device_batch_size),
        "--grad-accum-steps",
        str(args.grad_accum_steps),
        "--max-prompt-length",
        str(args.max_prompt_length),
        "--max-completion-length",
        str(args.max_completion_length),
        "--advantage-method",
        args.advantage_method,
        "--loss-type",
        args.loss_type,
        "--policy-gradient-formulation",
        args.policy_gradient_formulation,
        "--ppo-clip-low",
        str(args.ppo_clip_low),
        "--ppo-clip-high",
        str(args.ppo_clip_high),
        "--min-log-prob",
        str(args.min_log_prob),
        "--min-group-spread",
        str(args.min_group_spread),
        "--seed",
        str(args.seed + epoch * 97),
        "--report-to",
        args.report_to,
        "--run-name",
        f"{args.run_name}-ep{epoch}",
    ]
    if prev_adapter is not None:
        cmd.extend(["--prev-adapter", str(prev_adapter)])
    if args.enable_thinking:
        cmd.append("--enable-thinking")
    if args.wandb_live and wandb_run_id:
        cmd.extend(
            [
                "--wandb-live",
                "--wandb-entity",
                args.wandb_entity,
                "--wandb-project",
                args.wandb_project,
                "--wandb-campaign",
                args.wandb_campaign or args.output_dir.parent.name,
                "--wandb-arm",
                args.wandb_arm or args.output_dir.name,
                "--wandb-run-id",
                wandb_run_id,
                "--wandb-step-offset",
                str(wandb_step_offset),
                "--wandb-epoch",
                str(epoch),
            ]
        )
    env = os.environ.copy()
    if getattr(args, "train_gpu", ""):
        env["CUDA_VISIBLE_DEVICES"] = args.train_gpu
    subprocess.run(cmd, check=True, env=env)
    return json.loads((epoch_dir / "train_metrics.json").read_text(encoding="utf-8"))


def _score_rollout_groups(
    tasks: list[dict[str, Any]],
    rollouts_per_task: list[list[str]],
    rubrics_per_task: list[list[dict[str, Any]]],
    *,
    judge_model: str,
    judge_url: str,
    judge_concurrency: int,
    reasoning_effort: str,
    holistic_weight: float = 0.0,
) -> tuple[list[list[float]], list[list[dict[str, Any]]]]:
    flat_items: list[tuple[str, list[dict[str, Any]], str]] = []
    spans: list[tuple[int, int]] = []
    for task, rollouts, rubric in zip(tasks, rollouts_per_task, rubrics_per_task, strict=True):
        start = len(flat_items)
        for ans in rollouts:
            flat_items.append((task["sachverhalt"], rubric, ans))
        spans.append((start, len(flat_items)))

    scored = asyncio.run(
        score_many_completions(
            flat_items,
            model=judge_model,
            url=judge_url,
            concurrency=judge_concurrency,
            reasoning_effort=reasoning_effort,
            holistic_weight=holistic_weight,
        )
    )
    rewards_per_task: list[list[float]] = []
    details_per_task: list[list[dict[str, Any]]] = []
    for start, end in spans:
        group = scored[start:end]
        rewards_per_task.append([r for r, _ in group])
        details_per_task.append([d for _, d in group])
    return rewards_per_task, details_per_task


def _usage_cost(details: list[dict[str, Any]]) -> float:
    return sum(float(d.get("usage", {}).get("cost", 0.0) or 0.0) for d in details)


def run_experiment(args: argparse.Namespace) -> None:
    tasks = load_jsonl(args.tasks_jsonl)
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Starting Halo %s GRPO experiment: %d tasks, %d epochs, n=%d, probe_k=%d, model=%s",
        args.mode,
        len(tasks),
        args.epochs,
        args.num_rollouts,
        args.probe_rollouts,
        args.model,
    )

    initial_rubrics = [list(task["checklist"]) for task in tasks]
    active_rubrics = [list(task["checklist"]) for task in tasks]

    epoch0_dir = run_dir / "epoch_0"
    shared_dir = args.shared_epoch0_dir
    wb_campaign = args.wandb_campaign or run_dir.parent.name
    wb_arm = args.wandb_arm or run_dir.name
    wb_run_id, wb_created = _resolve_wandb_run_id(run_dir) if args.wandb_live else ("", False)
    wb_config = {
        "campaign": wb_campaign,
        "arm": wb_arm,
        "mode": args.mode,
        "model": args.model,
        "num_tasks": len(tasks),
        "epochs": args.epochs,
        "num_rollouts": args.num_rollouts,
        "probe_rollouts": args.probe_rollouts if args.mode == "hybrid" else 0,
        "learning_rate": args.learning_rate,
        "kl_beta": args.kl_beta,
        "enable_thinking": args.enable_thinking,
    }

    def _epoch_wandb_record(ep_summary: dict[str, Any], hist_so_far: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "epoch": int(ep_summary["epoch"]),
            "train/mean_reward": float(ep_summary.get("mean_reward", 0.0)),
            "train/loss": float(ep_summary["train_loss"]) if ep_summary.get("train_loss") is not None else 0.0,
            "rubric/active_items": float(ep_summary.get("mean_active_rubric_items", 0.0)),
            "cumulative/rollouts": sum(int(h.get("new_rollouts_generated", 0)) for h in hist_so_far),
            "cumulative/judge_calls": sum(int(h.get("judge_calls", 0)) for h in hist_so_far),
            "cumulative/judge_cost_usd": round(sum(float(h.get("judge_cost_usd", 0.0)) for h in hist_so_far), 5),
        }

    # Epoch 0: shared base rollout generation, initial full-rubric grading, and first Halo update.
    if shared_dir is not None and (shared_dir / "rollouts.json").exists() and (shared_dir / "adapter").exists():
        logger.info("Reusing shared Epoch-0 pool and adapter from %s", shared_dir)
        if epoch0_dir != shared_dir:
            if epoch0_dir.exists():
                shutil.rmtree(epoch0_dir)
            shutil.copytree(shared_dir, epoch0_dir)
        initial_rollouts = json.loads((epoch0_dir / "rollouts.json").read_text(encoding="utf-8"))
        epoch0_summary = json.loads((epoch0_dir / "epoch_summary.json").read_text(encoding="utf-8"))
        current_rewards: list[list[float]] = [
            [float(r) for r in row["rewards"]] for row in load_jsonl(epoch0_dir / "train_dataset.jsonl")
        ]
        if args.wandb_live and wb_created:
            replay_records: list[dict[str, Any]] = []
            tm0_path = epoch0_dir / "train_metrics.json"
            if tm0_path.exists():
                tm0 = json.loads(tm0_path.read_text(encoding="utf-8"))
                for entry in tm0.get("log_history", []):
                    payload = _step_log_to_wandb_payload(entry, epoch=0, step_offset=0)
                    if payload is not None:
                        replay_records.append(payload)
            replay_records.append(_epoch_wandb_record(epoch0_summary, [epoch0_summary]))
            _log_live_wandb_records(
                enabled=args.wandb_live,
                entity=args.wandb_entity,
                project=args.wandb_project,
                campaign=wb_campaign,
                arm=wb_arm,
                run_id=wb_run_id,
                records=replay_records,
                config=wb_config,
            )
    else:
        epoch0_dir.mkdir(parents=True, exist_ok=True)
        initial_rollouts = generate_rollouts(
            model_name_or_path=args.model,
            adapter_path=None,
            tasks=tasks,
            num_samples=args.num_rollouts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            batch_size=args.gen_batch_size,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
            cuda_graph_rollouts=args.cuda_graph_rollouts,
        )
        (epoch0_dir / "rollouts.json").write_text(json.dumps(initial_rollouts, ensure_ascii=False), encoding="utf-8")

        rewards0, details0 = _score_rollout_groups(
            tasks,
            initial_rollouts,
            initial_rubrics,
            judge_model=args.judge_model,
            judge_url=args.judge_url,
            judge_concurrency=args.judge_concurrency,
            reasoning_effort=args.judge_reasoning_effort,
            holistic_weight=args.holistic_weight,
        )
        (epoch0_dir / "judge_details.json").write_text(json.dumps(details0, ensure_ascii=False), encoding="utf-8")

        ds_rows0 = [
            {"row_id": task["row_id"], "prompt": task["messages"], "completions": comps, "rewards": rews}
            for task, comps, rews in zip(tasks, initial_rollouts, rewards0, strict=True)
        ]
        ds_path0 = epoch0_dir / "train_dataset.jsonl"
        write_jsonl(ds_path0, ds_rows0)
        current_rewards = rewards0

        train_metrics0 = _run_train_subprocess(
            args,
            epoch=0,
            prev_adapter=None,
            dataset_path=ds_path0,
            epoch_dir=epoch0_dir,
            wandb_run_id=wb_run_id,
            wandb_step_offset=0,
        )
        flat_rewards0 = [r for grp in rewards0 for r in grp]
        flat_details0 = [d for grp in details0 for d in grp]
        epoch0_summary = {
            "epoch": 0,
            "mode": args.mode,
            "new_rollouts_generated": len(flat_rewards0),
            "judge_calls": len(flat_rewards0),
            "judge_cost_usd": _usage_cost(flat_details0),
            "mean_reward": statistics.mean(flat_rewards0) if flat_rewards0 else 0.0,
            "mean_active_rubric_items": statistics.mean(len(r) for r in initial_rubrics),
            "train_loss": train_metrics0["train_loss"],
            "global_step": train_metrics0["global_step"],
            "train_seconds": train_metrics0["train_seconds"],
        }
        (epoch0_dir / "epoch_summary.json").write_text(json.dumps(epoch0_summary, indent=2), encoding="utf-8")
        _log_live_wandb_records(
            enabled=args.wandb_live,
            entity=args.wandb_entity,
            project=args.wandb_project,
            campaign=wb_campaign,
            arm=wb_arm,
            run_id=wb_run_id,
            records=[_epoch_wandb_record(epoch0_summary, [epoch0_summary])],
            config=wb_config,
        )
        if shared_dir is not None and shared_dir != epoch0_dir:
            if shared_dir.exists():
                shutil.rmtree(shared_dir)
            shutil.copytree(epoch0_dir, shared_dir)

    history = [epoch0_summary]
    prev_adapter = epoch0_dir / "adapter"

    for epoch in range(1, args.epochs):
        epoch_dir = run_dir / f"epoch_{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        if (epoch_dir / "adapter").exists() and (epoch_dir / "epoch_summary.json").exists():
            logger.info("Resuming: epoch %d already complete at %s", epoch, epoch_dir)
            ep_summary = json.loads((epoch_dir / "epoch_summary.json").read_text(encoding="utf-8"))
            if args.mode == "hybrid" and (epoch_dir / "rubric_updates.json").exists():
                recs = json.loads((epoch_dir / "rubric_updates.json").read_text(encoding="utf-8"))
                active_rubrics = [rec["updated_checklist"] for rec in recs]
            if (epoch_dir / "train_dataset.jsonl").exists():
                current_rewards = [
                    [float(r) for r in row["rewards"]] for row in load_jsonl(epoch_dir / "train_dataset.jsonl")
                ]
            prev_adapter = epoch_dir / "adapter"
            history.append(ep_summary)
            continue
        logger.info("=== Mode=%s | Epoch %d/%d ===", args.mode, epoch, args.epochs - 1)

        if args.mode == "standard" and (epoch - 1) % args.refresh_every == 0:
            rollouts = generate_rollouts(
                model_name_or_path=args.model,
                adapter_path=prev_adapter,
                tasks=tasks,
                num_samples=args.num_rollouts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                batch_size=args.gen_batch_size,
                seed=args.seed + epoch * 1000,
                enable_thinking=args.enable_thinking,
                cuda_graph_rollouts=args.cuda_graph_rollouts,
            )
            (epoch_dir / "rollouts.json").write_text(json.dumps(rollouts, ensure_ascii=False), encoding="utf-8")
            rewards, details = _score_rollout_groups(
                tasks,
                rollouts,
                initial_rubrics,
                judge_model=args.judge_model,
                judge_url=args.judge_url,
                judge_concurrency=args.judge_concurrency,
                reasoning_effort=args.judge_reasoning_effort,
                holistic_weight=args.holistic_weight,
            )
            (epoch_dir / "judge_details.json").write_text(json.dumps(details, ensure_ascii=False), encoding="utf-8")
            ds_rows = [
                {"row_id": task["row_id"], "prompt": task["messages"], "completions": comps, "rewards": rews}
                for task, comps, rews in zip(tasks, rollouts, rewards, strict=True)
            ]
            ds_path = epoch_dir / "train_dataset.jsonl"
            write_jsonl(ds_path, ds_rows)
            flat_rewards = [r for grp in rewards for r in grp]
            flat_details = [d for grp in details for d in grp]
            new_rollouts_count = len(flat_rewards)
            judge_calls = len(flat_rewards)
            judge_cost = _usage_cost(flat_details)
            mean_rubric_len = statistics.mean(len(r) for r in initial_rubrics)
            extra_summary: dict[str, Any] = {}

        elif args.mode in ("standard", "off_policy"):
            ds_path = epoch_dir / "train_dataset.jsonl"
            source_epoch = 0 if args.mode == "off_policy" else epoch - 1
            shutil.copyfile(run_dir / f"epoch_{source_epoch}" / "train_dataset.jsonl", ds_path)
            ds_rows = load_jsonl(ds_path)
            flat_rewards = [float(r) for row in ds_rows for r in row["rewards"]]
            new_rollouts_count = 0
            judge_calls = 0
            judge_cost = 0.0
            mean_rubric_len = statistics.mean(len(r) for r in initial_rubrics)
            extra_summary = {}

        elif args.mode == "hybrid":
            # 1. Run k (1-2) probe rollouts per task with current policy.
            probe_file = epoch_dir / "probe_rollouts.json"
            rollout_gpu_ids = [g.strip() for g in getattr(args, "rollout_gpus", "").split(",") if g.strip()]
            if probe_file.exists():
                probes = json.loads(probe_file.read_text(encoding="utf-8"))
                logger.info("Reusing existing probe rollouts from %s", probe_file)
            elif len(rollout_gpu_ids) > 1:
                probes = generate_rollouts_sharded(
                    model_name_or_path=args.model,
                    adapter_path=prev_adapter,
                    tasks=tasks,
                    num_samples=args.probe_rollouts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    batch_size=args.gen_batch_size,
                    seed=args.seed + epoch * 1000,
                    enable_thinking=args.enable_thinking,
                    cuda_graph_rollouts=args.cuda_graph_rollouts,
                    checkpoint_path=epoch_dir / "probe_rollouts_partial.json",
                    gpu_ids=rollout_gpu_ids,
                )
                probe_file.write_text(json.dumps(probes, ensure_ascii=False), encoding="utf-8")
            else:
                probes = generate_rollouts(
                    model_name_or_path=args.model,
                    adapter_path=prev_adapter,
                    tasks=tasks,
                    num_samples=args.probe_rollouts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    batch_size=args.gen_batch_size,
                    seed=args.seed + epoch * 1000,
                    enable_thinking=args.enable_thinking,
                    cuda_graph_rollouts=args.cuda_graph_rollouts,
                    checkpoint_path=epoch_dir / "probe_rollouts_partial.json",
                )
                probe_file.write_text(json.dumps(probes, ensure_ascii=False), encoding="utf-8")

            # 2. Ask judge to inspect probes and prune rubric items already addressed by the current policy.
            update_inputs = [
                (task["sachverhalt"], cur_rubric, task_probes)
                for task, cur_rubric, task_probes in zip(tasks, active_rubrics, probes, strict=True)
            ]
            update_results = asyncio.run(
                update_many_rubrics(
                    update_inputs,
                    model=args.judge_model,
                    url=args.judge_url,
                    concurrency=args.judge_concurrency,
                    reasoning_effort=args.judge_reasoning_effort,
                    min_active_items=args.min_active_rubric_items,
                    never_prune_pitfalls=args.never_prune_pitfalls,
                )
            )
            rubric_records = []
            new_active_rubrics: list[list[dict[str, Any]]] = []
            update_infos: list[dict[str, Any]] = []
            addressed_counts: list[int] = []
            for task, (upd, info) in zip(tasks, update_results, strict=True):
                new_active_rubrics.append(upd.updated_checklist)
                update_infos.append(info)
                addressed_counts.append(len(upd.addressed_indices))
                rubric_records.append(
                    {
                        "row_id": task["row_id"],
                        "prev_items": len(upd.addressed_indices) + len(upd.remaining_indices),
                        "addressed_indices": upd.addressed_indices,
                        "remaining_indices": upd.remaining_indices,
                        "active_items": len(upd.updated_checklist),
                        "fallback_applied": upd.fallback_applied,
                        "summary": upd.summary,
                        "updated_checklist": upd.updated_checklist,
                    }
                )
            active_rubrics = new_active_rubrics
            (epoch_dir / "rubric_updates.json").write_text(
                json.dumps(rubric_records, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            # 3. Re-score the OLD initial rollouts ONLY on tasks whose rubric actually updated;
            #    tasks whose rubric became empty (all items + pitfalls solved) get zero rewards and are dropped
            #    as degenerate groups; unchanged rubrics reuse cached rewards.
            changed_indices = [idx for idx, count in enumerate(addressed_counts) if count > 0]
            non_empty_changed = [idx for idx in changed_indices if active_rubrics[idx]]
            emptied_indices = [idx for idx in changed_indices if not active_rubrics[idx]]
            rewards = [list(r) for r in current_rewards]
            details: list[list[dict[str, Any]]] = [[] for _ in tasks]
            flat_details: list[dict[str, Any]] = []
            for idx in emptied_indices:
                rewards[idx] = [0.0 for _ in initial_rollouts[idx]]
                details[idx] = [{"empty_rubric": True, "valid": True} for _ in initial_rollouts[idx]]
            if non_empty_changed:
                changed_tasks = [tasks[idx] for idx in non_empty_changed]
                changed_rollouts = [initial_rollouts[idx] for idx in non_empty_changed]
                changed_rubrics = [active_rubrics[idx] for idx in non_empty_changed]
                new_rewards, new_details = _score_rollout_groups(
                    changed_tasks,
                    changed_rollouts,
                    changed_rubrics,
                    judge_model=args.judge_model,
                    judge_url=args.judge_url,
                    judge_concurrency=args.judge_concurrency,
                    reasoning_effort=args.judge_reasoning_effort,
                    holistic_weight=args.holistic_weight,
                )
                for idx, rews, dets in zip(non_empty_changed, new_rewards, new_details, strict=True):
                    rewards[idx] = rews
                    details[idx] = dets
                    flat_details.extend(dets)
            current_rewards = rewards
            (epoch_dir / "judge_details.json").write_text(json.dumps(details, ensure_ascii=False), encoding="utf-8")

            ds_rows = [
                {"row_id": task["row_id"], "prompt": task["messages"], "completions": comps, "rewards": rews}
                for task, comps, rews in zip(tasks, initial_rollouts, rewards, strict=True)
            ]
            ds_path = epoch_dir / "train_dataset.jsonl"
            write_jsonl(ds_path, ds_rows)

            flat_rewards = [r for grp in rewards for r in grp]
            new_rollouts_count = sum(len(p) for p in probes)
            judge_calls = len(update_infos) + len(flat_details)
            judge_cost = _usage_cost(update_infos) + _usage_cost(flat_details)
            mean_rubric_len = statistics.mean(len(r) for r in active_rubrics)
            extra_summary = {
                "tasks_rubric_updated": len(changed_indices),
                "mean_items_pruned_this_epoch": statistics.mean(addressed_counts) if addressed_counts else 0.0,
                "total_items_pruned_this_epoch": sum(addressed_counts),
            }
        else:
            raise ValueError(f"Unsupported mode: {args.mode!r}")

        step_offset = sum(int(h.get("global_step", 0)) for h in history)
        train_metrics = _run_train_subprocess(
            args,
            epoch=epoch,
            prev_adapter=prev_adapter,
            dataset_path=ds_path,
            epoch_dir=epoch_dir,
            wandb_run_id=wb_run_id,
            wandb_step_offset=step_offset,
        )
        prev_adapter = epoch_dir / "adapter"

        ep_summary = {
            "epoch": epoch,
            "mode": args.mode,
            "new_rollouts_generated": new_rollouts_count,
            "judge_calls": judge_calls,
            "judge_cost_usd": judge_cost,
            "mean_reward": statistics.mean(flat_rewards) if flat_rewards else 0.0,
            "mean_active_rubric_items": mean_rubric_len,
            "train_loss": train_metrics["train_loss"],
            "global_step": train_metrics["global_step"],
            "train_seconds": train_metrics["train_seconds"],
            **extra_summary,
        }
        (epoch_dir / "epoch_summary.json").write_text(json.dumps(ep_summary, indent=2), encoding="utf-8")
        history.append(ep_summary)
        _log_live_wandb_records(
            enabled=args.wandb_live,
            entity=args.wandb_entity,
            project=args.wandb_project,
            campaign=wb_campaign,
            arm=wb_arm,
            run_id=wb_run_id,
            records=[_epoch_wandb_record(ep_summary, history)],
            config=wb_config,
        )
        logger.info("Epoch %d summary: %s", epoch, json.dumps(ep_summary))

    final_summary = {
        "mode": args.mode,
        "model": args.model,
        "num_tasks": len(tasks),
        "epochs": args.epochs,
        "num_rollouts": args.num_rollouts,
        "probe_rollouts": args.probe_rollouts if args.mode == "hybrid" else 0,
        "total_rollouts_generated": sum(item["new_rollouts_generated"] for item in history),
        "total_judge_calls": sum(item["judge_calls"] for item in history),
        "total_judge_cost_usd": sum(item["judge_cost_usd"] for item in history),
        "final_adapter": str(prev_adapter),
        "epochs_history": history,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    logger.info("Finished %s run: total_rollouts=%d, judge_cost=$%.4f", args.mode, final_summary["total_rollouts_generated"], final_summary["total_judge_cost_usd"])


def train_scored_batches(args: argparse.Namespace) -> None:
    """Train once on the base batch, then reuse each fresh batch for the configured number of passes."""
    previous = None
    for epoch in range(args.epochs):
        source = 0 if epoch == 0 else epoch - (epoch - 1) % args.refresh_every
        directory = args.output_dir / f"epoch_{epoch}"
        _run_train_subprocess(
            args,
            epoch=epoch,
            prev_adapter=previous,
            dataset_path=args.scored_dir / f"epoch_{source}.jsonl",
            epoch_dir=directory,
        )
        previous = directory / "adapter"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subcommand", choices=["run", "train_epoch"], default="run")
    parser.add_argument("--mode", choices=["standard", "off_policy", "hybrid"], default="hybrid")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--tasks-jsonl", type=Path, default=None)
    parser.add_argument("--scored-dir", type=Path, help="Pre-scored rollout groups for the standard schedule.")
    parser.add_argument("--refresh-every", type=int, default=1, help="Passes per fresh batch after the initial pass.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--shared-epoch0-dir", type=Path, default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--num-rollouts", type=int, default=8)
    parser.add_argument("--probe-rollouts", type=int, default=2)
    parser.add_argument("--min-active-rubric-items", type=int, default=0)
    parser.add_argument("--never-prune-pitfalls", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--rollout-gpus", default="", help="Optional comma-separated GPU IDs for sharded probe rollouts.")
    parser.add_argument("--train-gpu", default="", help="Optional single GPU ID to pin train_epoch subprocesses.")
    parser.add_argument("--cuda-graph-rollouts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--judge-model", default=DEFAULT_RUBRIC_JUDGE_MODEL)
    parser.add_argument("--judge-url", default=DEFAULT_OPENROUTER_URL)
    parser.add_argument("--judge-concurrency", type=int, default=8)
    parser.add_argument("--judge-reasoning-effort", default="low")
    parser.add_argument("--holistic-weight", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=4.0e-5)
    parser.add_argument("--kl-beta", type=float, default=0.015)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--epoch-lr-decay", type=float, default=0.90)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-target-scope", choices=["attention", "all"], default="attention")
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-prompt-length", type=int, default=4608)
    parser.add_argument("--max-completion-length", type=int, default=4160)
    parser.add_argument("--advantage-method", default="z_norm")
    parser.add_argument("--loss-type", default="dr_grpo")
    parser.add_argument(
        "--policy-gradient-formulation",
        choices=["prob_weighted", "reinforce", "ppo_clip"],
        default="reinforce",
    )
    parser.add_argument("--ppo-clip-low", type=float, default=0.2)
    parser.add_argument("--ppo-clip-high", type=float, default=0.28)
    parser.add_argument("--min-log-prob", type=float, default=-3.0)
    parser.add_argument("--min-group-spread", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default="halo-hybrid-grpo")
    parser.add_argument("--wandb-live", action="store_true")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY") or None)
    parser.add_argument("--wandb-project", default="halo-hybrid-grpo")
    parser.add_argument("--wandb-campaign", default="")
    parser.add_argument("--wandb-arm", default="")

    # Internal train_epoch arguments
    parser.add_argument("--dataset-jsonl", type=Path, default=None)
    parser.add_argument("--epoch-dir", type=Path, default=None)
    parser.add_argument("--prev-adapter", type=Path, default=None)
    parser.add_argument("--wandb-run-id", default="")
    parser.add_argument("--wandb-step-offset", type=int, default=0)
    parser.add_argument("--wandb-epoch", type=int, default=0)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    parser = build_parser()
    args = parser.parse_args()
    # Apply Qwen3 vendor sampling defaults when temperature/top_p are not explicitly overridden:
    # thinking mode: temp=0.6, top_p=0.95, top_k=20; non-thinking mode: temp=0.7, top_p=0.8, top_k=20.
    if args.temperature is None:
        args.temperature = 0.6 if args.enable_thinking else 0.7
    if args.top_p is None:
        args.top_p = 0.95 if args.enable_thinking else 0.8
    if args.subcommand == "train_epoch":
        if args.dataset_jsonl is None or args.epoch_dir is None:
            raise ValueError("--dataset-jsonl and --epoch-dir are required for train_epoch")
        train_one_halo_epoch(
            model_name_or_path=args.model,
            prev_adapter_path=args.prev_adapter,
            dataset_jsonl=args.dataset_jsonl,
            output_dir=args.epoch_dir,
            learning_rate=args.learning_rate,
            kl_beta=args.kl_beta,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_target_scope=args.lora_target_scope,
            per_device_batch_size=args.per_device_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            advantage_method=args.advantage_method,
            loss_type=args.loss_type,
            policy_gradient_formulation=args.policy_gradient_formulation,
            ppo_clip_low=args.ppo_clip_low,
            ppo_clip_high=args.ppo_clip_high,
            min_log_prob=args.min_log_prob,
            min_group_spread=args.min_group_spread,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
            report_to=args.report_to,
            run_name=args.run_name,
            wandb_live=args.wandb_live,
            wandb_entity=args.wandb_entity,
            wandb_project=args.wandb_project,
            wandb_campaign=args.wandb_campaign,
            wandb_arm=args.wandb_arm,
            wandb_run_id=args.wandb_run_id,
            wandb_step_offset=args.wandb_step_offset,
            wandb_epoch=args.wandb_epoch,
        )
        return

    if args.refresh_every < 1 or args.epochs < 1:
        parser.error("--refresh-every and --epochs must be positive")
    if args.scored_dir is not None:
        if args.mode != "standard" or args.output_dir is None or args.tasks_jsonl is not None:
            parser.error("--scored-dir requires --mode standard and --output-dir, without --tasks-jsonl")
        train_scored_batches(args)
        return
    if args.tasks_jsonl is None or args.output_dir is None:
        raise ValueError("--tasks-jsonl and --output-dir are required")
    run_experiment(args)


if __name__ == "__main__":
    main()
