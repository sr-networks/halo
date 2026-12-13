#!/usr/bin/env python
"""Hybrid v2 GRPO driver: sliding-window FIFO replay (k=2) + soft rubric reweighting + $0 cached re-scoring + KL gate.

Starts from the exact shared_epoch0 pool & adapter used by all ablation arms, generates ``k`` fresh on-policy
rollouts per task in parallel across allocated GPUs, judges only the fresh rollouts on the full checklist, updates
per-item soft curriculum multipliers without hard deletion (keeping Pitfalls pinned at 1.0), replaces the oldest
``k`` rollouts in each task's ``n``-slot replay buffer, re-scores all ``n`` pool rollouts deterministically from
cached per-item verdicts at $0 judge cost, and triggers a full pool refresh if previous-epoch ``mean_kl`` reaches
``--kl-refresh-threshold``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from halo.rewards.rubric_adaptive import (
    compute_soft_rubric_multipliers,
    score_checklist_verdicts_weighted,
)
from scripts.training.grpo.hybrid_rubric import (
    _score_rollout_groups,
    _usage_cost,
    generate_rollouts,
    load_jsonl,
    write_jsonl,
)
from scripts.training.grpo.sharded_rollouts import generate_rollouts_sharded, resolve_visible_gpus

logger = logging.getLogger(__name__)

ABLATION_CAMPAIGN = "ablation-think-qwen3-8b-120t-off-vs-on"
MODEL_ID = "Qwen/Qwen3-8B"
JUDGE_MODEL = "meta/muse-spark-1.3-contributor"


def update_fifo_replay_pool(
    pool: list[list[dict[str, Any]]],
    *,
    fresh_rollouts: list[list[str]],
    fresh_details: list[list[dict[str, Any]]],
    epoch: int,
    pool_size: int,
    full_replace: bool = False,
) -> list[list[dict[str, Any]]]:
    """Replace oldest ``k`` entries (or full pool on KL refresh) with newly judged on-policy entries."""
    updated: list[list[dict[str, Any]]] = []
    for task_idx, (old_entries, comps, dets) in enumerate(zip(pool, fresh_rollouts, fresh_details, strict=True)):
        new_entries = [
            {
                "completion": comp,
                "verdict": det.get("verdict") or {},
                "origin_epoch": epoch,
                "valid": bool(det.get("valid", True)),
            }
            for comp, det in zip(comps, dets, strict=True)
        ]
        if full_replace or len(new_entries) >= pool_size:
            merged = new_entries[-pool_size:]
        else:
            keep = pool_size - len(new_entries)
            merged = list(old_entries[-keep:]) + new_entries
        if len(merged) != pool_size:
            raise RuntimeError(f"Task {task_idx} replay pool size mismatch: expected {pool_size}, got {len(merged)}")
        updated.append(merged)
    return updated


def rescore_pool_soft(
    tasks: list[dict[str, Any]],
    pool: list[list[dict[str, Any]]],
    fresh_details: list[list[dict[str, Any]]],
    *,
    unmastered_weight: float = 1.5,
    mastered_weight: float = 0.4,
) -> tuple[list[list[float]], list[list[float]]]:
    """Recompute soft-reweighted rewards for every rollout in ``pool`` at $0 judge cost."""
    all_rewards: list[list[float]] = []
    all_multipliers: list[list[float]] = []
    for task, entries, f_dets in zip(tasks, pool, fresh_details, strict=True):
        checklist = list(task["checklist"])
        probe_verdicts = [d.get("verdict") or {} for d in f_dets if d.get("verdict")]
        mults = compute_soft_rubric_multipliers(
            checklist,
            probe_verdicts,
            unmastered_weight=unmastered_weight,
            mastered_weight=mastered_weight,
        )
        all_multipliers.append(mults)
        rewards: list[float] = []
        for entry in entries:
            vd = entry.get("verdict") or {}
            if not vd:
                rewards.append(0.0)
            else:
                rew, _ = score_checklist_verdicts_weighted(vd, checklist, multipliers=mults)
                rewards.append(float(rew))
        all_rewards.append(rewards)
    return all_rewards, all_multipliers


def _extract_kl_and_gn(train_metrics: dict[str, Any]) -> tuple[float, float]:
    logs = [x for x in train_metrics.get("log_history", []) if "loss" in x]
    if not logs:
        return 0.0, 0.0
    mean_kl = statistics.mean(float(x.get("positive/kl_mean", 0.0)) for x in logs)
    fin_gn = float(logs[-1].get("grad_norm", 0.0))
    return mean_kl, fin_gn


def _train_epoch(
    *,
    prev_adapter: Path,
    dataset_jsonl: Path,
    epoch_dir: Path,
    learning_rate: float,
    seed: int,
    arm_name: str,
    epoch: int,
    wandb_run_id: str,
    step_offset: int,
    gpu_id: str,
    kl_beta: float = 0.005,
) -> dict[str, Any]:
    metrics_path = epoch_dir / "train_metrics.json"
    adapter_dir = epoch_dir / "adapter"
    if adapter_dir.exists() and metrics_path.exists():
        logger.info("Skipping completed train epoch %s ep%d", arm_name, epoch)
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    epoch_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        "scripts/training/grpo/hybrid_rubric.py",
        "--subcommand",
        "train_epoch",
        "--model",
        MODEL_ID,
        "--prev-adapter",
        str(prev_adapter),
        "--dataset-jsonl",
        str(dataset_jsonl),
        "--epoch-dir",
        str(epoch_dir),
        "--learning-rate",
        str(learning_rate),
        "--kl-beta",
        str(kl_beta),
        "--warmup-ratio",
        "0.1",
        "--max-grad-norm",
        "0.5",
        "--lora-r",
        "32",
        "--lora-alpha",
        "64",
        "--lora-target-scope",
        "attention",
        "--per-device-batch-size",
        "1",
        "--grad-accum-steps",
        "24",
        "--max-prompt-length",
        "4608",
        "--max-completion-length",
        "6208",
        "--advantage-method",
        "z_norm",
        "--loss-type",
        "dr_grpo",
        "--policy-gradient-formulation",
        "reinforce",
        "--min-log-prob",
        "-3.0",
        "--min-group-spread",
        "0.04",
        "--seed",
        str(seed),
        "--enable-thinking",
        "--report-to",
        "none",
        "--run-name",
        f"{ABLATION_CAMPAIGN}-{arm_name}-ep{epoch}",
    ]
    if os.environ.get("WANDB_API_KEY") and wandb_run_id:
        cmd.extend(
            [
                "--wandb-live",
                "--wandb-project",
                os.environ.get("WANDB_PROJECT", "halo-hybrid-grpo"),
                "--wandb-campaign",
                ABLATION_CAMPAIGN,
                "--wandb-arm",
                arm_name,
                "--wandb-run-id",
                wandb_run_id,
                "--wandb-step-offset",
                str(step_offset),
                "--wandb-epoch",
                str(epoch),
            ]
        )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    subprocess.run(cmd, check=True, env=env)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _launch_eval_adapter(
    *,
    heldout_jsonl: Path,
    eval_dir: Path,
    label: str,
    adapter_path: Path,
    n_samples: int,
    max_tasks: int = 30,
    seed: int = 42,
    gpu_id: str,
) -> tuple[subprocess.Popen[bytes] | None, Path]:
    summary_file = eval_dir / f"heldout_{label}_summary.json"
    if summary_file.exists():
        logger.info("Skipping completed eval %s", label)
        return None, summary_file
    eval_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        "scripts/eval/eval_heldout_rubric.py",
        "--model",
        MODEL_ID,
        "--adapter",
        str(adapter_path),
        "--tasks-jsonl",
        str(heldout_jsonl),
        "--out-dir",
        str(eval_dir),
        "--label",
        label,
        "--max-tasks",
        str(max_tasks),
        "--samples",
        str(n_samples),
        "--max-new-tokens",
        "6144",
        "--batch-size",
        "32",
        "--cuda-graph-rollouts",
        "--holistic-weight",
        "0.0",
        "--judge-model",
        JUDGE_MODEL,
        "--judge-concurrency",
        "12",
        "--seed",
        str(seed),
        "--enable-thinking",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    logger.info("Launching eval %s on GPU %s", label, gpu_id)
    return subprocess.Popen(cmd, env=env), summary_file


def _finish_eval_adapter(proc: subprocess.Popen[bytes] | None, summary_file: Path, label: str) -> dict[str, Any]:
    if proc is not None:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Eval subprocess for {label} exited with code {rc}")
    return json.loads(summary_file.read_text(encoding="utf-8"))


def _log_wb_eval(*, arm_name: str, run_id: str, epoch_idx: int, ev: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    if not os.environ.get("WANDB_API_KEY") or not run_id:
        return
    try:
        wandb = importlib.import_module("wandb")
        run = wandb.init(
            entity=os.environ.get("WANDB_ENTITY") or None,
            project=os.environ.get("WANDB_PROJECT", "halo-hybrid-grpo"),
            id=run_id,
            name=f"{ABLATION_CAMPAIGN}/{arm_name}",
            group=ABLATION_CAMPAIGN,
            job_type=arm_name,
            tags=["live-sync", "ablation", "hybrid-v2", ABLATION_CAMPAIGN, arm_name],
            resume="allow",
            reinit="finish_previous",
        )
        wandb.define_metric("epoch")
        wandb.define_metric("heldout/*", step_metric="epoch")
        wandb.define_metric("hybrid_v2/*", step_metric="epoch")
        payload: dict[str, Any] = {
            "epoch": epoch_idx,
            "heldout/rubric_reward": ev.get("mean_rubric_reward", 0.0),
            "heldout/median_rubric": ev.get("median_rubric_reward", 0.0),
            "heldout/items_frac": ev.get("mean_items_frac", 0.0),
            "heldout/pitfalls_hit": ev.get("mean_pitfalls_hit", 0.0),
            "heldout/words": ev.get("mean_words", 0.0),
        }
        if extra:
            payload.update(extra)
        run.log(payload)
        run.finish()
    except Exception as exc:
        logger.warning("W&B eval log failed for %s ep=%d: %s", arm_name, epoch_idx, exc)


def _seed_epoch0(arm_dir: Path, shared_ep0_dir: Path) -> list[list[dict[str, Any]]]:
    ep0_dir = arm_dir / "epoch_0"
    pool_file = ep0_dir / "replay_pool.json"
    if pool_file.exists() and (ep0_dir / "adapter").exists():
        return json.loads(pool_file.read_text(encoding="utf-8"))
    ep0_dir.mkdir(parents=True, exist_ok=True)
    if not (ep0_dir / "adapter").exists():
        shutil.copytree(shared_ep0_dir / "adapter", ep0_dir / "adapter")
    for fname in ("epoch_summary.json", "rollouts.json", "train_dataset.jsonl", "train_metrics.json", "judge_details.json"):
        src = shared_ep0_dir / fname
        dst = ep0_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    rollouts = json.loads((ep0_dir / "rollouts.json").read_text(encoding="utf-8"))
    details = json.loads((ep0_dir / "judge_details.json").read_text(encoding="utf-8"))
    pool: list[list[dict[str, Any]]] = [
        [
            {
                "completion": comp,
                "verdict": det.get("verdict") or {},
                "origin_epoch": 0,
                "valid": bool(det.get("valid", True)),
            }
            for comp, det in zip(comps, dets, strict=True)
        ]
        for comps, dets in zip(rollouts, details, strict=True)
    ]
    pool_file.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    return pool


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm-name", default="hybrid_v2_replay_k2")
    p.add_argument("--fresh-k", type=int, default=2, help="Fresh on-policy rollouts generated per task each epoch.")
    p.add_argument("--pool-size", type=int, default=6, help="Total FIFO replay buffer size per task.")
    p.add_argument("--unmastered-weight", type=float, default=1.5)
    p.add_argument("--mastered-weight", type=float, default=0.4)
    p.add_argument("--kl-refresh-threshold", type=float, default=0.15)
    p.add_argument("--start-epoch", type=int, default=1)
    p.add_argument("--end-epoch", type=int, default=4)
    p.add_argument("--gen-batch-size", type=int, default=48)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--shared-epoch0-dir", type=Path, required=True)
    p.add_argument("--seed-eval-dir", type=Path, default=None)
    args = p.parse_args()

    visible_gpus = resolve_visible_gpus()
    train_gpu = visible_gpus[0]
    eval_bg_gpu = visible_gpus[1] if len(visible_gpus) > 1 else None
    logger.info(
        "Hybrid v2 %s: ep%d..ep%d fresh_k=%d pool=%d soft=[%.2f, %.2f] kl_gate=%.3f gpus=%s",
        args.arm_name,
        args.start_epoch,
        args.end_epoch,
        args.fresh_k,
        args.pool_size,
        args.mastered_weight,
        args.unmastered_weight,
        args.kl_refresh_threshold,
        visible_gpus,
    )

    arm_dir = args.work_dir / args.arm_name
    eval_dir = args.work_dir / "heldout_eval"
    arm_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    heldout_jsonl = args.data_dir / "zjs_heldout_eval.jsonl"
    tasks = load_jsonl(args.data_dir / "zjs_train_tasks.jsonl")
    full_rubrics = [list(t["checklist"]) for t in tasks]

    _seed_epoch0(arm_dir, args.shared_epoch0_dir)

    id_file = arm_dir / "wandb_run_id.txt"
    if id_file.exists() and id_file.read_text(encoding="utf-8").strip():
        wandb_run_id = id_file.read_text(encoding="utf-8").strip()
    else:
        wandb_run_id = uuid.uuid4().hex[:12]
        id_file.write_text(wandb_run_id + "\n", encoding="utf-8")

    wb_seeded_marker = arm_dir / ".wb_base_seeded"
    if not wb_seeded_marker.exists() and args.seed_eval_dir is not None:
        for ep_idx, fname in ((-1, "heldout_base_summary.json"), (0, "heldout_shared_ep0_summary.json")):
            p_ev = args.seed_eval_dir / fname
            if p_ev.exists():
                _log_wb_eval(
                    arm_name=args.arm_name,
                    run_id=wandb_run_id,
                    epoch_idx=ep_idx,
                    ev=json.loads(p_ev.read_text(encoding="utf-8")),
                )
        wb_seeded_marker.write_text("ok\n", encoding="utf-8")

    # Compute running step_offset and previous KL from prior completed epochs.
    step_offset = 0
    prev_kl = 0.0
    for prev_ep in range(args.start_epoch):
        tm_path = arm_dir / f"epoch_{prev_ep}" / "train_metrics.json"
        if tm_path.exists():
            tm = json.loads(tm_path.read_text(encoding="utf-8"))
            step_offset += int(tm.get("global_step", 29))
            prev_kl, _ = _extract_kl_and_gn(tm)

    pending_bg_eval: tuple[int, str, subprocess.Popen[bytes] | None, Path, dict[str, Any]] | None = None

    for ep in range(args.start_epoch, args.end_epoch + 1):
        ep_t0 = time.time()
        ep_dir = arm_dir / f"epoch_{ep}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        prev_dir = arm_dir / f"epoch_{ep - 1}"
        prev_adapter = prev_dir / "adapter"
        prev_pool_path = prev_dir / "replay_pool.json"
        if not prev_adapter.exists() or not prev_pool_path.exists():
            raise FileNotFoundError(f"Missing previous epoch {ep - 1} state under {prev_dir}")

        ds_path = ep_dir / "train_dataset.jsonl"
        pool_out_path = ep_dir / "replay_pool.json"
        ep_meta_path = ep_dir / "hybrid_v2_meta.json"

        if ds_path.exists() and pool_out_path.exists() and ep_meta_path.exists():
            ep_meta = json.loads(ep_meta_path.read_text(encoding="utf-8"))
            logger.info("Reusing completed Hybrid v2 rollouts+pool for ep%d", ep)
        else:
            prev_pool: list[list[dict[str, Any]]] = json.loads(prev_pool_path.read_text(encoding="utf-8"))
            kl_triggered = prev_kl >= args.kl_refresh_threshold
            k_gen = args.pool_size if kl_triggered else args.fresh_k
            if kl_triggered:
                logger.warning(
                    "KL gate triggered before ep%d (prev_kl=%.4f >= %.4f): performing full %d-rollout refresh!",
                    ep,
                    prev_kl,
                    args.kl_refresh_threshold,
                    k_gen,
                )

            fresh_rollouts_file = ep_dir / "fresh_rollouts.json"
            if fresh_rollouts_file.exists():
                fresh_rollouts = json.loads(fresh_rollouts_file.read_text(encoding="utf-8"))
            else:
                rollout_gpus = list(visible_gpus)
                if pending_bg_eval is not None and eval_bg_gpu is not None:
                    p_ep, p_lbl, p_proc, p_file, p_extra = pending_bg_eval
                    if kl_triggered or p_proc is None or p_proc.poll() is not None:
                        p_ev = _finish_eval_adapter(p_proc, p_file, p_lbl)
                        _log_wb_eval(arm_name=args.arm_name, run_id=wandb_run_id, epoch_idx=p_ep, ev=p_ev, extra=p_extra)
                        pending_bg_eval = None
                    elif len(visible_gpus) > 1:
                        rollout_gpus = [g for g in visible_gpus if g != eval_bg_gpu]
                        logger.info("Overlapping bg eval %s on GPU %s with sharded rollouts on GPUs %s", p_lbl, eval_bg_gpu, rollout_gpus)
                if len(rollout_gpus) > 1:
                    fresh_rollouts = generate_rollouts_sharded(
                        model_name_or_path=MODEL_ID,
                        adapter_path=prev_adapter,
                        tasks=tasks,
                        num_samples=k_gen,
                        max_new_tokens=6144,
                        temperature=0.6,
                        top_p=0.95,
                        top_k=20,
                        batch_size=args.gen_batch_size,
                        seed=42 + ep * 1000,
                        enable_thinking=True,
                        cuda_graph_rollouts=True,
                        checkpoint_path=ep_dir / "fresh_rollouts_partial.json",
                        gpu_ids=rollout_gpus,
                    )
                else:
                    fresh_rollouts = generate_rollouts(
                        model_name_or_path=MODEL_ID,
                        adapter_path=prev_adapter,
                        tasks=tasks,
                        num_samples=k_gen,
                        max_new_tokens=6144,
                        temperature=0.6,
                        top_p=0.95,
                        top_k=20,
                        batch_size=args.gen_batch_size,
                        seed=42 + ep * 1000,
                        enable_thinking=True,
                        cuda_graph_rollouts=True,
                        checkpoint_path=ep_dir / "fresh_rollouts_partial.json",
                    )
                fresh_rollouts_file.write_text(json.dumps(fresh_rollouts, ensure_ascii=False), encoding="utf-8")

            # Score ONLY the fresh rollouts against the full original checklist.
            fresh_rewards, fresh_details = _score_rollout_groups(
                tasks,
                fresh_rollouts,
                full_rubrics,
                judge_model=JUDGE_MODEL,
                judge_url="https://openrouter.ai/api/v1/chat/completions",
                judge_concurrency=16,
                reasoning_effort="low",
                holistic_weight=0.0,
            )
            (ep_dir / "fresh_judge_details.json").write_text(
                json.dumps(fresh_details, ensure_ascii=False), encoding="utf-8"
            )

            new_pool = update_fifo_replay_pool(
                prev_pool,
                fresh_rollouts=fresh_rollouts,
                fresh_details=fresh_details,
                epoch=ep,
                pool_size=args.pool_size,
                full_replace=kl_triggered,
            )
            pool_rewards, all_mults = rescore_pool_soft(
                tasks,
                new_pool,
                fresh_details,
                unmastered_weight=args.unmastered_weight,
                mastered_weight=args.mastered_weight,
            )
            pool_out_path.write_text(json.dumps(new_pool, ensure_ascii=False), encoding="utf-8")

            ds_rows = [
                {
                    "row_id": task["row_id"],
                    "prompt": task["messages"],
                    "completions": [e["completion"] for e in entries],
                    "rewards": rews,
                }
                for task, entries, rews in zip(tasks, new_pool, pool_rewards, strict=True)
            ]
            write_jsonl(ds_path, ds_rows)

            flat_fresh_r = [r for grp in fresh_rewards for r in grp]
            flat_fresh_d = [d for grp in fresh_details for d in grp]
            flat_pool_r = [r for grp in pool_rewards for r in grp]
            flat_mults = [m for grp in all_mults for m in grp]
            mean_age = statistics.mean(ep - int(e["origin_epoch"]) for entries in new_pool for e in entries)
            ep_meta = {
                "epoch": ep,
                "k_generated": k_gen,
                "new_rollouts": len(tasks) * k_gen,
                "kl_gate_triggered": kl_triggered,
                "prev_kl": round(prev_kl, 5),
                "fresh_mean_reward": round(statistics.mean(flat_fresh_r), 4),
                "pool_soft_mean_reward": round(statistics.mean(flat_pool_r), 4),
                "mean_soft_multiplier": round(statistics.mean(flat_mults), 4),
                "mean_pool_age_epochs": round(mean_age, 3),
                "judge_cost_usd": round(_usage_cost(flat_fresh_d), 5),
            }
            ep_meta_path.write_text(json.dumps(ep_meta, indent=2), encoding="utf-8")
            logger.info("Hybrid v2 ep%d pool ready: %s", ep, json.dumps(ep_meta))

        lr = 6.0e-5 * (0.90**ep)
        tm = _train_epoch(
            prev_adapter=prev_adapter,
            dataset_jsonl=ds_path,
            epoch_dir=ep_dir,
            learning_rate=lr,
            seed=42 + ep * 97,
            arm_name=args.arm_name,
            epoch=ep,
            wandb_run_id=wandb_run_id,
            step_offset=step_offset,
            gpu_id=train_gpu,
        )
        step_offset += int(tm.get("global_step", 29))
        prev_kl, fin_gn = _extract_kl_and_gn(tm)
        logger.info("Hybrid v2 ep%d trained: mean_kl=%.5f fin_gn=%.4f elapsed=%.1fs", ep, prev_kl, fin_gn, time.time() - ep_t0)

        if pending_bg_eval is not None:
            p_ep, p_lbl, p_proc, p_file, p_extra = pending_bg_eval
            p_ev = _finish_eval_adapter(p_proc, p_file, p_lbl)
            _log_wb_eval(arm_name=args.arm_name, run_id=wandb_run_id, epoch_idx=p_ep, ev=p_ev, extra=p_extra)
            pending_bg_eval = None

        adapter_path = ep_dir / "adapter"
        lbl = f"{args.arm_name}_ep{ep}"
        wb_extra = {
            "hybrid_v2/fresh_mean_reward": ep_meta["fresh_mean_reward"],
            "hybrid_v2/mean_soft_multiplier": ep_meta["mean_soft_multiplier"],
            "hybrid_v2/mean_pool_age": ep_meta["mean_pool_age_epochs"],
            "hybrid_v2/train_mean_kl": prev_kl,
            "hybrid_v2/train_fin_gn": fin_gn,
            "hybrid_v2/kl_gate_triggered": int(ep_meta["kl_gate_triggered"]),
        }
        if eval_bg_gpu is not None and ep < args.end_epoch and ep not in (4, 8):
            proc, sfile = _launch_eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=lbl,
                adapter_path=adapter_path,
                n_samples=2,
                max_tasks=30,
                gpu_id=eval_bg_gpu,
            )
            pending_bg_eval = (ep, lbl, proc, sfile, wb_extra)
        elif eval_bg_gpu is not None and ep in (4, 8):
            proc_n60, file_n60 = _launch_eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=lbl,
                adapter_path=adapter_path,
                n_samples=2,
                max_tasks=30,
                gpu_id=train_gpu,
            )
            proc_n120, file_n120 = _launch_eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=f"{args.arm_name}_ep{ep}_n120",
                adapter_path=adapter_path,
                n_samples=3,
                max_tasks=40,
                gpu_id=eval_bg_gpu,
            )
            ev = _finish_eval_adapter(proc_n60, file_n60, lbl)
            _log_wb_eval(arm_name=args.arm_name, run_id=wandb_run_id, epoch_idx=ep, ev=ev, extra=wb_extra)
            _finish_eval_adapter(proc_n120, file_n120, f"{args.arm_name}_ep{ep}_n120")
        else:
            proc, sfile = _launch_eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=lbl,
                adapter_path=adapter_path,
                n_samples=2,
                max_tasks=30,
                gpu_id=train_gpu,
            )
            ev = _finish_eval_adapter(proc, sfile, lbl)
            _log_wb_eval(arm_name=args.arm_name, run_id=wandb_run_id, epoch_idx=ep, ev=ev, extra=wb_extra)
            if ep in (4, 8):
                p120, f120 = _launch_eval_adapter(
                    heldout_jsonl=heldout_jsonl,
                    eval_dir=eval_dir,
                    label=f"{args.arm_name}_ep{ep}_n120",
                    adapter_path=adapter_path,
                    n_samples=3,
                    max_tasks=40,
                    gpu_id=train_gpu,
                )
                _finish_eval_adapter(p120, f120, f"{args.arm_name}_ep{ep}_n120")

    if pending_bg_eval is not None:
        p_ep, p_lbl, p_proc, p_file, p_extra = pending_bg_eval
        p_ev = _finish_eval_adapter(p_proc, p_file, p_lbl)
        _log_wb_eval(arm_name=args.arm_name, run_id=wandb_run_id, epoch_idx=p_ep, ev=p_ev, extra=p_extra)

    logger.info("Finished Hybrid v2 %s epochs %d..%d!", args.arm_name, args.start_epoch, args.end_epoch)


if __name__ == "__main__":
    main()
