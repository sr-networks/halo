#!/usr/bin/env python
"""4h-safe epoch-sliced Discoverer+ driver for 9-epoch (ep0..ep8) hybrid rubric-adaptive GRPO arms.

Reuses the exact shared_epoch0 pool & adapter from think-qwen3-8b-120t-5ep-kl005-reinf, streams every
optimizer step and every N=60 held-out checkpoint live into W&B group
``ablation-think-qwen3-8b-120t-off-vs-on``, and runs an N=120 (40 cases x 3 samples) final eval at ep8.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from scripts.training.grpo.sharded_rollouts import resolve_visible_gpus

logger = logging.getLogger(__name__)

ABLATION_CAMPAIGN = "ablation-think-qwen3-8b-120t-off-vs-on"
MODEL_ID = "Qwen/Qwen3-8B"
JUDGE_MODEL = "meta/muse-spark-1.3-contributor"


def _launch_eval_adapter(
    *,
    heldout_jsonl: Path,
    eval_dir: Path,
    label: str,
    adapter_path: Path,
    n_samples: int,
    max_tasks: int = 30,
    seed: int = 42,
    gpu_id: str | None = None,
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
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
    logger.info("Launching eval %s on GPU %s", label, gpu_id or "default")
    return subprocess.Popen(cmd, env=env), summary_file


def _finish_eval_adapter(proc: subprocess.Popen[bytes] | None, summary_file: Path, label: str) -> dict[str, Any]:
    if proc is not None:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Eval subprocess for {label} exited with code {rc}")
    return json.loads(summary_file.read_text(encoding="utf-8"))


def _eval_adapter(
    *,
    heldout_jsonl: Path,
    eval_dir: Path,
    label: str,
    adapter_path: Path,
    n_samples: int,
    max_tasks: int = 30,
    seed: int = 42,
    gpu_id: str | None = None,
) -> dict[str, Any]:
    proc, summary_file = _launch_eval_adapter(
        heldout_jsonl=heldout_jsonl,
        eval_dir=eval_dir,
        label=label,
        adapter_path=adapter_path,
        n_samples=n_samples,
        max_tasks=max_tasks,
        seed=seed,
        gpu_id=gpu_id,
    )
    return _finish_eval_adapter(proc, summary_file, label)


def _log_wb_eval(*, arm_dir: Path, arm_name: str, epoch_idx: int, ev: dict[str, Any]) -> None:
    if not os.environ.get("WANDB_API_KEY"):
        return
    id_file = arm_dir / "wandb_run_id.txt"
    if not id_file.exists():
        return
    run_id = id_file.read_text(encoding="utf-8").strip()
    if not run_id:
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
            tags=["live-sync", "ablation", "hybrid", ABLATION_CAMPAIGN, arm_name],
            resume="allow",
            reinit="finish_previous",
        )
        wandb.define_metric("epoch")
        wandb.define_metric("heldout/*", step_metric="epoch")
        run.log(
            {
                "epoch": epoch_idx,
                "heldout/rubric_reward": ev.get("mean_rubric_reward", 0.0),
                "heldout/median_rubric": ev.get("median_rubric_reward", 0.0),
                "heldout/items_frac": ev.get("mean_items_frac", 0.0),
                "heldout/pitfalls_hit": ev.get("mean_pitfalls_hit", 0.0),
                "heldout/words": ev.get("mean_words", 0.0),
            }
        )
        run.finish()
    except Exception as exc:
        logger.warning("W&B eval log failed for %s ep=%d: %s", arm_name, epoch_idx, exc)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm-name", required=True)
    p.add_argument("--probe-rollouts", type=int, default=1)
    p.add_argument("--never-prune-pitfalls", action="store_true")
    p.add_argument("--start-epoch", type=int, default=1)
    p.add_argument("--end-epoch", type=int, default=3)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--shared-epoch0-dir", type=Path, required=True)
    p.add_argument("--seed-eval-dir", type=Path, default=None)
    p.add_argument("--gen-batch-size", type=int, default=48)
    p.add_argument("--learning-rate", type=float, default=6.0e-5)
    p.add_argument("--kl-beta", type=float, default=0.005)
    p.add_argument("--min-log-prob", type=float, default=-3.0)
    p.add_argument(
        "--policy-gradient-formulation",
        choices=["prob_weighted", "reinforce", "ppo_clip"],
        default="reinforce",
    )
    p.add_argument("--ppo-clip-low", type=float, default=0.2)
    p.add_argument("--ppo-clip-high", type=float, default=0.28)
    args = p.parse_args()

    visible_gpus = resolve_visible_gpus()
    train_gpu = visible_gpus[0]
    eval_bg_gpu = visible_gpus[1] if len(visible_gpus) > 1 else None
    logger.info(
        "Hybrid driver %s: visible_gpus=%s train_gpu=%s eval_bg_gpu=%s gen_batch_size=%d",
        args.arm_name,
        visible_gpus,
        train_gpu,
        eval_bg_gpu,
        args.gen_batch_size,
    )

    arm_dir = args.work_dir / args.arm_name
    eval_dir = args.work_dir / "heldout_eval"
    arm_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    heldout_jsonl = args.data_dir / "zjs_heldout_eval.jsonl"

    wb_seeded_marker = arm_dir / ".wb_base_seeded"
    pending_bg_eval: tuple[int, str, subprocess.Popen[bytes] | None, Path] | None = None

    for ep in range(args.start_epoch, args.end_epoch + 1):
        cmd = [
            sys.executable,
            "-u",
            "scripts/training/grpo/hybrid_rubric.py",
            "--mode",
            "hybrid",
            "--model",
            MODEL_ID,
            "--tasks-jsonl",
            str(args.data_dir / "zjs_train_tasks.jsonl"),
            "--output-dir",
            str(arm_dir),
            "--shared-epoch0-dir",
            str(args.shared_epoch0_dir),
            "--epochs",
            str(ep + 1),
            "--num-rollouts",
            "6",
            "--probe-rollouts",
            str(args.probe_rollouts),
            "--min-active-rubric-items",
            "0",
            "--max-new-tokens",
            "6144",
            "--max-completion-length",
            "6208",
            "--gen-batch-size",
            str(args.gen_batch_size),
            "--cuda-graph-rollouts",
            "--per-device-batch-size",
            "1",
            "--grad-accum-steps",
            "24",
            "--learning-rate",
            str(args.learning_rate),
            "--kl-beta",
            str(args.kl_beta),
            "--warmup-ratio",
            "0.1",
            "--max-grad-norm",
            "0.5",
            "--epoch-lr-decay",
            "0.90",
            "--lora-r",
            "32",
            "--lora-alpha",
            "64",
            "--lora-target-scope",
            "attention",
            "--advantage-method",
            "z_norm",
            "--loss-type",
            "dr_grpo",
            "--policy-gradient-formulation",
            args.policy_gradient_formulation,
            "--ppo-clip-low",
            str(args.ppo_clip_low),
            "--ppo-clip-high",
            str(args.ppo_clip_high),
            "--min-log-prob",
            str(args.min_log_prob),
            "--min-group-spread",
            "0.04",
            "--holistic-weight",
            "0.0",
            "--judge-model",
            JUDGE_MODEL,
            "--judge-concurrency",
            "12",
            "--seed",
            "42",
            "--enable-thinking",
            "--report-to",
            "none",
            "--run-name",
            f"{ABLATION_CAMPAIGN}-{args.arm_name}",
            "--wandb-live",
            "--wandb-project",
            os.environ.get("WANDB_PROJECT", "halo-hybrid-grpo"),
            "--wandb-campaign",
            ABLATION_CAMPAIGN,
            "--wandb-arm",
            args.arm_name,
        ]
        if args.never_prune_pitfalls:
            cmd.append("--never-prune-pitfalls")
        rollout_gpus = [train_gpu]
        if len(visible_gpus) > 1:
            if pending_bg_eval is not None and eval_bg_gpu is not None:
                prev_ep, prev_lbl, prev_proc, prev_file = pending_bg_eval
                if prev_proc is None or prev_proc.poll() is not None:
                    prev_ev = _finish_eval_adapter(prev_proc, prev_file, prev_lbl)
                    _log_wb_eval(arm_dir=arm_dir, arm_name=args.arm_name, epoch_idx=prev_ep, ev=prev_ev)
                    pending_bg_eval = None
                    rollout_gpus = list(visible_gpus)
                else:
                    rollout_gpus = [g for g in visible_gpus if g != eval_bg_gpu]
            else:
                rollout_gpus = list(visible_gpus)
        train_env = os.environ.copy()
        if len(rollout_gpus) > 1:
            cmd.extend(["--rollout-gpus", ",".join(rollout_gpus), "--train-gpu", train_gpu])
            logger.info("Running ep%d with sharded probes on GPUs %s and train on GPU %s", ep, rollout_gpus, train_gpu)
        else:
            train_env["CUDA_VISIBLE_DEVICES"] = train_gpu
        subprocess.run(cmd, check=True, env=train_env)

        # Once hybrid_rubric.py has created wandb_run_id.txt on ep1, seed base (-1) & shared_ep0 (0) points once.
        if not wb_seeded_marker.exists() and args.seed_eval_dir is not None:
            for ep_idx, fname in ((-1, "heldout_base_summary.json"), (0, "heldout_shared_ep0_summary.json")):
                p_ev = args.seed_eval_dir / fname
                if p_ev.exists():
                    _log_wb_eval(
                        arm_dir=arm_dir,
                        arm_name=args.arm_name,
                        epoch_idx=ep_idx,
                        ev=json.loads(p_ev.read_text(encoding="utf-8")),
                    )
            wb_seeded_marker.write_text("ok\n", encoding="utf-8")

        if pending_bg_eval is not None:
            prev_ep, prev_lbl, prev_proc, prev_file = pending_bg_eval
            prev_ev = _finish_eval_adapter(prev_proc, prev_file, prev_lbl)
            _log_wb_eval(arm_dir=arm_dir, arm_name=args.arm_name, epoch_idx=prev_ep, ev=prev_ev)
            pending_bg_eval = None

        adapter_path = arm_dir / f"epoch_{ep}" / "adapter"
        lbl = f"{args.arm_name}_ep{ep}"
        if eval_bg_gpu is not None and ep < args.end_epoch and ep not in (4, 8):
            # Overlap current epoch's held-out eval on GPU 1 while next epoch runs on remaining GPUs.
            proc, summary_file = _launch_eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=lbl,
                adapter_path=adapter_path,
                n_samples=2,
                max_tasks=30,
                gpu_id=eval_bg_gpu,
            )
            pending_bg_eval = (ep, lbl, proc, summary_file)
        elif eval_bg_gpu is not None and ep in (4, 8):
            # Run N=60 eval on GPU 0 and N=120 eval on GPU 1 in parallel at milestone epochs (4 and 8).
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
            _log_wb_eval(arm_dir=arm_dir, arm_name=args.arm_name, epoch_idx=ep, ev=ev)
            _finish_eval_adapter(proc_n120, file_n120, f"{args.arm_name}_ep{ep}_n120")
        else:
            ev = _eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=lbl,
                adapter_path=adapter_path,
                n_samples=2,
                max_tasks=30,
                gpu_id=train_gpu,
            )
            _log_wb_eval(arm_dir=arm_dir, arm_name=args.arm_name, epoch_idx=ep, ev=ev)
            if ep in (4, 8):
                _eval_adapter(
                    heldout_jsonl=heldout_jsonl,
                    eval_dir=eval_dir,
                    label=f"{args.arm_name}_ep{ep}_n120",
                    adapter_path=adapter_path,
                    n_samples=3,
                    max_tasks=40,
                    gpu_id=train_gpu,
                )

    if pending_bg_eval is not None:
        prev_ep, prev_lbl, prev_proc, prev_file = pending_bg_eval
        prev_ev = _finish_eval_adapter(prev_proc, prev_file, prev_lbl)
        _log_wb_eval(arm_dir=arm_dir, arm_name=args.arm_name, epoch_idx=prev_ep, ev=prev_ev)

    logger.info("Finished %s epochs %d..%d!", args.arm_name, args.start_epoch, args.end_epoch)


if __name__ == "__main__":
    main()
