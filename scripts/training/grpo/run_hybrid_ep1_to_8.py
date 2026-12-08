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

logger = logging.getLogger(__name__)

ABLATION_CAMPAIGN = "ablation-think-qwen3-8b-120t-off-vs-on"
MODEL_ID = "Qwen/Qwen3-8B"
JUDGE_MODEL = "meta/muse-spark-1.3-contributor"


def _eval_adapter(
    *,
    heldout_jsonl: Path,
    eval_dir: Path,
    label: str,
    adapter_path: Path,
    n_samples: int,
    max_tasks: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    summary_file = eval_dir / f"heldout_{label}_summary.json"
    if summary_file.exists():
        logger.info("Skipping completed eval %s", label)
        return json.loads(summary_file.read_text(encoding="utf-8"))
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
    subprocess.run(cmd, check=True)
    return json.loads(summary_file.read_text(encoding="utf-8"))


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
            entity="sten-ruediger-capgemini",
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
    args = p.parse_args()

    arm_dir = args.work_dir / args.arm_name
    eval_dir = args.work_dir / "heldout_eval"
    arm_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    heldout_jsonl = args.data_dir / "zjs_heldout_eval.jsonl"

    wb_seeded_marker = arm_dir / ".wb_base_seeded"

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
            "32",
            "--cuda-graph-rollouts",
            "--per-device-batch-size",
            "1",
            "--grad-accum-steps",
            "24",
            "--learning-rate",
            "6.0e-5",
            "--kl-beta",
            "0.005",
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
            "reinforce",
            "--min-log-prob",
            "-3.0",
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
        subprocess.run(cmd, check=True)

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

        adapter_path = arm_dir / f"epoch_{ep}" / "adapter"
        ev = _eval_adapter(
            heldout_jsonl=heldout_jsonl,
            eval_dir=eval_dir,
            label=f"{args.arm_name}_ep{ep}",
            adapter_path=adapter_path,
            n_samples=2,
            max_tasks=30,
        )
        _log_wb_eval(arm_dir=arm_dir, arm_name=args.arm_name, epoch_idx=ep, ev=ev)

        if ep == 8:
            _eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=f"{args.arm_name}_ep8_n120",
                adapter_path=adapter_path,
                n_samples=3,
                max_tasks=40,
            )

    logger.info("Finished %s epochs %d..%d!", args.arm_name, args.start_epoch, args.end_epoch)


if __name__ == "__main__":
    main()
