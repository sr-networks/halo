#!/usr/bin/env python
"""Replace-in-place W&B sync for Halo hybrid GRPO campaigns.

Deletes any existing synced run matching the target campaign(s) before uploading exactly one clean
run per ``<campaign>/<arm>`` containing both per-epoch training stats and held-out rubric curves.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import wandb

logger = logging.getLogger(__name__)

ARMS = ("standard", "off_policy", "hybrid", "hybrid_k1", "hybrid_k2")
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


def _load_eval(eval_dir: Path, label: str) -> dict[str, Any] | None:
    path = eval_dir / f"heldout_{label}_summary.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("summary", data)


def _infer_planned_epochs(camp_dir: Path, n_eps: int) -> int:
    report_path = camp_dir / "campaign_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("epochs"):
            return max(int(report["epochs"]), n_eps)
    if "6ep" in camp_dir.name:
        return max(6, n_eps)
    if "4ep" in camp_dir.name or "lr2e4" in camp_dir.name or "lr3e5" in camp_dir.name:
        return max(4, n_eps)
    return n_eps


def sync_campaigns(
    runs_dir: Path,
    *,
    entity: str,
    project: str,
    campaigns: list[str] | None,
) -> int:
    target_dirs = (
        [runs_dir / name for name in campaigns if (runs_dir / name).is_dir()]
        if campaigns
        else sorted(p for p in runs_dir.iterdir() if p.is_dir())
    )
    target_names = {p.name for p in target_dirs}
    if not target_names:
        logger.warning("No matching campaign directories found under %s", runs_dir)
        return 0

    api = wandb.Api()
    deleted = 0
    for run in list(api.runs(f"{entity}/{project}")):
        run_tags = set(run.tags or [])
        is_synced = "/" in run.name or "clean-sync" in run_tags
        if not is_synced:
            continue
        run_camp = run.name.split("/", 1)[0] if "/" in run.name else run.group
        if campaigns is None or run_camp in target_names:
            run.delete()
            deleted += 1
    logger.info("Deleted %d prior synced W&B run(s) in %s/%s", deleted, entity, project)

    synced = 0
    for camp_dir in target_dirs:
        camp = camp_dir.name
        eval_dir = camp_dir / "heldout_eval"
        base_ev = _load_eval(eval_dir, "base")
        ep0_ev = _load_eval(eval_dir, "shared_ep0")
        for arm in ARMS:
            arm_dir = camp_dir / arm
            if not arm_dir.is_dir():
                continue
            ep_files = sorted(arm_dir.glob("epoch_*/epoch_summary.json"))
            if not ep_files:
                continue
            planned_eps = _infer_planned_epochs(camp_dir, len(ep_files))
            run = wandb.init(
                entity=entity,
                project=project,
                name=f"{camp}/{arm}",
                group=camp,
                job_type=arm,
                tags=["clean-sync", camp, arm],
                config={"campaign": camp, "arm": arm, "completed_epochs": len(ep_files)},
                reinit="finish_previous",
            )
            wandb.define_metric("train_step")
            wandb.define_metric("step/*", step_metric="train_step")
            wandb.define_metric("epoch")
            wandb.define_metric("train/*", step_metric="epoch")
            wandb.define_metric("rubric/*", step_metric="epoch")
            wandb.define_metric("cumulative/*", step_metric="epoch")
            wandb.define_metric("heldout/*", step_metric="epoch")
            if base_ev is not None:
                wandb.log(
                    {
                        "epoch": -1,
                        "cumulative/rollouts": 0,
                        "heldout/rubric_reward": base_ev.get("mean_rubric_reward", 0.0),
                        "heldout/median_rubric": base_ev.get("median_rubric_reward", 0.0),
                        "heldout/items_frac": base_ev.get("mean_items_frac", 0.0),
                        "heldout/pitfalls_hit": base_ev.get("mean_pitfalls_hit", 0.0),
                        "heldout/words": base_ev.get("mean_words", 0.0),
                    }
                )
            cum_roll = 0
            cum_jc = 0
            cum_cost = 0.0
            step_offset = 0
            for ep_file in ep_files:
                ed = json.loads(ep_file.read_text(encoding="utf-8"))
                ep = int(ed.get("epoch", 0))
                tm_path = ep_file.parent / "train_metrics.json"
                ep_steps = int(ed.get("global_step", 0))
                if tm_path.exists():
                    tm = json.loads(tm_path.read_text(encoding="utf-8"))
                    hist = tm.get("log_history", []) if isinstance(tm, dict) else []
                    max_step_in_ep = 0
                    for entry in hist:
                        if not isinstance(entry, dict) or ("loss" not in entry and "grad_norm" not in entry):
                            continue
                        raw_step = entry.get("step")
                        if raw_step is None:
                            continue
                        max_step_in_ep = max(max_step_in_ep, int(raw_step))
                        step_payload: dict[str, Any] = {
                            "train_step": step_offset + int(raw_step),
                            "step/epoch": ep,
                        }
                        for src_key, dst_key in _STEP_METRIC_MAP:
                            val = entry.get(src_key)
                            if isinstance(val, (int, float)) and not math.isnan(val) and not math.isinf(val):
                                step_payload[dst_key] = float(val)
                        wandb.log(step_payload)
                    ep_steps = max(ep_steps, max_step_in_ep)
                step_offset += ep_steps
                cum_roll += int(ed.get("new_rollouts_generated", 0))
                cum_jc += int(ed.get("judge_calls", 0))
                cum_cost += float(ed.get("judge_cost_usd", 0.0))
                log_d: dict[str, Any] = {
                    "epoch": ep,
                    "train/mean_reward": float(ed.get("mean_reward", 0.0)),
                    "train/loss": float(ed["train_loss"]) if ed.get("train_loss") is not None else 0.0,
                    "rubric/active_items": float(ed.get("mean_active_rubric_items", 0.0)),
                    "cumulative/rollouts": cum_roll,
                    "cumulative/judge_calls": cum_jc,
                    "cumulative/judge_cost_usd": round(cum_cost, 5),
                }
                if ep == 0 and ep0_ev is not None:
                    ev = ep0_ev
                elif ep == planned_eps - 1:
                    ev = _load_eval(eval_dir, arm) or _load_eval(eval_dir, f"{arm}_ep{ep}")
                else:
                    ev = _load_eval(eval_dir, f"{arm}_ep{ep}")
                if ev is not None:
                    log_d.update(
                        {
                            "heldout/rubric_reward": ev.get("mean_rubric_reward", 0.0),
                            "heldout/median_rubric": ev.get("median_rubric_reward", 0.0),
                            "heldout/items_frac": ev.get("mean_items_frac", 0.0),
                            "heldout/pitfalls_hit": ev.get("mean_pitfalls_hit", 0.0),
                            "heldout/words": ev.get("mean_words", 0.0),
                        }
                    )
                wandb.log(log_d)
            run.finish()
            synced += 1
            logger.info("Synced %s/%s (%d eps)", camp, arm, len(ep_files))
    return synced


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY") or None)
    parser.add_argument("--project", default="halo-hybrid-grpo")
    parser.add_argument("--campaign", action="append", dest="campaigns", default=None)
    args = parser.parse_args()
    synced = sync_campaigns(args.runs_dir, entity=args.entity, project=args.project, campaigns=args.campaigns)
    logger.info("Clean replace-in-place sync complete: %d run(s).", synced)


if __name__ == "__main__":
    main()
