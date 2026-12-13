#!/usr/bin/env python
"""Standalone (non-Modal) driver for extending std_2x2_iterative from ep4 -> ep5..ep8 and running N=120 baselines.

Designed for Discoverer+ Slurm H200s (or any single-GPU Halo environment). Streams every optimizer step
and every held-out eval live into ``ablation-think-qwen3-8b-120t-off-vs-on/std_2x2_iterative``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import shutil
import statistics
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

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
    kl_beta: float = 0.005,
    policy_gradient_formulation: str = "reinforce",
    ppo_clip_low: float = 0.2,
    ppo_clip_high: float = 0.28,
    gpu_id: str | None = None,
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
        policy_gradient_formulation,
        "--ppo-clip-low",
        str(ppo_clip_low),
        "--ppo-clip-high",
        str(ppo_clip_high),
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
    if gpu_id is not None:
        # Pin single-GPU Trainer subprocess so multi-GPU Slurm allocations never trigger HF DataParallel.
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
    subprocess.run(cmd, check=True, env=env)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _build_eval_cmd(
    *,
    heldout_jsonl: Path,
    eval_dir: Path,
    label: str,
    adapter_path: Path | None,
    n_samples: int,
    max_tasks: int = 30,
    seed: int = 42,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        "scripts/eval/eval_heldout_rubric.py",
        "--model",
        MODEL_ID,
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
    if adapter_path is not None:
        cmd.extend(["--adapter", str(adapter_path)])
    return cmd


def _launch_eval_adapter(
    *,
    heldout_jsonl: Path,
    eval_dir: Path,
    label: str,
    adapter_path: Path | None,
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
    cmd = _build_eval_cmd(
        heldout_jsonl=heldout_jsonl,
        eval_dir=eval_dir,
        label=label,
        adapter_path=adapter_path,
        n_samples=n_samples,
        max_tasks=max_tasks,
        seed=seed,
    )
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
    adapter_path: Path | None,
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


def _log_wb_eval(*, arm_name: str, run_id: str, epoch_idx: int, ev: dict[str, Any]) -> None:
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
            tags=["live-sync", "ablation", ABLATION_CAMPAIGN, arm_name],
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


def _measure_geometry(arm_dir: Path, epochs: list[int]) -> list[dict[str, Any]]:
    def load_f(ad: Path) -> dict[str, tuple[Any, Any]]:
        cfg = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        sd = load_file(str(ad / "adapter_model.safetensors"), device="cuda")
        out: dict[str, tuple[Any, Any]] = {}
        for ak in sorted(k for k in sd if ".lora_A." in k):
            bk = ak.replace(".lora_A.", ".lora_B.")
            out[ak.split(".lora_A.")[0]] = (sd[ak].float().contiguous(), (scale * sd[bk].float()).contiguous())
        return out

    def fdot(f1: dict[str, tuple[Any, Any]], f2: dict[str, tuple[Any, Any]]) -> float:
        return sum(float(((f1[k][1].T @ f2[k][1]) * (f1[k][0] @ f2[k][0].T)).sum().item()) for k in f1)

    def ldot(t1: list[tuple[float, Any]], t2: list[tuple[float, Any]]) -> float:
        return sum(c1 * c2 * fdot(a, b) for c1, a in t1 for c2, b in t2)

    def lnorm(t: list[tuple[float, Any]]) -> float:
        return math.sqrt(max(0.0, ldot(t, t)))

    def lcos(t1: list[tuple[float, Any]], t2: list[tuple[float, Any]]) -> float:
        n1, n2 = lnorm(t1), lnorm(t2)
        return ldot(t1, t2) / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0

    rows = []
    prev_f = None
    prev_step = None
    sum_steps = 0.0
    for ep in epochs:
        ad = arm_dir / f"epoch_{ep}" / "adapter"
        if not ad.exists():
            continue
        f = load_f(ad)
        cur = [(1.0, f)]
        step = [(1.0, f)] if prev_f is None else [(1.0, f), (-1.0, prev_f)]
        cn = lnorm(cur)
        sn = lnorm(step)
        sum_steps += sn
        cp = lcos(step, prev_step) if prev_step is not None else None
        rows.append(
            {
                "epoch": ep,
                "cum_norm": round(cn, 4),
                "step_norm": round(sn, 4),
                "coherence": round(cn / sum_steps, 4) if sum_steps > 0 else 1.0,
                "cos_prev_step": round(cp, 4) if cp is not None else None,
            }
        )
        prev_f = f
        prev_step = step
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["std_2x2_ep5_to_8", "eval_n120_baselines"], required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--adapters-dir", type=Path, required=True)
    p.add_argument("--arm-name", default="std_2x2_iterative")
    p.add_argument("--wandb-run-id", default="c283dfde5b6f")
    p.add_argument("--rounds", default="5,7", help="Comma-separated refresh rounds to run (subset of 5,7).")
    p.add_argument("--phase", choices=["all", "rollouts", "train"], default="all")
    p.add_argument("--gen-batch-size", type=int, default=48)
    p.add_argument("--learning-rate", type=float, default=6.0e-5)
    p.add_argument("--kl-beta", type=float, default=0.005)
    p.add_argument(
        "--policy-gradient-formulation",
        choices=["prob_weighted", "reinforce", "ppo_clip"],
        default="reinforce",
    )
    p.add_argument("--ppo-clip-low", type=float, default=0.2)
    p.add_argument("--ppo-clip-high", type=float, default=0.28)
    p.add_argument("--seed-round5-dataset", type=Path, default=None)
    args = p.parse_args()

    visible_gpus = resolve_visible_gpus()
    train_gpu = visible_gpus[0]
    eval_bg_gpu = visible_gpus[1] if len(visible_gpus) > 1 else None
    logger.info("Visible GPUs: %s (train_gpu=%s, eval_bg_gpu=%s)", visible_gpus, train_gpu, eval_bg_gpu)

    heldout_jsonl = args.data_dir / "zjs_heldout_eval.jsonl"
    eval_dir = args.work_dir / "heldout_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "eval_n120_baselines":
        res = {
            "base_n120": _eval_adapter(
                heldout_jsonl=heldout_jsonl, eval_dir=eval_dir, label="base_n120", adapter_path=None, n_samples=3, max_tasks=40
            ),
            "off_policy_ep4_n120": _eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label="off_policy_ep4_n120",
                adapter_path=args.adapters_dir / "off_policy_ep4" / "adapter",
                n_samples=3,
                max_tasks=40,
            ),
            "standard_ep4_n120": _eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label="standard_ep4_n120",
                adapter_path=args.adapters_dir / "standard_ep4" / "adapter",
                n_samples=3,
                max_tasks=40,
            ),
        }
        (args.work_dir / "n120_baselines_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        logger.info("Finished eval_n120_baselines!")
        return

    arm_name = args.arm_name
    arm_dir = args.work_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    wandb_run_id = args.wandb_run_id
    if not wandb_run_id:
        id_file = arm_dir / "wandb_run_id.txt"
        if id_file.exists():
            wandb_run_id = id_file.read_text(encoding="utf-8").strip()
        if not wandb_run_id:
            wandb_run_id = uuid.uuid4().hex[:12]
            id_file.write_text(f"{wandb_run_id}\n", encoding="utf-8")
    tasks = load_jsonl(args.data_dir / "zjs_train_tasks.jsonl")
    rubrics = [list(t["checklist"]) for t in tasks]

    selected_rounds = {int(x.strip()) for x in args.rounds.split(",") if x.strip()}
    # Seed epoch_4 adapter from downloaded Modal checkpoint; if starting at round 7, resume from epoch_6!
    ep4_ad = arm_dir / "epoch_4" / "adapter"
    if not ep4_ad.exists():
        src_ep4 = args.adapters_dir / "std_2x2_ep4" / "adapter"
        if not src_ep4.exists():
            raise FileNotFoundError(f"Missing starting adapter: {src_ep4}")
        shutil.copytree(src_ep4, ep4_ad)

    first_round = min(selected_rounds)
    if first_round == 7:
        prev_adapter = arm_dir / "epoch_6" / "adapter"
        if not prev_adapter.exists():
            raise FileNotFoundError(f"Missing epoch_6 adapter for round 7: {prev_adapter}")
        step_offset = 145 + 58
        geom_epochs = [4, 5, 6]
    else:
        prev_adapter = ep4_ad
        step_offset = 145
        geom_epochs = [4]

    train_history: list[dict[str, Any]] = []
    eval_results: dict[str, Any] = {}

    for round_start, seed_bump in ((5, 5000), (7, 7000)):
        if round_start not in selected_rounds:
            continue
        refresh_dir = arm_dir / f"epoch_{round_start}"
        refresh_dir.mkdir(parents=True, exist_ok=True)
        ds_path = refresh_dir / "train_dataset.jsonl"
        if round_start == 5 and not ds_path.exists() and args.seed_round5_dataset is not None:
            if not args.seed_round5_dataset.exists():
                raise FileNotFoundError(f"Missing --seed-round5-dataset: {args.seed_round5_dataset}")
            shutil.copy2(args.seed_round5_dataset, ds_path)
            logger.info("Seeded round-5 dataset from %s -> %s", args.seed_round5_dataset, ds_path)
        if not ds_path.exists():
            if args.phase == "train":
                raise FileNotFoundError(f"Missing rollout dataset for phase=train: {ds_path}")
            rollouts_file = refresh_dir / "rollouts.json"
            if rollouts_file.exists():
                rollouts = json.loads(rollouts_file.read_text(encoding="utf-8"))
                logger.info("Reusing existing rollouts from %s", rollouts_file)
            elif len(visible_gpus) > 1:
                rollouts = generate_rollouts_sharded(
                    model_name_or_path=MODEL_ID,
                    adapter_path=prev_adapter,
                    tasks=tasks,
                    num_samples=6,
                    max_new_tokens=6144,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    batch_size=args.gen_batch_size,
                    seed=42 + seed_bump,
                    enable_thinking=True,
                    cuda_graph_rollouts=True,
                    checkpoint_path=refresh_dir / "rollouts_partial.json",
                    gpu_ids=visible_gpus,
                )
                rollouts_file.write_text(json.dumps(rollouts, ensure_ascii=False), encoding="utf-8")
            else:
                rollouts = generate_rollouts(
                    model_name_or_path=MODEL_ID,
                    adapter_path=prev_adapter,
                    tasks=tasks,
                    num_samples=6,
                    max_new_tokens=6144,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    batch_size=args.gen_batch_size,
                    seed=42 + seed_bump,
                    enable_thinking=True,
                    cuda_graph_rollouts=True,
                    checkpoint_path=refresh_dir / "rollouts_partial.json",
                )
                rollouts_file.write_text(json.dumps(rollouts, ensure_ascii=False), encoding="utf-8")
            rewards, details = _score_rollout_groups(
                tasks,
                rollouts,
                rubrics,
                judge_model=JUDGE_MODEL,
                judge_url="https://openrouter.ai/api/v1/chat/completions",
                judge_concurrency=12,
                reasoning_effort="low",
                holistic_weight=0.0,
            )
            (refresh_dir / "judge_details.json").write_text(json.dumps(details, ensure_ascii=False), encoding="utf-8")
            ds_rows = [
                {"row_id": task["row_id"], "prompt": task["messages"], "completions": comps, "rewards": rews}
                for task, comps, rews in zip(tasks, rollouts, rewards, strict=True)
            ]
            write_jsonl(ds_path, ds_rows)
            flat_r = [r for grp in rewards for r in grp]
            flat_d = [d for grp in details for d in grp]
            (refresh_dir / "refresh_stats.json").write_text(
                json.dumps(
                    {
                        "epoch": round_start,
                        "mean_reward": statistics.mean(flat_r),
                        "best_of_6": statistics.mean(max(grp) for grp in rewards),
                        "judge_cost_usd": _usage_cost(flat_d),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        if args.phase == "rollouts":
            logger.info("Finished rollouts+judge for round %d (%s)", round_start, ds_path)
            continue

        pending_evals: list[tuple[int, str, subprocess.Popen[bytes] | None, Path]] = []
        for idx_in_round, ep in enumerate((round_start, round_start + 1)):
            lr = args.learning_rate * (0.90**ep)
            ep_dir = arm_dir / f"epoch_{ep}"
            tm = _train_epoch(
                prev_adapter=prev_adapter,
                dataset_jsonl=ds_path,
                epoch_dir=ep_dir,
                learning_rate=lr,
                seed=42 + ep * 97,
                arm_name=arm_name,
                epoch=ep,
                wandb_run_id=wandb_run_id,
                step_offset=step_offset,
                kl_beta=args.kl_beta,
                policy_gradient_formulation=args.policy_gradient_formulation,
                ppo_clip_low=args.ppo_clip_low,
                ppo_clip_high=args.ppo_clip_high,
                gpu_id=train_gpu,
            )
            step_offset += int(tm.get("global_step", 29))
            prev_adapter = ep_dir / "adapter"
            geom_epochs.append(ep)
            logs = [x for x in tm.get("log_history", []) if "loss" in x]
            train_history.append(
                {
                    "epoch": ep,
                    "lr": lr,
                    "mean_kl": round(statistics.mean(x.get("positive/kl_mean", 0.0) for x in logs), 5) if logs else 0.0,
                    "fin_gn": round(logs[-1].get("grad_norm", 0.0), 4) if logs else 0.0,
                    "pos_lp": round(statistics.mean(x.get("positive/logps_mean", 0.0) for x in logs), 4) if logs else 0.0,
                    "neg_lp": round(statistics.mean(x.get("negative/logps_mean", 0.0) for x in logs), 4) if logs else 0.0,
                }
            )
            lbl = f"{arm_name}_ep{ep}"
            if idx_in_round == 0 and eval_bg_gpu is not None:
                # Overlap first epoch's eval on GPU 1 while second epoch trains on GPU 0.
                proc, summary_file = _launch_eval_adapter(
                    heldout_jsonl=heldout_jsonl,
                    eval_dir=eval_dir,
                    label=lbl,
                    adapter_path=prev_adapter,
                    n_samples=2,
                    max_tasks=30,
                    gpu_id=eval_bg_gpu,
                )
                pending_evals.append((ep, lbl, proc, summary_file))
            elif idx_in_round == 1 and eval_bg_gpu is not None:
                # Launch second epoch's eval on GPU 0 so W&B eval logging finishes in strict epoch order.
                proc_ep2, file_ep2 = _launch_eval_adapter(
                    heldout_jsonl=heldout_jsonl,
                    eval_dir=eval_dir,
                    label=lbl,
                    adapter_path=prev_adapter,
                    n_samples=2,
                    max_tasks=30,
                    gpu_id=train_gpu,
                )
                pending_evals.append((ep, lbl, proc_ep2, file_ep2))
            else:
                ev = _eval_adapter(
                    heldout_jsonl=heldout_jsonl,
                    eval_dir=eval_dir,
                    label=lbl,
                    adapter_path=prev_adapter,
                    n_samples=2,
                    max_tasks=30,
                    gpu_id=train_gpu,
                )
                eval_results[lbl] = ev
                _log_wb_eval(arm_name=arm_name, run_id=wandb_run_id, epoch_idx=ep, ev=ev)

        if round_start == 7 and args.phase != "rollouts" and eval_bg_gpu is not None:
            # Wait for ep7 background eval on GPU 1 before reusing GPU 1 for ep8 N=120 eval.
            if pending_evals and pending_evals[0][0] == 7:
                ep_done, lbl_done, proc_done, file_done = pending_evals.pop(0)
                ev_done = _finish_eval_adapter(proc_done, file_done, lbl_done)
                eval_results[lbl_done] = ev_done
                _log_wb_eval(arm_name=arm_name, run_id=wandb_run_id, epoch_idx=ep_done, ev=ev_done)
            n120_lbl = f"{arm_name}_ep8_n120"
            proc_n120, file_n120 = _launch_eval_adapter(
                heldout_jsonl=heldout_jsonl,
                eval_dir=eval_dir,
                label=n120_lbl,
                adapter_path=prev_adapter,
                n_samples=3,
                max_tasks=40,
                gpu_id=eval_bg_gpu,
            )
            pending_evals.append((-1, n120_lbl, proc_n120, file_n120))

        for ep_done, lbl_done, proc_done, file_done in pending_evals:
            ev_done = _finish_eval_adapter(proc_done, file_done, lbl_done)
            eval_results[lbl_done] = ev_done
            if ep_done >= 0:
                _log_wb_eval(arm_name=arm_name, run_id=wandb_run_id, epoch_idx=ep_done, ev=ev_done)

    n120_lbl = f"{arm_name}_ep8_n120"
    if 7 in selected_rounds and args.phase != "rollouts" and n120_lbl not in eval_results:
        eval_results[n120_lbl] = _eval_adapter(
            heldout_jsonl=heldout_jsonl,
            eval_dir=eval_dir,
            label=n120_lbl,
            adapter_path=prev_adapter,
            n_samples=3,
            max_tasks=40,
            gpu_id=train_gpu,
        )
    summary = {
        "arm": f"{arm_name}_ep5_to_8",
        "rounds": sorted(selected_rounds),
        "train_history": train_history,
        "geometry": _measure_geometry(arm_dir, geom_epochs),
        "eval_results": eval_results,
    }
    suffix = "_".join(str(r) for r in sorted(selected_rounds))
    (arm_dir / f"ablation_summary_r{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Finished std_2x2_ep5_to_8 rounds=%s!", sorted(selected_rounds))


if __name__ == "__main__":
    main()
