#!/usr/bin/env python
"""Run the Halo Standard vs Off-Policy vs Hybrid Rubric-Adaptive GRPO suite on Modal (H200).

Uses Halo's official Hopper image with this repository's local checkout overlaid onto /workspace so every
experiment runs the modified Halo code and OfflineGRPOTrainer. Supports parallel per-arm execution on
independent H200 containers once shared_epoch0 is populated, plus clean replace-in-place W&B syncing.

Usage (from /tmp so uv 0.8 skips pyproject uv-version constraint):
    uv run --no-project --with modal modal run --detach \
        /abs/path/scripts/modal/run_hybrid_grpo_modal.py \
        --campaign-id stab-qwen3-8b-48t-4ep-kl015-reinf \
        --data-subdir data_synth_48 --model Qwen/Qwen3-8B \
        --epochs 8 --modes standard,off_policy --parallel-arms
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
VOLUME_NAME = "halo-hybrid-grpo-zjs"
APP_NAME = "halo-hybrid-grpo-zjs"
SECRET_NAME = "halo-hybrid-grpo-secrets"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
runtime_secret = modal.Secret.from_name(SECRET_NAME)

# Overlay only the files Halo needs at runtime so image builds stay fast and clean.
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "TOKENIZERS_PARALLELISM": "false",
            "WANDB_PROJECT": "halo-hybrid-grpo",
        }
    )
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "examples"), remote_path="/workspace/examples")
    .add_local_dir(str(REPO_ROOT / "tests"), remote_path="/workspace/tests")
)


def _resolve_arm_spec(arm_name: str, default_probe_k: int) -> tuple[str, int]:
    """Map arm directory name ('standard', 'off_policy', 'hybrid_k1', 'hybrid_k2', 'hybrid') to (mode, probe_k)."""
    if arm_name in ("standard", "off_policy"):
        return arm_name, default_probe_k
    if arm_name.startswith("hybrid_k") and arm_name[8:].isdigit():
        return "hybrid", int(arm_name[8:])
    if arm_name == "hybrid":
        return "hybrid", default_probe_k
    raise ValueError(f"Unsupported arm name: {arm_name!r}")


def _log_eval_to_live_wandb(
    *,
    campaign_id: str,
    arm_dir: Path,
    arm_name: str,
    epoch_idx: int,
    eval_summary: dict,
    cumulative_rollouts: int | None = None,
) -> None:
    """Append one held-out eval checkpoint directly into the arm's single live W&B run."""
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

        ev = eval_summary.get("summary", eval_summary)
        run = wandb.init(
            entity=os.environ.get("WANDB_ENTITY") or None,
            project=os.environ.get("WANDB_PROJECT", "halo-hybrid-grpo"),
            id=run_id,
            name=f"{campaign_id}/{arm_name}",
            group=campaign_id,
            job_type=arm_name,
            tags=["live-sync", campaign_id, arm_name],
            resume="allow",
            reinit="finish_previous",
        )
        wandb.define_metric("epoch")
        wandb.define_metric("heldout/*", step_metric="epoch")
        wandb.define_metric("cumulative/*", step_metric="epoch")
        payload: dict[str, object] = {
            "epoch": epoch_idx,
            "heldout/rubric_reward": ev.get("mean_rubric_reward", 0.0),
            "heldout/median_rubric": ev.get("median_rubric_reward", 0.0),
            "heldout/items_frac": ev.get("mean_items_frac", 0.0),
            "heldout/pitfalls_hit": ev.get("mean_pitfalls_hit", 0.0),
            "heldout/words": ev.get("mean_words", 0.0),
        }
        if cumulative_rollouts is not None:
            payload["cumulative/rollouts"] = cumulative_rollouts
        run.log(payload)
        run.finish()
    except Exception as exc:
        logger.warning("Live W&B eval log failed for %s/%s ep=%d: %s", campaign_id, arm_name, epoch_idx, exc)


def _maybe_sync_wandb(campaign_id: str) -> None:
    if not os.environ.get("WANDB_API_KEY"):
        logger.info("WANDB_API_KEY not set in Modal secret; skipping in-container W&B sync.")
        return
    subprocess.run(
        [
            "python",
            "-u",
            "scripts/eval/sync_wandb.py",
            "--runs-dir",
            "/mnt/halo/runs",
            "--campaign",
            campaign_id,
            "--project",
            os.environ.get("WANDB_PROJECT", "halo-hybrid-grpo"),
        ],
        check=False,
    )


def _eval_checkpoint(
    *,
    model: str,
    heldout_jsonl: Path,
    eval_dir: Path,
    label: str,
    adapter_path: Path | None,
    eval_max_tasks: int,
    n_samples: int,
    max_new_tokens: int,
    gen_batch_size: int,
    holistic_weight: float,
    judge_model: str,
    judge_concurrency: int,
    seed: int,
    enable_thinking: bool,
) -> dict:
    summary_file = eval_dir / f"heldout_{label}_summary.json"
    if summary_file.exists():
        logger.info("Eval already complete: %s", label)
        return json.loads(summary_file.read_text(encoding="utf-8"))
    eval_cmd = [
        "python",
        "-u",
        "scripts/eval/eval_heldout_rubric.py",
        "--model",
        model,
        "--tasks-jsonl",
        str(heldout_jsonl),
        "--out-dir",
        str(eval_dir),
        "--label",
        label,
        "--max-tasks",
        str(eval_max_tasks),
        "--samples",
        str(n_samples),
        "--max-new-tokens",
        str(max_new_tokens),
        "--batch-size",
        str(gen_batch_size),
        "--cuda-graph-rollouts",
        "--holistic-weight",
        str(holistic_weight),
        "--judge-model",
        judge_model,
        "--judge-concurrency",
        str(judge_concurrency),
        "--seed",
        str(seed),
    ]
    if adapter_path is not None:
        eval_cmd.extend(["--adapter", str(adapter_path)])
    if enable_thinking:
        eval_cmd.append("--enable-thinking")
    subprocess.run(eval_cmd, check=True)
    volume.commit()
    return json.loads(summary_file.read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=98304,
    volumes={"/mnt/halo": volume},
    secrets=[runtime_secret],
    timeout=24 * 3600,
)
def run_arm_worker(
    *,
    campaign_id: str,
    arm_name: str,
    data_subdir: str,
    model: str,
    epochs: int,
    num_rollouts: int,
    probe_rollouts: int,
    max_tasks: int,
    max_new_tokens: int,
    learning_rate: float,
    kl_beta: float,
    warmup_ratio: float,
    max_grad_norm: float,
    epoch_lr_decay: float,
    lora_target_scope: str,
    min_group_spread: float,
    judge_model: str,
    judge_concurrency: int,
    eval_max_tasks: int,
    eval_samples: int,
    seed: int,
    enable_thinking: bool = False,
    eval_all_epochs: bool = True,
    advantage_method: str = "z_norm",
    loss_type: str = "dr_grpo",
    policy_gradient_formulation: str = "reinforce",
    holistic_weight: float = 0.0,
    min_active_rubric_items: int = 0,
    gen_batch_size: int = 24,
    per_device_batch_size: int = 2,
    grad_accum_steps: int = 4,
    run_base_eval: bool = False,
    skip_arm_eval: bool = False,
    sync_wandb: bool = True,
) -> dict:
    """Train one arm through ``epochs`` and evaluate its intermediate and final checkpoints on held-out rubrics."""
    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "models", "runs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    subprocess.run(
        ["pytest", "-q", "tests/cpu/rewards/test_rubric_adaptive.py", "tests/cpu/conventions/test_import_layering.py"],
        check=True,
    )

    data_root = Path("/mnt/halo") / data_subdir
    tasks_jsonl = data_root / "zjs_train_tasks.jsonl"
    heldout_jsonl = data_root / "zjs_heldout_eval.jsonl"
    if not tasks_jsonl.exists() or not heldout_jsonl.exists():
        raise FileNotFoundError(f"Expected staged datasets in {data_root}: {tasks_jsonl}, {heldout_jsonl}")

    campaign_dir = Path("/mnt/halo/runs") / campaign_id
    shared_epoch0 = campaign_dir / "shared_epoch0"
    eval_dir = campaign_dir / "heldout_eval"
    campaign_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    if run_base_eval:
        _eval_checkpoint(
            model=model,
            heldout_jsonl=heldout_jsonl,
            eval_dir=eval_dir,
            label="base",
            adapter_path=None,
            eval_max_tasks=eval_max_tasks,
            n_samples=eval_samples,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            holistic_weight=holistic_weight,
            judge_model=judge_model,
            judge_concurrency=judge_concurrency,
            seed=seed,
            enable_thinking=enable_thinking,
        )

    mode, arm_probe_k = _resolve_arm_spec(arm_name, probe_rollouts)
    arm_dir = campaign_dir / arm_name
    cmd = [
        "python",
        "-u",
        "scripts/training/grpo/hybrid_rubric.py",
        "--mode",
        mode,
        "--model",
        model,
        "--tasks-jsonl",
        str(tasks_jsonl),
        "--output-dir",
        str(arm_dir),
        "--shared-epoch0-dir",
        str(shared_epoch0),
        "--epochs",
        str(epochs),
        "--num-rollouts",
        str(num_rollouts),
        "--probe-rollouts",
        str(arm_probe_k),
        "--min-active-rubric-items",
        str(min_active_rubric_items),
        "--max-new-tokens",
        str(max_new_tokens),
        "--max-completion-length",
        str(max_new_tokens + 64),
        "--gen-batch-size",
        str(gen_batch_size),
        "--cuda-graph-rollouts",
        "--per-device-batch-size",
        str(per_device_batch_size),
        "--grad-accum-steps",
        str(grad_accum_steps),
        "--learning-rate",
        str(learning_rate),
        "--kl-beta",
        str(kl_beta),
        "--warmup-ratio",
        str(warmup_ratio),
        "--max-grad-norm",
        str(max_grad_norm),
        "--epoch-lr-decay",
        str(epoch_lr_decay),
        "--lora-target-scope",
        lora_target_scope,
        "--advantage-method",
        advantage_method,
        "--loss-type",
        loss_type,
        "--policy-gradient-formulation",
        policy_gradient_formulation,
        "--min-group-spread",
        str(min_group_spread),
        "--holistic-weight",
        str(holistic_weight),
        "--judge-model",
        judge_model,
        "--judge-concurrency",
        str(judge_concurrency),
        "--seed",
        str(seed),
        "--report-to",
        "none",
        "--run-name",
        f"{campaign_id}-{arm_name}",
    ]
    if max_tasks > 0:
        cmd.extend(["--max-tasks", str(max_tasks)])
    if enable_thinking:
        cmd.append("--enable-thinking")
    if sync_wandb and os.environ.get("WANDB_API_KEY"):
        cmd.extend(
            [
                "--wandb-live",
                "--wandb-project",
                os.environ.get("WANDB_PROJECT", "halo-hybrid-grpo"),
                "--wandb-campaign",
                campaign_id,
                "--wandb-arm",
                arm_name,
            ]
        )
    subprocess.run(cmd, check=True)
    volume.commit()

    arm_summary = json.loads((arm_dir / "run_summary.json").read_text(encoding="utf-8"))
    live_wandb_active = sync_wandb and bool(os.environ.get("WANDB_API_KEY")) and (arm_dir / "wandb_run_id.txt").exists()

    base_summary_path = eval_dir / "heldout_base_summary.json"
    if live_wandb_active and base_summary_path.exists():
        _log_eval_to_live_wandb(
            campaign_id=campaign_id,
            arm_dir=arm_dir,
            arm_name=arm_name,
            epoch_idx=-1,
            eval_summary=json.loads(base_summary_path.read_text(encoding="utf-8")),
            cumulative_rollouts=0,
        )

    eval_summaries: dict[str, dict] = {}
    if run_base_eval and eval_all_epochs and (shared_epoch0 / "adapter").exists():
        eval_summaries["shared_ep0"] = _eval_checkpoint(
            model=model,
            heldout_jsonl=heldout_jsonl,
            eval_dir=eval_dir,
            label="shared_ep0",
            adapter_path=shared_epoch0 / "adapter",
            eval_max_tasks=eval_max_tasks,
            n_samples=1,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            holistic_weight=holistic_weight,
            judge_model=judge_model,
            judge_concurrency=judge_concurrency,
            seed=seed,
            enable_thinking=enable_thinking,
        )
    ep0_summary_path = eval_dir / "heldout_shared_ep0_summary.json"
    if live_wandb_active and ep0_summary_path.exists():
        _log_eval_to_live_wandb(
            campaign_id=campaign_id,
            arm_dir=arm_dir,
            arm_name=arm_name,
            epoch_idx=0,
            eval_summary=json.loads(ep0_summary_path.read_text(encoding="utf-8")),
        )

    if eval_all_epochs and not skip_arm_eval:
        for ep in range(1, epochs - 1):
            ep_adapter = arm_dir / f"epoch_{ep}" / "adapter"
            if ep_adapter.exists():
                eval_summaries[f"{arm_name}_ep{ep}"] = _eval_checkpoint(
                    model=model,
                    heldout_jsonl=heldout_jsonl,
                    eval_dir=eval_dir,
                    label=f"{arm_name}_ep{ep}",
                    adapter_path=ep_adapter,
                    eval_max_tasks=eval_max_tasks,
                    n_samples=1,
                    max_new_tokens=max_new_tokens,
                    gen_batch_size=gen_batch_size,
                    holistic_weight=holistic_weight,
                    judge_model=judge_model,
                    judge_concurrency=judge_concurrency,
                    seed=seed,
                    enable_thinking=enable_thinking,
                )
                if live_wandb_active:
                    _log_eval_to_live_wandb(
                        campaign_id=campaign_id,
                        arm_dir=arm_dir,
                        arm_name=arm_name,
                        epoch_idx=ep,
                        eval_summary=eval_summaries[f"{arm_name}_ep{ep}"],
                    )

    final_adapter = arm_dir / f"epoch_{epochs - 1}" / "adapter"
    if not skip_arm_eval and final_adapter.exists():
        eval_summaries[arm_name] = _eval_checkpoint(
            model=model,
            heldout_jsonl=heldout_jsonl,
            eval_dir=eval_dir,
            label=arm_name,
            adapter_path=final_adapter,
            eval_max_tasks=eval_max_tasks,
            n_samples=eval_samples,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            holistic_weight=holistic_weight,
            judge_model=judge_model,
            judge_concurrency=judge_concurrency,
            seed=seed,
            enable_thinking=enable_thinking,
        )
        if live_wandb_active:
            _log_eval_to_live_wandb(
                campaign_id=campaign_id,
                arm_dir=arm_dir,
                arm_name=arm_name,
                epoch_idx=epochs - 1,
                eval_summary=eval_summaries[arm_name],
            )

    if sync_wandb and not live_wandb_active:
        _maybe_sync_wandb(campaign_id)
    volume.commit()
    return {"arm": arm_name, "summary": arm_summary, "evals": eval_summaries}


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/halo": volume},
    secrets=[runtime_secret],
    timeout=600,
)
def finalize_campaign_report(
    *,
    campaign_id: str,
    model: str,
    epochs: int,
    num_rollouts: int,
    learning_rate: float,
    kl_beta: float,
    warmup_ratio: float,
    max_grad_norm: float,
    epoch_lr_decay: float,
    advantage_method: str,
    loss_type: str,
    policy_gradient_formulation: str,
    sync_wandb: bool = True,
) -> dict:
    """Assemble campaign_report.json from all arms and held-out evals on the shared Modal volume."""
    volume.reload()
    os.chdir("/workspace")
    campaign_dir = Path("/mnt/halo/runs") / campaign_id
    eval_dir = campaign_dir / "heldout_eval"
    arms = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(campaign_dir.glob("*/run_summary.json"))}
    evals = {
        p.name.removeprefix("heldout_").removesuffix("_summary.json"): json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(eval_dir.glob("heldout_*_summary.json"))
    }
    report = {
        "campaign_id": campaign_id,
        "model": model,
        "epochs": epochs,
        "num_rollouts": num_rollouts,
        "learning_rate": learning_rate,
        "kl_beta": kl_beta,
        "warmup_ratio": warmup_ratio,
        "max_grad_norm": max_grad_norm,
        "epoch_lr_decay": epoch_lr_decay,
        "advantage_method": advantage_method,
        "loss_type": loss_type,
        "policy_gradient_formulation": policy_gradient_formulation,
        "holistic_weight": 0.0,
        "min_active_rubric_items": 0,
        "arms": arms,
        "heldout_eval": evals,
    }
    (campaign_dir / "campaign_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    has_live_runs = any((campaign_dir / arm / "wandb_run_id.txt").exists() for arm in arms)
    if sync_wandb and not has_live_runs:
        _maybe_sync_wandb(campaign_id)
    return report


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/halo": volume},
    secrets=[runtime_secret],
    timeout=24 * 3600,
)
def orchestrate_campaign(
    *,
    arm_names: list[str],
    parallel_arms: bool,
    common_kwargs: dict,
) -> dict:
    """Server-side orchestrator so ``modal run --detach`` survives local disconnects."""
    volume.reload()
    campaign_dir = Path("/mnt/halo/runs") / common_kwargs["campaign_id"]
    shared_adapter = campaign_dir / "shared_epoch0" / "adapter"

    if parallel_arms and len(arm_names) > 1:
        # Bootstrap shared_epoch0 + base eval once on a single H200 before fanning out parallel arms.
        if not shared_adapter.exists():
            boot_kwargs = {**common_kwargs, "epochs": 1}
            run_arm_worker.remote(arm_name=arm_names[0], run_base_eval=True, skip_arm_eval=True, **boot_kwargs)
            volume.reload()
        handles = [
            run_arm_worker.spawn(arm_name=arm, run_base_eval=False, **common_kwargs)
            for arm in arm_names
        ]
        for handle in handles:
            handle.get()
    else:
        for idx, arm in enumerate(arm_names):
            run_arm_worker.remote(arm_name=arm, run_base_eval=(idx == 0), **common_kwargs)

    return finalize_campaign_report.remote(
        campaign_id=common_kwargs["campaign_id"],
        model=common_kwargs["model"],
        epochs=common_kwargs["epochs"],
        num_rollouts=common_kwargs["num_rollouts"],
        learning_rate=common_kwargs["learning_rate"],
        kl_beta=common_kwargs["kl_beta"],
        warmup_ratio=common_kwargs["warmup_ratio"],
        max_grad_norm=common_kwargs["max_grad_norm"],
        epoch_lr_decay=common_kwargs["epoch_lr_decay"],
        advantage_method=common_kwargs["advantage_method"],
        loss_type=common_kwargs["loss_type"],
        policy_gradient_formulation=common_kwargs["policy_gradient_formulation"],
        sync_wandb=common_kwargs["sync_wandb"],
    )


@app.local_entrypoint()
def main(
    data_dir: str = "",
    data_subdir: str = "data_synth_48",
    campaign_id: str = "stab-qwen3-8b-48t-4ep-kl015-reinf",
    model: str = "Qwen/Qwen3-8B",
    epochs: int = 8,
    num_rollouts: int = 8,
    probe_rollouts: int = 2,
    max_tasks: int = 0,
    max_new_tokens: int = 4096,
    learning_rate: float = 4.0e-5,
    kl_beta: float = 0.015,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 0.5,
    epoch_lr_decay: float = 0.90,
    lora_target_scope: str = "attention",
    min_group_spread: float = 0.04,
    judge_model: str = "meta/muse-spark-1.3-contributor",
    judge_concurrency: int = 12,
    eval_max_tasks: int = 30,
    eval_samples: int = 2,
    seed: int = 42,
    modes: str = "standard,off_policy",
    parallel_arms: bool = True,
    detach_remote: bool = True,
    enable_thinking: bool = False,
    eval_all_epochs: bool = True,
    advantage_method: str = "z_norm",
    loss_type: str = "dr_grpo",
    policy_gradient_formulation: str = "reinforce",
    holistic_weight: float = 0.0,
    min_active_rubric_items: int = 0,
    gen_batch_size: int = 24,
    per_device_batch_size: int = 2,
    grad_accum_steps: int = 4,
    sync_wandb: bool = True,
    out_report: str = "/tmp/halo_hybrid_campaign_report.json",
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if data_dir:
        local_data = Path(data_dir)
        with volume.batch_upload(force=True) as batch:
            for fname in ("zjs_sft_warmstart.jsonl", "zjs_train_tasks.jsonl", "zjs_heldout_eval.jsonl", "manifest.json"):
                fpath = local_data / fname
                if fpath.exists():
                    batch.put_file(fpath, f"/{data_subdir}/{fname}")

    arm_names = [m.strip() for m in modes.split(",") if m.strip()]
    common_kwargs = {
        "campaign_id": campaign_id,
        "data_subdir": data_subdir,
        "model": model,
        "epochs": epochs,
        "num_rollouts": num_rollouts,
        "probe_rollouts": probe_rollouts,
        "max_tasks": max_tasks,
        "max_new_tokens": max_new_tokens,
        "learning_rate": learning_rate,
        "kl_beta": kl_beta,
        "warmup_ratio": warmup_ratio,
        "max_grad_norm": max_grad_norm,
        "epoch_lr_decay": epoch_lr_decay,
        "lora_target_scope": lora_target_scope,
        "min_group_spread": min_group_spread,
        "judge_model": judge_model,
        "judge_concurrency": judge_concurrency,
        "eval_max_tasks": eval_max_tasks,
        "eval_samples": eval_samples,
        "seed": seed,
        "enable_thinking": enable_thinking,
        "eval_all_epochs": eval_all_epochs,
        "advantage_method": advantage_method,
        "loss_type": loss_type,
        "policy_gradient_formulation": policy_gradient_formulation,
        "holistic_weight": holistic_weight,
        "min_active_rubric_items": min_active_rubric_items,
        "gen_batch_size": gen_batch_size,
        "per_device_batch_size": per_device_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "sync_wandb": sync_wandb,
    }

    if detach_remote:
        call = orchestrate_campaign.spawn(arm_names=arm_names, parallel_arms=parallel_arms, common_kwargs=common_kwargs)
        logger.info("Spawned detached Modal orchestrator call_id=%s for %s arms=%s", call.object_id, campaign_id, arm_names)
        return

    report = orchestrate_campaign.remote(arm_names=arm_names, parallel_arms=parallel_arms, common_kwargs=common_kwargs)
    Path(out_report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Modal campaign %s complete -> %s", campaign_id, out_report)
