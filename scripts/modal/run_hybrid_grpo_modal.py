#!/usr/bin/env python
"""Run the Halo Standard vs Off-Policy vs Hybrid Rubric-Adaptive GRPO suite on Modal (1x H100).

Uses Halo's official Hopper image with this repository's local checkout overlaid onto /workspace so every
experiment runs the modified Halo code and OfflineGRPOTrainer.

Usage (from repo root):
    uv run --no-project --with modal modal run scripts/modal/run_hybrid_grpo_modal.py \
        --data-dir /tmp/halo_zjs_hybrid_data --epochs 4 --num-rollouts 8 --probe-rollouts 2
"""

from __future__ import annotations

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
        }
    )
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "examples"), remote_path="/workspace/examples")
    .add_local_dir(str(REPO_ROOT / "tests"), remote_path="/workspace/tests")
)


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={"/mnt/halo": volume},
    secrets=[runtime_secret],
    timeout=4 * 3600,
)
def run_campaign(
    *,
    campaign_id: str,
    model: str,
    epochs: int,
    num_rollouts: int,
    probe_rollouts: int,
    max_tasks: int,
    max_new_tokens: int,
    learning_rate: float,
    kl_beta: float,
    judge_model: str,
    eval_max_tasks: int,
    eval_samples: int,
    seed: int,
    modes_csv: str,
    enable_thinking: bool = False,
    warmstart_sft: bool = False,
    eval_all_epochs: bool = True,
    advantage_method: str = "z_norm",
    loss_type: str = "dapo",
    policy_gradient_formulation: str = "prob_weighted",
    holistic_weight: float = 0.0,
    min_active_rubric_items: int = 0,
    gen_batch_size: int = 16,
    per_device_batch_size: int = 2,
    grad_accum_steps: int = 4,
    probe_only: bool = False,
) -> dict:
    """Execute optional Halo SFT warm-start, run the requested GRPO arms, and evaluate on held-out task-specific rubrics."""
    for subdir in ("hf", "hf/datasets", "tmp", "data", "models", "runs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    # Verify in-image CPU unit tests for our new module before spending GPU time.
    subprocess.run(
        ["pytest", "-q", "tests/cpu/rewards/test_rubric_adaptive.py", "tests/cpu/conventions/test_import_layering.py"],
        check=True,
    )

    active_model = model
    if warmstart_sft:
        sft_dir = Path("/mnt/halo/models/qwen3-1.7b-zjs-sft")
        existing_ckpts = sorted(
            (p for p in sft_dir.glob("checkpoint-*") if (p / "config.json").exists()),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not existing_ckpts:
            logger.info("Running Halo SFT warm-start on disjoint ZJS solutions -> %s", sft_dir)
            subprocess.run(
                [
                    "python",
                    "-u",
                    "scripts/training/sft.py",
                    "examples/sft/qwen3/qwen3-1.7b-zjs-warmstart.yaml",
                    f"--model_name_or_path={model}",
                    f"--output_dir={sft_dir}",
                    f"--seed={seed}",
                ],
                check=True,
            )
            volume.commit()
            existing_ckpts = sorted(
                (p for p in sft_dir.glob("checkpoint-*") if (p / "config.json").exists()),
                key=lambda p: int(p.name.split("-")[-1]),
            )
        if not existing_ckpts:
            raise FileNotFoundError(f"Halo SFT warm-start produced no checkpoint-* under {sft_dir}")
        active_model = str(existing_ckpts[-1])
        logger.info("Using Halo SFT warm-start checkpoint as pi_0: %s", active_model)

    tasks_jsonl = Path("/mnt/halo/data/zjs_train_tasks.jsonl")
    heldout_jsonl = Path("/mnt/halo/data/zjs_heldout_eval.jsonl")
    if not tasks_jsonl.exists() or not heldout_jsonl.exists():
        raise FileNotFoundError(f"Expected staged datasets in /mnt/halo/data/: {tasks_jsonl}, {heldout_jsonl}")

    campaign_dir = Path("/mnt/halo/runs") / campaign_id
    shared_epoch0 = campaign_dir / "shared_epoch0"
    eval_dir = campaign_dir / "heldout_eval"
    campaign_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    modes = [] if probe_only else [m.strip() for m in modes_csv.split(",") if m.strip()]
    arm_summaries: dict[str, dict] = {}

    for mode in modes:
        arm_dir = campaign_dir / mode
        cmd = [
            "python",
            "-u",
            "scripts/training/grpo/hybrid_rubric.py",
            "--mode",
            mode,
            "--model",
            active_model,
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
            str(probe_rollouts),
            "--min-active-rubric-items",
            str(min_active_rubric_items),
            "--max-new-tokens",
            str(max_new_tokens),
            "--max-completion-length",
            str(max_new_tokens + 64),
            "--gen-batch-size",
            str(gen_batch_size),
            "--per-device-batch-size",
            str(per_device_batch_size),
            "--grad-accum-steps",
            str(grad_accum_steps),
            "--learning-rate",
            str(learning_rate),
            "--kl-beta",
            str(kl_beta),
            "--advantage-method",
            advantage_method,
            "--loss-type",
            loss_type,
            "--policy-gradient-formulation",
            policy_gradient_formulation,
            "--holistic-weight",
            str(holistic_weight),
            "--judge-model",
            judge_model,
            "--seed",
            str(seed),
            "--run-name",
            f"{campaign_id}-{mode}",
        ]
        if max_tasks > 0:
            cmd.extend(["--max-tasks", str(max_tasks)])
        if enable_thinking:
            cmd.append("--enable-thinking")
        subprocess.run(cmd, check=True)
        volume.commit()
        arm_summaries[mode] = json.loads((arm_dir / "run_summary.json").read_text(encoding="utf-8"))

    # Evaluate base policy + final checkpoints (and optionally every intermediate epoch) on held-out task-specific rubrics.
    eval_targets: list[tuple[str, Path | None, int]] = [("base", None, eval_samples)]
    if eval_all_epochs and (shared_epoch0 / "adapter").exists() and modes:
        eval_targets.append(("shared_ep0", shared_epoch0 / "adapter", 1))
    for mode in modes:
        if eval_all_epochs:
            for ep in range(1, epochs - 1):
                ep_adapter = campaign_dir / mode / f"epoch_{ep}" / "adapter"
                if ep_adapter.exists():
                    eval_targets.append((f"{mode}_ep{ep}", ep_adapter, 1))
        final_adapter = Path(arm_summaries[mode]["final_adapter"])
        eval_targets.append((mode, final_adapter, eval_samples))

    eval_summaries: dict[str, dict] = {}
    for label, adapter_path, n_samples in eval_targets:
        summary_file = eval_dir / f"heldout_{label}_summary.json"
        if summary_file.exists():
            eval_summaries[label] = json.loads(summary_file.read_text(encoding="utf-8"))
            continue
        eval_cmd = [
            "python",
            "-u",
            "scripts/eval/eval_heldout_rubric.py",
            "--model",
            active_model,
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
            "--holistic-weight",
            str(holistic_weight),
            "--seed",
            str(seed),
            "--judge-model",
            judge_model,
        ]
        if adapter_path is not None:
            eval_cmd.extend(["--adapter", str(adapter_path)])
        if enable_thinking:
            eval_cmd.append("--enable-thinking")
        subprocess.run(eval_cmd, check=True)
        volume.commit()
        eval_summaries[label] = json.loads(summary_file.read_text(encoding="utf-8"))

    report = {
        "campaign_id": campaign_id,
        "model": active_model,
        "base_model": model,
        "warmstart_sft": warmstart_sft,
        "epochs": epochs,
        "num_rollouts": num_rollouts,
        "probe_rollouts": probe_rollouts,
        "judge_model": judge_model,
        "arms": arm_summaries,
        "heldout_eval": eval_summaries,
    }
    (campaign_dir / "campaign_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    data_dir: str = "/tmp/halo_zjs_hybrid_data",
    campaign_id: str = "qwen3-1.7b-zjs-v1",
    model: str = "Qwen/Qwen3-1.7B",
    epochs: int = 4,
    num_rollouts: int = 8,
    probe_rollouts: int = 2,
    max_tasks: int = 0,
    max_new_tokens: int = 1536,
    learning_rate: float = 2.0e-5,
    kl_beta: float = 0.04,
    judge_model: str = "meta/muse-spark-1.3-contributor",
    eval_max_tasks: int = 30,
    eval_samples: int = 2,
    seed: int = 42,
    modes: str = "standard,off_policy,hybrid",
    enable_thinking: bool = False,
    warmstart_sft: bool = False,
    eval_all_epochs: bool = True,
    advantage_method: str = "z_norm",
    loss_type: str = "dapo",
    policy_gradient_formulation: str = "prob_weighted",
    holistic_weight: float = 0.0,
    min_active_rubric_items: int = 0,
    gen_batch_size: int = 16,
    per_device_batch_size: int = 2,
    grad_accum_steps: int = 4,
    probe_only: bool = False,
    out_report: str = "/tmp/halo_hybrid_campaign_report.json",
) -> None:
    local_data = Path(data_dir)
    with volume.batch_upload(force=True) as batch:
        for fname in ("zjs_sft_warmstart.jsonl", "zjs_train_tasks.jsonl", "zjs_heldout_eval.jsonl", "manifest.json"):
            fpath = local_data / fname
            if fpath.exists():
                batch.put_file(fpath, f"/data/{fname}")

    report = run_campaign.remote(
        campaign_id=campaign_id,
        model=model,
        epochs=epochs,
        num_rollouts=num_rollouts,
        probe_rollouts=probe_rollouts,
        max_tasks=max_tasks,
        max_new_tokens=max_new_tokens,
        learning_rate=learning_rate,
        kl_beta=kl_beta,
        judge_model=judge_model,
        eval_max_tasks=eval_max_tasks,
        eval_samples=eval_samples,
        seed=seed,
        modes_csv=modes,
        enable_thinking=enable_thinking,
        warmstart_sft=warmstart_sft,
        eval_all_epochs=eval_all_epochs,
        advantage_method=advantage_method,
        loss_type=loss_type,
        policy_gradient_formulation=policy_gradient_formulation,
        holistic_weight=holistic_weight,
        min_active_rubric_items=min_active_rubric_items,
        gen_batch_size=gen_batch_size,
        per_device_batch_size=per_device_batch_size,
        grad_accum_steps=grad_accum_steps,
        probe_only=probe_only,
    )
    Path(out_report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for label, ev in report["heldout_eval"].items():
        arm = report["arms"].get(label, {})
        rollouts = arm.get("total_rollouts_generated", 0)
        jcost = arm.get("total_judge_cost_usd", 0.0)
        logger.info(
            "RESULT %-12s | heldout_rubric=%.4f median=%.4f holistic=%s | rollouts=%d judge_cost=$%.3f",
            label,
            ev["mean_rubric_reward"],
            ev["median_rubric_reward"],
            f"{ev['mean_holistic_score']:.1f}" if ev.get("mean_holistic_score") is not None else "n/a",
            rollouts,
            jcost,
        )
