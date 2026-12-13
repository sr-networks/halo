"""Reproduce the legal GRPO training, score a model, or audit the original measurements."""

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from competition.legal_data import (
    EVAL_SHA256,
    ROLLOUTS,
    TRAIN_SHA256,
    archived_cases,
    check_batch,
    dataset_file,
    read_rows,
    rebuild_tasks,
)
from halo.rewards.rubric_adaptive import score_checklist_verdicts

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples/grpo/offline/qwen3/offline-grpo-qwen3-8b-legal-hybrid.yaml"
ARTIFACTS = ROOT / "artifacts/hybrid_grpo_qwen3_8b_synth_4k"
BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ADAPTER = "StenRuediger/qwen3-8b-german-law-halo-grpo"
ADAPTER_REVISION = "7bfeeb4f77b3731ba7c167bcbe41618b64db8044"


def load_recipe() -> dict:
    """Map the Halo example's model field to the hybrid trainer's CLI argument."""
    config = yaml.safe_load(CONFIG.read_text())
    config["model"] = config.pop("model_name_or_path")
    return config


def stage_batches(directory: Path, group_size: int) -> None:
    tasks = read_rows(dataset_file("train.jsonl", TRAIN_SHA256))
    directory.mkdir(parents=True, exist_ok=True)
    for epoch, digest in ROLLOUTS.items():
        name = f"epoch_{epoch}.jsonl"
        batch = dataset_file(f"rollouts/{name}", digest)
        check_batch(read_rows(batch), tasks, group_size)
        shutil.copyfile(batch, directory / name)


def paired_scores(tasks: list[dict], grades: list[dict]) -> dict[str, list[list[float]]]:
    """Rescore measured marks and require exactly three answers per case on both sides."""
    checklists = {row["row_id"]: row["checklist"] for row in tasks}
    if len(checklists) != len(tasks) or not tasks:
        raise ValueError("Expected distinct held-out IDs")
    scores = {}
    for row in grades:
        key = (row["model"], row["row_id"], row["sample"])
        items = checklists[row["row_id"]]
        marks = row["verdict"]
        if key in scores or len(marks) != len(items) or any(m not in (0, 0.5, 1) for m in marks):
            raise ValueError(f"Duplicate or malformed grade for {key}")
        scores[key] = score_checklist_verdicts(dict(enumerate(marks)), items)[0]
    models = ("base", "adapter")
    if set(scores) != {(m, case, i) for m in models for case in checklists for i in range(3)}:
        raise ValueError("Incomplete paired evaluation")
    return {m: [[scores[m, case, i] for case in checklists] for i in range(3)] for m in models}


def verify(directory: Path, config: dict) -> None:
    rebuild_tasks(archived_cases(), directory)
    stage_batches(directory / "rollouts", config["num_rollouts"])
    tasks = read_rows(directory / "test.jsonl")
    grades = json.loads((ARTIFACTS / "paired_item_grades.json").read_text())
    scores = paired_scores(tasks, grades)
    summaries = {
        "base": json.loads((ARTIFACTS / "n120_baselines_summary.json").read_text())["base_n120"],
        "adapter": json.loads(
            (ARTIFACTS / "hybrid_discoverer_partial/heldout_std_2x2_iterative_ep8_n120_summary.json").read_text()
        ),
    }
    for model, draws in scores.items():
        cases = summaries[model]["case_means"]
        for task, values in zip(tasks, zip(*draws, strict=True), strict=True):
            if abs(statistics.mean(values) - cases[task["row_id"]]) > 1e-10:
                raise ValueError(f"Score mismatch for {model} on {task['row_id']}")
        means = [statistics.mean(draw) for draw in draws]
        sys.stdout.write(json.dumps({"model": model, "sample_means": means, "mean": statistics.mean(means)}) + "\n")


def flags(config: dict) -> list[str]:
    result = []
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            result.append(flag)
        elif value is not False:
            result.extend([flag, str(value)])
    return result


def launch(module: str, arguments: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    subprocess.run([sys.executable, "-m", module, *arguments], cwd=ROOT, env=env, check=True)


def train(directory: Path, config: dict, regenerate: bool) -> None:
    args = ["--mode", "standard", "--output-dir", str(directory)]
    if regenerate:
        args += ["--tasks-jsonl", str(dataset_file("train.jsonl", TRAIN_SHA256))]
    else:
        stage_batches(directory / "rollouts", config["num_rollouts"])
        args += ["--scored-dir", str(directory / "rollouts")]
    launch("scripts.training.grpo.hybrid_rubric", args + flags(config))


def evaluate(directory: Path, config: dict, args: argparse.Namespace) -> None:
    tasks = (
        args.tasks_jsonl.resolve() if args.tasks_jsonl else dataset_file("test.jsonl", EVAL_SHA256, evaluation=True)
    )
    rows = read_rows(tasks)
    if not rows or len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty file of distinct evaluation tasks")
    settings = {
        key: config[key]
        for key in (
            "model",
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "enable_thinking",
            "judge_model",
            "judge_concurrency",
            "judge_reasoning_effort",
            "holistic_weight",
        )
    }
    labels = ("base", "adapter") if args.both else ("base" if args.base else "adapter",)
    if "adapter" in labels:
        adapter = (
            args.adapter.resolve()
            if args.adapter
            else snapshot_download(
                ADAPTER,
                revision=ADAPTER_REVISION,
                token=False,
                allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
            )
        )
    settings.update(tasks_jsonl=tasks, samples=3, batch_size=config["gen_batch_size"])
    runs = []
    for seed in args.seeds or [args.seed]:
        output = directory / f"seed_{seed}" if args.seeds else directory
        output.mkdir(exist_ok=True)
        scores = {}
        for label in labels:
            options = dict(settings, out_dir=output, label=label, seed=seed)
            if label == "adapter":
                options["adapter"] = adapter
            launch("scripts.eval.eval_heldout_rubric", flags(options))
            summary = json.loads((output / f"heldout_{label}_summary.json").read_text())
            if summary["valid_judged"] != 3 * len(rows) or summary["total_answers"] != 3 * len(rows):
                raise ValueError("Incomplete evaluation. Check the judge responses before reporting a score.")
            if (
                summary["seed"] != seed
                or summary["label"] != label
                or summary["judge_model"] != settings["judge_model"]
                or set(summary["case_means"]) != {row["row_id"] for row in rows}
            ):
                raise ValueError("Evaluation summary does not match the requested run")
            score = summary["mean_rubric_reward"]
            if not 0 <= score <= 1 or not math.isclose(
                score, statistics.mean(summary["case_means"].values()), abs_tol=1e-12
            ):
                raise ValueError("Inconsistent evaluation score")
            scores[label] = score
            sys.stdout.write(json.dumps({"model": label, "seed": seed, "mean": score}) + "\n")
        if args.both:
            scores["adapter_minus_base"] = scores["adapter"] - scores["base"]
        runs.append({"seed": seed, **scores})
    if args.seeds:
        report = {"judge": settings["judge_model"], "cases": len(rows), "samples_per_case": 3, "runs": runs}
        for key in scores:
            values = [run[key] for run in runs]
            report[key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
        (directory / "three_seeds.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        sys.stdout.write(json.dumps(report) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("data", "verify", "train", "eval"):
        command = commands.add_parser(name)
        command.add_argument(
            "--output-dir", type=Path, help="New directory. Defaults to a unique temporary directory."
        )
        if name == "train":
            command.add_argument(
                "--regenerate", action="store_true", help="Generate new rollouts and pay for OpenRouter grading."
            )
        if name == "eval":
            model = command.add_mutually_exclusive_group()
            model.add_argument("--base", action="store_true")
            model.add_argument("--adapter", type=Path, help="Local PEFT directory. Defaults to the published adapter.")
            model.add_argument(
                "--both", action="store_true", help="Evaluate the base and the published adapter with matched seeds."
            )
            seeds = command.add_mutually_exclusive_group()
            seeds.add_argument("--seed", type=int, default=42)
            seeds.add_argument(
                "--seeds", type=int, nargs=3, help="Run three distinct generation seeds and summarize their scores."
            )
            command.add_argument("--tasks-jsonl", type=Path, help="Fresh tasks in the test.jsonl format.")
    args = parser.parse_args()
    if args.action == "eval":
        requested = args.seeds or [args.seed]
        if len(set(requested)) != len(requested) or any(not 0 <= seed < 2**32 for seed in requested):
            parser.error("Use distinct nonnegative 32-bit seeds")
    if (args.action == "eval" or getattr(args, "regenerate", False)) and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Live grading requires OPENROUTER_API_KEY and may incur charges. Use verify for saved grades.")
    if args.output_dir:
        directory = args.output_dir.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = Path(tempfile.mkdtemp(prefix="halo-law-"))
    sys.stdout.write(f"Output directory: {directory}\n")
    sys.stdout.flush()
    config = load_recipe()
    if args.action == "data":
        rebuild_tasks(archived_cases(), directory)
    elif args.action == "verify":
        verify(directory, config)
    else:
        config["model"] = snapshot_download(
            config["model"],
            revision=BASE_REVISION,
            token=False,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
        )
        if args.action == "train":
            train(directory, config, args.regenerate)
        else:
            evaluate(directory, config, args)


if __name__ == "__main__":
    main()
