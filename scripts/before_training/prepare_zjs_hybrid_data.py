#!/usr/bin/env python
"""Prepare balanced ZJS + Muse-rubric training tasks and Benchathon eval tasks for hybrid GRPO experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _stable_sort_key(row_id: str, seed: str) -> str:
    return hashlib.sha256(f"{seed}/{row_id}".encode()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_zjs_tasks(
    train_path: Path,
    rubrics_path: Path,
    *,
    per_domain: int,
    seed: str,
) -> list[dict[str, Any]]:
    """Select a domain-balanced set of ZJS tasks joined with their Muse-generated checklists."""
    train_rows = load_jsonl(train_path)
    rubric_rows = load_jsonl(rubrics_path)
    rubric_by_id = {row["row_id"]: row for row in rubric_rows}

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        row_id = row["input_metadata"]["row_id"]
        rubric = rubric_by_id.get(row_id)
        if rubric is None or not rubric.get("items"):
            continue
        domain = row["input_metadata"].get("dataset_info", {}).get("bereich", "unknown")
        by_domain[domain].append(
            {
                "row_id": row_id,
                "domain": domain,
                "messages": row["messages"],
                "sachverhalt": row["ground_truth"]["sachverhalt"],
                "checklist": rubric["items"],
                "rubric_generator": rubric.get("generator", "unknown"),
            }
        )

    selected: list[dict[str, Any]] = []
    for domain in sorted(by_domain):
        ordered = sorted(by_domain[domain], key=lambda item: _stable_sort_key(item["row_id"], seed))
        selected.extend(ordered[:per_domain])

    selected.sort(key=lambda item: _stable_sort_key(item["row_id"], f"{seed}/order"))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subsumption-dir",
        type=Path,
        required=True,
        help="Path to the local subsumption repository containing ZJS cases, Muse rubrics, and Benchathon rows.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for prepared JSONL files (keep outside git if datasets are private).",
    )
    parser.add_argument(
        "--per-domain",
        type=int,
        default=8,
        help="Number of ZJS cases per legal domain (zivilrecht, strafrecht, oeffentliches_recht).",
    )
    parser.add_argument("--seed", default="halo-hybrid-grpo-v1")
    args = parser.parse_args()

    train_path = args.subsumption_dir / "data" / "rft" / "zjs_rl_train_449.jsonl"
    rubrics_path = args.subsumption_dir / "evaluator" / "zjs_rubrics.jsonl"
    benchathon_path = args.subsumption_dir / "data" / "eval" / "benchathon_rows.jsonl"

    tasks = build_zjs_tasks(train_path, rubrics_path, per_domain=args.per_domain, seed=args.seed)
    benchathon_rows = load_jsonl(benchathon_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks_out = args.output_dir / "zjs_train_tasks.jsonl"
    with tasks_out.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")

    bench_out = args.output_dir / "benchathon_eval.jsonl"
    with bench_out.open("w", encoding="utf-8") as handle:
        for row in benchathon_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "seed": args.seed,
        "per_domain": args.per_domain,
        "zjs_task_count": len(tasks),
        "zjs_row_ids": [t["row_id"] for t in tasks],
        "benchathon_count": len(benchathon_rows),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("Wrote %d ZJS tasks to %s and %d Benchathon rows to %s", len(tasks), tasks_out, len(benchathon_rows), bench_out)


if __name__ == "__main__":
    main()
