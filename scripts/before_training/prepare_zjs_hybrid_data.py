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
    parser.add_argument(
        "--heldout-per-domain",
        type=int,
        default=15,
        help="Number of disjoint held-out lockbox ZJS cases per legal domain (max 15 -> 45 total).",
    )
    parser.add_argument(
        "--use-high-spread",
        action="store_true",
        help="Select training cases from zjs_overfit32.jsonl (high within-case reward spread), excluding lockbox overlap.",
    )
    parser.add_argument(
        "--source",
        choices=["zjs", "synth"],
        default="zjs",
        help="Case pool: 'zjs' (ZJS exam cases + lockbox) or 'synth' (synthetic BGH legal cases + filtered rubrics).",
    )
    parser.add_argument(
        "--min-met-rate",
        type=float,
        default=0.15,
        help="Minimum precomputed mean item met_rate when --source=synth (filters out floor-zero cases).",
    )
    parser.add_argument(
        "--keep-heldout-from",
        type=Path,
        default=None,
        help="Optional existing zjs_heldout_eval.jsonl whose exact held-out rows are preserved and excluded from train.",
    )
    parser.add_argument("--seed", default="halo-hybrid-grpo-v1")
    args = parser.parse_args()

    if args.source == "synth":
        synth_path = args.subsumption_dir / "data" / "rft" / "synth_train.jsonl"
        rubrics_path = args.subsumption_dir / "data" / "rft" / "synth_rubrics_filtered.jsonl"
        all_rows = build_zjs_tasks(synth_path, rubrics_path, per_domain=999, seed=args.seed)
        filtered = []
        for task in all_rows:
            rates = [
                float(it["met_rate"])
                for it in task["checklist"]
                if it.get("category") != "Pitfall" and "met_rate" in it
            ]
            if len(rates) >= 5 and (sum(rates) / len(rates)) >= args.min_met_rate:
                filtered.append(task)
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for task in filtered:
            by_dom[task["domain"]].append(task)
        tasks = []
        if args.keep_heldout_from is not None:
            heldout = load_jsonl(args.keep_heldout_from)
            fixed_heldout_ids = {t["row_id"] for t in heldout}
            for dom in sorted(by_dom):
                ordered = [
                    item
                    for item in sorted(by_dom[dom], key=lambda item: _stable_sort_key(item["row_id"], args.seed))
                    if item["row_id"] not in fixed_heldout_ids
                ]
                tasks.extend(ordered[: args.per_domain])
            tasks.sort(key=lambda item: _stable_sort_key(item["row_id"], f"{args.seed}/order"))
        else:
            heldout = []
            for dom in sorted(by_dom):
                ordered = sorted(by_dom[dom], key=lambda item: _stable_sort_key(item["row_id"], args.seed))
                tasks.extend(ordered[: args.per_domain])
                heldout.extend(ordered[args.per_domain : args.per_domain + args.heldout_per_domain])
            tasks.sort(key=lambda item: _stable_sort_key(item["row_id"], f"{args.seed}/order"))
            heldout.sort(key=lambda item: _stable_sort_key(item["row_id"], f"{args.seed}/heldout"))
        sft_rows = []
    else:
        train_path = args.subsumption_dir / "data" / "rft" / (
            "zjs_overfit32.jsonl" if args.use_high_spread else "zjs_rl_train_449.jsonl"
        )
        lockbox_path = args.subsumption_dir / "data" / "rft" / "zjs_rl_lockbox_45.jsonl"
        rubrics_path = args.subsumption_dir / "evaluator" / "zjs_rubrics.jsonl"
        sft_source_path = args.subsumption_dir / "data" / "rft" / "zjs_ctxdistill_sft_8b.jsonl"

        heldout = build_zjs_tasks(
            lockbox_path, rubrics_path, per_domain=args.heldout_per_domain, seed=f"{args.seed}/heldout"
        )
        heldout_ids = {t["row_id"] for t in heldout}
        if args.use_high_spread:
            all_high = build_zjs_tasks(train_path, rubrics_path, per_domain=999, seed=args.seed)
            tasks = [t for t in all_high if t["row_id"] not in heldout_ids][: args.per_domain * 3]
        else:
            tasks = build_zjs_tasks(train_path, rubrics_path, per_domain=args.per_domain, seed=args.seed)
        sft_rows = []
        if sft_source_path.exists():
            train_ids_pre = {t["row_id"] for t in tasks}
            for row in load_jsonl(sft_source_path):
                rid = row.get("row_id")
                if rid and rid not in train_ids_pre and rid not in heldout_ids and row.get("messages"):
                    sft_rows.append({"messages": row["messages"]})

    heldout_ids = {t["row_id"] for t in heldout}
    train_ids = {t["row_id"] for t in tasks}
    overlap = train_ids & heldout_ids
    if overlap:
        raise ValueError(f"Training and held-out sets overlap on {len(overlap)} row(s): {sorted(overlap)[:5]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks_out = args.output_dir / "zjs_train_tasks.jsonl"
    with tasks_out.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")

    heldout_out = args.output_dir / "zjs_heldout_eval.jsonl"
    with heldout_out.open("w", encoding="utf-8") as handle:
        for row in heldout:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    sft_out = args.output_dir / "zjs_sft_warmstart.jsonl"
    with sft_out.open("w", encoding="utf-8") as handle:
        for row in sft_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "seed": args.seed,
        "per_domain": args.per_domain,
        "heldout_per_domain": args.heldout_per_domain,
        "sft_warmstart_count": len(sft_rows),
        "zjs_task_count": len(tasks),
        "zjs_row_ids": [t["row_id"] for t in tasks],
        "heldout_count": len(heldout),
        "heldout_row_ids": [t["row_id"] for t in heldout],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info(
        "Wrote %d SFT warm-start rows, %d ZJS RL tasks, and %d held-out rubric tasks to %s",
        len(sft_rows),
        len(tasks),
        len(heldout),
        args.output_dir,
    )


if __name__ == "__main__":
    main()
