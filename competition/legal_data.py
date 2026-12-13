"""Reconstruct the German law tasks from the archived BGH synthesis and item statistics."""

import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

TRAIN_REPO = "StenRuediger/german-law-rubric-grpo-train-120"
EVAL_REPO = "StenRuediger/german-law-rubric-grpo-eval-40"
TRAIN_REVISION = "e20549bd48a526fcb928655659ad693dc640ba6c"
EVAL_REVISION = "07a6544004d2b3dfa768492ae30796e00a79fdfe"
TRAIN_SHA256 = "9d6066acefc68e04b740808385c62b34fb45cc2b24ec60297449f0a8bb1efc9a"
EVAL_SHA256 = "72bce476175a332ea270899206f4364a09ebe538b82df44fc0a6573c6f95d792"
ROLLOUTS = {
    0: "c87bc9aa376b6e00987d7f79410ffe581aa855283a16f774426533718b61450d",
    1: "10a82673dccd75e224e34f9aba476d5113f6ba69400c0f8d67e5c80a625709e6",
    3: "2761866e2bffd88685caf464c190837de084e78e3446bc680d674ffe6a1f63a1",
    5: "38c85f775d7391cd6cdeb3ba98b8efd28e105595bab5de95a50632f562568c4d",
    7: "b0f4a336dfc9f7861d3d9f7b30b2e1b67358d0cd2dab11584a953ba2de9e6407",
}


def dataset_file(filename: str, digest: str, *, evaluation: bool = False) -> Path:
    """Download a public file and reject any mismatch with the training or evaluation snapshot."""
    repo, rev = (EVAL_REPO, EVAL_REVISION) if evaluation else (TRAIN_REPO, TRAIN_REVISION)
    path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev, token=False))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected data in {repo}/{filename} at {rev}")
    return path


def _order(row: dict, suffix: str = "") -> str:
    return hashlib.sha256(f"halo-hybrid-grpo-v1{suffix}/{row['row_id']}".encode()).hexdigest()


def build_splits(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """Freeze the original held-out set before tightening the filter and expanding training."""
    if len({r["row_id"] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate ID")
    eligible = sorted((r for r in candidates if len(r["rates"]) >= 5), key=_order)
    heldout = []
    for domain in ("strafrecht", "zivilrecht"):
        pool = [r for r in eligible if r["domain"] == domain and sum(r["rates"]) / len(r["rates"]) >= 0.15]
        heldout.extend(pool[12:32])
    frozen = {r["row_id"] for r in heldout}
    train = [r for r in eligible if r["row_id"] not in frozen and sum(r["rates"]) / len(r["rates"]) >= 0.20]
    return sorted(train, key=lambda r: _order(r, "/order")), sorted(heldout, key=lambda r: _order(r, "/heldout"))


def build_task(row: dict, system: str, instruction: str) -> dict:
    """Construct the conversation and the separate fields used only by the judge."""
    question = row["facts"].strip() + "\n\nFragestellung:\n" + row["question"].strip()
    return {
        "row_id": row["row_id"],
        "domain": row["domain"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": instruction.replace("{{sachverhalt}}", question)},
        ],
        "sachverhalt": question,
        "checklist": row["checklist"],
        "rubric_generator": row["rubric_generator"],
    }


def rebuild_tasks(source: Path, output: Path) -> None:
    """Regenerate the released task files and verify their exact contents before writing."""
    archive = json.loads(source.read_text(encoding="utf-8"))
    splits = build_splits(archive["candidates"])
    output.mkdir(parents=True, exist_ok=True)
    for (name, expected), rows in zip([("train", TRAIN_SHA256), ("test", EVAL_SHA256)], splits, strict=True):
        tasks = [build_task(row, archive["system"], archive["instruction"]) for row in rows]
        payload = "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks).encode()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != expected:
            raise ValueError(f"Rebuilt {name} has a different SHA-256: {digest}")
        (output / f"{name}.jsonl").write_bytes(payload)
        sys.stdout.write(f"{name}: {len(tasks)} cases, SHA-256 {digest}\n")


def archived_cases() -> Path:
    return dataset_file(
        "provenance/cases.json", "12487d670d43d93fb268980e7ee6f11e2b4dc084ccc0d11aff4288734cb18e19", evaluation=True
    )


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_batch(groups: list[dict], tasks: list[dict], size: int) -> None:
    """Check group alignment before the trainer discards the original task IDs."""
    for task, group in zip(tasks, groups, strict=True):
        if group["row_id"] != task["row_id"] or group["prompt"] != task["messages"]:
            raise ValueError(f"Unexpected rollout group for {task['row_id']}")
        if len(group["rewards"]) != size or len(group["completions"]) != size:
            raise ValueError(f"Wrong rollout count for {task['row_id']}")
        if any(not 0 <= reward <= 1 for reward in group["rewards"]):
            raise ValueError(f"Invalid reward for {task['row_id']}")
