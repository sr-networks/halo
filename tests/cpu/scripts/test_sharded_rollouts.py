"""CPU tests for multi-GPU sharded rollout partitioning, checkpoint resume, and deterministic merging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.training.grpo.sharded_rollouts import (
    build_remaining_shards,
    load_partial_checkpoint,
    merge_shard_outputs,
    resolve_visible_gpus,
)


def _make_tasks(n: int) -> list[dict]:
    return [{"row_id": f"case_{i}", "messages": [{"role": "user", "content": f"prompt {i}"}]} for i in range(n)]


@pytest.mark.cpu
def test_resolve_visible_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3,5,7")
    assert resolve_visible_gpus() == ["2", "3", "5", "7"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resolve_visible_gpus() == ["0"]


@pytest.mark.cpu
def test_resume_and_round_robin_merge(tmp_path: Path) -> None:
    tasks = _make_tasks(5)
    num_samples = 6
    total_prompts = len(tasks) * num_samples
    # Simulate single-GPU checkpoint after 14 prompts (tasks 0 & 1 complete, task 2 has 2/6).
    partial_results = [[f"prev_t0_s{s}" for s in range(6)], [f"prev_t1_s{s}" for s in range(6)], ["prev_t2_s0", "prev_t2_s1"], [], []]
    ckpt_path = tmp_path / "rollouts_partial.json"
    ckpt_path.write_text(json.dumps({"done_prompts": 14, "results": partial_results}), encoding="utf-8")

    done, base_results = load_partial_checkpoint(ckpt_path, num_tasks=len(tasks), total_prompts=total_prompts)
    assert done == 14

    shards = build_remaining_shards(tasks=tasks, num_samples=num_samples, start_offset=done, num_workers=4)
    assert len(shards) == 4
    assert [len(s) for s in shards] == [4, 4, 4, 4]

    # Simulate out-of-order worker completion across the 4 shards.
    records = []
    for shard in reversed(shards):
        for item in shard:
            g = item["global_idx"]
            records.append({"global_idx": g, "task_idx": item["task_idx"], "answer": f"gen_{g}"})

    merged = merge_shard_outputs(base_results=base_results, shard_records=records, num_samples=num_samples)
    assert [len(row) for row in merged] == [6, 6, 6, 6, 6]
    assert merged[0] == [f"prev_t0_s{s}" for s in range(6)]
    assert merged[2] == ["prev_t2_s0", "prev_t2_s1", "gen_14", "gen_15", "gen_16", "gen_17"]
    assert merged[4] == ["gen_24", "gen_25", "gen_26", "gen_27", "gen_28", "gen_29"]


@pytest.mark.cpu
def test_merge_fails_loud_on_count_mismatch() -> None:
    with pytest.raises(RuntimeError, match="count mismatch"):
        merge_shard_outputs(
            base_results=[["a"], []],
            shard_records=[{"global_idx": 1, "task_idx": 0, "answer": "b"}],
            num_samples=2,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
