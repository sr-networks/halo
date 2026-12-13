"""CPU tests for Hybrid v2 soft rubric reweighting and FIFO sliding-window replay pool."""

from __future__ import annotations

import pytest

from halo.rewards.rubric_adaptive import (
    compute_soft_rubric_multipliers,
    score_checklist_verdicts,
    score_checklist_verdicts_weighted,
)
from scripts.training.grpo.run_hybrid_v2_replay import rescore_pool_soft, update_fifo_replay_pool


@pytest.mark.cpu
def test_soft_multipliers_pin_pitfalls_and_downweight_mastered() -> None:
    checklist = [
        {"category": "Essential", "text": "norm"},
        {"category": "Important", "text": "subsumtion"},
        {"category": "Pitfall", "text": "wrong rule"},
    ]
    # Both k=2 probes nailed item 0, missed item 1, and avoided pitfall 2.
    probes = [{"0": 1.0, "1": 0.0, "2": 1.0}, {"0": 1.0, "1": 0.0, "2": 1.0}]
    mults = compute_soft_rubric_multipliers(checklist, probes, unmastered_weight=1.5, mastered_weight=0.4)
    assert mults == [0.4, 1.5, 1.0]


@pytest.mark.cpu
def test_weighted_scoring_matches_unweighted_at_unit_multipliers() -> None:
    checklist = [
        {"category": "Essential", "text": "a"},
        {"category": "Important", "text": "b"},
        {"category": "Pitfall", "text": "p"},
    ]
    verdict = {0: 1.0, 1: 0.5, 2: 0.0}
    r_base, d_base = score_checklist_verdicts(verdict, checklist)
    r_unit, d_unit = score_checklist_verdicts_weighted(verdict, checklist, multipliers=[1.0, 1.0, 1.0])
    assert r_unit == pytest.approx(r_base)
    assert d_unit == d_base


@pytest.mark.cpu
def test_fifo_replay_pool_evicts_oldest_and_rescores_deterministically() -> None:
    tasks = [
        {
            "row_id": "t0",
            "messages": [{"role": "user", "content": "q"}],
            "checklist": [
                {"category": "Essential", "text": "mastered"},
                {"category": "Essential", "text": "hard"},
            ],
        }
    ]
    init_pool = [
        [{"completion": f"old_{i}", "verdict": {"0": 1.0, "1": 0.0}, "origin_epoch": 0, "valid": True} for i in range(6)]
    ]
    fresh_rollouts = [["new_0", "new_1"]]
    fresh_details = [
        [
            {"verdict": {"0": 1.0, "1": 1.0}, "valid": True},
            {"verdict": {"0": 1.0, "1": 0.0}, "valid": True},
        ]
    ]
    new_pool = update_fifo_replay_pool(
        init_pool,
        fresh_rollouts=fresh_rollouts,
        fresh_details=fresh_details,
        epoch=1,
        pool_size=6,
    )
    assert [e["completion"] for e in new_pool[0]] == ["old_2", "old_3", "old_4", "old_5", "new_0", "new_1"]
    assert [e["origin_epoch"] for e in new_pool[0]] == [0, 0, 0, 0, 1, 1]

    rewards, mults = rescore_pool_soft(tasks, new_pool, fresh_details, unmastered_weight=1.5, mastered_weight=0.4)
    # Item 0 mastered (1.0 -> 0.4), item 1 half-mastered (0.5 -> 0.95).
    assert mults[0] == [0.4, 0.95]
    # new_0 hits both items -> reward 1.0; old completions hit only mastered item 0 -> 0.4 / (0.4 + 0.95)
    assert rewards[0][4] == pytest.approx(1.0)
    assert rewards[0][0] == pytest.approx(0.4 / 1.35)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
