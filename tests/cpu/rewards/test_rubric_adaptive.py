"""CPU unit tests for rubric-adaptive GRPO reward parsing, rubric pruning, and BenGER scoring."""

from __future__ import annotations

import json

import pytest

from halo.rewards.rubric_adaptive import (
    BENGER_DIMENSIONS,
    build_rubric_judge_prompt,
    build_rubric_update_prompt,
    combine_rubric_reward,
    parse_benger_score,
    parse_rubric_update,
    parse_rubric_verdicts,
    prune_rubric,
    score_checklist_verdicts,
    strip_thinking,
)

SAMPLE_CHECKLIST = [
    {"category": "Essential", "text": "Prüft § 433 Abs. 1 BGB sauber."},
    {"category": "Important", "text": "Subsumiert den Sachmangel unter § 434 BGB."},
    {"category": "Optional", "text": "Erwähnt die Beweislastumkehr nach § 477 BGB."},
    {"category": "Pitfall", "text": "Verwechselt Rücktritt und Widerruf."},
]


def test_strip_thinking_removes_think_tags():
    raw = "<think>interne überlegung\nmehr text</think>\nA. Anspruch aus § 433 BGB"
    assert strip_thinking(raw) == "A. Anspruch aus § 433 BGB"
    assert strip_thinking("orphan reasoning</think>Final answer") == "Final answer"


def test_parse_rubric_verdicts_json_and_regex_fallback():
    reply = json.dumps(
        {
            "items": [
                {"nr": 1, "erfuellt": "ja", "begruendung": "ok"},
                {"nr": 2, "erfuellt": "teilweise", "begruendung": "lückenhaft"},
                {"nr": 3, "erfuellt": "nein", "begruendung": "fehlt"},
                {"nr": 4, "erfuellt": "ja", "begruendung": "fehler vermieden"},
            ],
            "gesamtwuerdigung": "Solide.",
            "score": 68,
        }
    )
    verdicts, holistic = parse_rubric_verdicts(reply, len(SAMPLE_CHECKLIST))
    assert verdicts == {0: 1.0, 1: 0.5, 2: 0.0, 3: 1.0}
    assert holistic == 68.0

    # Broken JSON should still recover via regex fallback.
    broken = '{"items": [{"nr": 1, "erfuellt": "ja"}, {"nr": 2, "erfuellt": "nein"}, {"nr": 3, "erfuellt": "teilweise"}], "score": 55'
    verdicts_fb, holistic_fb = parse_rubric_verdicts(broken, len(SAMPLE_CHECKLIST))
    assert verdicts_fb == {0: 1.0, 1: 0.0, 2: 0.5}
    assert holistic_fb == 55.0

    # Truncated reply below min_coverage must fail loudly (return None).
    truncated = '{"items": [{"nr": 1, "erfuellt": "ja"}]}'
    verdicts_trunc, _ = parse_rubric_verdicts(truncated, len(SAMPLE_CHECKLIST))
    assert verdicts_trunc is None


def test_score_checklist_verdicts_weights_and_pitfall_penalty():
    # Total non-pitfall weight = 1.0 + 0.7 + 0.3 = 2.0.
    # Got = 1.0*1.0 + 0.7*0.5 + 0.3*0.0 = 1.35 -> frac = 0.675. Pitfall avoided (1.0) -> 0 penalty.
    reward, detail = score_checklist_verdicts({0: 1.0, 1: 0.5, 2: 0.0, 3: 1.0}, SAMPLE_CHECKLIST)
    assert reward == pytest.approx(1.35 / 2.0)
    assert detail["pitfalls_hit"] == 0

    # Pitfall committed (0.0) subtracts 0.5 / total = 0.25.
    reward_pit, detail_pit = score_checklist_verdicts({0: 1.0, 1: 0.5, 2: 0.0, 3: 0.0}, SAMPLE_CHECKLIST)
    assert reward_pit == pytest.approx(1.35 / 2.0 - 0.5 / 2.0)
    assert detail_pit["pitfalls_hit"] == 1

    # Default combine_rubric_reward uses pure checklist reward (no holistic blend, no hard length penalty).
    assert combine_rubric_reward(0.0, 40.0) == pytest.approx(0.0)
    assert combine_rubric_reward(0.5, 90.0) == pytest.approx(0.5)
    assert combine_rubric_reward(0.5, None, word_count=1900) == pytest.approx(0.5)
    # Optional over-length decay scales down cleanly only when explicitly enabled.
    assert combine_rubric_reward(0.8, word_count=1900, word_penalty_start=1400, word_penalty_zero=2400) == pytest.approx(
        0.4
    )


def test_rubric_update_parse_and_prune_removes_solved_items_and_pitfalls():
    reply = json.dumps(
        {
            "items": [
                {"nr": 1, "addressed": True, "reason": "In beiden Versuchen sauber geprüft."},
                {"nr": 2, "addressed": False, "reason": "Subsumtion fehlt."},
                {"nr": 3, "addressed": False, "reason": "Nicht genannt."},
                {"nr": 4, "addressed": True, "reason": "Fehler sicher vermieden."},
            ],
            "summary": "Grundnorm und Pitfall gelöst, Subsumtion bleibt offen.",
        }
    )
    parsed = parse_rubric_update(reply, len(SAMPLE_CHECKLIST))
    assert parsed is not None
    addressed_map, reasons, summary = parsed
    res = prune_rubric(SAMPLE_CHECKLIST, addressed_map, reasons, summary)
    # Both solved substantive item (index 0) and solved Pitfall (index 3) disappear completely.
    assert res.addressed_indices == [0, 3]
    assert res.remaining_indices == [1, 2]
    assert len(res.updated_checklist) == 2
    assert all(it["category"] != "Pitfall" for it in res.updated_checklist)
    assert res.fallback_applied is False

    # Re-scoring on the updated checklist applies no penalty for the removed Pitfall.
    rew_after, detail_after = score_checklist_verdicts({0: 1.0, 1: 0.0}, res.updated_checklist)
    assert detail_after["pitfalls"] == 0
    assert detail_after["pitfalls_hit"] == 0
    assert rew_after == pytest.approx(0.7 / (0.7 + 0.3))

    # If every item and pitfall is solved, the updated rubric becomes empty.
    all_done = {0: True, 1: True, 2: True, 3: True}
    res_empty = prune_rubric(SAMPLE_CHECKLIST, all_done, {}, "all done")
    assert res_empty.updated_checklist == []
    assert res_empty.remaining_indices == []
    assert res_empty.fallback_applied is False

    # Optional min_active_items guard still works when explicitly requested.
    res_guard = prune_rubric(SAMPLE_CHECKLIST, all_done, {}, "all done", min_active_items=2, never_prune_pitfalls=True)
    assert res_guard.fallback_applied is True
    assert res_guard.remaining_indices == [0, 1, 3]
    assert [it["category"] for it in res_guard.updated_checklist] == ["Essential", "Important", "Pitfall"]


def test_prompts_embed_case_items_and_probes():
    judge_prompt = build_rubric_judge_prompt("Sachverhalt X", SAMPLE_CHECKLIST, "<think>t</think>Antwort Y")
    assert "Sachverhalt X" in judge_prompt
    assert "1. [Essential]" in judge_prompt
    assert "Antwort Y" in judge_prompt
    assert "<think>" not in judge_prompt

    update_prompt = build_rubric_update_prompt("Sachverhalt X", SAMPLE_CHECKLIST, ["Probe 1", "Probe 2"])
    assert "NEUER LÖSUNGSVERSUCH 1" in update_prompt
    assert "NEUER LÖSUNGSVERSUCH 2" in update_prompt


def test_parse_benger_score_sums_ten_dimensions():
    payload = {
        "scores": {dim: {"score": max_pts * 0.5, "max": max_pts, "reason": "ok"} for dim, max_pts in BENGER_DIMENSIONS.items()},
        "total_score": 50.0,
        "grade_points": 4,
        "passed": True,
        "overall_assessment": "Gerade bestanden.",
    }
    total, dims, meta = parse_benger_score(json.dumps(payload))
    assert total == pytest.approx(50.0)
    assert len(dims) == 10
    assert meta["passed"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
