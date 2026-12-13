"""Check the legal GRPO entry points without inference, network access or judge calls."""

import argparse
import json
from pathlib import Path

import pytest

from competition import legal_data, reproduce, synthesize_cases
from scripts.training.grpo import hybrid_rubric


def test_replay_preserves_epoch_schedule_and_adapter_chain(tmp_path, monkeypatch):
    commands = []
    config = reproduce.load_recipe()
    assert config["model"] == "Qwen/Qwen3-8B"
    args = hybrid_rubric.build_parser().parse_args(
        [
            "--mode",
            "standard",
            "--scored-dir",
            str(tmp_path / "groups"),
            "--output-dir",
            str(tmp_path),
            *reproduce.flags(config),
        ]
    )

    def capture(command, *, check, env):
        assert check
        parsed = hybrid_rubric.build_parser().parse_args(command[2:])
        parsed.epoch_dir.mkdir()
        (parsed.epoch_dir / "train_metrics.json").write_text("{}")
        commands.append(parsed)

    monkeypatch.setattr(hybrid_rubric.subprocess, "run", capture)
    hybrid_rubric.train_scored_batches(args)
    for epoch, (run, source) in enumerate(zip(commands, [0, 1, 1, 3, 3, 5, 5, 7, 7], strict=True)):
        assert run.dataset_jsonl == tmp_path / "groups" / f"epoch_{source}.jsonl"
        assert run.prev_adapter == (tmp_path / f"epoch_{epoch - 1}" / "adapter" if epoch else None)
        assert run.seed == 42 + epoch * 97
        assert run.learning_rate == pytest.approx(6e-5 * 0.9**epoch)
        assert run.enable_thinking and run.report_to == "none"
        assert run.grad_accum_steps == 24 and run.per_device_batch_size == 1


def test_reject_incomplete_or_misaligned_rollouts():
    tasks = [{"row_id": "a", "messages": ["facts"]}]
    group = {"row_id": "a", "prompt": ["facts"], "rewards": [0.2], "completions": ["answer"]}
    legal_data.check_batch([group], tasks, 1)
    for batch in ([], [dict(group, row_id="b")], [dict(group, rewards=[])], [dict(group, rewards=[float("nan")])]):
        with pytest.raises(ValueError):
            legal_data.check_batch(batch, tasks, 1)


def test_frozen_split_is_disjoint_and_order_independent():
    rows = [
        {"domain": law, "row_id": f"{law}{i}", "rates": [0.2] * 5}
        for law in ("strafrecht", "zivilrecht")
        for i in range(40)
    ]
    train, test = legal_data.build_splits(rows)
    assert len(train) == len(test) == 40
    assert {r["row_id"] for r in train}.isdisjoint(r["row_id"] for r in test)
    assert (train, test) == legal_data.build_splits(rows[::-1])
    with pytest.raises(ValueError, match="Duplicate"):
        legal_data.build_splits([*rows, rows[0]])


def test_checklist_uses_complete_pairs():
    tasks = [{"row_id": "a", "checklist": [{"category": "Essential"}, {"category": "Pitfall"}]}]
    grades = [
        {"model": model, "row_id": "a", "sample": i, "verdict": [1, 0]}
        for model in ("base", "adapter")
        for i in range(3)
    ]
    assert reproduce.paired_scores(tasks, grades)["base"] == [[0.5]] * 3
    for invalid in (grades[:-1], [*grades, grades[0]], [*grades[:-1], dict(grades[-1], verdict=[1])]):
        with pytest.raises(ValueError):
            reproduce.paired_scores(tasks, invalid)


@pytest.mark.parametrize("base", [True, False])
def test_live_eval_scores_requested_model_and_seed(tmp_path, monkeypatch, base):
    tasks = tmp_path / "fresh.jsonl"
    tasks.write_text('{"row_id":"fresh"}\n')
    args = argparse.Namespace(
        tasks_jsonl=tasks, base=base, both=False, adapter=tmp_path / "local", seed=17, seeds=None
    )

    def simulate(module, flags):
        assert module == "scripts.eval.eval_heldout_rubric"
        assert ("--adapter" in flags) != base
        assert flags[flags.index("--seed") + 1] == "17"
        assert flags[flags.index("--batch-size") + 1] == "32"
        assert flags[flags.index("--samples") + 1] == "3"
        assert Path(flags[flags.index("--tasks-jsonl") + 1]) == tasks
        label = "base" if base else "adapter"
        (tmp_path / f"heldout_{label}_summary.json").write_text(json.dumps({"total_answers": 3, "valid_judged": 2}))

    monkeypatch.setattr(reproduce, "launch", simulate)
    with pytest.raises(ValueError, match="Incomplete"):
        reproduce.evaluate(tmp_path, reproduce.load_recipe(), args)


def test_item_filter_preserves_pitfalls_and_boundary():
    row = {"checklist": [{"category": "Important"}] * 5 + [{"category": "Pitfall"}]}
    filtered = synthesize_cases.filter_items(row, [[1] * 6, [0, 0, 0, 0, 1, 1]])
    assert filtered["rates"] == [0.5] * 4
    assert len(filtered["checklist"]) == 5
    assert filtered["checklist"][-1]["category"] == "Pitfall"


def test_synthesis_keeps_reference_solution_out_of_blind_prompt(monkeypatch):
    example = {"row_id": "id", "domain": "zivilrecht", "source": "court"}
    calls = []
    replies = iter(
        [
            "### SACHVERHALT\nFacts\n### FRAGESTELLUNG\nQuestion\n### MUSTERLÖSUNG\nGold answer\n### ERGEBNIS\nOutcome",
            "blind " * 120,
            '{"gleich": true}',
            '{"items": [{"category": "Essential", "text": "Requirement"}]}',
        ]
    )

    def respond(prompt, limit, **kwargs):
        calls.append(prompt)
        return next(replies)

    monkeypatch.setattr(synthesize_cases, "decision_prompt", lambda _: "Generate")
    monkeypatch.setattr(synthesize_cases, "complete", respond)
    case = synthesize_cases.synthesize(example, remote=False)
    assert "Question" in calls[1] and "Gold answer" not in calls[1] and "Outcome" not in calls[1]
    assert "Outcome" in calls[2] and "Gold answer" in calls[3]
    assert case["facts"] == "Facts" and case["checklist"][0]["text"] == "Requirement"


@pytest.mark.parametrize("command", [["eval"], ["train", "--regenerate"]])
def test_paid_grading_without_credentials_stops_before_download(monkeypatch, command):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(reproduce.sys, "argv", ["reproduce", *command])
    monkeypatch.setattr(reproduce, "snapshot_download", lambda *a, **k: pytest.fail("premature model download"))
    with pytest.raises(SystemExit) as exc:
        reproduce.main()
    assert exc.value.code == 2


def test_paired_three_seed_eval(tmp_path, monkeypatch):
    tasks = tmp_path / "test.jsonl"
    tasks.write_text('{"row_id": "case"}\n')
    output = tmp_path / "evaluation"
    args = [
        "reproduce",
        "eval",
        "--both",
        "--seeds",
        "42",
        "43",
        "44",
        "--tasks-jsonl",
        str(tasks),
        "--output-dir",
        str(output),
    ]
    calls = []

    def simulate(module, flags):
        assert module == "scripts.eval.eval_heldout_rubric"
        seed = int(flags[flags.index("--seed") + 1])
        label = flags[flags.index("--label") + 1]
        directory = Path(flags[flags.index("--out-dir") + 1])
        assert directory == output / f"seed_{seed}"
        assert ("--adapter" in flags) == (label == "adapter")
        calls.append((seed, label))
        score = 0.1 if label == "base" else (seed - 40) / 10
        summary = {
            "seed": seed,
            "label": label,
            "judge_model": flags[flags.index("--judge-model") + 1],
            "total_answers": 3,
            "valid_judged": 3,
            "mean_rubric_reward": score,
            "case_means": {"case": score},
        }
        (directory / f"heldout_{label}_summary.json").write_text(json.dumps(summary))

    monkeypatch.setattr(reproduce, "launch", simulate)
    monkeypatch.setattr(reproduce, "snapshot_download", lambda name, **kwargs: name)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-by-mocked-launcher")
    monkeypatch.setattr(reproduce.sys, "argv", args)
    reproduce.main()
    assert calls == [(seed, label) for seed in [42, 43, 44] for label in ["base", "adapter"]]
    report = json.loads((output / "three_seeds.json").read_text())
    assert [r["seed"] for r in report["runs"]] == [42, 43, 44]
    assert report["adapter_minus_base"] == pytest.approx({"mean": 0.2, "sample_sd": 0.1})
    assert report["base"]["sample_sd"] == 0


@pytest.mark.parametrize("seeds", [["42", "42", "43"], ["-1", "43", "44"], ["42", "43", "4294967296"]])
def test_bad_seeds_stop_before_grading(seeds, monkeypatch, capsys):
    monkeypatch.setattr(reproduce.sys, "argv", ["reproduce", "eval", "--seeds", *seeds])
    with pytest.raises(SystemExit) as exc:
        reproduce.main()
    assert exc.value.code == 2
    assert "distinct nonnegative" in capsys.readouterr().err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
