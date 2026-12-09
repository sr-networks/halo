#!/usr/bin/env python
"""Paired statistical analysis and Pareto comparison across Halo GRPO arms (N=120 & N=60)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def _normal_two_sided_p(t_abs: float, df: int) -> float:
    """Approximate two-sided p-value for paired t-statistic (exact Student-t via Beta series when df > 0)."""
    if df <= 0 or math.isnan(t_abs):
        return 1.0
    if t_abs == 0.0:
        return 1.0
    # Regularized incomplete beta I_x(df/2, 1/2) at x = df / (df + t^2) via Lentz continued fraction.
    x = df / (df + t_abs * t_abs)
    a = df / 2.0
    b = 0.5
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - ln_beta) / a
    # Continued fraction for I_x(a, b)
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        num1 = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + num1 * d
        c = 1.0 + num1 / c
        d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
        c = c if abs(c) >= 1e-30 else 1e-30
        h *= d * c
        num2 = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + num2 * d
        c = 1.0 + num2 / c
        d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
        c = c if abs(c) >= 1e-30 else 1e-30
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return max(0.0, min(1.0, front * h))


def paired_case_test(a_summary: dict[str, Any], b_summary: dict[str, Any]) -> dict[str, Any]:
    """Compute paired case-level t-test of ``a_summary`` minus ``b_summary``."""
    cm_a: dict[str, float] = a_summary.get("case_means", {})
    cm_b: dict[str, float] = b_summary.get("case_means", {})
    common = sorted(set(cm_a) & set(cm_b))
    if len(common) < 2:
        raise ValueError(f"Need at least 2 shared cases for paired test, got {len(common)}")
    diffs = [float(cm_a[k]) - float(cm_b[k]) for k in common]
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    se_d = sd_d / math.sqrt(len(diffs))
    t_stat = mean_d / se_d if se_d > 0 else 0.0
    # 95% t-critical for df=39 is 2.0227; use 2.0227 for df==39 else 1.96 fallback.
    t_crit = 2.0227 if len(diffs) == 40 else (2.0452 if len(diffs) == 30 else 1.96)
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = len(diffs) - wins - losses
    p_val = _normal_two_sided_p(abs(t_stat), len(diffs) - 1)
    return {
        "n_cases": len(common),
        "delta": round(mean_d, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "t_stat": round(t_stat, 2),
        "p_value": round(p_val, 5),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def load_summaries(dirs: list[Path]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for root in dirs:
        if not root.exists():
            continue
        for path in sorted(root.rglob("heldout_*_summary.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            label = str(data.get("label") or path.stem.removeprefix("heldout_").removesuffix("_summary"))
            summaries[label] = data
    return summaries


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/hybrid_grpo_qwen3_8b_synth_4k"))
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    summaries = load_summaries([args.artifacts_dir])
    base_n120_path = args.artifacts_dir / "n120_baselines_summary.json"
    if base_n120_path.exists():
        for lbl, payload in json.loads(base_n120_path.read_text(encoding="utf-8")).items():
            summaries.setdefault(lbl, payload)

    n120 = {k: v for k, v in sorted(summaries.items()) if int(v.get("total_answers", 0)) == 120}
    n60 = {k: v for k, v in sorted(summaries.items()) if int(v.get("total_answers", 0)) == 60}

    print("=== N=120 CHECKPOINTS (40 cases x 3) ===")
    for lbl, ev in n120.items():
        dom = ev.get("domain_means", {})
        print(
            f"{lbl:36s} mean={ev['mean_rubric_reward']:.4f} median={ev['median_rubric_reward']:.4f} "
            f"items={ev['mean_items_frac']:.4f} pit={ev['mean_pitfalls_hit']:.3f} "
            f"ziv={dom.get('zivilrecht', 0.0):.4f} str={dom.get('strafrecht', 0.0):.4f} words={ev['mean_words']:.0f}"
        )

    paired_out: dict[str, dict[str, Any]] = {}
    anchors = [a for a in ("base_n120", "standard_ep4_n120", "off_policy_ep4_n120") if a in n120]
    if anchors:
        print("\n=== PAIRED 40-CASE T-TESTS (N=120) ===")
        for lbl, ev in n120.items():
            for anc in anchors:
                if lbl == anc:
                    continue
                res = paired_case_test(ev, n120[anc])
                key = f"{lbl}_vs_{anc}"
                paired_out[key] = res
                print(
                    f"{lbl} vs {anc}: delta={res['delta']:+.4f} CI95={res['ci95']} "
                    f"t={res['t_stat']:+.2f} p={res['p_value']:.5f} ({res['wins']}W/{res['losses']}L/{res['ties']}T)"
                )

    print("\n=== N=60 TRAJECTORY CHECKPOINTS (30 cases x 2) ===")
    for lbl, ev in n60.items():
        print(
            f"{lbl:36s} mean={ev['mean_rubric_reward']:.4f} median={ev['median_rubric_reward']:.4f} "
            f"items={ev['mean_items_frac']:.4f} pit={ev['mean_pitfalls_hit']:.3f} words={ev['mean_words']:.0f}"
        )

    if args.out_json is not None:
        out_payload = {"n120_labels": sorted(n120), "n60_labels": sorted(n60), "paired_n120": paired_out}
        args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
