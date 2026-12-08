# Hackathon Post-Training Handoff & Cluster Runbook

> **Context:** Migrated from the `Hackathon Post-Training` thread on `2026-12-08` into the isolated `t3-posthack` sandbox on the Mac mini so all post-training runs, queue management, and result analysis can be driven directly from Slack (`#halo-posthack`) across **Discoverer+ (`plus`)**, **Modal**, and **Jupiter (`jupiter`)**.

---

## 1. Research Objective & Completed Findings (`Qwen3-8B` Thinking-Mode, 120-Task GRPO)

We are comparing **Standard On-Policy GRPO**, **Off-Policy GRPO** (reusing frozen `shared_epoch0` rollouts), **Iterative Multi-Pass On-Policy GRPO (`std_2x2_iterative`)**, and **Hybrid Rubric-Adaptive GRPO (`hybrid_k1`, `hybrid_k1_keep_pitfalls`)** on German legal BGH/ZJS rubric tasks (`Qwen/Qwen3-8B`, thinking mode, 120 training tasks, evaluated with `meta/muse-spark-1.3-contributor`).

### Completed Artifacts (in `artifacts/hybrid_grpo_qwen3_8b_synth_4k/`)
- `campaign_report_think_120t_5ep_std_vs_off.json` — initial 5-epoch standard vs off-policy campaign (`N=60`)
- `forensics_off_vs_on_policy.json` — LoRA geometry + fixed-probe KL forensics
- `ablation_report_off_vs_on.json` — 4-arm causal GPU ablation explaining why 4-pass off-policy beat 1-pass on-policy (`std_ep1_4pass`, `std_4batches_lr3x`, `off_policy_ep5_to_8`, `std_2x2_iterative`)
- `n120_baselines_summary.json` — high-precision **`N=120` (`40` held-out BGH cases × `3` samples)** baselines:

| Checkpoint | Mean reward (`N=120`) | Median | Items frac | Pitfalls / ans | Zivilrecht | Strafrecht | Mean words |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`base`** (`Qwen3-8B`) | **0.1556** | 0.1250 | 0.1914 | 0.625 | 0.1659 | 0.1454 | 658 |
| **`standard_ep4`** (on-policy `μ=1`) | **0.2170** | 0.1849 | 0.2531 | 0.633 | 0.2083 | 0.2258 | 635 |
| **`off_policy_ep4`** (frozen `ep0` pool) | **0.2300** | 0.2228 | 0.2603 | 0.558 | 0.2247 | 0.2354 | 655 |

- **Paired 40-case t-tests (`N=120`):**
  - `off_policy_ep4` vs `base`: `+0.0744` (`95% CI [+0.0349, +0.1139]`, `t = +3.81`, `29W/10L`) — significant.
  - `standard_ep4` vs `base`: `+0.0614` (`95% CI [+0.0139, +0.1089]`, `t = +2.61`, `27W/10L`) — significant.
  - `off_policy_ep4` vs `standard_ep4`: `+0.0130` (`95% CI [-0.0364, +0.0624]`, `t = +0.53`, `23W/16L`) — tie at `ep4`.
- **Key causal insight:**
  - Pure `off_policy` collapsed at `ep6–8` (`0.256 → 0.032` on `N=60`) because hammering frozen `ep0` rollouts drove KL (`exp(log π_0 − log π_θ)`) from `0.009 → 7.79` and `grad_norm` from `0.02 → 3.80`.
  - Refreshing rollouts every 2 passes (`std_2x2_iterative`) stopped KL compounding at `ep3–4` (`KL = 0.0151 → 0.0212`, `grad_norm = 0.035`).
  - All `ep8` endpoints must be evaluated on the exact same **`N=120` (`40 × 3`)** held-out set for apples-to-apples comparison.

---

## 2. Live Discoverer+ (`plus`) Queue & Next Stages

### CRITICAL Slurm Safety Rules
1. **NEVER cancel, touch, or disturb Sten’s other jobs** (e.g. `ta-pareto-*`, `zjs-*`, or anything not prefixed with `halo-`).
2. Respect the per-user Slurm job limit (`8` max jobs for `srudiger`): only occupy the remaining free slots (typically `5/8` while Sten’s 3 other jobs are in queue).
3. Keep each Slurm job under `--time=03:55:00` (4h partition limit) by chaining stages with `--dependency=afterok:<JOBID>`.

### Active Queue Snapshot (`2026-12-08 21:55 CET`)
| Job ID | Name | Arm / Stage | Dependency | Notes |
|---|---|---|---|---|
| `227824` | `halo-std2x2-r5` | `std_2x2_iterative` `ep5–6` | — | Streams live to W&B `c283dfde5b6f` |
| `227825` | `halo-std2x2-r7` | `std_2x2_iterative` `ep7–8 + N=120` | `afterok:227824` | Final `N=120` eval included |
| `227827` | `halo-hybk1-13` | `hybrid_k1` `ep1–3` | — | Starts from `shared_ep0` |
| `227828` | `halo-hybk1-46` | `hybrid_k1` `ep4–6` | `afterok:227827` | Continues `hybrid_k1` |
| `227856` | `halo-hybkp-13` | `hybrid_k1_keep_pitfalls` `ep1–3` | — | `--never-prune-pitfalls`, starts from `shared_ep0` |

### Remaining Chained Stages to Submit as Slots Open
Run on `ssh plus` (verify `squeue -u srudiger` has free slots first):

```bash
BASE=/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo
SB="$BASE/repo/scripts/slurm/run_hybrid_ext_plus.sbatch"

# 1. hybrid_k1 ep7-8 (after 227828)
sbatch --job-name=halo-hybk1-78 --dependency=afterok:227828 \
  --export=ALL,ARM_NAME=hybrid_k1,PROBE_K=1,KEEP_PITFALLS=0,START_EP=7,END_EP=8 "$SB"

# 2. hybrid_k1_keep_pitfalls ep4-6 (after 227856)
sbatch --job-name=halo-hybkp-46 --dependency=afterok:227856 \
  --export=ALL,ARM_NAME=hybrid_k1_keep_pitfalls,PROBE_K=1,KEEP_PITFALLS=1,START_EP=4,END_EP=6 "$SB"

# 3. hybrid_k1_keep_pitfalls ep7-8 (after ep4-6 job ID)
sbatch --job-name=halo-hybkp-78 --dependency=afterok:<EP46_JOBID> \
  --export=ALL,ARM_NAME=hybrid_k1_keep_pitfalls,PROBE_K=1,KEEP_PITFALLS=1,START_EP=7,END_EP=8 "$SB"
```

When each arm completes:
1. Inspect logs in `$BASE/slurm_logs/` and output JSONs in `$BASE/runs/ablation-think-qwen3-8b-120t-off-vs-on/`.
2. Pull the summary metrics/JSONs into `artifacts/hybrid_grpo_qwen3_8b_synth_4k/`.
3. Check W&B (`WANDB_PROJECT=halo-hybrid-grpo`) and report paired `N=120` comparisons against `base`, `standard_ep4`, and `off_policy_ep4`.

---

## 3. Cluster Reference

### Discoverer+ (`ssh plus`)
- **Host:** `srudiger@login-plus.discoverer.bg` (SSH alias `plus`)
- **Slurm account / partition:** `--account=ehpc-aif-2026pg01-1878 --partition=common`
- **Base path:** `/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/halo_hybrid_grpo`
  - Repo checkout: `$BASE/repo` (keep synced with `work` branch before submitting new scripts)
  - Python venv: `$BASE/venv_cu126`
  - Training data: `$BASE/data_synth_120`
  - Shared adapters: `$BASE/modal_adapters/shared_ep0`, `$BASE/modal_adapters/seed_eval`
  - Run outputs: `$BASE/runs/ablation-think-qwen3-8b-120t-off-vs-on`
  - Slurm logs: `$BASE/slurm_logs`
  - HF cache: `/valhalla/projects/ehpc-aif-2026pg01-1878/srudiger/plus_smoke/cache/huggingface`
  - Cluster env file (already on Discoverer+): `~/.config/subsumption-plus/credentials.env`
- **Slurm runners in repo:**
  - `scripts/slurm/run_std_2x2_ext_plus.sbatch`
  - `scripts/slurm/run_hybrid_ext_plus.sbatch`
  - `scripts/slurm/run_hybrid_grpo_plus.sbatch`
  - `scripts/slurm/run_multi_gpu_pack_plus.sbatch`

### Modal (`modal` CLI)
- **Config:** `~/.modal.toml` (mounted persistently in container `/data`)
- **Volume:** `halo-hybrid-grpo-zjs` (v2)
- **Secret:** `halo-hybrid-grpo-secrets`
- **Apps & runners:**
  - `halo-hybrid-grpo-zjs` — `scripts/modal/run_hybrid_grpo_modal.py`
  - `halo-grpo-causal-ablations` — `scripts/modal/run_causal_ablations_modal.py`
- **Quick checks:** `modal app list`, `modal volume ls halo-hybrid-grpo-zjs`

### Jupiter (`ssh jupiter`)
- **Host:** `ruediger2@login.jupiter.fz-juelich.de` (SSH alias `jupiter`)
- **Note on JSC certificates:** Jupiter requires a short-lived (~10h) JSC SSH user certificate (`~/.ssh/id_login.jupiter.fz-juelich.de-cert.pub`). If `ssh jupiter` reports an expired certificate, ask Sten to run the cert-sync script from his MacBook Air after renewing his JSC cert.
