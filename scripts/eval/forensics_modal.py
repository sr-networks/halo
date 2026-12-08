#!/usr/bin/env python
"""Mechanistic forensics on Modal H200: why off-policy GRPO matches/beats on-policy GRPO in Halo.

Measures across saved LoRA checkpoints on the shared Modal volume:
  1. Exact LoRA weight-space geometry (||ΔW||_F, per-epoch step norm ||δ_e||_F,
     consecutive-epoch cosine cos(δ_e, δ_{e-1}), coherence ratio ||ΔW|| / Σ||δ||,
     cross-arm alignment cos(ΔW_std, ΔW_off), effective spectral rank, per-layer norms).
  2. True policy-shift KL, full-vocab token entropy H(π_θ), and <think> vs answer log-prob shifts
     on BOTH:
       - Fixed Train Probe (shared_epoch0 full <think>+answer rollouts, high vs low reward)
       - Fixed Unseen Held-Out Probe (fresh π_0 thinking rollouts on 30 unseen BGH cases,
         plus unseen judged high-vs-zero reward answers).
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import statistics
from pathlib import Path
from typing import Any

import modal

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
VOLUME_NAME = "halo-hybrid-grpo-zjs"
APP_NAME = "halo-grpo-forensics"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=98304,
    volumes={"/mnt/halo": volume},
    timeout=3600,
)
def run_forensics() -> dict[str, Any]:
    torch = importlib.import_module("torch")
    F = importlib.import_module("torch.nn.functional")
    PeftModel = importlib.import_module("peft").PeftModel
    load_file = importlib.import_module("safetensors.torch").load_file
    transformers = importlib.import_module("transformers")
    AutoModelForCausalLM = transformers.AutoModelForCausalLM
    AutoTokenizer = transformers.AutoTokenizer

    volume.reload()
    device = torch.device("cuda")

    def load_lora_factors(adapter_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Load scaled low-rank factors ``(A, s*B)`` so ΔW = (s*B) @ A without materializing dense matrices."""
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        sf_path = adapter_dir / "adapter_model.safetensors"
        sd = load_file(str(sf_path), device="cuda") if sf_path.exists() else torch.load(adapter_dir / "adapter_model.bin", map_location="cuda")
        a_keys = sorted(k for k in sd if ".lora_A." in k)
        factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for ak in a_keys:
            bk = ak.replace(".lora_A.", ".lora_B.")
            base_name = ak.split(".lora_A.")[0]
            A = sd[ak].float().contiguous()
            B = (scale * sd[bk].float()).contiguous()
            factors[base_name] = (A, B)
        return factors

    def factor_dot(f1: dict[str, tuple[torch.Tensor, torch.Tensor]], f2: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> float:
        """Exact Frobenius inner product <B1 A1, B2 A2>_F = tr((B1^T B2)(A2 A1^T)) in O(r^2) memory."""
        total = 0.0
        for k in f1:
            A1, B1 = f1[k]
            A2, B2 = f2[k]
            total += float(((B1.T @ B2) * (A1 @ A2.T)).sum().item())
        return total

    def lincomb_dot(
        terms1: list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]],
        terms2: list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]],
    ) -> float:
        total = 0.0
        for c1, f1 in terms1:
            for c2, f2 in terms2:
                total += c1 * c2 * factor_dot(f1, f2)
        return total

    def lincomb_norm(terms: list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]]) -> float:
        return math.sqrt(max(0.0, lincomb_dot(terms, terms)))

    def lincomb_cos(
        terms1: list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]],
        terms2: list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]],
    ) -> float:
        n1, n2 = lincomb_norm(terms1), lincomb_norm(terms2)
        if n1 == 0.0 or n2 == 0.0:
            return 0.0
        return lincomb_dot(terms1, terms2) / (n1 * n2)

    def effective_rank_mean(f: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> float:
        """Exact singular values of B @ A via thin QR of B and A^T -> 32x32 SVD."""
        ranks = []
        for k in sorted(f):
            A, B = f[k]
            _, rb = torch.linalg.qr(B, mode="reduced")
            _, ra = torch.linalg.qr(A.T, mode="reduced")
            sv = torch.linalg.svdvals(rb @ ra.T)
            sv = sv[sv > 1e-8]
            if sv.numel() == 0:
                continue
            p = (sv**2) / (sv**2).sum()
            ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
            ranks.append(math.exp(ent))
        return statistics.mean(ranks) if ranks else 0.0

    def analyze_campaign_geometry(camp_id: str, max_ep: int) -> dict[str, Any]:
        camp_dir = Path("/mnt/halo/runs") / camp_id
        out: dict[str, Any] = {"campaign_id": camp_id, "arms": {}, "cross_arm": []}
        arm_factors: dict[str, dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}
        arm_steps: dict[str, dict[int, list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]]]] = {}

        for arm in ("standard", "off_policy"):
            arm_factors[arm] = {}
            arm_steps[arm] = {}
            rows = []
            sum_step_norms = 0.0
            prev_f: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
            prev_step: list[tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]] | None = None
            f0: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
            for ep in range(max_ep):
                ad = camp_dir / arm / f"epoch_{ep}" / "adapter"
                if not ad.exists():
                    continue
                f = load_lora_factors(ad)
                arm_factors[arm][ep] = f
                cur_term = [(1.0, f)]
                if ep == 0:
                    f0 = f
                    step_terms = [(1.0, f)]
                else:
                    assert prev_f is not None
                    step_terms = [(1.0, f), (-1.0, prev_f)]
                arm_steps[arm][ep] = step_terms
                cum_norm = lincomb_norm(cur_term)
                step_norm = lincomb_norm(step_terms)
                sum_step_norms += step_norm
                coherence = cum_norm / sum_step_norms if sum_step_norms > 0 else 1.0
                cos_prev = lincomb_cos(step_terms, prev_step) if prev_step is not None else None
                cos_ep0_step = lincomb_cos(step_terms, [(1.0, f0)]) if (f0 is not None and ep > 0) else None
                cos_ep0_cum = lincomb_cos(cur_term, [(1.0, f0)]) if (f0 is not None and ep > 0) else None
                eff_r = effective_rank_mean(f)
                proj_norms = {}
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    p_sq = sum(
                        float(((B.T @ B) * (A @ A.T)).sum().item())
                        for k, (A, B) in f.items()
                        if k.endswith(proj)
                    )
                    proj_norms[proj] = round(math.sqrt(max(0.0, p_sq)), 4)
                rows.append(
                    {
                        "epoch": ep,
                        "cum_norm": round(cum_norm, 4),
                        "step_norm": round(step_norm, 4),
                        "coherence_ratio": round(coherence, 4),
                        "cos_prev_step": round(cos_prev, 4) if cos_prev is not None else None,
                        "cos_step_vs_ep0": round(cos_ep0_step, 4) if cos_ep0_step is not None else None,
                        "cos_cum_vs_ep0": round(cos_ep0_cum, 4) if cos_ep0_cum is not None else None,
                        "effective_rank": round(eff_r, 2),
                        "proj_norms": proj_norms,
                    }
                )
                prev_f = f
                prev_step = step_terms
            out["arms"][arm] = rows

        for ep in range(max_ep):
            if ep in arm_factors["standard"] and ep in arm_factors["off_policy"]:
                c_cum = lincomb_cos([(1.0, arm_factors["standard"][ep])], [(1.0, arm_factors["off_policy"][ep])])
                c_step = lincomb_cos(arm_steps["standard"][ep], arm_steps["off_policy"][ep])
                norm_ratio = lincomb_norm([(1.0, arm_factors["off_policy"][ep])]) / max(
                    1e-9, lincomb_norm([(1.0, arm_factors["standard"][ep])])
                )
                out["cross_arm"].append(
                    {
                        "epoch": ep,
                        "cos_cum_std_vs_off": round(c_cum, 4),
                        "cos_step_std_vs_off": round(c_step, 4),
                        "norm_ratio_off_over_std": round(norm_ratio, 3),
                    }
                )
        del arm_factors, arm_steps
        torch.cuda.empty_cache()
        return out

    geom_think = analyze_campaign_geometry("think-qwen3-8b-120t-5ep-kl005-reinf", 5)
    geom_48t = analyze_campaign_geometry("stab-qwen3-8b-48t-4ep-kl015-reinf", 8)

    # ---- PART 2: Fixed-probe log-prob, true KL, entropy, <think> vs answer shift ----
    camp_dir = Path("/mnt/halo/runs/think-qwen3-8b-120t-5ep-kl005-reinf")
    model_id = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = tokenizer.eos_token or ""
    think_close_ids = tokenizer.encode("</think>", add_special_tokens=False)

    def render_prompt(messages: list[dict[str, str]]) -> str:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)

    # Probe A: first 20 tasks x 6 rollouts = 120 full <think>+answer train rollouts from shared_epoch0
    train_rows = [
        json.loads(line)
        for line in (camp_dir / "shared_epoch0" / "train_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    probe_train: list[dict[str, Any]] = []
    for row in train_rows[:20]:
        ptxt = render_prompt(row["prompt"])
        rs = [float(r) for r in row["rewards"]]
        mean_r = statistics.mean(rs)
        for comp, r in zip(row["completions"], rs, strict=True):
            probe_train.append({"prompt": ptxt, "completion": comp + eos, "reward": r, "is_pos": r > mean_r + 1e-6, "is_neg": r < mean_r - 1e-6})

    # Probe B: 30 unseen held-out cases -> generate 1 authentic thinking rollout each from base π_0!
    heldout_tasks = [
        json.loads(line)
        for line in Path("/mnt/halo/data_synth_120/zjs_heldout_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:30]
    heldout_prompts = [render_prompt(t["messages"]) for t in heldout_tasks]

    # Probe C: Unseen judged answers from heldout_base + heldout_off_policy + heldout_standard (high >= 0.30 vs zero == 0.0)
    task_by_id = {t["row_id"]: t for t in heldout_tasks}
    probe_unseen_answers: list[dict[str, Any]] = []
    for fname in ("heldout_base.jsonl", "heldout_off_policy.jsonl", "heldout_standard.jsonl"):
        for line in (camp_dir / "heldout_eval" / fname).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["row_id"] not in task_by_id:
                continue
            r = float(rec["rubric_reward"])
            if r >= 0.30 or r <= 1e-9:
                ptxt = render_prompt(task_by_id[rec["row_id"]]["messages"]) + "<think>\n\n</think>\n\n"
                probe_unseen_answers.append({"prompt": ptxt, "completion": rec["answer"] + eos, "reward": r, "bucket": "high" if r >= 0.30 else "zero", "source": fname})

    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
    base_model.eval()

    # Generate Probe B (30 unseen base thinking rollouts) in 1 batch!
    tokenizer.padding_side = "left"
    enc_gen = tokenizer(heldout_prompts, return_tensors="pt", padding=True, truncation=True, max_length=4608).to(device)
    torch.manual_seed(123)
    with torch.no_grad():
        gen_out = base_model.generate(
            **enc_gen,
            max_new_tokens=6144,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = enc_gen["input_ids"].shape[1]
    probe_unseen_think: list[dict[str, Any]] = []
    for i, ptxt in enumerate(heldout_prompts):
        comp_txt = tokenizer.decode(gen_out[i, prompt_len:], skip_special_tokens=True)
        probe_unseen_think.append({"prompt": ptxt, "completion": comp_txt + eos})
    del enc_gen, gen_out
    torch.cuda.empty_cache()

    def tokenize_probes(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tok_items = []
        for it in items:
            p_ids = tokenizer.encode(it["prompt"], add_special_tokens=False)
            c_ids = tokenizer.encode(it["completion"], add_special_tokens=False)[:6144]
            if not c_ids:
                continue
            # Find </think> boundary inside c_ids
            split_idx = None
            if think_close_ids:
                k = len(think_close_ids)
                for j in range(len(c_ids) - k + 1):
                    if c_ids[j : j + k] == think_close_ids:
                        split_idx = j + k
                        break
            tok_items.append({**it, "p_ids": p_ids, "c_ids": c_ids, "think_split": split_idx})
        return tok_items

    tok_train = tokenize_probes(probe_train)
    tok_unseen_think = tokenize_probes(probe_unseen_think)
    tok_unseen_ans = tokenize_probes(probe_unseen_answers)

    @torch.no_grad()
    def score_probe_set(model: Any, tok_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for it in tok_items:
            full_ids = it["p_ids"] + it["c_ids"]
            p_len = len(it["p_ids"])
            c_len = len(it["c_ids"])
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(inp).logits[0, p_len - 1 : p_len + c_len - 1, :].float()
            log_probs = F.log_softmax(logits, dim=-1)
            target = torch.tensor(it["c_ids"], dtype=torch.long, device=device)
            tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            # Full-vocab entropy per token: -sum p log p
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs).sum(dim=-1)
            results.append(
                {
                    "tok_lp": tok_lp.cpu(),
                    "entropy": float(ent.mean().item()),
                    "think_split": it["think_split"],
                    "reward": it.get("reward"),
                    "is_pos": it.get("is_pos"),
                    "is_neg": it.get("is_neg"),
                    "bucket": it.get("bucket"),
                }
            )
        return results

    def summarize_against_base(cur: list[dict[str, Any]], base_res: list[dict[str, Any]]) -> dict[str, Any]:
        all_k3, all_fwd_kl, all_abs_d, all_ent, all_lp = [], [], [], [], []
        think_k3, ans_k3, think_d, ans_d = [], [], [], []
        pos_d, neg_d, high_d, zero_d = [], [], [], []
        for c, b in zip(cur, base_res, strict=True):
            # Δ = log π_0 - log π_θ
            delta = b["tok_lp"] - c["tok_lp"]
            k3 = torch.exp(delta.clamp(max=10.0)) - delta - 1.0
            all_k3.append(float(k3.mean().item()))
            all_fwd_kl.append(float(delta.mean().item()))
            all_abs_d.append(float(delta.abs().mean().item()))
            all_ent.append(c["entropy"])
            all_lp.append(float(c["tok_lp"].mean().item()))
            sp = c["think_split"]
            if sp is not None and sp > 5 and sp < len(delta) - 5:
                think_k3.append(float(k3[:sp].mean().item()))
                ans_k3.append(float(k3[sp:].mean().item()))
                think_d.append(float((c["tok_lp"][:sp] - b["tok_lp"][:sp]).mean().item()))
                ans_d.append(float((c["tok_lp"][sp:] - b["tok_lp"][sp:]).mean().item()))
            # log π_θ - log π_0 (positive = model increased probability!)
            lp_shift = float((c["tok_lp"] - b["tok_lp"]).mean().item())
            if c.get("is_pos"):
                pos_d.append(lp_shift)
            if c.get("is_neg"):
                neg_d.append(lp_shift)
            if c.get("bucket") == "high":
                high_d.append(lp_shift)
            if c.get("bucket") == "zero":
                zero_d.append(lp_shift)
        res: dict[str, Any] = {
            "mean_k3_kl": round(statistics.mean(all_k3), 5),
            "mean_fwd_kl": round(statistics.mean(all_fwd_kl), 5),
            "mean_abs_logratio": round(statistics.mean(all_abs_d), 5),
            "mean_entropy": round(statistics.mean(all_ent), 4),
            "mean_tok_lp": round(statistics.mean(all_lp), 4),
        }
        if think_k3:
            res["think_k3_kl"] = round(statistics.mean(think_k3), 5)
            res["answer_k3_kl"] = round(statistics.mean(ans_k3), 5)
            res["think_lp_shift"] = round(statistics.mean(think_d), 5)
            res["answer_lp_shift"] = round(statistics.mean(ans_d), 5)
        if pos_d and neg_d:
            res["pos_lp_shift"] = round(statistics.mean(pos_d), 5)
            res["neg_lp_shift"] = round(statistics.mean(neg_d), 5)
            res["pos_minus_neg_margin"] = round(statistics.mean(pos_d) - statistics.mean(neg_d), 5)
        if high_d and zero_d:
            res["unseen_high_lp_shift"] = round(statistics.mean(high_d), 5)
            res["unseen_zero_lp_shift"] = round(statistics.mean(zero_d), 5)
            res["unseen_high_minus_zero_margin"] = round(statistics.mean(high_d) - statistics.mean(zero_d), 5)
        return res

    base_train_res = score_probe_set(base_model, tok_train)
    base_unseen_think_res = score_probe_set(base_model, tok_unseen_think)
    base_unseen_ans_res = score_probe_set(base_model, tok_unseen_ans)

    checkpoints = [
        ("base", None),
        ("shared_ep0", camp_dir / "shared_epoch0" / "adapter"),
        ("std_ep1", camp_dir / "standard" / "epoch_1" / "adapter"),
        ("std_ep2", camp_dir / "standard" / "epoch_2" / "adapter"),
        ("std_ep3", camp_dir / "standard" / "epoch_3" / "adapter"),
        ("std_ep4", camp_dir / "standard" / "epoch_4" / "adapter"),
        ("off_ep1", camp_dir / "off_policy" / "epoch_1" / "adapter"),
        ("off_ep2", camp_dir / "off_policy" / "epoch_2" / "adapter"),
        ("off_ep3", camp_dir / "off_policy" / "epoch_3" / "adapter"),
        ("off_ep4", camp_dir / "off_policy" / "epoch_4" / "adapter"),
    ]

    probe_summary: dict[str, Any] = {}
    for label, ad_path in checkpoints:
        if ad_path is None:
            probe_summary[label] = {
                "train_probe": summarize_against_base(base_train_res, base_train_res),
                "unseen_think_probe": summarize_against_base(base_unseen_think_res, base_unseen_think_res),
                "unseen_answer_probe": summarize_against_base(base_unseen_ans_res, base_unseen_ans_res),
            }
            continue
        peft_m = PeftModel.from_pretrained(base_model, str(ad_path), is_trainable=False)
        peft_m.eval()
        cur_train = score_probe_set(peft_m, tok_train)
        cur_uthink = score_probe_set(peft_m, tok_unseen_think)
        cur_uans = score_probe_set(peft_m, tok_unseen_ans)
        probe_summary[label] = {
            "train_probe": summarize_against_base(cur_train, base_train_res),
            "unseen_think_probe": summarize_against_base(cur_uthink, base_unseen_think_res),
            "unseen_answer_probe": summarize_against_base(cur_uans, base_unseen_ans_res),
        }
        # Unload adapter cleanly back to base_model
        base_model = peft_m.unload()
        del peft_m
        torch.cuda.empty_cache()

    report = {
        "geometry_think_120t_5ep": geom_think,
        "geometry_48t_8ep": geom_48t,
        "fixed_probe_think_120t_5ep": probe_summary,
    }
    out_path = camp_dir / "forensics_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()
    return report


@app.local_entrypoint()
def main(out_json: str = "/tmp/halo_forensics_report.json") -> None:
    report = run_forensics.remote()
    Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved forensics report -> {out_json}")
