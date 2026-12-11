"""PPO-clipped importance-ratio formulation in OfflineGRPOTrainer: zero PG gradient outside the clip band,
exact equivalence to reinforce at ratio == 1, and fail-loud config/loss guards."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.trainers.grpo.objective.offline_loss import offline_token_objective
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics


class _Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = nn.Parameter(torch.arange(96, dtype=torch.float32).reshape(3, 4, 8).remainder(11) / 2)

    def forward(self, input_ids, attention_mask, logits_to_keep):
        return SimpleNamespace(logits=self.scores[:, -logits_to_keep:])


def _batch():
    return {
        "prompt_input_ids": torch.tensor([[1, 2], [3, 4], [0, 5]]),
        "prompt_attention_mask": torch.tensor([[1, 1], [1, 1], [0, 1]]),
        "completion_input_ids": torch.tensor([[2, 4, 6], [1, 3, 0], [5, 0, 0]]),
        "completion_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0]]),
        "advantage": torch.tensor([1.5, -0.8, -1.3]),
        "group_size": torch.tensor([2, 2, 3]),
        REF_PER_TOKEN_LOGPS_COLUMN: torch.tensor([[-2.4, -1.2, -3.5], [-1.9, -2.5, 0.0], [-2.1, 0.0, 0.0]]),
    }


def _oracle_ppo_clip(scores, batch, *, floor, loss_type, clip_low, clip_high, beta):
    target = batch["completion_input_ids"]
    raw_policy = scores[:, :-1].log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    raw_ref = batch[REF_PER_TOKEN_LOGPS_COLUMN]
    adv = batch["advantage"].unsqueeze(1)
    ratio = torch.exp((raw_policy - raw_ref).clamp(min=-20.0, max=20.0))
    clipped = ratio.clamp(min=1.0 - clip_low, max=1.0 + clip_high)
    tokens = -torch.minimum(ratio * adv, clipped * adv)

    negative = adv < 0
    policy = torch.where(negative, raw_policy.clamp(min=floor), raw_policy) if floor is not None else raw_policy
    reference = torch.where(negative, raw_ref.clamp(min=floor), raw_ref) if floor is not None else raw_ref
    delta = torch.minimum(reference, policy.detach() + 5.0) - policy
    tokens = tokens + beta * (delta.exp() - delta - 1)

    mask = batch["completion_attention_mask"]
    group_weights = batch["group_size"].float().reciprocal()
    rows = (tokens * mask).sum(1) * group_weights
    counts = mask.sum(1).float()
    if loss_type == "grpo":
        return (rows / counts.clamp(min=1)).sum() / group_weights.sum()
    if loss_type == "dapo":
        return rows.sum() / (counts * group_weights).sum()
    return rows.sum() / (group_weights.sum() * 4)


def test_ppo_clip_zeroes_gradient_outside_clip_band_and_matches_reinforce_at_ratio_one():
    ref = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]], dtype=torch.float32)
    # Row 0 (A > 0): tok0 ratio=1.0 (inside), tok1 ratio=exp(0.5)≈1.65 > 1.28 (clipped), tok2 ratio=exp(-0.5)≈0.61 (active)
    # Row 1 (A < 0): tok0 ratio=1.0 (inside), tok1 ratio=exp(-0.5)≈0.61 < 0.80 (clipped), tok2 ratio=exp(0.5)≈1.65 (active)
    offsets = torch.tensor([[0.0, 0.5, -0.5], [0.0, -0.5, 0.5]], dtype=torch.float32)
    logps = (ref + offsets).detach().requires_grad_(True)
    advantages = torch.tensor([1.2, -0.9], dtype=torch.float32)

    loss, _ = offline_token_objective(
        logps,
        logps,
        advantages,
        policy_gradient_formulation="ppo_clip",
        beta=0.0,
        ref_logps=ref,
        ref_logps_unclamped=ref,
        ppo_clip_low=0.2,
        ppo_clip_high=0.28,
    )
    loss.sum().backward()
    grad = logps.grad

    # Clipped in advantage direction -> exact zero gradient.
    assert grad[0, 1].item() == 0.0
    assert grad[1, 1].item() == 0.0
    # At ratio == 1.0 -> exact match with reinforce (-A).
    torch.testing.assert_close(grad[0, 0], torch.tensor(-1.2), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(grad[1, 0], torch.tensor(0.9), rtol=1e-6, atol=1e-6)
    # Drifting opposite to advantage stays active (pulls token back).
    assert grad[0, 2].item() < 0.0
    assert grad[1, 2].item() > 0.0


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
@pytest.mark.parametrize("floor", [-3.0, None])
def test_trainer_ppo_clip_matches_closed_form_oracle(loss_type, floor):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = _Policy()
    trainer.model.min_log_prob = floor
    trainer.min_log_prob = floor
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer._use_chunked_grpo_logprobs = False
    trainer._precompute_reference = True
    trainer.ref_model = None
    trainer.beta = 0.05
    trainer.loss_type = loss_type
    trainer.args = SimpleNamespace(
        policy_gradient_formulation="ppo_clip",
        ppo_clip_low=0.2,
        ppo_clip_high=0.28,
    )
    trainer.max_completion_length = 4
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

    batch = _batch()
    oracle_scores = trainer.model.scores.detach().clone().requires_grad_()
    expected = _oracle_ppo_clip(
        oracle_scores,
        batch,
        floor=floor,
        loss_type=loss_type,
        clip_low=0.2,
        clip_high=0.28,
        beta=0.05,
    )
    actual = trainer._compute_loss_inner(trainer.model, batch)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(trainer.model.scores.grad, oracle_scores.grad, rtol=1e-6, atol=1e-6)


def test_ppo_clip_fail_loud_guards(tmp_path):
    with pytest.raises(ValueError, match="kl_beta > 0"):
        OfflineGRPOConfig(
            output_dir=str(tmp_path),
            policy_gradient_formulation="ppo_clip",
            kl_beta=0.0,
        )
    with pytest.raises(ValueError, match="ppo_clip_low"):
        OfflineGRPOConfig(
            output_dir=str(tmp_path),
            policy_gradient_formulation="ppo_clip",
            kl_beta=0.005,
            ppo_clip_low=1.0,
        )
    with pytest.raises(ValueError, match="ppo_clip_high"):
        OfflineGRPOConfig(
            output_dir=str(tmp_path),
            policy_gradient_formulation="ppo_clip",
            kl_beta=0.005,
            ppo_clip_high=0.0,
        )
    logps = torch.zeros((2, 3), requires_grad=True)
    with pytest.raises(ValueError, match="requires reference log-probs"):
        offline_token_objective(
            logps,
            logps,
            torch.tensor([1.0, -1.0]),
            policy_gradient_formulation="ppo_clip",
            beta=0.0,
            ref_logps=None,
            ref_logps_unclamped=None,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
