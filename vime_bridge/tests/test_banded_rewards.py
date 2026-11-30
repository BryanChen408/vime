"""Banded rewards keep GRPO signs and bypass independent attempt additions."""

import logging
from types import SimpleNamespace

import pytest

from vime_bridge.reward_post_process import post_process_rewards


ARGS = SimpleNamespace(rewards_normalization=True, advantage_estimator="grpo",
                       grpo_std_normalization=True)


def samples(rewards, scheme="correctness_banded"):
    return [SimpleNamespace(
        group_index=0, index=i, status=SimpleNamespace(name="COMPLETED"),
        get_reward_value=lambda args, r=r: r,
        loss_mask=[1, 0],
        metadata={"attempt_spans": [[0, 2, 0, i / len(rewards)]], "polar": {
            "trajectory_metadata": {"evaluation": {"reward_scheme": scheme}}}},
        train_metadata={"attempt_advantage": [100., 100.]},
    ) for i, r in enumerate(rewards)]


def test_mixed_signs_order_and_no_attempt_even_with_old_env(monkeypatch):
    monkeypatch.setenv("POLAR_ATTEMPT_CREDIT", "1")
    monkeypatch.setenv("POLAR_ATTEMPT_W", "0.3")
    for values in ([.9] + [1.] * 6 + [.1], [.9, .1] + [0.] * 6,
                   [.03, .044, .086, .9, .95, .98]):
        batch = samples(values)
        raw, advantages = post_process_rewards(ARGS, batch)
        assert raw == values
        assert all((a > 0 if r >= .9 else a < 0) for r, a in zip(raw, advantages))
        assert all((a - b) * (r - s) >= 0 for r, a in zip(raw, advantages)
                   for s, b in zip(raw, advantages))
        assert all("attempt_advantage" not in s.train_metadata for s in batch)
        assert all(s.loss_mask == [1, 0] for s in batch)


def test_same_outcome_groups_keep_progress_and_performance(monkeypatch):
    monkeypatch.setenv("POLAR_ATTEMPT_W", "0.1")
    for values in ([0., .02, .03, .086], [.9, .95, .98], [.03] * 8):
        _, advantages = post_process_rewards(ARGS, samples(values))
        if len(set(values)) == 1:
            assert advantages == [0.] * len(values)
        else:
            assert min(advantages) < 0 < max(advantages)


def test_reject_invalid_guarantee_configuration(caplog):
    with pytest.raises(ValueError, match="at most 8"):
        post_process_rewards(ARGS, samples([.9] + [.03] * 8))
    mixed = samples([.9, .03])
    mixed[1].metadata["polar"]["trajectory_metadata"]["evaluation"]["reward_scheme"] = "legacy"
    with caplog.at_level(logging.WARNING, logger="vime_bridge.reward_post_process"):
        raw, advantages = post_process_rewards(ARGS, mixed)
    assert "mixed reward schemes" in caplog.text
    assert raw == [0.9, 0.03]
    assert len(advantages) == 2
    args = SimpleNamespace(rewards_normalization=False, advantage_estimator="grpo")
    with pytest.raises(ValueError, match="group-centered"):
        post_process_rewards(args, samples([.9, .03]))
    args = SimpleNamespace(rewards_normalization=True, advantage_estimator="grpo",
                           normalize_advantages=True)
    with pytest.raises(ValueError, match="whitening/OPD"):
        post_process_rewards(args, samples([.9, .03]))


def test_unscored_completed_uses_zero_without_mixing(monkeypatch):
    monkeypatch.setenv("POLAR_ATTEMPT_CREDIT", "1")
    monkeypatch.setenv("POLAR_ATTEMPT_W", "0.3")
    batch = samples([0.9, 0.95])
    unscored = samples([0.0])[0]
    unscored.metadata["polar"]["trajectory_metadata"]["evaluation"] = None
    batch.append(unscored)

    raw, advantages = post_process_rewards(ARGS, batch)

    assert raw == [0.9, 0.95, 0.0]
    assert len(advantages) == 3
    assert "attempt_advantage" not in unscored.train_metadata


def test_weight_zero_clears_legacy_attempt_terms(monkeypatch):
    monkeypatch.setenv("POLAR_ATTEMPT_CREDIT", "1")
    monkeypatch.setenv("POLAR_ATTEMPT_W", "0")
    batch = samples([.1, .2, .3], scheme="legacy")
    post_process_rewards(ARGS, batch)
    assert all("attempt_advantage" not in s.train_metadata for s in batch)
