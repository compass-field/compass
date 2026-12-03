"""Tests for the replay policy and the synthetic Count Fruit rollout replayed through the task field."""
from pathlib import Path

import numpy as np

from compass.arbitration import ArmState
from compass.replay import FakeReplayPolicy, OfflineRollout, ReplayFieldRunner

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "count_fruit_rollout.json"


def test_fake_replay_policy_sequential_and_nearest():
    rollout = OfflineRollout.load(FIXTURE_PATH)
    seq = FakeReplayPolicy(rollout, mode="sequential")
    near = FakeReplayPolicy(rollout, mode="nearest_state")

    first = rollout.steps[0]
    c_seq = seq.predict(first.state)
    c_near = near.predict(first.state)
    np.testing.assert_allclose(c_seq.positions, first.policy_chunk.positions)
    np.testing.assert_allclose(c_near.positions, first.policy_chunk.positions)

    # A slightly perturbed state still retrieves the nearest recorded chunk.
    perturbed = ArmState(first.state.position + np.array([0.002, -0.002, 0.0]), first.state.quaternion, first.state.gripper)
    np.testing.assert_allclose(near.predict(perturbed).positions, first.policy_chunk.positions)


def test_count_fruit_rollout_arbitration_detour_and_quota_ledger():
    rollout = OfflineRollout.load(FIXTURE_PATH)
    policy = FakeReplayPolicy(rollout, mode="sequential")
    runner = ReplayFieldRunner(rollout, policy)
    results, ledger = runner.run_all()

    assert len(results) == len(rollout.steps)
    for step, res in zip(rollout.steps, results):
        assert res.mode == step.expected_mode, f"Step {step.step_index} ({step.stage}): got {res.mode}, expected {step.expected_mode}"
        assert res.non_target_barrier_peak <= rollout.config.bump_epsilon + 1e-6

    # Once the banana quota is met at step 3, banana_excess must join N_z for steps 4 and 6.
    assert "banana_excess" in results[4].active_non_target_ids
    assert "banana_excess" in results[6].active_non_target_ids
    assert results[4].detour_goal is not None
    assert results[6].mode == "field"

    assert ledger.is_complete()
    assert ledger.counts == {"banana": 2, "cucumber": 2, "avocado": 1}
    assert ledger.non_target_ids() == {"banana_excess", "cucumber_excess"}
