"""Tests for the chunk test, bounded descent correction, local-minimum detours, and W_k handling (Paper Alg. 1)."""
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from compass.arbitration import (
    ActionChunk,
    ArbitrationConfig,
    ArmState,
    _eval_arm,
    decide,
    decide_bimanual,
    find_detour_goal,
)
from compass.geometry import FrameTransform, geodesic_angle
from compass.potential import evaluate, with_gripper_field

BASE_FIELD = {
    "goal": [0.2, 0.0, 0.2],
    "tolerance": [0.06, 0.06, 0.06],
    "workspace": {"center": [0.2, 0.0, 0.2], "radius": 0.07},
    "obstacles": [],
    "repulsors": [],
    "table_z": 0.0,
    "clearance": 0.01,
    "barrier_weight": 2.0,
}


def _state(xyz=(0.0, 0.0, 0.2), quat=(0.0, 0.0, 0.0, 1.0), gripper=-3.0) -> ArmState:
    return ArmState(np.asarray(xyz, float), np.asarray(quat, float), gripper)


def _linear_chunk(start: ArmState, end_xyz, frames: int = 30) -> ActionChunk:
    """Return a chunk that translates linearly from ``start`` to ``end_xyz``, keeping orientation and gripper."""
    alphas = np.linspace(1.0 / frames, 1.0, frames)[:, None]
    positions = start.position[None, :] + alphas * (np.asarray(end_xyz, float)[None, :] - start.position[None, :])
    quaternions = np.repeat(start.quaternion[None, :], frames, axis=0)
    grippers = np.full(frames, start.gripper, dtype=float)
    return ActionChunk(positions, quaternions, grippers)


def test_admissible_policy_chunk_is_kept():
    start = _state()
    chunk = _linear_chunk(start, [0.06, 0.0, 0.2])
    selected, report = decide(BASE_FIELD, start, chunk)
    assert report["mode"] == "policy"
    assert not report["triggered"]
    assert selected is not None
    np.testing.assert_array_equal(selected.positions, chunk.positions)


def test_deviating_chunk_is_rejected_and_corrected_by_descent():
    start = _state()
    bad_chunk = _linear_chunk(start, [-0.08, 0.0, 0.2])
    cfg = ArbitrationConfig(translation_budget_m=0.05)
    selected, report = decide(BASE_FIELD, start, bad_chunk, cfg=cfg)
    assert report["mode"] == "field"
    assert report["triggered"]
    assert selected is not None
    assert report["v_selected_end"] < report["v_current"]
    assert report["descent"]["distance_m"] <= 0.05 + 1e-9
    assert np.all(np.diff(report["descent"]["selected_values"]) <= 1e-9)


def test_dense_interpolation_catches_non_target_bump_crossing():
    field = deepcopy(BASE_FIELD)
    field["repulsors"] = [
        {"id": "distractor", "center": [0.1, 0.0, 0.2], "radius": [0.02, 0.02, 0.02], "weight": 4.0, "support": 2.0}
    ]
    start = _state((0.0, 0.0, 0.2))
    # Both chunk endpoints lie outside the bump, but the straight segment between them crosses its core.
    jumping_chunk = _linear_chunk(start, [0.15, 0.0, 0.2], frames=2)
    selected, report = decide(field, start, jumping_chunk)
    assert report["mode"] == "field"
    assert report["triggered"]
    assert report["check"]["phi_peak"] > 0.05
    assert selected is not None
    for p in selected.positions:
        assert evaluate(field, p)["non_target_barrier"] <= 0.05 + 1e-6


def test_local_minima_detour_routes_around_blocking_bump_to_workspace():
    field = deepcopy(BASE_FIELD)
    field["repulsors"] = [
        {"id": "distractor", "center": [0.1, 0.0, 0.2], "radius": [0.025, 0.025, 0.025], "weight": 5.0, "support": 2.0}
    ]
    cur = _state((0.0, 0.005, 0.2))
    cfg = ArbitrationConfig(horizon=15, potential_tolerance=-1e-4, translation_budget_m=0.08)

    detour = find_detour_goal(field, cur.position, cfg)
    assert detour is not None
    assert evaluate(field, detour)["non_target_barrier"] <= cfg.bump_epsilon

    saw_detour = False
    entered_workspace = False
    for _ in range(10):
        # A stationary chunk outside W_k fails the chunk test because tau < 0, so the field must
        # detour around the bump and bring the arm into W_k.
        stalling = ActionChunk.hold(cur, cfg.horizon)
        selected, report = decide(field, cur, stalling, cfg=cfg)
        if report["mode"] == "policy" and report["reason"] == "inside_workspace":
            entered_workspace = True
            break
        assert selected is not None
        if report.get("detour_goal") is not None:
            saw_detour = True
        for p in selected.positions:
            assert evaluate(field, p)["non_target_barrier"] <= cfg.bump_epsilon + 1e-6
        cur = selected.state(-1)

    assert saw_detour
    assert entered_workspace


def test_stalled_descent_triggers_detour_fallback():
    field = deepcopy(BASE_FIELD)
    # The straight line to the goal is clear of bumps, but the clearance barrier of a packed
    # obstacle (not a non-target) stalls gradient descent, so a detour must be found after the stall.
    field["obstacles"] = [
        {
            "id": "packed_wall",
            "center": [0.11, 0.0, 0.2],
            "half": [0.015, 0.025, 0.03],
            "clearance": 0.015,
            "barrier_weight": 120.0,
            "non_target": False,
        }
    ]
    start = _state((0.080, 0.0, 0.2))
    stalling = ActionChunk.hold(start, 15)
    cfg = ArbitrationConfig(horizon=15, potential_tolerance=-1e-4, translation_budget_m=0.08)

    assert find_detour_goal(field, start.position, cfg, allow_when_clear=False) is None
    selected, report = decide(field, start, stalling, cfg=cfg)
    assert report["mode"] == "field"
    assert report["reason"] == "detour_correction"
    assert report["detour_goal"] is not None
    assert selected is not None
    for p in selected.positions:
        assert evaluate(field, p)["non_target_barrier"] <= cfg.bump_epsilon + 1e-6


def test_pose_and_gripper_bounded_descent():
    field = with_gripper_field({**deepcopy(BASE_FIELD), "phase": "place"})
    field["workspace"] = {"center": [0.2, 0.0, 0.2], "radius": 0.01}
    goal_rot = Rotation.from_euler("xyz", [0.0, np.pi / 2.0, 0.0])
    field["orientation"] = {
        "mode": "pose",
        "goal_quat_xyzw": goal_rot.as_quat().tolist(),
        "weight": 1.0,
        "tolerance_rad": np.deg2rad(20.0),
    }
    start_rot = Rotation.from_euler("z", 40.0, degrees=True) * goal_rot
    start = _state(xyz=(0.18, 0.0, 0.2), quat=start_rot.as_quat(), gripper=-0.5)
    hold = ActionChunk.hold(start, 30)
    cfg = ArbitrationConfig(
        horizon=30,
        potential_tolerance=-5.0,  # rejects the holding chunk, forcing an orientation and gripper correction
        translation_budget_m=0.10,
        rotation_budget_rad=float(np.deg2rad(15.0)),
        max_rotation_step_rad=float(np.deg2rad(1.0)),
    )
    selected, report = decide(field, start, hold, cfg=cfg)
    assert report["mode"] == "field"
    assert selected is not None
    assert report["v_selected_end"] < report["v_current"]
    assert report["descent"]["rotation_rad"] <= np.deg2rad(15.0) + 1e-9
    final_angle = geodesic_angle(selected.quaternions[-1], goal_rot.as_quat())
    initial_angle = geodesic_angle(start.quaternion, goal_rot.as_quat())
    assert final_angle < initial_angle


def test_policy_workspace_control_repair_and_replan():
    field = deepcopy(BASE_FIELD)
    cfg = ArbitrationConfig(horizon=10, max_workspace_repair_m=0.02)

    # Inside W_k and staying within it: the policy chunk is executed unchanged.
    s_in = _state((0.18, 0.0, 0.2))
    inside_chunk = _linear_chunk(s_in, [0.20, 0.01, 0.2], frames=10)
    kept, report = decide(field, s_in, inside_chunk, cfg=cfg)
    assert report["mode"] == "policy"
    assert report["reason"] == "inside_workspace"
    np.testing.assert_array_equal(kept.positions, inside_chunk.positions)

    # Inside W_k with a small exit (at most 2 cm): only positions are repaired; the policy's
    # orientations and gripper commands are kept.
    s_edge = _state((0.145, 0.0, 0.2), quat=Rotation.from_euler("z", 0.3).as_quat(), gripper=-1.2)
    small_exit = _linear_chunk(s_edge, [0.12, 0.0, 0.2], frames=10)
    repaired, rep_report = decide(field, s_edge, small_exit, cfg=cfg)
    assert rep_report["mode"] == "workspace_repair"
    assert rep_report["workspace"]["repaired_frames"] > 0
    assert np.all(np.linalg.norm(repaired.positions - np.array(field["goal"]), axis=1) <= 0.07 + 1e-6)
    np.testing.assert_array_equal(repaired.quaternions, small_exit.quaternions)
    np.testing.assert_array_equal(repaired.grippers, small_exit.grippers)

    # An exit beyond the repair limit requests a new policy query.
    big_exit = _linear_chunk(s_edge, [0.05, 0.0, 0.2], frames=10)
    replanned, replan_report = decide(field, s_edge, big_exit, cfg=cfg)
    assert replanned is None
    assert replan_report["mode"] == "replan"


def test_bimanual_arms_are_evaluated_independently():
    left_field = deepcopy(BASE_FIELD)
    right_field = {**deepcopy(BASE_FIELD), "goal": [-0.2, 0.0, 0.2], "workspace": {"center": [-0.2, 0.0, 0.2], "radius": 0.07}}
    s_left = _state((0.0, 0.0, 0.2))
    s_right = _state((-0.02, 0.0, 0.2))
    c_left = _linear_chunk(s_left, [0.06, 0.0, 0.2], frames=10)      # admissible toward left goal
    c_right = _linear_chunk(s_right, [0.06, 0.0, 0.2], frames=10)    # drifts away from right goal

    selected, reports = decide_bimanual(
        {"left": left_field, "right": right_field},
        {"left": s_left, "right": s_right},
        {"left": c_left, "right": c_right},
    )
    assert reports["left"]["mode"] == "policy"
    assert reports["right"]["mode"] == "field"
    assert selected["left"] is not None and selected["right"] is not None


def test_frame_transform_fingertip_gradient_and_descent():
    # Pulled-back end-effector gradients must match central finite differences of V_z, and a
    # correction computed through the transform must lower V_z.
    R =Rotation.from_euler("z", 25.0, degrees=True).as_matrix()
    frame = FrameTransform(
        rotation=R,
        translation=np.array([0.04, -0.02, 0.01]),
        scale=1.15,
        tip_offset=np.array([0.08, 0.0, 0.0]),
    )
    field = deepcopy(BASE_FIELD)
    ee_quat = Rotation.from_euler("xyz", [0.2, -0.3, 0.5]).as_quat()
    state = _state((0.02, 0.04, 0.21), quat=ee_quat)

    res, ee_gp, ee_gr = _eval_arm(field, state, frame=frame)
    eps = 1e-6
    num_p = []
    for axis in np.eye(3):
        vp = float(evaluate(field, frame.to_field_state(state.position + eps * axis, ee_quat, state.gripper))["value"])
        vm = float(evaluate(field, frame.to_field_state(state.position - eps * axis, ee_quat, state.gripper))["value"])
        num_p.append((vp - vm) / (2.0 * eps))
    np.testing.assert_allclose(ee_gp, num_p, rtol=1e-5, atol=1e-5)

    num_r = []
    rot = Rotation.from_quat(ee_quat)
    for axis in np.eye(3):
        qp = (Rotation.from_rotvec(eps * axis) * rot).as_quat()
        qm = (Rotation.from_rotvec(-eps * axis) * rot).as_quat()
        vp = float(evaluate(field, frame.to_field_state(state.position, qp, state.gripper))["value"])
        vm = float(evaluate(field, frame.to_field_state(state.position, qm, state.gripper))["value"])
        num_r.append((vp - vm) / (2.0 * eps))
    np.testing.assert_allclose(ee_gr, num_r, rtol=1e-5, atol=1e-5)

    bad_chunk = _linear_chunk(state, [-0.08, 0.04, 0.21], frames=15)
    selected, report = decide(field, state, bad_chunk, cfg=ArbitrationConfig(horizon=15, translation_budget_m=0.06), frame=frame)
    assert report["mode"] == "field"
    assert report["v_selected_end"] < res["value"]
    assert selected is not None
