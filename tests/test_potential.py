"""Tests for the closed-form stage potential V_z and its gradients (Paper Sec. 3.2 & Supp. 6)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from compass.potential import (
    evaluate,
    peak_coefficients,
    sdf_obstacle,
    sdf_polygon,
    support_radius,
    with_gripper_field,
    with_pose_field,
)


def _base_field():
    return {
        "goal": [0.2, 0.0, 0.2],
        "tolerance": [0.06, 0.06, 0.06],
        "obstacles": [],
        "repulsors": [],
        "table_z": 0.0,
        "clearance": 0.01,
        "barrier_weight": 2.0,
    }


def test_target_minimum_and_quadratic_potential():
    field = _base_field()
    at_goal = evaluate(field, [0.2, 0.0, 0.2])
    assert at_goal["value"] == 0.0
    assert at_goal["attraction"] == 0.0
    np.testing.assert_allclose(at_goal["gradient"], [0.0, 0.0, 0.0])

    shifted = evaluate(field, [0.26, 0.0, 0.2])
    assert np.isclose(shifted["attraction"], 0.5)
    assert shifted["gradient"][0] > 0.0


def test_clearance_barrier_activates_only_within_margin():
    field = _base_field()
    field["obstacles"] = [
        {"id": "packed_item", "center": [0.0, 0.0, 0.2], "half": [0.02, 0.02, 0.02], "non_target": False}
    ]
    far = evaluate(field, [0.0, 0.05, 0.2])
    assert far["barrier"] == 0.0

    near = evaluate(field, [0.0, 0.025, 0.2])
    assert near["barrier"] > 0.0
    assert near["gradient"][1] < 0.0


def test_non_target_bump_c2_smooth_and_compactly_supported():
    support = support_radius([0.2, 0.0, 0.2], [0.0, 0.0, 0.2], [0.03, 0.03, 0.03])
    assert np.isclose(support, 2.5)
    h, c = peak_coefficients(support)
    # The quintic starts at 0.9 at the core boundary and its coefficients sum to q(1) = 0.
    assert np.isclose(c[0], 0.9)
    assert np.isclose(sum(c), 0.0, atol=1e-12)

    field = _base_field()
    field["repulsors"] = [
        {"id": "distractor", "center": [0.0, 0.0, 0.2], "radius": [0.03, 0.03, 0.03], "weight": 4.0}
    ]
    inside = evaluate(field, [0.0, 0.0, 0.2])
    outside = evaluate(field, [0.08, 0.0, 0.2])
    at_goal = evaluate(field, field["goal"])
    assert inside["non_target_barrier"] > 0.0
    assert outside["non_target_barrier"] == 0.0
    assert at_goal["value"] == 0.0

    with pytest.raises(ValueError):
        support_radius([0.01, 0.0, 0.2], [0.0, 0.0, 0.2], [0.03, 0.03, 0.03])


def test_concave_footprint_prism_sdf():
    # L-shaped footprint: (0.02, 0.02) lies inside it and (0.07, 0.07) lies in the notch, outside it.
    poly =[[0.0, 0.0], [0.1, 0.0], [0.1, 0.04], [0.04, 0.04], [0.04, 0.1], [0.0, 0.1]]
    dist_in, _ = sdf_polygon([0.02, 0.02], poly)
    dist_notch, _ = sdf_polygon([0.07, 0.07], poly)
    assert dist_in < 0.0
    assert dist_notch > 0.0

    obs = {"shape": "footprint_prism", "center": [0.0, 0.0, 0.1], "half": [0.05, 0.05, 0.02], "yaw": 0.0, "footprints": [poly]}
    d_in, _ = sdf_obstacle([0.02, 0.02, 0.1], obs)
    d_notch, _ = sdf_obstacle([0.07, 0.07, 0.1], obs)
    assert d_in < 0.0
    assert d_notch > 0.0


def test_with_pose_field_attaches_orientation_and_gripper():
    base = {
        **_base_field(),
        "phase": "approach",
        "task": 0,
        "box": {"center": [0.25, 0.0, 0.1], "size": [0.2, 0.15], "yaw": 0.0},
        "objects": [{"collision_bounds_local": [[-0.02, -0.04, -0.02], [0.02, 0.04, 0.02]]}],
    }
    pose_field = with_pose_field(base)
    assert "orientation" in pose_field
    assert "gripper" in pose_field
    assert pose_field["state_variables"] == ["ee_x", "ee_y", "ee_z", "gripper", "qx", "qy", "qz", "qw"]


@pytest.mark.parametrize("rot_mode", ["axis", "pose"])
def test_finite_difference_gradient_matches_evaluate(rot_mode):
    # The test state lies within the clearance margin of the non-target obstacle and in the
    # decaying part of the bump, so their gradients are checked together with the target,
    # gripper, and orientation terms.
    field =with_gripper_field({**_base_field(), "phase": "place"})
    field["obstacles"] = [
        {"id": "distractor", "center": [0.05, 0.02, 0.2], "half": [0.02, 0.02, 0.02], "non_target": True}
    ]
    field["repulsors"] = [
        {"id": "bump", "center": [0.02, -0.01, 0.2], "radius": [0.03, 0.03, 0.03], "weight": 3.0, "support": 2.0}
    ]
    if rot_mode == "axis":
        field["orientation"] = {
            "mode": "axis",
            "axis_local": [1, 0, 0],
            "target_axis": [0, 0, -1],
            "weight": 0.5,
            "tolerance_rad": np.deg2rad(20.0),
        }
    else:
        field["orientation"] = {
            "mode": "pose",
            "goal_quat_xyzw": Rotation.from_euler("xyz", [0.0, np.pi / 2.0, 0.0]).as_quat().tolist(),
            "weight": 0.8,
            "tolerance_rad": np.deg2rad(20.0),
        }
    quat = Rotation.from_euler("xyz", [0.3, 0.5, 0.4]).as_quat()
    state = np.r_[[0.025, 0.02, 0.20, -0.5], quat]
    res = evaluate(field, state)
    eps = 1e-6
    num_pos_grip = np.array(
        [
            (evaluate(field, state + eps * a)["value"] - evaluate(field, state - eps * a)["value"]) / (2 * eps)
            for a in np.eye(8)[:4]
        ]
    )
    np.testing.assert_allclose(res["state_gradient"][:4], num_pos_grip, rtol=1e-5, atol=1e-5)

    num_rot = []
    rot = Rotation.from_quat(quat)
    for axis in np.eye(3):
        q_plus = (Rotation.from_rotvec(eps * axis) * rot).as_quat()
        q_minus = (Rotation.from_rotvec(-eps * axis) * rot).as_quat()
        v_plus = evaluate(field, np.r_[state[:4], q_plus])["value"]
        v_minus = evaluate(field, np.r_[state[:4], q_minus])["value"]
        num_rot.append((v_plus - v_minus) / (2 * eps))
    np.testing.assert_allclose(res["rotation_gradient"], num_rot, rtol=1e-5, atol=1e-5)
