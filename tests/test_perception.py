"""Tests for depth anchoring, 2D-to-3D mask lifting, and field projection for verification (Paper Supp. 7.2 & 7.3)."""
import numpy as np
from scipy.spatial.transform import Rotation

from compass.perception import (
    anchor_depth_to_plane,
    lift_mask_to_3d,
    project_field_to_image,
)
from compass.potential import sdf_obstacle


def _camera_setup():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    # Camera 1 m above the table plane z = 0, looking straight down along -Z of the robot frame.
    R_c = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    t_c = np.array([0.0, 0.0, 1.0])
    return K, R_c, t_c


def test_anchor_depth_to_plane_and_lift_mask_to_prism():
    K, R_c, t_c = _camera_setup()
    H, W = 120, 160
    K_small = np.array([[150.0, 0.0, 80.0], [0.0, 150.0, 60.0], [0.0, 0.0, 1.0]])
    true_depth = np.full((H, W), 1.0, dtype=float)
    plane_mask = np.ones((H, W), dtype=bool)

    # A rectangular block whose top is at z = 0.08 m in the robot frame (camera depth 0.92 m).
    obj_mask = np.zeros((H, W), dtype=bool)
    obj_mask[45:75, 65:95] = True
    plane_mask[obj_mask] = False
    true_depth[obj_mask] = 0.92

    # Relative monocular depth differs from metric depth by an unknown scale (here 3.7).
    rel_depth = true_depth / 3.7
    anchored, alpha = anchor_depth_to_plane(rel_depth, plane_mask, K_small, R_c, t_c, plane_z=0.0)
    assert np.isclose(alpha, 3.7, rtol=1e-4)
    np.testing.assert_allclose(anchored, true_depth, rtol=1e-4)

    ext = lift_mask_to_3d(obj_mask, anchored, K_small, R_c, t_c)
    assert ext["num_points"] > 100
    assert abs(ext["center"][2] - 0.08) < 1e-3
    assert len(ext["footprint_xy"]) >= 3

    # The lifted footprint_xy can be used directly as a footprint_prism obstacle in compass.potential.sdf_obstacle.
    obs = {
        "shape": "footprint_prism",
        "center": ext["center"],
        "half": ext["half_extents"],
        "footprints": [ext["footprint_xy"]],
    }
    d_in, _ = sdf_obstacle(ext["center"], obs)
    d_out, _ = sdf_obstacle([0.5, 0.5, 0.08], obs)
    assert d_in < 0.0
    assert d_out > 0.0


def test_project_field_to_image_returns_overlay_coords():
    K, R_c, t_c = _camera_setup()
    field = {
        "goal": [0.1, -0.05, 0.0],
        "workspace": {"center": [0.1, -0.05, 0.0], "radius": 0.07},
        "obstacles": [{"id": "box", "center": [0.0, 0.1, 0.0], "half": [0.05, 0.05, 0.03]}],
        "repulsors": [{"id": "distractor", "center": [-0.1, 0.0, 0.0], "radius": [0.03, 0.03, 0.02], "support": 2.0}],
    }
    proj = project_field_to_image(field, K, R_c, t_c)
    assert len(proj["goal_uv"]) == 2
    assert len(proj["workspace_uv"]) == 16
    assert "box" in proj["obstacles_uv"]
    assert len(proj["repulsors_uv"]["distractor"]) == 16
