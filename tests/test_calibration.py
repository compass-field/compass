"""Tests for board-free camera-to-robot calibration on synthetic landmark data (Paper Supp. 7.1, Eq. 6)."""
import numpy as np
from scipy.spatial.transform import Rotation

from compass.calibration import (
    CalibrationSample,
    calibrate_arm,
    leave_one_pose_out_cv,
    project_points,
)


def _synthetic_samples(seed: int = 7, noise_px: float = 0.6):
    """Generate noisy observations of four gripper landmarks over 15 random poses with a known camera."""
    rng =np.random.default_rng(seed)
    K = np.array([[610.0, 0.0, 480.0], [0.0, 610.0, 360.0], [0.0, 0.0, 1.0]])
    rvec_true = np.array([2.2, -0.15, 0.1])
    R_true = Rotation.from_rotvec(rvec_true).as_matrix()
    t_true = np.array([0.05, 0.12, 0.92])
    offsets_true = {
        "screw_a": np.array([0.01, -0.02, 0.015]),
        "screw_b": np.array([0.01, 0.02, 0.015]),
        "tip_a": np.array([0.09, -0.025, 0.0]),
        "tip_b": np.array([0.09, 0.025, 0.0]),
    }

    samples = []
    for p_idx in range(15):
        ee_pos = rng.uniform([-0.22, -0.18, 0.08], [0.22, 0.22, 0.34])
        ee_rot = Rotation.from_euler("xyz", rng.uniform([-0.5, -0.5, -1.2], [0.5, 0.5, 1.2])).as_matrix()
        for lid, offset in offsets_true.items():
            # Simulate partial self-occlusion by dropping about 10% of the observations.
            if rng.random() < 0.10:
                continue
            world = ee_pos + ee_rot @ offset
            uv, _ = project_points(world[None, :], rvec_true, t_true, K)
            uv_noisy = uv[0] + rng.normal(0.0, noise_px, size=2)
            samples.append(
                CalibrationSample(
                    pose_id=f"pose_{p_idx:02d}",
                    ee_position=ee_pos,
                    ee_rotation=ee_rot,
                    landmark_id=lid,
                    pixel_uv=uv_noisy,
                )
            )
    return samples, K, R_true, t_true, offsets_true


def test_calibrate_arm_recovers_extrinsics_and_offsets():
    samples, K, R_true, t_true, offsets_true = _synthetic_samples()
    fit = calibrate_arm(samples, K, huber_delta=3.0)
    assert fit["success"]
    assert fit["metrics"]["positive_depth"]
    assert fit["metrics"]["rms_px"] < 1.5

    R_est = np.asarray(fit["rotation"])
    rot_err_deg = np.rad2deg(Rotation.from_matrix(R_est @ R_true.T).magnitude())
    t_err_mm = 1000.0 * np.linalg.norm(np.asarray(fit["translation_m"]) - t_true)
    assert rot_err_deg < 1.0
    assert t_err_mm < 5.0
    for lid, true_off in offsets_true.items():
        assert np.linalg.norm(np.asarray(fit["landmark_offsets_ee_m"][lid]) - true_off) < 0.005


def test_leave_one_pose_out_cross_validation():
    samples, K, _, _, _ = _synthetic_samples(seed=11, noise_px=0.8)
    cv = leave_one_pose_out_cv(samples, K, huber_delta=3.0)
    assert cv["poses"] == 15
    assert cv["rms_px"] < 2.0
