"""Board-free camera-to-robot calibration from gripper landmarks (Paper Supp. 7.1, Eq. 6).

Given 2D pixel observations of a few landmarks on the gripper (for example the
fingertips and screws) across several measured end-effector poses, the camera
extrinsics (R_c, t_c) and the landmark offsets {b_l} in the end-effector frame
are estimated jointly by minimizing a robust (Huber) reprojection error. The
solution is seeded by a linear PnP and validated by leave-one-pose-out
cross-validation. Calibration is done separately for each arm.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CalibrationSample:
    """One 2D landmark observation paired with the measured end-effector pose.

    Attributes:
        pose_id: Identifier of the arm configuration; samples sharing it were
            observed at the same pose.
        ee_position: End-effector position p_n in the arm base frame, in metres, (3,).
        ee_rotation: End-effector rotation R_n in the arm base frame, (3, 3).
        landmark_id: Identifier of the gripper landmark l.
        pixel_uv: Observed pixel coordinates u_nl, (2,).
        weight: Non-negative weight of the residual.
    """

    pose_id: str
    ee_position: np.ndarray
    ee_rotation: np.ndarray
    landmark_id: str
    pixel_uv: np.ndarray
    weight: float = 1.0


def project_points(
    world_xyz: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project robot-frame points into the image through extrinsics (R_c, t_c) and intrinsics K.

    Args:
        world_xyz: Points in the robot base frame, in metres, (N, 3).
        rvec: Camera rotation R_c as a rotation vector, (3,).
        tvec: Camera translation t_c in metres, (3,).
        K: Camera intrinsic matrix, (3, 3).
        dist: Optional distortion coefficients ``(k1, k2, p1, p2, k3)``;
            missing trailing coefficients are treated as zero.

    Returns:
        A tuple ``(uv, cam_xyz)`` of pixel coordinates (N, 2) and the points in
        the camera frame (N, 3).
    """
    pts = np.asarray(world_xyz, dtype=float).reshape(-1, 3)
    R_c = Rotation.from_rotvec(np.asarray(rvec, dtype=float)).as_matrix()
    t_c = np.asarray(tvec, dtype=float).reshape(3)
    cam_xyz = pts @ R_c.T + t_c[None, :]
    # Clamp near-zero depths to avoid division by zero.
    z = np.where(np.abs(cam_xyz[:, 2]) > 1e-9, cam_xyz[:, 2], 1e-9)
    x = cam_xyz[:, 0] / z
    y = cam_xyz[:, 1] / z
    if dist is not None:
        # Radial (k1, k2, k3) and tangential (p1, p2) distortion, in the OpenCV coefficient order.
        d = np.asarray(dist, dtype=float).ravel()
        k1, k2, p1, p2, k3 = (list(d) + [0.0] * 5)[:5]
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * (r2 ** 3)
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    else:
        xd, yd = x, y
    K_mat = np.asarray(K, dtype=float).reshape(3, 3)
    u = K_mat[0, 0] * xd + K_mat[0, 1] * yd + K_mat[0, 2]
    v = K_mat[1, 1] * yd + K_mat[1, 2]
    return np.column_stack([u, v]), cam_xyz


def _solve_pnp_dlt(world_xyz: np.ndarray, uv: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a PnP seed with the Direct Linear Transform in pure NumPy.

    The linear 3x4 solution is sign-corrected so that points lie in front of the
    camera, rescaled, and its rotation block is projected onto SO(3).

    Returns:
        A tuple ``(rvec, tvec)`` of the camera rotation vector and translation in metres.
    """
    K_inv = np.linalg.inv(np.asarray(K, dtype=float).reshape(3, 3))
    rays = (np.column_stack([uv, np.ones(len(uv))]) @ K_inv.T)[:, :2]
    A = np.zeros((2 * len(world_xyz), 12), dtype=float)
    X, Y, Z = world_xyz[:, 0], world_xyz[:, 1], world_xyz[:, 2]
    A[0::2, 0:3] = world_xyz
    A[0::2, 3] = 1.0
    A[0::2, 8:11] = -rays[:, 0:1] * world_xyz
    A[0::2, 11] = -rays[:, 0]
    A[1::2, 4:7] = world_xyz
    A[1::2, 7] = 1.0
    A[1::2, 8:11] = -rays[:, 1:2] * world_xyz
    A[1::2, 11] = -rays[:, 1]
    _, _, vt = np.linalg.svd(A)
    P = vt[-1].reshape(3, 4)
    # The SVD null vector is defined up to sign; choose the one that puts points at positive depth.
    cam_test = world_xyz @ P[:3, :3].T + P[:, 3]
    if float(np.mean(cam_test[:, 2])) < 0.0:
        P = -P
    scale = 0.5 * (float(np.linalg.norm(P[0, :3])) + float(np.linalg.norm(P[1, :3])))
    R_raw = P[:3, :3] / max(scale, 1e-12)
    U, _, Vt = np.linalg.svd(R_raw)
    R_c = U @ Vt
    if np.linalg.det(R_c) < 0.0:
        U[:, -1] *= -1.0
        R_c = U @ Vt
    t_c = P[:, 3] / max(scale, 1e-12)
    return Rotation.from_matrix(R_c).as_rotvec(), t_c


def _pack(samples: list[CalibrationSample], landmark_ids: list[str]) -> tuple[np.ndarray, ...]:
    """Stack samples into arrays: positions, rotations, landmark indices, pixels, and sqrt weights."""
    idx_map = {name: i for i, name in enumerate(landmark_ids)}
    return (
        np.asarray([s.ee_position for s in samples], dtype=float),
        np.asarray([s.ee_rotation for s in samples], dtype=float),
        np.asarray([idx_map[s.landmark_id] for s in samples], dtype=int),
        np.asarray([s.pixel_uv for s in samples], dtype=float),
        np.sqrt([max(0.0, float(s.weight)) for s in samples]),
    )


def _metrics(world_xyz: np.ndarray, uv_obs: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, dist: np.ndarray | None, pose_ids: set[str]) -> dict:
    """Summarize reprojection errors in pixels and check that all points have positive depth."""
    uv_pred, cam = project_points(world_xyz, rvec, tvec, K, dist)
    err = np.linalg.norm(uv_pred - uv_obs, axis=1)
    return {
        "points": int(len(uv_obs)),
        "poses": int(len(pose_ids)),
        "rms_px": float(np.sqrt(np.mean(err ** 2))),
        "median_px": float(np.median(err)),
        "max_px": float(np.max(err)),
        "positive_depth": bool(np.all(cam[:, 2] > 0.0)),
    }


def calibrate_arm(
    samples: list[CalibrationSample],
    K: object,
    dist: object = None,
    huber_delta: float = 3.0,
) -> dict:
    """Jointly estimate camera extrinsics (R_c, t_c) and landmark offsets {b_l} for one arm (Eq. 6).

    The 6 + 3L unknowns are fitted to the 2|O| pixel constraints by robust
    least squares from five starting points (zero offsets and four random
    offset guesses, each with a DLT PnP seed); the fit with the lowest cost is
    returned.

    Args:
        samples: Landmark observations across poses; at least six are required.
        K: Camera intrinsic matrix, (3, 3).
        dist: Optional distortion coefficients, as in :func:`project_points`.
        huber_delta: Huber loss threshold in pixels.

    Returns:
        A dict with ``rotation`` (R_c, 3x3), ``translation_m`` (t_c),
        ``landmark_offsets_ee_m`` (offset per landmark id in the end-effector
        frame, metres), reprojection ``metrics``, and the solver ``success`` flag.

    Raises:
        ValueError: If there are fewer than six observations or fewer pixel
            constraints than unknowns.
    """
    if len(samples) < 6:
        raise ValueError("Calibration requires at least 6 landmark observations")
    K_mat = np.asarray(K, dtype=float).reshape(3, 3)
    dist_arr = None if dist is None else np.asarray(dist, dtype=float).ravel()
    landmark_ids = sorted({s.landmark_id for s in samples})
    L = len(landmark_ids)
    if 2 * len(samples) < 6 + 3 * L:
        raise ValueError(f"Underdetermined system: 2*|O|={2*len(samples)} < 6+3L={6+3*L}")

    ee_pos, ee_rot, lm_idx, uv_obs, sqrt_w = _pack(samples, landmark_ids)
    # Extrinsics are unbounded; each landmark offset coordinate is bounded to +/-0.35 m in the end-effector frame.
    lower = np.r_[[-np.inf] * 6, [-0.35] * (3 * L)]
    upper = np.r_[[np.inf] * 6, [0.35] * (3 * L)]

    def residual(x: np.ndarray) -> np.ndarray:
        # Parameter layout: x[:3] camera rotation vector, x[3:6] camera translation, x[6:] offsets b_l.
        offsets = x[6:].reshape(L, 3)
        world = ee_pos + np.einsum("nij,nj->ni", ee_rot, offsets[lm_idx])
        uv_pred, cam = project_points(world, x[:3], x[3:6], K_mat, dist_arr)
        reproj = ((uv_pred - uv_obs) * sqrt_w[:, None]).ravel()
        # Steep penalty on landmarks closer than 5 cm to (or behind) the camera keeps the solution physical.
        depth_guard = np.minimum(cam[:, 2] - 0.05, 0.0) * 500.0
        return np.r_[reproj, depth_guard]

    rng = np.random.default_rng(42)
    starts = []
    for trial in range(5):
        off0 = np.zeros((L, 3)) if trial == 0 else rng.normal(0.0, 0.04, (L, 3))
        w0 = ee_pos + np.einsum("nij,nj->ni", ee_rot, off0[lm_idx])
        r0, t0 = _solve_pnp_dlt(w0, uv_obs, K_mat)
        starts.append(np.r_[r0, t0, off0.ravel()])

    fits = [
        least_squares(residual, x0, bounds=(lower, upper), loss="huber", f_scale=huber_delta, max_nfev=1200, x_scale="jac")
        for x0 in starts
    ]
    best = min(fits, key=lambda f: f.cost)
    offsets = best.x[6:].reshape(L, 3)
    world_fit = ee_pos + np.einsum("nij,nj->ni", ee_rot, offsets[lm_idx])
    metrics = _metrics(world_fit, uv_obs, best.x[:3], best.x[3:6], K_mat, dist_arr, {s.pose_id for s in samples})
    return {
        "rotation": Rotation.from_rotvec(best.x[:3]).as_matrix().tolist(),
        "translation_m": best.x[3:6].tolist(),
        "landmark_offsets_ee_m": {name: offsets[i].tolist() for i, name in enumerate(landmark_ids)},
        "metrics": metrics,
        "success": bool(best.success),
    }


def leave_one_pose_out_cv(
    samples: list[CalibrationSample],
    K: object,
    dist: object = None,
    huber_delta: float = 3.0,
) -> dict:
    """Measure held-out reprojection error by leave-one-pose-out cross-validation.

    For each pose, the calibration is fitted on the remaining N - 1 poses and
    evaluated on the held-out pose. Observations of landmarks absent from the
    training split are skipped.

    Args:
        samples: Landmark observations across poses.
        K: Camera intrinsic matrix, (3, 3).
        dist: Optional distortion coefficients, as in :func:`project_points`.
        huber_delta: Huber loss threshold in pixels.

    Returns:
        A dict with the number of poses and held-out points and the RMS,
        median, and maximum held-out reprojection error in pixels.
    """
    K_mat = np.asarray(K, dtype=float).reshape(3, 3)
    dist_arr = None if dist is None else np.asarray(dist, dtype=float).ravel()
    pose_ids = sorted({s.pose_id for s in samples})
    held_errors: list[float] = []
    for held in pose_ids:
        train = [s for s in samples if s.pose_id != held]
        val = [s for s in samples if s.pose_id == held]
        fit = calibrate_arm(train, K_mat, dist=dist_arr, huber_delta=huber_delta)
        R_c = np.asarray(fit["rotation"], dtype=float)
        rvec = Rotation.from_matrix(R_c).as_rotvec()
        tvec = np.asarray(fit["translation_m"], dtype=float)
        offsets = fit["landmark_offsets_ee_m"]
        val_known = [s for s in val if s.landmark_id in offsets]
        if not val_known:
            continue
        world = np.asarray([s.ee_position + s.ee_rotation @ np.asarray(offsets[s.landmark_id]) for s in val_known])
        uv_pred, _ = project_points(world, rvec, tvec, K_mat, dist_arr)
        uv_obs = np.asarray([s.pixel_uv for s in val_known], dtype=float)
        held_errors.extend(np.linalg.norm(uv_pred - uv_obs, axis=1).tolist())

    arr = np.asarray(held_errors, dtype=float)
    return {
        "poses": int(len(pose_ids)),
        "points": int(len(arr)),
        "rms_px": float(np.sqrt(np.mean(arr ** 2))),
        "median_px": float(np.median(arr)),
        "max_px": float(np.max(arr)),
    }
