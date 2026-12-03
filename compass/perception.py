"""One-shot 2D-to-3D lifting and projection of the compiled field for visual verification (Paper Supp. 7.2 & 7.3).

These functions run once during compilation, never in the control loop. They
anchor relative monocular depth to metric scale using the table plane, lift
segmentation masks to robot-frame 3D extents and footprints, and project the
compiled field back onto the head-camera image for inspection.

Camera extrinsics follow :mod:`compass.calibration`: a robot-frame point x maps
to the camera frame as ``R_c @ x + t_c``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from compass.calibration import project_points


def backproject_pixels(
    uv: np.ndarray,
    depth: np.ndarray,
    K: object,
    R_c: object,
    t_c: object,
) -> np.ndarray:
    """Back-project pixels with metric depth into the robot frame.

    Args:
        uv: Pixel coordinates, (N, 2).
        depth: Camera-frame depth (Z) of each pixel in metres, (N,).
        K: Camera intrinsic matrix, (3, 3).
        R_c: Robot-to-camera rotation, (3, 3).
        t_c: Robot-to-camera translation in metres, (3,).

    Returns:
        Robot-frame points in metres, (N, 3).

    Raises:
        ValueError: If ``uv`` and ``depth`` differ in length.
    """
    uv_arr = np.asarray(uv, dtype=float).reshape(-1, 2)
    z = np.asarray(depth, dtype=float).reshape(-1)
    if len(uv_arr) != len(z):
        raise ValueError("uv and depth must have equal length")
    K_inv = np.linalg.inv(np.asarray(K, dtype=float).reshape(3, 3))
    homog = np.column_stack([uv_arr, np.ones(len(uv_arr))])
    cam_pts = (homog @ K_inv.T) * z[:, None]
    R_mat = np.asarray(R_c, dtype=float).reshape(3, 3)
    t_vec = np.asarray(t_c, dtype=float).reshape(3)
    # Invert x_cam = R_c x + t_c; right-multiplying by R_c applies R_c^T to each row.
    return (cam_pts - t_vec[None, :]) @ R_mat


def anchor_depth_to_plane(
    relative_depth: np.ndarray,
    plane_mask: np.ndarray,
    K: object,
    R_c: object,
    t_c: object,
    plane_z: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Scale relative monocular depth so that masked support-plane pixels lie at z = ``plane_z`` (Supp. 7.2).

    For every valid plane pixel, the metric depth at which its viewing ray meets
    the plane is computed in closed form; the scale is the median ratio of that
    depth to the predicted relative depth. The relative depth is assumed to be
    proportional to metric depth.

    Args:
        relative_depth: Relative depth map, (H, W).
        plane_mask: Boolean mask of pixels on the support plane, (H, W).
        K: Camera intrinsic matrix, (3, 3).
        R_c: Robot-to-camera rotation, (3, 3).
        t_c: Robot-to-camera translation in metres, (3,).
        plane_z: Height of the support plane in the robot frame, in metres.

    Returns:
        A tuple ``(metric_depth, alpha)`` of the scaled depth map in metres and
        the scale factor.

    Raises:
        ValueError: If the shapes differ, no valid plane pixel exists, or the
            estimated scale is not finite and positive.
    """
    rel = np.asarray(relative_depth, dtype=float)
    mask = np.asarray(plane_mask, dtype=bool)
    if rel.shape != mask.shape:
        raise ValueError("relative_depth and plane_mask must have the same HxW shape")
    v_idx, u_idx = np.nonzero(mask & np.isfinite(rel) & (rel > 1e-6))
    if len(u_idx) == 0:
        raise ValueError("No valid plane pixels for metric depth anchoring")

    K_inv = np.linalg.inv(np.asarray(K, dtype=float).reshape(3, 3))
    R_mat = np.asarray(R_c, dtype=float).reshape(3, 3)
    t_vec = np.asarray(t_c, dtype=float).reshape(3)
    # Third column of R_c: the camera-frame direction of the robot Z axis.
    r3 = R_mat[:, 2]

    homog = np.column_stack([u_idx, v_idx, np.ones(len(u_idx))])
    d_cam = homog @ K_inv.T
    # Robot-frame height of the point at depth z along ray d is r3 . (z d - t_c); solve it for z = plane_z.
    denom = d_cam @ r3
    valid = np.abs(denom) > 1e-6
    z_plane = (float(plane_z) + float(r3 @ t_vec)) / denom[valid]
    # The median makes the scale robust to mask pixels that are not on the plane.
    alpha = float(np.median(z_plane / rel[v_idx[valid], u_idx[valid]]))
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("Anchored depth scale must be finite and positive")
    return rel * alpha, alpha


def extract_xy_contour(points_xy: np.ndarray, max_vertices: int = 16) -> list[list[float]]:
    """Extract a 2D footprint contour, centred on the point centroid, for ``footprint_prism`` obstacles.

    Dense point sets are reduced to the farthest point in each of
    ``max_vertices`` angular sectors around the centroid, which preserves
    concavities of star-shaped footprints. Sparse sets, or sets that yield
    fewer than three sectors, use the convex hull.

    Args:
        points_xy: XY points, (N, 2).
        max_vertices: Number of angular sectors.

    Returns:
        Contour vertices relative to the centroid, ordered by angle.

    Raises:
        ValueError: If fewer than three points are given.
    """
    pts = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("At least 3 XY points are required to form a contour")
    centroid = np.mean(pts, axis=0)
    rel = pts - centroid
    if len(pts) >= max(24, max_vertices * 2):
        angles = np.arctan2(rel[:, 1], rel[:, 0])
        bins = np.linspace(-np.pi, np.pi, max_vertices + 1)
        contour = []
        for i in range(max_vertices):
            in_bin = (angles >= bins[i]) & (angles < bins[i + 1])
            if np.any(in_bin):
                sub = rel[in_bin]
                idx = int(np.argmax(np.linalg.norm(sub, axis=1)))
                contour.append(sub[idx].tolist())
        if len(contour) >= 3:
            return contour
    hull = ConvexHull(rel)
    return rel[hull.vertices].tolist()


def lift_mask_to_3d(
    mask: np.ndarray,
    metric_depth: np.ndarray,
    K: object,
    R_c: object,
    t_c: object,
    min_points: int = 8,
) -> dict:
    """Lift a 2D segmentation mask to a robot-frame 3D extent and XY footprint.

    Args:
        mask: Boolean object mask, (H, W).
        metric_depth: Metric depth map in metres, (H, W).
        K: Camera intrinsic matrix, (3, 3).
        R_c: Robot-to-camera rotation, (3, 3).
        t_c: Robot-to-camera translation in metres, (3,).
        min_points: Minimum number of valid depth pixels in the mask.

    Returns:
        A dict with the axis-aligned box ``center``, ``bounds`` and
        ``half_extents`` in metres, the ``footprint_xy`` contour (see
        :func:`extract_xy_contour`), and the number of points used.

    Raises:
        ValueError: If the mask has fewer than ``min_points`` valid depth pixels.
    """
    m = np.asarray(mask, dtype=bool)
    d = np.asarray(metric_depth, dtype=float)
    v_idx, u_idx = np.nonzero(m & np.isfinite(d) & (d > 1e-6))
    if len(u_idx) < min_points:
        raise ValueError(f"Mask contains too few valid depth pixels ({len(u_idx)} < {min_points})")

    pts = backproject_pixels(np.column_stack([u_idx, v_idx]), d[v_idx, u_idx], K, R_c, t_c)
    # Trim per-axis outliers (mask bleed, depth edges) unless too few points would remain.
    lo, hi = np.quantile(pts, [0.02, 0.98], axis=0)
    keep = np.all((pts >= lo) & (pts <= hi), axis=1)
    pts = pts[keep] if np.count_nonzero(keep) >= min_points else pts
    b_min = np.min(pts, axis=0)
    b_max = np.max(pts, axis=0)
    center = 0.5 * (b_min + b_max)
    # Floor half-extents at 5 mm so thin objects keep a non-degenerate box.
    half = np.maximum(0.5 * (b_max - b_min), 0.005)
    contour = extract_xy_contour(pts[:, :2] - center[:2])
    return {
        "center": center.tolist(),
        "bounds": [b_min.tolist(), b_max.tolist()],
        "half_extents": half.tolist(),
        "footprint_xy": contour,
        "num_points": int(len(pts)),
    }


def project_field_to_image(
    field: dict,
    K: object,
    R_c: object,
    t_c: object,
    dist: object = None,
    ring_points: int = 16,
) -> dict:
    """Project the compiled goal, W_k boundary, obstacles, and bumps onto image pixels (Supp. 7.3).

    The workspace W_k is drawn as a horizontal ring (or ellipse, for box
    workspaces) around its centre, each non-target bump as a horizontal ring at
    its support radius, and each obstacle as its centre point.

    Args:
        field: Stage field dict.
        K: Camera intrinsic matrix, (3, 3).
        R_c: Robot-to-camera rotation, (3, 3).
        t_c: Robot-to-camera translation in metres, (3,).
        dist: Optional distortion coefficients, as in :func:`compass.calibration.project_points`.
        ring_points: Number of points per projected ring.

    Returns:
        A dict with ``goal_uv``, ``workspace_uv``, ``obstacles_uv`` (by id), and
        ``repulsors_uv`` (by id), all in pixel coordinates.
    """
    rvec = Rotation.from_matrix(np.asarray(R_c, dtype=float).reshape(3, 3)).as_rotvec()
    tvec = np.asarray(t_c, dtype=float).reshape(3)
    K_mat = np.asarray(K, dtype=float).reshape(3, 3)
    dist_arr = None if dist is None else np.asarray(dist, dtype=float).ravel()

    thetas = np.linspace(0.0, 2.0 * np.pi, ring_points, endpoint=False)
    unit_ring = np.column_stack([np.cos(thetas), np.sin(thetas), np.zeros(ring_points)])

    goal_uv = None
    if field.get("goal") is not None:
        uv, _ = project_points(np.asarray([field["goal"]], dtype=float), rvec, tvec, K_mat, dist_arr)
        goal_uv = uv[0].tolist()

    ws_uv = []
    ws = field.get("workspace")
    if ws:
        center = np.asarray(ws.get("center", field["goal"]), dtype=float)
        rx = float(ws["radius"] if "radius" in ws else ws["half_extents"][0])
        ry = float(ws["radius"] if "radius" in ws else ws["half_extents"][1])
        ring = center[None, :] + unit_ring * np.array([rx, ry, 0.0])
        uv, _ = project_points(ring, rvec, tvec, K_mat, dist_arr)
        ws_uv = uv.tolist()

    obs_uv = {}
    for idx, obs in enumerate(field.get("obstacles", [])):
        oid = obs.get("id", f"obstacle_{idx}")
        uv, _ = project_points(np.asarray([obs["center"]], dtype=float), rvec, tvec, K_mat, dist_arr)
        obs_uv[oid] = uv[0].tolist()

    rep_uv = {}
    for idx, peak in enumerate(field.get("repulsors", [])):
        rid = peak.get("id", f"repulsor_{idx}")
        c = np.asarray(peak["center"], dtype=float)
        r = np.asarray(peak["radius"], dtype=float) * float(peak.get("support", 2.0))
        ring = c[None, :] + unit_ring * np.array([r[0], r[1], 0.0])
        uv, _ = project_points(ring, rvec, tvec, K_mat, dist_arr)
        rep_uv[rid] = uv.tolist()

    return {
        "goal_uv": goal_uv,
        "workspace_uv": ws_uv,
        "obstacles_uv": obs_uv,
        "repulsors_uv": rep_uv,
    }
