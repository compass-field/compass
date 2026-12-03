"""Top-down parallel-jaw orientation goals derived from object and container geometry.

The functions here build the orientation term of the stage potential: a set of
candidate goal orientations R_k* for a top-down parallel-jaw grasp or
placement, which is bound to the nearest candidate at run time.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# Parallel-jaw end-effector frame convention: fingers extend along +X, jaws close along +/-Y.
TOOL = {
    "approach_axis": [1, 0, 0],
    "closing_axis": [0, 1, 0],
}


def shape_axis(obj: dict) -> tuple[np.ndarray, float, str]:
    """Estimate the principal XY axis and aspect ratio of an object.

    Uses PCA of the observed points when at least eight finite points are
    available, and the axis-aligned collision bounds otherwise.

    Args:
        obj: Object description with ``observed_local`` (an (N, 3) point array)
            or ``collision_bounds_local`` (``[lower, upper]`` corners).

    Returns:
        A tuple ``(axis, ratio, source)``: the unit principal axis as a 3-vector
        with zero Z component, the ratio of major to minor extent (at least 1),
        and a label naming the data the estimate came from.
    """
    points = np.asarray(obj.get("observed_local", []), dtype=float)
    if points.ndim == 2 and points.shape[1] == 3 and len(points) >= 8 and np.isfinite(points).all():
        xy = points[:, :2]
        # Drop points outside the 2nd-98th percentile so stray depth samples do not tilt the axis.
        lo, hi = np.quantile(xy, [0.02, 0.98], axis=0)
        xy = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
        values, vectors = np.linalg.eigh(np.cov(xy.T))
        source = "observed_depth_xy_pca"
    else:
        lo, hi = np.asarray(obj["collision_bounds_local"], dtype=float)
        values = (hi[:2] - lo[:2]) ** 2
        order = np.argsort(values)
        values, vectors = values[order], np.eye(2)[:, order]
        source = "observed_bounds_xy"
    ratio = float(np.sqrt(max(values[-1], 1e-12) / max(values[0], 1e-12)))
    axis = np.r_[vectors[:, -1], 0.0]
    return axis, ratio, source


def geometry_spec(obj: dict, box: dict, phase: str) -> dict:
    """Build the orientation term specification for a grasp or placement stage.

    The approach axis points straight down and the jaws close across the
    object's principal axis. In placement phases the principal axis is taken
    from the container (its longer side) unless the object carries an explicit
    placement rotation. Both jaw signs are returned as candidates because a
    parallel-jaw gripper is symmetric under a half turn about its approach axis.

    Args:
        obj: Object description, as accepted by :func:`shape_axis`; may carry
            ``placement_pose.rotation_matrix_table``.
        box: Container description with ``size`` (XY extent) and optional
            ``yaw`` in radians.
        phase: Stage phase; ``transfer``, ``lower``, ``release`` and ``place``
            are treated as placement.

    Returns:
        An orientation specification for the ``orientation`` entry of a field.
        ``goal_quat_xyzw`` is left as None and is resolved at run time by
        :func:`bind_geometry`.
    """
    axis, ratio, source = shape_axis(obj)
    place = phase in ("transfer", "lower", "release", "place")
    placement = obj.get("placement_pose", {})
    placement_rotation = placement.get("rotation_matrix_table") if place else None
    if place and placement_rotation is None:
        yaw = box.get("yaw", 0.0) + (np.pi / 2 if box["size"][1] > box["size"][0] else 0.0)
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])

    approach, closing = np.array(TOOL["approach_axis"]), np.array(TOOL["closing_axis"])
    local = np.column_stack([approach, closing, np.cross(approach, closing)])
    candidates = []
    for sign in (1.0, -1.0):
        # Map the tool approach axis to -Z and the closing axis across the principal axis.
        jaw = sign * np.array([-axis[1], axis[0], 0.0])
        down = np.array([0.0, 0.0, -1.0])
        target = np.column_stack([down, jaw, np.cross(down, jaw)]) @ local.T
        if placement_rotation is not None:
            target = np.asarray(placement_rotation) @ target
        candidates.append(Rotation.from_matrix(target).as_quat().tolist())

    return {
        "goal_quat_xyzw": None,
        "frame": "field",
        "goal_source": (
            "placement_geometry"
            if placement_rotation is not None
            else "box_geometry"
            if place
            else "object_geometry"
        ),
        "candidates_quat_xyzw": candidates,
        # Near-isotropic footprints (major/minor ratio below 1.2) leave yaw unconstrained.
        "yaw_free": ratio < 1.2 and placement_rotation is None,
        "object_axis_source": source,
        "object_axis_ratio": ratio,
        "tool_frame": TOOL,
        "weight": 1.0,
        "tolerance_rad": float(np.deg2rad(20.0)),
    }


def bind_geometry(spec: dict, measured_quat: object) -> list[float]:
    """Resolve the goal orientation closest to the measured end-effector orientation.

    When yaw is free, the measured orientation is tilted by the smallest
    rotation that points the approach axis straight down, keeping its yaw.
    Otherwise the candidate with the smallest geodesic angle is chosen.

    Args:
        spec: Orientation specification from :func:`geometry_spec`.
        measured_quat: Measured orientation as an xyzw quaternion.

    Returns:
        The goal orientation as an xyzw quaternion.
    """
    current = Rotation.from_quat(measured_quat)
    if spec.get("yaw_free"):
        approach = current.apply(spec["tool_frame"]["approach_axis"])
        tilt, _ = Rotation.align_vectors([[0.0, 0.0, -1.0]], [approach])
        return (tilt * current).as_quat().tolist()
    candidates = Rotation.from_quat(spec["candidates_quat_xyzw"])
    index = int(np.argmin((candidates * current.inv()).magnitude()))
    return candidates[index].as_quat().tolist()
