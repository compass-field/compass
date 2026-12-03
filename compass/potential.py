"""Closed-form stage potential V_z(a) over position, SO(3), and gripper (Paper Eq. 2 & Eq. 5).

For an action a = (p, R, g), the potential combines up to five additive terms:
the target term pulling the gripper tip toward the stage goal p_k*, clearance
barriers to obstacles and the table, compactly supported non-target bumps
phi_i over N_z, an orientation term toward R_k*, and a gripper term toward the
position-dependent schedule g_k*(p). Every term and its gradient is evaluated in
closed form, so the field can be checked at control rate on the CPU.

A stage field is a plain dict. Positions are in metres in the field frame,
angles in radians, and quaternions in xyzw order. Its main keys are:

- ``goal``: stage goal p_k*; ``tolerance``: diagonal target tolerance Sigma_k.
- ``obstacles``: boxes or ``footprint_prism`` shapes with clearance margins;
  ``table_z``: height of the table plane; ``clearance`` and ``barrier_weight``:
  default margin r_j and weight w_j.
- ``repulsors``: non-target bumps with ``center``, ``radius`` (semi-axes),
  ``weight`` and optional ``support`` (kappa_i).
- ``orientation`` and ``gripper``: optional pose terms (see :func:`pose_terms`).
- ``workspace``: policy workspace W_k, used by :mod:`compass.arbitration`.
"""
from __future__ import annotations

import copy
import numpy as np
from scipy.spatial.transform import Rotation

from compass.geometry import rotate_xy, unit_quaternion
from compass.orientation import geometry_spec


def support_radius(goal: object, center: object, radius: object) -> float:
    """Compute the finite support radius kappa_i = min(2.5, (1 + u_i(p*)) / 2) (Paper Supp. 6).

    Choosing kappa_i halfway between the bump boundary and the stage goal makes
    every bump vanish before p_k*, so bumps never shift the goal minimum.

    Args:
        goal: Stage goal p_k*, (3,).
        center: Bump centre c_i, (3,).
        radius: Bump semi-axes, (3,).

    Returns:
        The support radius in normalized units of ``radius``.

    Raises:
        ValueError: If the goal lies inside the bump core (u_i(p*) <= 1).
    """
    u_goal = float(np.linalg.norm((np.asarray(goal, float) - np.asarray(center, float)) / np.asarray(radius, float)))
    if u_goal <= 1.0:
        raise ValueError("Stage goal lies inside a non-target bump core")
    return min(2.5, 0.5 * (1.0 + u_goal))


def peak_coefficients(support: float) -> tuple[float, tuple[float, ...]]:
    """Return the quintic q_i of the bump profile (Paper Eq. 5).

    The polynomial is expressed in t = (u - 1) / h with h = kappa_i - 1. It
    decays from 0.9 at the core boundary (u = 1) to 0 at u = kappa_i, matching
    the value and first two derivatives of the core 1 - 0.1 u^2 at u = 1 and
    vanishing with its first two derivatives at u = kappa_i, so the bump is C2.

    Args:
        support: Support radius kappa_i (> 1).

    Returns:
        A tuple ``(h, (a, b, c, d, e, f))`` with q(t) = a + b t + c t^2 + d t^3 + e t^4 + f t^5.

    Raises:
        ValueError: If ``support`` does not exceed 1.
    """
    h = float(support) - 1.0
    if h <= 0.0:
        raise ValueError("Support radius must exceed 1.0")
    # Value, slope and curvature of the core 1 - 0.1 u^2 at u = 1, rescaled to the variable t.
    a, b, c = 0.9, -0.2 * h, -0.1 * h * h
    return h, (
        a,
        b,
        c,
        -10.0 * a - 6.0 * b - 3.0 * c,
        15.0 * a + 8.0 * b + 3.0 * c,
        -6.0 * a - 3.0 * b - c,
    )


def sdf_box(point: object, center: object, half: object, yaw: float = 0.0) -> tuple[float, np.ndarray]:
    """Return the signed distance and unit outward normal of a box rotated by ``yaw`` about Z.

    Args:
        point: Query point, (3,).
        center: Box centre, (3,).
        half: Box half-extents, (3,).
        yaw: Box rotation about Z in radians.

    Returns:
        A tuple ``(distance, normal)``; the distance is negative inside the box.
    """
    delta = rotate_xy(np.asarray(point, float) - np.asarray(center, float), -yaw)
    q = np.abs(delta) - np.asarray(half, float)
    outside = np.maximum(q, 0.0)
    length = float(np.linalg.norm(outside))
    if length > 1e-12:
        gradient = outside / length * np.sign(delta)
    else:
        # Inside (or on) the box: the normal of the nearest face.
        gradient = np.zeros(3)
        axis = int(np.argmax(q))
        gradient[axis] = 1.0 if delta[axis] >= 0.0 else -1.0
    return length + min(float(np.max(q)), 0.0), rotate_xy(gradient, yaw)


def sdf_polygon(point: object, vertices: object) -> tuple[float, np.ndarray]:
    """Return the exact signed 2D distance and outward normal of a simple, possibly concave, polygon.

    Args:
        point: Query point, (2,).
        vertices: Polygon vertices in order, (M, 2).

    Returns:
        A tuple ``(distance, normal)``; the distance is negative inside.
    """
    pts = np.asarray(vertices, dtype=float)
    p2 = np.asarray(point, dtype=float)
    edges = np.roll(pts, -1, axis=0) - pts
    relative = p2 - pts
    length2 = np.sum(edges * edges, axis=1)
    # Closest point on every edge segment.
    t = np.clip(np.sum(relative * edges, axis=1) / np.maximum(length2, 1e-20), 0.0, 1.0)
    deltas = relative - t[:, None] * edges
    norms = np.linalg.norm(deltas, axis=1)
    index = int(np.argmin(norms))
    distance = float(norms[index])
    # Even-odd rule: cast a ray toward +X and count edge crossings.
    y = p2[1]
    end = np.roll(pts, -1, axis=0)
    crosses = (pts[:, 1] > y) != (end[:, 1] > y)
    denom = np.where(np.abs(edges[:, 1]) > 1e-20, edges[:, 1], 1.0)
    crossing_x = pts[:, 0] + (y - pts[:, 1]) * edges[:, 0] / denom
    inside = bool(np.count_nonzero(crosses & (p2[0] < crossing_x)) % 2)
    sign = -1.0 if inside else 1.0
    if distance > 1e-12:
        normal = sign * deltas[index] / distance
    else:
        # On the boundary: use the edge normal, oriented outward by the polygon winding.
        area = np.sum(pts[:, 0] * end[:, 1] - end[:, 0] * pts[:, 1])
        edge = edges[index]
        normal = np.array([edge[1], -edge[0]]) * np.sign(area)
        normal /= max(float(np.linalg.norm(normal)), 1e-20)
    return sign * distance, normal


def sdf_obstacle(point: object, obstacle: dict) -> tuple[float, np.ndarray]:
    """Return the signed distance and outward normal of an obstacle.

    An obstacle is either a box (``center``, ``half``, optional ``yaw``) or,
    with ``shape == "footprint_prism"``, the union of the XY polygons in
    ``footprints`` (relative to ``center``) extruded over +/- ``half[2]`` in Z.
    The prism form represents objects that depart from a box or ellipsoid, such
    as elongated produce or puzzle pieces (Paper Supp. 6).
    """
    if obstacle.get("shape") != "footprint_prism":
        return sdf_box(point, obstacle["center"], obstacle["half"], obstacle.get("yaw", 0.0))
    local = rotate_xy(np.asarray(point, float) - np.asarray(obstacle["center"], float), -obstacle.get("yaw", 0.0))
    distances = [sdf_polygon(local[:2], poly) for poly in obstacle["footprints"]]
    xy, normal = min(distances, key=lambda item: item[0])
    # Combine the 2D footprint distance with the vertical slab distance, as for a box.
    q = np.array([xy, abs(local[2]) - obstacle["half"][2]])
    outside = np.maximum(q, 0.0)
    length = float(np.linalg.norm(outside))
    gradient = np.zeros(3)
    if length > 1e-12:
        gradient[:2] = normal * outside[0] / length
        gradient[2] = np.sign(local[2]) * outside[1] / length
    elif q[0] >= q[1]:
        gradient[:2] = normal
    else:
        gradient[2] = 1.0 if local[2] >= 0.0 else -1.0
    return float(length + min(float(np.max(q)), 0.0)), rotate_xy(gradient, obstacle.get("yaw", 0.0))


def with_gripper_field(field: dict, mode: str | None = None) -> dict:
    """Return a copy of ``field`` with a stage-conditioned gripper schedule g_k*(p) attached.

    Without an explicit ``mode``, the schedule follows the field's ``phase``:
    ``grasp`` closes near the goal; ``lower``, ``release`` and ``place`` open
    near the goal; ``lift`` and ``transfer`` hold; any other phase stays open.
    The schedule switches smoothly between 3 cm and 1 cm from the goal (see
    :func:`gripper_target`).

    Args:
        field: Stage field dict.
        mode: Optional gripper mode overriding the phase-based choice.
    """
    out = copy.deepcopy(field)
    phase = out.get("phase", "approach")
    if mode is None:
        mode = (
            "near_goal_close"
            if phase == "grasp"
            else "near_goal_open"
            if phase in ("lower", "release", "place")
            else "hold"
            if phase in ("lift", "transfer")
            else "open"
        )
    out.update(
        state_variables=["ee_x", "ee_y", "ee_z", "gripper"],
        gripper={
            "mode": mode,
            "open": -3.0,
            "closed": 0.0,
            "tolerance": 0.3,
            "weight": 1.0,
            "activation_radius_m": 0.03,
            "fully_active_radius_m": 0.01,
        },
    )
    return out


def with_pose_field(field: dict, obj: dict | None = None, box: dict | None = None) -> dict:
    """Return a copy of ``field`` with gripper and orientation terms attached.

    Args:
        field: Stage field dict. When ``obj`` or ``box`` is omitted it must
            provide ``objects`` indexed by ``task``, or ``box``, respectively.
        obj: Object geometry for :func:`compass.orientation.geometry_spec`.
        box: Container geometry for :func:`compass.orientation.geometry_spec`.
    """
    out = with_gripper_field(field)
    out["state_variables"] = ["ee_x", "ee_y", "ee_z", "gripper", "qx", "qy", "qz", "qw"]
    if obj is None:
        obj = out["objects"][out["task"]]
    out["orientation"] = geometry_spec(obj, box or out["box"], out.get("phase", "approach"))
    return out


def gripper_target(field: dict, point: object) -> tuple[float, np.ndarray]:
    """Evaluate the gripper schedule g_k*(p) and its spatial gradient dg_k*/dp.

    In the ``near_goal_*`` modes the target blends from the held value to the
    final (open or closed) value with a smoothstep gate that starts at
    ``activation_radius_m`` from the goal and is complete at
    ``fully_active_radius_m``; the distance to the goal is divided by
    ``field_scale`` before it is compared with these radii.

    Args:
        field: Stage field dict with a ``gripper`` entry.
        point: Gripper-tip position in the field frame, (3,).

    Returns:
        A tuple ``(g_target, gradient)`` with the gradient as a (3,) array.

    Raises:
        ValueError: If the gripper mode is unknown.
    """
    spec = field["gripper"]
    mode = spec["mode"]
    # Unless hold_position is given, the held value is open for a closing schedule (approach to a
    # grasp) and closed otherwise (an object is being carried).
    held = spec.get("hold_position", spec["open"] if mode == "near_goal_close" else spec["closed"])
    if mode in ("open", "hold"):
        return float(spec["open"] if mode == "open" else held), np.zeros(3)
    if mode not in ("near_goal_open", "near_goal_close"):
        raise ValueError("Unknown gripper field mode: " + mode)
    delta = np.asarray(point, float) - np.asarray(field["goal"], float)
    length = float(np.linalg.norm(delta))
    scale = float(spec.get("field_scale", 1.0))
    outer, inner = float(spec["activation_radius_m"]), float(spec["fully_active_radius_m"])
    t = float(np.clip((outer - length / scale) / (outer - inner), 0.0, 1.0))
    gate = t * t * (3.0 - 2.0 * t)
    final = float(spec["open"] if mode == "near_goal_open" else spec["closed"])
    derivative = (
        -6.0 * t * (1.0 - t) / (outer - inner) / scale * delta / length
        if length > 1e-12
        else np.zeros(3)
    )
    return float(held + (final - held) * gate), (final - held) * derivative


def pose_terms(
    field: dict,
    point: object,
    gripper: float | None = None,
    orientation: object = None,
) -> dict:
    """Evaluate the orientation term psi(R, R_k*) and the gripper term on (g - g_k*(p))^2.

    Both terms are normalized quadratics (Paper Supp. 6). The gripper term is
    ``0.5 * w / tol^2 * (g - g_k*(p))^2``. The orientation term has two modes:
    ``pose`` penalizes the geodesic angle theta to ``goal_quat_xyzw`` as
    ``0.5 * w / tol^2 * theta^2``; ``axis`` penalizes only the angle between the
    rotated ``axis_local`` and ``target_axis`` as ``w / tol^2 * (1 - cos)``,
    leaving twist about that axis free.

    Args:
        field: Stage field dict, optionally with ``gripper`` and ``orientation``.
        point: Gripper-tip position in the field frame, (3,).
        gripper: Gripper opening g, or None to skip the gripper term.
        orientation: Orientation R as an xyzw quaternion, or None to skip the
            orientation term.

    Returns:
        A dict with the combined ``value``, the per-term values, the gripper
        target and gradient, the rotation error in radians, the rotation
        gradient (a field-frame rotation vector), and the position ``gradient``
        contributed by the position-dependent gripper schedule.

    Raises:
        ValueError: If the gripper is not finite, or the orientation
            specification is invalid.
    """
    p = np.asarray(point, dtype=float)
    gradient = np.zeros(3)

    grip_value, grip_gradient, grip_goal = 0.0, 0.0, None
    if field.get("gripper") and gripper is not None:
        if not np.isfinite(gripper):
            raise ValueError("Expected finite gripper position")
        spec = field["gripper"]
        grip_goal, goal_gradient = gripper_target(field, p)
        gain = float(spec["weight"]) / float(spec["tolerance"]) ** 2
        grip_gradient = gain * (float(gripper) - grip_goal)
        grip_value = 0.5 * gain * (float(gripper) - grip_goal) ** 2
        # The schedule g_k*(p) depends on position, so the gripper term also pulls on p.
        gradient -= grip_gradient * goal_gradient

    rotation_value, rotation_error = 0.0, None
    rotation_gradient = np.zeros(3)
    if field.get("orientation") and orientation is not None:
        spec = field["orientation"]
        rot = Rotation.from_quat(unit_quaternion(orientation))
        weight, tol = float(spec["weight"]), float(spec["tolerance_rad"])
        if not np.isfinite(weight) or weight < 0.0 or not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("Orientation weight must be nonnegative and tolerance positive")
        gain = weight / (tol * tol)
        if spec.get("mode") == "axis":
            axis = np.asarray(spec["axis_local"], dtype=float)
            target = np.asarray(spec["target_axis"], dtype=float)
            if any(v.shape != (3,) or not np.isfinite(v).all() or abs(np.linalg.norm(v) - 1.0) > 1e-6 for v in (axis, target)):
                raise ValueError("Orientation axes must be finite unit vectors")
            actual = rot.apply(axis)
            cosine = float(np.clip(actual @ target, -1.0, 1.0))
            rotation_error = float(np.arccos(cosine))
            rotation_value = gain * (1.0 - cosine)
            rotation_gradient = gain * np.cross(target, actual)
        else:
            if spec.get("goal_quat_xyzw") is None:
                raise ValueError("Orientation goal requires goal_quat_xyzw")
            target = Rotation.from_quat(unit_quaternion(spec["goal_quat_xyzw"]))
            error = (rot * target.inv()).as_rotvec()
            rotation_error = float(np.linalg.norm(error))
            rotation_value = 0.5 * gain * rotation_error ** 2
            rotation_gradient = gain * error

    return {
        "value": float(grip_value + rotation_value),
        "gripper_value": float(grip_value),
        "gripper_target": grip_goal,
        "gripper_gradient": float(grip_gradient),
        "rotation_value": float(rotation_value),
        "rotation_error_rad": rotation_error,
        "rotation_gradient": rotation_gradient.tolist(),
        "gradient": gradient.tolist(),
    }


def evaluate(
    field: dict,
    point: object,
    gripper: float | None = None,
    orientation: object = None,
) -> dict:
    """Evaluate the stage potential V_z(a), the non-target potential Phi_z(a), and their gradients.

    Args:
        field: Stage field dict with at least ``goal`` and ``tolerance``.
        point: Gripper-tip position (3,), position and gripper (4,), or the
            full state ``[x, y, z, gripper, qx, qy, qz, qw]`` (8,), in the field frame.
        gripper: Gripper opening, if not included in ``point``.
        orientation: Orientation as an xyzw quaternion, if not included in ``point``.

    Returns:
        A dict with the total ``value`` V_z, its ``attraction`` (target),
        ``barrier`` (clearance and bumps) and pose components,
        ``non_target_barrier`` Phi_z (bumps and non-target obstacles), the
        position ``gradient``, the ``state_gradient`` over position, gripper
        and (when present) rotation, and the ``goal_distance`` in metres.

    Raises:
        ValueError: If the goal is missing, the action has an unsupported
            shape, or the gripper or orientation is supplied twice.
    """
    if field.get("goal") is None:
        raise ValueError("Field requires a valid stage goal p_k*")
    p = np.asarray(point, dtype=float)
    if p.shape == (8,):
        if orientation is not None:
            raise ValueError("Supply orientation once")
        p, orientation = p[:4], p[4:]
    if p.shape == (4,):
        if gripper is not None:
            raise ValueError("Supply gripper once")
        p, gripper = p[:3], float(p[3])
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected a 3D, 4D, or 8D finite action vector")

    # Target term: 0.5 * ||Sigma_k^-1 (p - p_k*)||^2.
    goal = np.asarray(field["goal"], dtype=float)
    delta = p - goal
    scale = np.asarray(field["tolerance"], dtype=float)
    attraction = 0.5 * float(np.sum((delta / scale) ** 2))
    gradient = delta / (scale ** 2)

    default_clearance = float(field.get("clearance", 0.012))
    default_weight = float(field.get("barrier_weight", 2.0))
    barrier, non_target_barrier = 0.0, 0.0

    # Clearance term: the table is a horizontal plane, every obstacle a signed distance field.
    distances: list[tuple[float, np.ndarray, dict]] = []
    if field.get("table_z") is not None:
        distances.append((float(p[2] - field["table_z"]), np.array([0.0, 0.0, 1.0]), {}))
    distances.extend((*sdf_obstacle(p, obs), obs) for obs in field.get("obstacles", []))

    for distance, normal, obstacle in distances:
        margin = float(obstacle.get("clearance", default_clearance))
        weight = float(obstacle.get("barrier_weight", default_weight))
        # 0.5 * w_j * ((r_j - d_j) / r_j)^2, active only within the margin.
        violation = max(0.0, (margin - distance) / margin)
        term = 0.5 * weight * violation ** 2
        barrier += term
        # Obstacles flagged as non-target (for example footprint prisms of distractors) also count toward Phi_z.
        if obstacle.get("non_target"):
            non_target_barrier += term
        gradient -= weight * violation / margin * normal

    # Non-target bumps phi_i(p) = w_i * beta_i(u_i) with u_i = ||Lambda_i^-1 (p - c_i)|| (Eq. 5).
    for peak in field.get("repulsors", []):
        offset = p - np.asarray(peak["center"], dtype=float)
        radius = np.asarray(peak["radius"], dtype=float)
        u = float(np.linalg.norm(offset / radius))
        kappa = float(peak["support"]) if "support" in peak else support_radius(goal, peak["center"], radius)
        if u < kappa:
            w = float(peak["weight"])
            if u <= 1.0:
                val = w * (1.0 - 0.1 * u * u)
                gradient -= 0.2 * w * offset / (radius ** 2)
            else:
                h, (a, b, c, d, e, f) = peak_coefficients(kappa)
                t = (u - 1.0) / h
                # Horner evaluation of q(t) and dq/du.
                val = w * (a + t * (b + t * (c + t * (d + t * (e + t * f)))))
                deriv = w * (b + t * (2 * c + t * (3 * d + t * (4 * e + t * 5 * f)))) / h
                gradient += deriv * offset / (u * (radius ** 2))
            barrier += val
            non_target_barrier += val

    pose = pose_terms(field, p, gripper, orientation)
    gradient += np.asarray(pose["gradient"], dtype=float)
    state_gradient = [*gradient.tolist(), pose["gripper_gradient"]]
    if orientation is not None and field.get("orientation"):
        state_gradient += pose["rotation_gradient"]

    return {
        **pose,
        "value": float(attraction + barrier + pose["value"]),
        "attraction": float(attraction),
        "position_value": float(attraction + barrier),
        "barrier": float(barrier),
        "non_target_barrier": float(non_target_barrier),
        "gradient": gradient.tolist(),
        "state_gradient": state_gradient,
        "goal_distance": float(np.linalg.norm(delta)),
    }
