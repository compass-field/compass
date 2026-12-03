"""Field-guided execution of one action chunk: chunk test, bounded correction, detours, and W_k (Paper Alg. 1).

For each arm and each proposed chunk, :func:`decide` follows Algorithm 1:

1. If the stage field has no active term for the arm, the chunk is executed.
2. If the measured state is inside the policy workspace W_k, the policy keeps
   every degree of freedom; small exits from W_k are repaired by a bounded
   position shift and larger ones request a new policy query.
3. Otherwise the chunk test (Eq. 3) keeps the chunk if the potential does not
   rise by more than tau and the interpolated path stays out of non-target
   bumps.
4. A rejected chunk is replaced by H actions of bounded descent correction
   (Eq. 4), routed through a temporary detour goal when a bump blocks the
   straight line to the stage goal or descent stalls.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from compass.geometry import FrameTransform, geodesic_angle, integrate_so3, slerp_quat, unit_quaternion
from compass.potential import evaluate, support_radius


@dataclass(frozen=True)
class ArbitrationConfig:
    """Run-time execution settings (Paper Table 4).

    Correction budgets and tau are task-level settings; the line-search and
    path-discretization constants are fixed across tasks.

    Attributes:
        horizon: Chunk horizon H in frames.
        potential_tolerance: Tolerance tau on the potential increase in Eq. 3.
        bump_epsilon: Threshold epsilon below which a bump counts as inactive.
        translation_budget_m: Cumulative translation budget per correction, in metres.
        rotation_budget_rad: Cumulative rotation budget per correction, in radians.
        max_rotation_step_rad: Rotation limit per corrected frame, in radians.
        gripper_budget: Cumulative gripper change budget per correction.
        max_gripper_step: Gripper change limit per corrected frame.
        line_search_steps: Maximum number of backtracking halvings per step.
        path_pos_step_m: Path discretization step for position, in metres.
        path_rot_step_rad: Path discretization step for rotation, in radians.
        path_gripper_step: Path discretization step for the gripper.
        max_workspace_repair_m: Largest exit from W_k repaired by a position
            shift; larger exits request a new policy query.
    """

    horizon: int = 30
    potential_tolerance: float = 0.02
    bump_epsilon: float = 0.05
    translation_budget_m: float = 0.10
    rotation_budget_rad: float = float(np.deg2rad(15.0))
    max_rotation_step_rad: float = float(np.deg2rad(1.0))
    gripper_budget: float = 1.0
    max_gripper_step: float = 0.10
    line_search_steps: int = 24
    path_pos_step_m: float = 0.002
    path_rot_step_rad: float = float(np.deg2rad(2.0))
    path_gripper_step: float = 0.05
    max_workspace_repair_m: float = 0.02


@dataclass
class ArmState:
    """Measured or commanded arm state a = (p, R, g) in field coordinates.

    Attributes:
        position: Gripper-tip position p in metres, (3,).
        quaternion: Orientation R as a unit xyzw quaternion, (4,).
        gripper: Gripper opening g; the default -3.0 is fully open in the
            reference fields.
    """

    position: np.ndarray
    quaternion: np.ndarray
    gripper: float = -3.0

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(3)
        if not np.isfinite(self.position).all():
            raise ValueError("ArmState position must be finite")
        self.quaternion = unit_quaternion(self.quaternion)
        self.gripper = float(self.gripper)
        if not np.isfinite(self.gripper):
            raise ValueError("ArmState gripper must be finite")

    def as_vector(self) -> np.ndarray:
        """Return the 8D vector ``[x, y, z, gripper, qx, qy, qz, qw]``."""
        return np.r_[self.position, self.gripper, self.quaternion]


@dataclass
class ActionChunk:
    """Chunk A_t of H absolute actions (a_{t+1}, ..., a_{t+H}).

    Attributes:
        positions: Gripper-tip positions in metres, (H, 3).
        quaternions: Orientations as xyzw quaternions, (H, 4).
        grippers: Gripper openings, (H,).
    """

    positions: np.ndarray
    quaternions: np.ndarray
    grippers: np.ndarray

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        self.quaternions = np.asarray(self.quaternions, dtype=float)
        self.grippers = np.asarray(self.grippers, dtype=float).reshape(-1)
        h = len(self.positions)
        if h == 0 or self.positions.shape != (h, 3) or self.quaternions.shape != (h, 4) or len(self.grippers) != h:
            raise ValueError("ActionChunk shapes must match (H, 3), (H, 4), (H,)")

    def __len__(self) -> int:
        return len(self.positions)

    def state(self, index: int) -> ArmState:
        """Return action ``index`` of the chunk as an :class:`ArmState`."""
        return ArmState(self.positions[index], self.quaternions[index], float(self.grippers[index]))

    @classmethod
    def hold(cls, state: ArmState, horizon: int) -> ActionChunk:
        """Return a stationary chunk that holds ``state`` for ``horizon`` frames."""
        return cls(
            positions=np.repeat(state.position[None, :], horizon, axis=0),
            quaternions=np.repeat(state.quaternion[None, :], horizon, axis=0),
            grippers=np.full(horizon, state.gripper, dtype=float),
        )


def has_active_terms(field: dict | None) -> bool:
    """Return True if the stage field has active terms for this arm (a goal and no ``active: False``)."""
    if not field or field.get("active", True) is False:
        return False
    return field.get("goal") is not None


def workspace_distance(field: dict, position: object) -> tuple[float, np.ndarray]:
    """Return the distance from ``position`` to the policy workspace W_k and the closest point in W_k.

    W_k is a ball (``radius``) or an axis-aligned box (``half_extents``)
    centred on ``workspace.center``, or on the stage goal if no centre is given.

    Returns:
        A tuple ``(violation_m, closest_point)``. The violation is 0 inside
        W_k, and infinite when the field defines no workspace.

    Raises:
        ValueError: If the workspace has neither ``radius`` nor ``half_extents``.
    """
    p = np.asarray(position, dtype=float)
    ws = field.get("workspace")
    if not ws:
        return float("inf"), p
    center = np.asarray(ws.get("center", field["goal"]), dtype=float)
    if "radius" in ws:
        radius = float(ws["radius"])
        delta = p - center
        dist = float(np.linalg.norm(delta))
        if dist <= radius:
            return 0.0, p.copy()
        return dist - radius, center + delta * (radius / dist)
    if "half_extents" in ws:
        half = np.asarray(ws["half_extents"], dtype=float)
        clamped = center + np.clip(p - center, -half, half)
        return float(np.linalg.norm(p - clamped)), clamped
    raise ValueError("Workspace specification requires 'radius' or 'half_extents'")


def in_workspace(field: dict, position: object) -> bool:
    """Return True when ``position`` lies inside the policy workspace W_k."""
    return workspace_distance(field, position)[0] <= 1e-9


def interpolate_chunk(start: ArmState, chunk: ActionChunk, cfg: ArbitrationConfig) -> list[ArmState]:
    """Densely interpolate the path from s_t through every action of A_t.

    Each segment between consecutive actions is split so that no sub-step
    exceeds the path discretization steps of Table 4 in position, rotation, or
    gripper; positions and gripper are interpolated linearly and orientations
    by slerp.

    Returns:
        The interpolated states, starting with ``start`` and ending at the
        last action of the chunk.
    """
    samples: list[ArmState] = [start]
    prev = start
    for i in range(len(chunk)):
        nxt = chunk.state(i)
        # The finest of the three discretizations sets the number of sub-steps.
        n_pos = int(np.ceil(np.linalg.norm(nxt.position - prev.position) / cfg.path_pos_step_m))
        n_rot = int(np.ceil(geodesic_angle(prev.quaternion, nxt.quaternion) / cfg.path_rot_step_rad))
        n_grip = int(np.ceil(abs(nxt.gripper - prev.gripper) / cfg.path_gripper_step))
        steps = max(1, n_pos, n_rot, n_grip)
        for k in range(1, steps + 1):
            t = k / steps
            samples.append(
                ArmState(
                    position=(1.0 - t) * prev.position + t * nxt.position,
                    quaternion=slerp_quat(prev.quaternion, nxt.quaternion, t),
                    gripper=(1.0 - t) * prev.gripper + t * nxt.gripper,
                )
            )
        prev = nxt
    return samples


def _eval_arm(
    field: dict,
    state: ArmState,
    frame: FrameTransform | None = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate the potential for an arm state and return gradients with respect to the end effector.

    With a non-identity ``frame``, the state is first mapped to the gripper tip
    in the field frame and the field gradients are pulled back to the end effector.

    Returns:
        A tuple ``(result, grad_p, grad_r)`` of the :func:`compass.potential.evaluate`
        result and the position and rotation gradients.
    """
    if frame is None or frame.is_identity():
        res = evaluate(field, state.as_vector())
        return res, np.asarray(res["gradient"], dtype=float), np.asarray(res["rotation_gradient"], dtype=float)
    f_vec = frame.to_field_state(state.position, state.quaternion, state.gripper)
    res = evaluate(field, f_vec)
    ee_gp, ee_gr = frame.pullback_gradients(res["gradient"], res["rotation_gradient"], state.quaternion)
    return res, ee_gp, ee_gr


def is_admissible(
    field: dict,
    start: ArmState,
    chunk: ActionChunk,
    cfg: ArbitrationConfig,
    frame: FrameTransform | None = None,
) -> tuple[bool, dict]:
    """Apply the chunk test of Paper Eq. 3 to a proposed chunk A_t.

    The chunk is kept if (i) V_z(a_{t+H}) - V_z(s_t) <= tau, (ii) the
    non-target potential Phi_z along the densely interpolated path never
    exceeds max(epsilon, Phi_z(s_t)), and (iii) if the arm starts inside a bump
    (Phi_z(s_t) > epsilon), the chunk ends with a lower Phi_z. Only the net
    potential change is tested, so the policy is free to choose its
    intermediate path.

    Args:
        field: Stage field dict.
        start: Measured state s_t.
        chunk: Proposed chunk A_t.
        cfg: Run-time settings.
        frame: Optional end-effector-to-field transform.

    Returns:
        A tuple ``(admissible, check)``, where ``check`` holds the potentials
        and the outcome of each condition.
    """
    v_start, _, _ = _eval_arm(field, start, frame)
    v_end, _, _ = _eval_arm(field, chunk.state(-1), frame)
    delta_v = float(v_end["value"] - v_start["value"])
    phi_start = float(v_start["non_target_barrier"])
    phi_end = float(v_end["non_target_barrier"])
    phi_peak = max(float(_eval_arm(field, s, frame)[0]["non_target_barrier"]) for s in interpolate_chunk(start, chunk, cfg))

    ok_progress = delta_v <= cfg.potential_tolerance
    ok_peak = phi_peak <= max(cfg.bump_epsilon, phi_start)
    ok_exit = (phi_end < phi_start) if phi_start > cfg.bump_epsilon else True
    admissible = ok_progress and ok_peak and ok_exit
    return admissible, {
        "v_start": float(v_start["value"]),
        "v_end": float(v_end["value"]),
        "delta_v": delta_v,
        "phi_start": phi_start,
        "phi_end": phi_end,
        "phi_peak": phi_peak,
        "ok_progress": ok_progress,
        "ok_peak": ok_peak,
        "ok_exit": ok_exit,
    }


def segment_non_target_peak(field: dict, p0: np.ndarray, p1: np.ndarray, step_m: float = 0.004) -> float:
    """Return the maximum non-target potential Phi_z sampled every ``step_m`` metres along the segment p0 -> p1."""
    dist = float(np.linalg.norm(p1 - p0))
    n = max(2, int(np.ceil(dist / step_m)) + 1)
    return max(
        float(evaluate(field, (1.0 - t) * p0 + t * p1)["non_target_barrier"])
        for t in np.linspace(0.0, 1.0, n)
    )


def find_detour_goal(
    field: dict,
    start_pos: np.ndarray,
    cfg: ArbitrationConfig,
    allow_when_clear: bool = False,
) -> np.ndarray | None:
    """Select a temporary detour goal outside the support of blocking regions (Paper Sec. 3.4 & Supp. 8).

    Candidates lie just outside each region, above it or to either side of it
    perpendicular to the direction toward the goal. A candidate is valid if it
    is above the table clearance, lies outside every bump, and is reachable
    along a straight segment that never exceeds max(epsilon, Phi_z(start)).
    The valid candidate closest to the stage goal is returned.

    Args:
        field: Stage field dict.
        start_pos: Current gripper-tip position in the field frame, (3,).
        cfg: Run-time settings.
        allow_when_clear: Search even when the straight line to the goal is
            clear of bumps. Used after descent stalls; in this mode every
            obstacle, not only non-target ones, is treated as a blocking region
            and candidates must be clear of the full barrier.

    Returns:
        The detour goal in the field frame, or None if the straight line is
        clear (and ``allow_when_clear`` is False) or no candidate is valid.
    """
    goal = np.asarray(field["goal"], dtype=float)
    phi_start = float(evaluate(field, start_pos)["non_target_barrier"])
    if not allow_when_clear and segment_non_target_peak(field, start_pos, goal) <= cfg.bump_epsilon:
        return None

    direction = goal - start_pos
    xy_dir = direction[:2]
    xy_norm = float(np.linalg.norm(xy_dir))
    perp_xy = np.array([-xy_dir[1], xy_dir[0]]) / xy_norm if xy_norm > 1e-8 else np.array([0.0, 1.0])
    # Keep detour goals 5 mm above the table clearance margin.
    min_z = float(field.get("table_z", 0.0)) + float(field.get("clearance", 0.012)) + 0.005
    # Extra 1.5 cm beyond each region's support so the detour goal itself is clear of it.
    pad = 0.015

    # Blocking regions as (centre, horizontal radius, vertical radius), in metres.
    regions: list[tuple[np.ndarray, float, float]] = []
    for peak in field.get("repulsors", []):
        center = np.asarray(peak["center"], dtype=float)
        radius = np.asarray(peak["radius"], dtype=float)
        kappa = float(peak["support"]) if "support" in peak else support_radius(goal, center, radius)
        regions.append((center, kappa * float(max(radius[0], radius[1])) + pad, kappa * float(radius[2]) + pad))
    for obs in field.get("obstacles", []):
        if obs.get("non_target") or allow_when_clear:
            center = np.asarray(obs["center"], dtype=float)
            half = np.asarray(obs["half"], dtype=float)
            margin = float(obs.get("clearance", field.get("clearance", 0.012)))
            regions.append((center, float(max(half[0], half[1])) + margin + pad, float(half[2]) + margin + pad))

    candidates: list[np.ndarray] = []
    for center, r_xy, r_z in regions:
        candidates.append(center + np.array([0.0, 0.0, r_z]))
        for sign in (1.0, -1.0):
            lat = center[:2] + sign * r_xy * perp_xy
            candidates.append(np.array([lat[0], lat[1], float(start_pos[2])]))
            candidates.append(np.array([lat[0], lat[1], float(center[2] + 0.5 * r_z)]))

    barrier_key = "barrier" if allow_when_clear else "non_target_barrier"
    valid: list[np.ndarray] = []
    for cand in candidates:
        if cand[2] < min_z:
            continue
        if float(evaluate(field, cand)[barrier_key]) > cfg.bump_epsilon:
            continue
        if segment_non_target_peak(field, start_pos, cand) <= max(cfg.bump_epsilon, phi_start):
            valid.append(cand)
    if not valid:
        return None
    return min(valid, key=lambda c: float(np.linalg.norm(c - goal)))


def _active_descent_field(field: dict, goal_override: np.ndarray | None) -> dict:
    """Return a shallow field copy whose goal is replaced by ``goal_override``.

    The support radius of each bump depends on the goal, so supports are frozen
    at the values computed for the original stage goal; a detour goal must not
    shrink or invalidate them.
    """
    if goal_override is None:
        return field
    orig_goal = np.asarray(field["goal"], dtype=float)
    repulsors = []
    for peak in field.get("repulsors", []):
        p = dict(peak)
        if "support" not in p:
            p["support"] = support_radius(orig_goal, p["center"], p["radius"])
        repulsors.append(p)
    return {**field, "goal": goal_override.tolist(), "repulsors": repulsors}


def bounded_gradient_descent(
    field: dict,
    start: ArmState,
    cfg: ArbitrationConfig,
    goal_override: np.ndarray | None = None,
    horizon: int | None = None,
    frame: FrameTransform | None = None,
) -> tuple[ActionChunk, dict]:
    """Generate H actions by bounded gradient descent on V_z with joint backtracking (Paper Eq. 4).

    Each step moves position, orientation (on SO(3)), and gripper against
    their gradients. The three nominal step sizes are halved together until the
    potential decreases, the interpolated step stays below
    max(epsilon, Phi_z) of the current state, and, if the current state is
    inside a bump, the step lowers Phi_z. Per-frame limits and the cumulative
    per-correction budgets of ``cfg`` bound the correction; once no step is
    accepted, the remaining frames hold the last state.

    Args:
        field: Stage field dict.
        start: Measured state s_t.
        cfg: Run-time settings.
        goal_override: Optional detour goal that replaces the stage goal.
        horizon: Number of actions to generate; defaults to ``cfg.horizon``.
        frame: Optional end-effector-to-field transform.

    Returns:
        A tuple ``(chunk, info)``. ``info`` reports the translation, rotation and
        gripper change used, the potential along the chunk, and ``stalled``,
        which is True when descent stops short of the goal.
    """
    active_field = _active_descent_field(field, goal_override)
    h = cfg.horizon if horizon is None else horizon
    scale = np.asarray(active_field["tolerance"], dtype=float)
    # Per-frame translation cap: the budget spread over the horizon, clipped to [2 mm, 15 mm].
    pos_step_cap = min(max(cfg.translation_budget_m / max(h, 1), 0.002), 0.015)

    cur = ArmState(start.position.copy(), start.quaternion.copy(), start.gripper)
    v_start = float(_eval_arm(active_field, cur, frame)[0]["value"])
    rem_pos = float(cfg.translation_budget_m)
    rem_rot = float(cfg.rotation_budget_rad)
    rem_grip = float(cfg.gripper_budget)

    positions, quats, grippers = [], [], []
    values = [v_start]
    stalled = False

    for _ in range(h):
        res, grad_p, grad_r = _eval_arm(active_field, cur, frame)
        grad_g = float(res["gripper_gradient"])

        # Position step preconditioned by Sigma_k^2, so the target term alone yields a step straight
        # toward the goal; with a frame transform the tolerance is mapped to the end-effector frame.
        inv_scale2 =scale ** 2 if frame is None else ((frame.rotation.T @ scale) / frame.scale) ** 2
        dp_raw = inv_scale2 * grad_p
        dp_norm = float(np.linalg.norm(dp_raw))
        dp_limit = min(rem_pos, pos_step_cap)
        dp_nom = dp_raw * (dp_limit / dp_norm) if dp_norm > dp_limit > 0.0 else (dp_raw if dp_limit > 0.0 else np.zeros(3))

        # Rotation and gripper steps divide the gradient by the term's gain (weight / tolerance^2),
        # so the nominal step is roughly the remaining angular or opening error, clipped to the
        # per-frame limits.
        # Without an orientation term, a tip offset still couples rotation to the tip position.
        dr_norm = float(np.linalg.norm(grad_r))
        rot_limit = min(rem_rot, cfg.max_rotation_step_rad)
        if dr_norm > 1e-12 and rot_limit > 0.0 and (active_field.get("orientation") or (frame and not frame.is_identity())):
            spec = active_field.get("orientation")
            rot_gain = float(spec["weight"]) / max(float(spec["tolerance_rad"]) ** 2, 1e-12) if spec else max(float(np.linalg.norm(grad_p)) * 0.1, 1.0)
            dr_raw = grad_r / max(rot_gain, 1e-12)
            dr_raw_norm = float(np.linalg.norm(dr_raw))
            dr_nom = dr_raw * min(1.0, rot_limit / dr_raw_norm) if dr_raw_norm > 1e-12 else np.zeros(3)
        else:
            dr_nom = np.zeros(3)

        grip_limit = min(rem_grip, cfg.max_gripper_step)
        if abs(grad_g) > 1e-12 and grip_limit > 0.0 and active_field.get("gripper"):
            spec = active_field["gripper"]
            grip_gain = float(spec["weight"]) / max(float(spec["tolerance"]) ** 2, 1e-12)
            dg_raw = grad_g / max(grip_gain, 1e-12)
            dg_nom = float(np.clip(dg_raw, -grip_limit, grip_limit))
        else:
            dg_nom = 0.0

        phi_cur = float(res["non_target_barrier"])
        v_cur = float(res["value"])
        accepted: tuple[ArmState, float, float, float, float] | None = None

        # Joint backtracking line search over (eta_p, eta_R, eta_g).
        for ls in range(cfg.line_search_steps):
            alpha = 0.5 ** ls
            dp, dr, dg = alpha * dp_nom, alpha * dr_nom, alpha * dg_nom
            cand_p = cur.position - dp
            cand_q = integrate_so3(cur.quaternion, -dr) if np.linalg.norm(dr) > 0.0 else cur.quaternion.copy()
            cand_g = cur.gripper - dg
            if np.linalg.norm(dp) < 1e-9 and np.linalg.norm(dr) < 1e-9 and abs(dg) < 1e-9:
                continue
            cand = ArmState(cand_p, cand_q, cand_g)
            cand_res, _, _ = _eval_arm(active_field, cand, frame)
            v_cand = float(cand_res["value"])
            if v_cand >= v_cur - 1e-12:
                continue
            # The step must not enter a non-target region anywhere along its interpolated path.
            seg_ok = True
            for t in np.linspace(0.0, 1.0, max(2, int(np.ceil(np.linalg.norm(dp) / cfg.path_pos_step_m)) + 1))[1:]:
                mid = ArmState((1.0 - t) * cur.position + t * cand_p, slerp_quat(cur.quaternion, cand_q, t), (1.0 - t) * cur.gripper + t * cand_g)
                if float(_eval_arm(active_field, mid, frame)[0]["non_target_barrier"]) > max(cfg.bump_epsilon, phi_cur):
                    seg_ok = False
                    break
            if not seg_ok:
                continue
            # Inside a bump, a step is accepted only if it moves out of it.
            if phi_cur > cfg.bump_epsilon and float(cand_res["non_target_barrier"]) >= phi_cur:
                continue
            accepted = (cand, v_cand, float(np.linalg.norm(dp)), float(np.linalg.norm(dr)), abs(dg))
            break

        if accepted is None:
            # No admissible step: a stall unless the arm is already within 1 mm of the active goal.
            stalled = float(res["goal_distance"]) > 1e-3
            break

        cur, v_next, used_p, used_r, used_g = accepted
        rem_pos = max(0.0, rem_pos - used_p)
        rem_rot = max(0.0, rem_rot - used_r)
        rem_grip = max(0.0, rem_grip - used_g)
        positions.append(cur.position.copy())
        quats.append(cur.quaternion.copy())
        grippers.append(cur.gripper)
        values.append(v_next)

    # Pad the chunk to H frames by holding the last accepted state.
    while len(positions) < h:
        positions.append(cur.position.copy())
        quats.append(cur.quaternion.copy())
        grippers.append(cur.gripper)
        values.append(values[-1])

    distance_m = cfg.translation_budget_m - rem_pos
    rotation_rad = cfg.rotation_budget_rad - rem_rot
    end_goal_distance = float(_eval_arm(active_field, cur, frame)[0]["goal_distance"])
    # Without a detour goal, also a stall: still more than 2 cm from the stage goal after a
    # correction that barely translated (under min(5 mm, 10% of the budget)) and did not rotate.
    if (
        goal_override is None
        and end_goal_distance > 0.02
        and distance_m < min(0.005, 0.1 * cfg.translation_budget_m)
        and rotation_rad < 1e-3
    ):
        stalled = True

    chunk = ActionChunk(np.array(positions), np.array(quats), np.array(grippers))
    return chunk, {
        "distance_m": distance_m,
        "rotation_rad": rotation_rad,
        "gripper_delta": cfg.gripper_budget - rem_grip,
        "v_active_start": v_start,
        "v_active_end": values[-1],
        "selected_values": values,
        "stalled": stalled,
    }


def repair_workspace_chunk(
    field: dict,
    chunk: ActionChunk,
    cfg: ArbitrationConfig,
    frame: FrameTransform | None = None,
) -> tuple[ActionChunk | None, dict]:
    """Repair small exits of a chunk from W_k by a position shift, or request a new policy query.

    Frames whose gripper tip leaves W_k are projected back onto its boundary.
    Orientation and gripper are left unchanged, so the policy keeps control of
    them inside W_k.

    Returns:
        A tuple ``(chunk, info)``. The chunk is unchanged when no frame leaves
        W_k, repaired when the largest exit is at most
        ``cfg.max_workspace_repair_m``, and None (with
        ``info["replan_required"]`` set) otherwise.
    """
    repaired_pos = chunk.positions.copy()
    max_violation = 0.0
    repaired_frames = 0
    for i in range(len(chunk)):
        tip_pos = chunk.positions[i] if frame is None else frame.to_field_position(chunk.positions[i], chunk.quaternions[i])
        violation, projected = workspace_distance(field, tip_pos)
        if violation > 1e-9:
            max_violation = max(max_violation, violation)
            repaired_pos[i] = projected if frame is None else chunk.positions[i] + frame.field_shift_to_ee_shift(projected - tip_pos)
            repaired_frames += 1

    if repaired_frames == 0:
        return chunk, {"repaired_frames": 0, "max_violation_m": 0.0, "replan_required": False}
    if max_violation <= cfg.max_workspace_repair_m + 1e-9:
        repaired = ActionChunk(repaired_pos, chunk.quaternions.copy(), chunk.grippers.copy())
        return repaired, {
            "repaired_frames": repaired_frames,
            "max_violation_m": float(max_violation),
            "replan_required": False,
        }
    return None, {"repaired_frames": 0, "max_violation_m": float(max_violation), "replan_required": True}


def decide(
    field: dict | None,
    state: ArmState,
    chunk: ActionChunk,
    cfg: ArbitrationConfig | None = None,
    frame: FrameTransform | None = None,
) -> tuple[ActionChunk | None, dict]:
    """Select the chunk to execute for one arm (Paper Algorithm 1, lines 2-10).

    Args:
        field: Stage field for this arm, or None.
        state: Measured state s_t.
        chunk: Chunk A_t proposed by the policy.
        cfg: Run-time settings; defaults to :class:`ArbitrationConfig`.
        frame: Optional end-effector-to-field transform.

    Returns:
        A tuple ``(selected, report)``. ``selected`` is the chunk to execute,
        or None when a new policy query is required. ``report["mode"]`` is
        ``policy`` (chunk kept), ``workspace_repair``, ``replan``, or ``field``
        (correction), with the ``reason`` and diagnostic details.
    """
    cfg = cfg or ArbitrationConfig()
    # Line 2: no active term for this arm.
    if not has_active_terms(field):
        return chunk, {"mode": "policy", "reason": "no_active_terms", "triggered": False}

    assert field is not None
    tip_pos = state.position if frame is None else frame.to_field_position(state.position, state.quaternion)
    # Line 4: inside W_k the policy keeps every degree of freedom; only exits from W_k are handled.
    if in_workspace(field, tip_pos):
        repaired, ws_info = repair_workspace_chunk(field, chunk, cfg, frame=frame)
        if ws_info["replan_required"]:
            return None, {"mode": "replan", "reason": "workspace_excursion", "triggered": True, "workspace": ws_info}
        if ws_info["repaired_frames"] == 0:
            return chunk, {"mode": "policy", "reason": "inside_workspace", "triggered": False, "workspace": ws_info}
        return repaired, {"mode": "workspace_repair", "reason": "small_workspace_exit", "triggered": True, "workspace": ws_info}

    # Line 6: chunk test (Eq. 3).
    admissible, check = is_admissible(field, state, chunk, cfg, frame=frame)
    if admissible:
        return chunk, {"mode": "policy", "reason": "admissible", "triggered": False, "check": check}

    # Line 9: bounded correction (Eq. 4), through a detour goal when a bump blocks the straight line.
    detour = find_detour_goal(field, tip_pos, cfg)
    corrected, descent = bounded_gradient_descent(field, state, cfg, goal_override=detour, horizon=len(chunk), frame=frame)
    # If direct descent stalls in a local minimum, search for a detour around any blocking obstacle.
    if detour is None and descent["stalled"]:
        stall_detour = find_detour_goal(field, tip_pos, cfg, allow_when_clear=True)
        if stall_detour is not None:
            detour = stall_detour
            corrected, descent = bounded_gradient_descent(field, state, cfg, goal_override=detour, horizon=len(chunk), frame=frame)
    v_end = float(_eval_arm(field, corrected.state(-1), frame)[0]["value"])
    return corrected, {
        "mode": "field",
        "reason": "detour_correction" if detour is not None else "field_correction",
        "triggered": True,
        "detour_goal": None if detour is None else detour.tolist(),
        "v_current": check["v_start"],
        "v_selected_end": v_end,
        "check": check,
        "descent": descent,
    }


def decide_bimanual(
    fields: dict[str, dict | None],
    states: dict[str, ArmState],
    chunks: dict[str, ActionChunk],
    cfg: ArbitrationConfig | None = None,
    frames: dict[str, FrameTransform] | None = None,
) -> tuple[dict[str, ActionChunk | None], dict[str, dict]]:
    """Apply :func:`decide` to the left and right arms independently, each against its own stage field.

    The two potentials are not summed: coordination between the arms stays
    with the policy. Arms without both a state and a proposed chunk are skipped.

    Returns:
        Per-arm selected chunks and reports, keyed by ``"left"`` and ``"right"``.
    """
    selected: dict[str, ActionChunk | None] = {}
    reports: dict[str, dict] = {}
    for side in ("left", "right"):
        if side in states and side in chunks:
            side_frame = None if frames is None else frames.get(side)
            selected[side], reports[side] = decide(fields.get(side), states[side], chunks[side], cfg=cfg, frame=side_frame)
    return selected, reports
