"""Closed-loop COMPASS execution connecting a compiled task field, a policy, and a robot (Alg. 1).

:class:`CompassRunner` repeats Algorithm 1: query the frozen policy with the
stage prompt l_k, select or correct each arm's chunk against the stage field,
execute it, and update the field state z = (k, m) from the transition
predicates E_k. The robot, policy, and visual checker are accessed through
small protocols, and offline mock implementations allow the loop to run
without hardware or a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from compass.arbitration import (
    ActionChunk,
    ArbitrationConfig,
    ArmState,
    decide_bimanual,
    has_active_terms,
    in_workspace,
)
from compass.geometry import FrameTransform, slerp_quat
from compass.ledger import TaskLedger
from compass.transitions import StageMachine, StageObservation, StageSpec, build_predicate


class PolicyClient(Protocol):
    """Interface of the frozen visuomotor policy."""

    def predict(
        self,
        states: dict[str, ArmState],
        prompt: str,
        obs: dict | None = None,
    ) -> dict[str, ActionChunk]:
        """Return an absolute action chunk per arm for the measured states, stage prompt, and observation."""
        ...


class RobotEnv(Protocol):
    """Interface of a bimanual robot or an offline environment."""

    def observe(self) -> tuple[dict[str, ArmState], dict]:
        """Return the measured arm states and the current observation."""
        ...

    def execute(self, chunks: dict[str, ActionChunk]) -> tuple[dict[str, ArmState], dict]:
        """Execute one chunk per arm and return the post-chunk states and observation."""
        ...


class VisualChecker(Protocol):
    """Interface of the lightweight image check used by appearance predicates."""

    def score(self, stage_name: str, obs: dict) -> float | None:
        """Return a match score for the stage's appearance check, or None if unavailable."""
        ...


class OfflineMockVisualChecker:
    """Synthetic visual checker that returns a constant score; for offline runs only."""

    def __init__(self, score_value: float = 0.9) -> None:
        self.score_value = float(score_value)

    def score(self, stage_name: str, obs: dict) -> float | None:
        del stage_name, obs
        return self.score_value


class OfflineMockEnv:
    """In-memory bimanual environment for closed-loop runs without hardware.

    Each executed chunk moves the arm exactly to the chunk's last action; both
    arms start open with identity orientation at the given positions (metres).
    """

    def __init__(
        self,
        left_start: tuple[float, float, float] = (-0.15, 0.0, 0.22),
        right_start: tuple[float, float, float] = (0.0, 0.0, 0.22),
    ) -> None:
        self.states = {
            "left": ArmState(left_start, [0.0, 0.0, 0.0, 1.0], -3.0),
            "right": ArmState(right_start, [0.0, 0.0, 0.0, 1.0], -3.0),
        }
        self._obs: dict = {}

    def observe(self) -> tuple[dict[str, ArmState], dict]:
        return dict(self.states), dict(self._obs)

    def execute(self, chunks: dict[str, ActionChunk]) -> tuple[dict[str, ArmState], dict]:
        for side, chunk in chunks.items():
            if side in self.states and len(chunk) > 0:
                self.states[side] = chunk.state(-1)
        return self.observe()


class OfflineMockPolicy:
    """Synthetic policy that drifts before contact and completes contact inside W_k.

    It reads the stage spec and field from the ``obs`` dict passed by
    :class:`CompassRunner`. Outside W_k it moves toward the stage goal in steps
    of at most 12 cm per chunk; with ``inject_drift``, the first chunk of a
    field-guided stage that starts outside W_k instead moves 8 cm away from the
    goal, so that the chunk test and the bounded correction are exercised. Inside W_k, or in stages
    without active field terms, it closes and lifts for grasp stages, opens at
    the placement region for release stages, and holds otherwise. The inactive
    arm always holds.
    """

    def __init__(self, horizon: int = 30, inject_drift: bool = True) -> None:
        self.horizon = int(horizon)
        self.inject_drift = inject_drift

    @staticmethod
    def _linear_chunk(
        start: ArmState,
        end_pos: np.ndarray,
        end_quat: np.ndarray | None,
        end_gripper: float,
        horizon: int,
    ) -> ActionChunk:
        """Return a chunk that moves linearly (slerp for orientation) from ``start`` to the end state."""
        tgt_q = start.quaternion if end_quat is None else end_quat
        alphas = np.linspace(1.0 / horizon, 1.0, horizon)
        pos = start.position[None, :] + alphas[:, None] * (end_pos[None, :] - start.position[None, :])
        quats = np.array([slerp_quat(start.quaternion, tgt_q, float(a)) for a in alphas])
        grips = start.gripper + alphas * (float(end_gripper) - start.gripper)
        return ActionChunk(pos, quats, grips)

    def predict(self, states: dict[str, ArmState], prompt: str, obs: dict | None = None) -> dict[str, ActionChunk]:
        del prompt
        meta = obs or {}
        active_arm = meta.get("arm", "right")
        spec: StageSpec | None = meta.get("stage_spec")
        active_field: dict | None = meta.get("active_field")
        step_in_stage = int(meta.get("step_in_stage", 0))
        chunks: dict[str, ActionChunk] = {}

        for side, state in states.items():
            if side != active_arm or spec is None:
                chunks[side] = ActionChunk.hold(state, self.horizon)
                continue

            pred = spec.predicate_spec if isinstance(spec.predicate_spec, dict) else {}
            kind = pred.get("type")

            if has_active_terms(active_field):
                assert active_field is not None
                goal = np.asarray(active_field["goal"], dtype=float)
                ori = active_field.get("orientation") or {}
                tgt_q = np.asarray(ori["goal_quat_xyzw"], dtype=float) if "goal_quat_xyzw" in ori else None

                if not in_workspace(active_field, state.position):
                    if self.inject_drift and step_in_stage == 0:
                        # Propose a chunk that drifts away from the target, so the chunk test (Eq. 3)
                        # rejects it and the bounded correction (Eq. 4) takes over.
                        away = state.position - goal
                        away_norm = float(np.linalg.norm(away))
                        away_dir = np.array([-1.0, 0.0, 0.0]) if away_norm < 1e-6 else (away / away_norm)
                        drift_end = state.position + away_dir * 0.08
                        chunks[side] = self._linear_chunk(state, drift_end, state.quaternion, state.gripper, self.horizon)
                    else:
                        step_vec = goal - state.position
                        dist = float(np.linalg.norm(step_vec))
                        end_pos = goal if dist <= 0.12 else state.position + step_vec * (0.12 / dist)
                        chunks[side] = self._linear_chunk(state, end_pos, tgt_q, state.gripper, self.horizon)
                    continue

            # Inside W_k, or in a stage without active field terms: complete the contact-rich part.
            if kind == "grasp_contact":
                lift_z = float(pred.get("min_lift_z", state.position[2] + 0.04))
                target_pos = np.array([state.position[0], state.position[1], max(state.position[2], lift_z)])
                chunks[side] = self._linear_chunk(state, target_pos, None, -0.25, self.horizon)
            elif kind == "release_in_region":
                reg = np.asarray(pred["region_center"], dtype=float)
                if has_active_terms(active_field) and active_field is not None and not in_workspace(active_field, reg):
                    reg = np.asarray(active_field["goal"], dtype=float)
                chunks[side] = self._linear_chunk(state, reg, None, -2.8, self.horizon)
            else:
                chunks[side] = ActionChunk.hold(state, self.horizon)
        return chunks


@dataclass
class RunReport:
    """Summary of a closed-loop run returned by :meth:`CompassRunner.run`.

    Attributes:
        task: Task name.
        completed: Whether every stage passed.
        paused: Whether execution paused on an exhausted retry budget.
        total_steps: Number of executed chunks.
        mode_counts: Number of chunks per arbitration mode, plus re-queries under ``replan``.
        detour_count: Number of corrections that used a detour goal.
        stage_transitions: Stage advances, completions, recoveries, and pauses.
        final_counts: Completed instances per category in the ledger.
        trace: Per-chunk record of stage, arm, mode, reason, detour goal, and transition.
    """

    task: str
    completed: bool
    paused: bool
    total_steps: int
    mode_counts: dict[str, int]
    detour_count: int
    stage_transitions: list[dict]
    final_counts: dict[str, int]
    trace: list[dict] = field(default_factory=list)


class CompassRunner:
    """Closed-loop COMPASS runtime for one compiled task field.

    Args:
        task: Task name used in reports.
        stage_machine: Stage machine holding the stages and the stage ledger.
        env: Robot or offline environment.
        policy: Frozen visuomotor policy.
        cfg: Run-time settings; defaults to :class:`ArbitrationConfig`.
        instance_regions: Bump parameters per ledger instance; instances in
            N_z are added to the active stage field as non-target bumps.
        frames: Optional end-effector-to-field transform per arm.
        visual_checker: Optional image check for appearance predicates; without
            it, appearance predicates stay UNKNOWN.
    """

    def __init__(
        self,
        task: str,
        stage_machine: StageMachine,
        env: RobotEnv,
        policy: PolicyClient,
        cfg: ArbitrationConfig | None = None,
        instance_regions: dict[str, dict] | None = None,
        frames: dict[str, FrameTransform] | None = None,
        visual_checker: VisualChecker | None = None,
    ) -> None:
        self.task = task
        self.stage_machine = stage_machine
        self.env = env
        self.policy = policy
        self.cfg = cfg or ArbitrationConfig()
        self.instance_regions = dict(instance_regions or {})
        self.frames = frames
        self.visual_checker = visual_checker

    @classmethod
    def from_field_spec(
        cls,
        spec: dict,
        env: RobotEnv,
        policy: PolicyClient,
        cfg: ArbitrationConfig | None = None,
        visual_checker: VisualChecker | None = None,
        frames: dict[str, FrameTransform] | None = None,
    ) -> CompassRunner:
        """Build a runner from a compiled task-field spec (the JSON produced from a task skill).

        Run-time settings come from the spec's ``runtime`` block unless ``cfg``
        is given, and per-arm frame transforms from ``frames`` in the spec unless
        ``frames`` is given. Instances without an explicit category take the
        prefix of their id before the first underscore as the category.
        """
        runtime_raw = spec.get("runtime", {})
        if cfg is None:
            cfg = ArbitrationConfig(
                horizon=int(runtime_raw.get("horizon", 30)),
                potential_tolerance=float(runtime_raw.get("tau", 0.02)),
                bump_epsilon=float(runtime_raw.get("epsilon", 0.05)),
                translation_budget_m=float(runtime_raw.get("translation_budget_m", 0.10)),
                rotation_budget_rad=float(np.deg2rad(runtime_raw.get("rotation_budget_deg", 15.0))),
            )

        quotas = dict(spec.get("quotas", {}))
        instances: dict[str, str] = dict(spec.get("instances", {}))
        for iid in spec.get("instance_regions", {}):
            instances.setdefault(iid, iid.split("_")[0])
        for st in spec["stages"]:
            tid = st.get("target_id")
            if tid:
                instances.setdefault(tid, tid.split("_")[0])
        ledger = TaskLedger(instances=instances, quotas=quotas)

        stages: list[StageSpec] = []
        for raw in spec["stages"]:
            pred_spec = raw.get("predicate") or raw.get("predicates")
            stages.append(
                StageSpec(
                    name=raw["name"],
                    field=raw.get("field"),
                    prompt=raw.get("prompt", spec.get("prompt", "")),
                    arm=raw.get("arm", "right"),
                    predicates=build_predicate(pred_spec),
                    predicate_spec=pred_spec,
                    timeout_steps=int(raw.get("timeout_steps", 60)),
                    recovery_stage=raw.get("recovery_stage"),
                    target_id=raw.get("target_id"),
                    completes_target=bool(raw.get("completes_target", False)),
                )
            )
        sm = StageMachine(stages, ledger)
        if frames is None and "frames" in spec:
            frames = {side: FrameTransform.from_dict(fd) for side, fd in spec["frames"].items()}
        return cls(
            task=spec.get("task", "compass"),
            stage_machine=sm,
            env=env,
            policy=policy,
            cfg=cfg,
            instance_regions=spec.get("instance_regions"),
            frames=frames,
            visual_checker=visual_checker,
        )

    def _prepare_stage_field(self, spec: StageSpec) -> dict | None:
        """Return the stage field with a bump added for every instance in the current N_z.

        Also marks the stage's target as active in the ledger, which determines N_z.
        """
        if spec.field is None or spec.field.get("active", True) is False or spec.field.get("goal") is None:
            return spec.field
        field = dict(spec.field)
        self.stage_machine.ledger.active_target_id = spec.target_id
        if self.instance_regions:
            repulsors = list(field.get("repulsors", []))
            existing = {r.get("id") for r in repulsors}
            for nid in sorted(self.stage_machine.ledger.non_target_ids()):
                if nid in self.instance_regions and nid not in existing:
                    repulsors.append({"id": nid, **self.instance_regions[nid]})
            field["repulsors"] = repulsors
        return field

    def run(self, max_steps: int = 200, max_replan_attempts: int = 3) -> RunReport:
        """Run Algorithm 1 in closed loop until the task completes, execution pauses, or ``max_steps`` chunks run.

        Args:
            max_steps: Maximum number of executed chunks.
            max_replan_attempts: Maximum number of policy re-queries per chunk
                when the selected chunk leaves W_k too far to be repaired.

        Returns:
            The run summary.
        """
        mode_counts = {"policy": 0, "field": 0, "workspace_repair": 0, "replan": 0}
        detour_count = 0
        transitions: list[dict] = []
        trace: list[dict] = []
        step_in_stage = 0
        states, obs = self.env.observe()

        for step in range(max_steps):
            spec = self.stage_machine.active_spec()
            if spec is None or self.stage_machine.paused:
                break

            active_field = self._prepare_stage_field(spec)
            replan_attempt = 0
            # Query the policy, re-querying while a chunk leaves W_k too far to be repaired.
            while True:
                policy_obs = {
                    **obs,
                    "stage": spec.name,
                    "arm": spec.arm,
                    "stage_spec": spec,
                    "active_field": active_field,
                    "step_in_stage": step_in_stage,
                    "replan_attempt": replan_attempt,
                }
                proposed = self.policy.predict(states, spec.prompt, policy_obs)
                selected, reports = decide_bimanual(
                    {spec.arm: active_field},
                    states,
                    proposed,
                    cfg=self.cfg,
                    frames=self.frames,
                )
                rep = reports[spec.arm]
                if rep["mode"] != "replan" or replan_attempt >= max_replan_attempts:
                    break
                mode_counts["replan"] = mode_counts.get("replan", 0) + 1
                replan_attempt += 1

            mode_counts[rep["mode"]] = mode_counts.get(rep["mode"], 0) + 1
            if rep.get("detour_goal") is not None:
                detour_count += 1

            # A chunk that still requires a re-query (selected[side] is None) is never executed;
            # the arm holds its current state instead.
            exec_chunks = {
                side: (
                    ActionChunk.hold(states[side], self.cfg.horizon)
                    if selected.get(side) is None
                    else selected[side]
                )
                for side in states
                if side in proposed
            }
            states, obs = self.env.execute(exec_chunks)

            vis_score = None if self.visual_checker is None else self.visual_checker.score(spec.name, obs)

            # Algorithm 1, line 12: update z from the post-chunk evidence.
            step_in_stage += 1
            trans = self.stage_machine.step(
                StageObservation(
                    arm_state=states[spec.arm],
                    step_in_stage=step_in_stage,
                    visual_match_score=vis_score,
                    extra=obs,
                )
            )
            trace.append(
                {
                    "step": step,
                    "stage": spec.name,
                    "arm": spec.arm,
                    "mode": rep["mode"],
                    "reason": rep["reason"],
                    "detour_goal": rep.get("detour_goal"),
                    "transition": trans["transition"],
                }
            )
            if trans["transition"] in ("advance", "complete", "recovery", "pause"):
                transitions.append({"step": step, "from": spec.name, **trans})
                step_in_stage = 0
                if trans["transition"] in ("complete", "pause"):
                    break

        return RunReport(
            task=self.task,
            completed=self.stage_machine.done,
            paused=self.stage_machine.paused,
            total_steps=len(trace),
            mode_counts=mode_counts,
            detour_count=detour_count,
            stage_transitions=transitions,
            final_counts=dict(self.stage_machine.ledger.counts),
            trace=trace,
        )
