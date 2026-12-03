"""Three-valued transition predicates E_k and the stage machine delta (Paper Sec. 3.2 & Supp. 8).

Each predicate maps a control-rate observation to TRUE, FALSE, or UNKNOWN using
proprioception and lightweight image checks only. The stage machine advances
the field state only when all predicates of the active stage are TRUE, so
missing evidence is never treated as success; FALSE or a stage timeout moves to
a recovery stage under a bounded retry budget.

Gripper values follow the convention of the reference fields: more negative
means wider open (about -3.0 fully open) and 0.0 means fully closed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np

from compass.arbitration import ArmState
from compass.ledger import TaskLedger


class PredicateStatus(str, Enum):
    """Three-valued predicate outcome; UNKNOWN is never treated as success."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


@dataclass
class StageObservation:
    """Control-rate evidence for evaluating the transition predicates E_k.

    Attributes:
        arm_state: Measured state of the stage's arm, in the field frame.
        step_in_stage: Number of executed chunks since the stage was entered.
        visual_match_score: Score of the stage's appearance check, or None if
            no visual evidence is available.
        extra: Additional observation data from the environment.
    """

    arm_state: ArmState
    step_in_stage: int = 0
    visual_match_score: float | None = None
    extra: dict = field(default_factory=dict)


PredicateFn = Callable[[StageObservation], PredicateStatus]


def grasp_contact_predicate(
    closed_thresh: float = -0.4,
    empty_thresh: float = -0.05,
    min_lift_z: float = 0.16,
) -> PredicateFn:
    """Build a predicate that confirms a grasp by gripper closure on an object followed by a lift.

    Args:
        closed_thresh: Gripper value at or above which the jaws count as closed.
        empty_thresh: Gripper value at or above which the jaws closed without
            an object between them.
        min_lift_z: Minimum height in metres that confirms the lift.

    Returns:
        A predicate that is FALSE for an empty grasp, TRUE for a closed grasp
        at or above ``min_lift_z``, and UNKNOWN otherwise.
    """

    def _check(obs: StageObservation) -> PredicateStatus:
        g = obs.arm_state.gripper
        if g >= empty_thresh:
            return PredicateStatus.FALSE
        if closed_thresh <= g < empty_thresh and float(obs.arm_state.position[2]) >= min_lift_z:
            return PredicateStatus.TRUE
        return PredicateStatus.UNKNOWN

    return _check


def release_in_region_predicate(
    region_center: object,
    region_radius: float,
    open_thresh: float = -2.0,
) -> PredicateFn:
    """Build a predicate that confirms the gripper opened inside the compiled placement region.

    Args:
        region_center: Centre of the placement region in the field frame, in metres.
        region_radius: Radius of the placement region in metres.
        open_thresh: Gripper value at or below which the gripper counts as open.

    Returns:
        A predicate that, once the gripper is open, is TRUE inside the region
        and FALSE outside it; it is UNKNOWN while the gripper is not open.
    """
    center = np.asarray(region_center, dtype=float).reshape(3)

    def _check(obs: StageObservation) -> PredicateStatus:
        if obs.arm_state.gripper <= open_thresh:
            dist = float(np.linalg.norm(obs.arm_state.position - center))
            return PredicateStatus.TRUE if dist <= region_radius else PredicateStatus.FALSE
        return PredicateStatus.UNKNOWN

    return _check


def appearance_check_predicate(
    pos_thresh: float = 0.75,
    neg_thresh: float = 0.35,
) -> PredicateFn:
    """Build a predicate that confirms target presence or seating from an image match score.

    Scores between the two thresholds, and a missing score, yield UNKNOWN.

    Args:
        pos_thresh: Score at or above which the check is TRUE.
        neg_thresh: Score at or below which the check is FALSE.
    """

    def _check(obs: StageObservation) -> PredicateStatus:
        score = obs.visual_match_score
        if score is None:
            return PredicateStatus.UNKNOWN
        if score >= pos_thresh:
            return PredicateStatus.TRUE
        if score <= neg_thresh:
            return PredicateStatus.FALSE
        return PredicateStatus.UNKNOWN

    return _check


def enter_workspace_predicate(center: object, radius: float) -> PredicateFn:
    """Build a predicate that is TRUE once the arm is within ``radius`` metres of ``center``.

    Outside the sphere the predicate is UNKNOWN rather than FALSE, so not yet
    having entered W_k never triggers a recovery.
    """
    c = np.asarray(center, dtype=float).reshape(3)

    def _check(obs: StageObservation) -> PredicateStatus:
        if float(np.linalg.norm(obs.arm_state.position - c)) <= float(radius):
            return PredicateStatus.TRUE
        return PredicateStatus.UNKNOWN

    return _check


def build_predicate(spec: dict | list | None) -> list[PredicateFn]:
    """Instantiate predicate callables from a declarative stage predicate spec.

    Args:
        spec: One predicate dict, a list of them, or None. Each dict has a
            ``type`` (``grasp_contact``, ``release_in_region``,
            ``appearance_check`` or ``enter_workspace``) and the keyword
            arguments of the corresponding builder.

    Returns:
        The predicates in the order given; an empty list for None.

    Raises:
        ValueError: If a predicate type is unknown.
    """
    if spec is None:
        return []
    items = spec if isinstance(spec, list) else [spec]
    fns: list[PredicateFn] = []
    for item in items:
        kind = item["type"]
        if kind == "grasp_contact":
            fns.append(
                grasp_contact_predicate(
                    closed_thresh=float(item.get("closed_thresh", -0.4)),
                    empty_thresh=float(item.get("empty_thresh", -0.05)),
                    min_lift_z=float(item.get("min_lift_z", 0.16)),
                )
            )
        elif kind == "release_in_region":
            fns.append(
                release_in_region_predicate(
                    region_center=item["region_center"],
                    region_radius=float(item["region_radius"]),
                    open_thresh=float(item.get("open_thresh", -2.0)),
                )
            )
        elif kind == "appearance_check":
            fns.append(
                appearance_check_predicate(
                    pos_thresh=float(item.get("pos_thresh", 0.75)),
                    neg_thresh=float(item.get("neg_thresh", 0.35)),
                )
            )
        elif kind == "enter_workspace":
            fns.append(enter_workspace_predicate(item["center"], float(item["radius"])))
        else:
            raise ValueError(f"Unknown predicate type: {kind}")
    return fns


@dataclass
class StageSpec:
    """One compiled stage: its field, stage prompt, transition predicates E_k, and recovery.

    Attributes:
        name: Unique stage name.
        field: Stage field dict for the stage's arm, or None for a stage
            without active field terms.
        prompt: Stage prompt l_k passed to the policy.
        arm: Arm that executes the stage (``"left"`` or ``"right"``).
        predicates: Transition predicates E_k.
        predicate_spec: Declarative form of ``predicates``, as accepted by
            :func:`build_predicate`.
        timeout_steps: Number of chunks after which the stage counts as failed.
        recovery_stage: Stage to enter on failure; None retries the same stage.
        target_id: Ledger instance the stage acts on, if any.
        completes_target: Whether passing this stage records ``target_id`` as
            completed in the ledger.
    """

    name: str
    field: dict | None
    prompt: str
    arm: str = "right"
    predicates: list[PredicateFn] = field(default_factory=list)
    predicate_spec: dict | list | None = None
    timeout_steps: int = 60
    recovery_stage: str | None = None
    target_id: str | None = None
    completes_target: bool = False


class StageMachine:
    """Evidence-gated transition function delta with bounded recovery retries.

    Stages run in the order given. The machine pauses when a stage's retry
    budget in the ledger is exhausted and is done after the last stage passes.
    """

    def __init__(
        self,
        stages: list[StageSpec],
        ledger: TaskLedger,
        initial_stage: str | None = None,
    ) -> None:
        if not stages:
            raise ValueError("StageMachine requires at least one StageSpec")
        self.stages: dict[str, StageSpec] = {s.name: s for s in stages}
        self.stage_order: list[str] = [s.name for s in stages]
        self.ledger = ledger
        self.current_stage: str = initial_stage or self.stage_order[0]
        self.paused: bool = False
        self.done: bool = False

    def active_spec(self) -> StageSpec | None:
        """Return the active stage, or None once all stages are done."""
        return None if self.done else self.stages[self.current_stage]

    def step(self, obs: StageObservation) -> dict:
        """Evaluate E_k on ``obs`` and update the field state z = (k, m).

        Returns:
            A dict with the resulting ``stage``, the ``transition`` taken
            (``advance``, ``complete``, ``recovery``, ``retry``, ``pause``,
            ``hold`` or ``none``), its ``reason``, and the predicate ``statuses``.
        """
        if self.paused or self.done:
            return {
                "stage": self.current_stage,
                "transition": "none",
                "reason": "done" if self.done else "paused",
                "statuses": [],
            }

        spec = self.stages[self.current_stage]
        statuses = [pred(obs) for pred in spec.predicates]
        timed_out = obs.step_in_stage >= spec.timeout_steps

        # Detected failure or timeout: consume a retry, then recover, retry in place, or pause.
        if PredicateStatus.FALSE in statuses or timed_out:
            reason = "predicate_false" if PredicateStatus.FALSE in statuses else "timeout"
            allowed = self.ledger.record_retry(spec.name)
            if not allowed:
                self.paused = True
                return {"stage": self.current_stage, "transition": "pause", "reason": "retry_budget_exhausted", "statuses": statuses}
            if spec.recovery_stage is not None and spec.recovery_stage in self.stages:
                self.current_stage = spec.recovery_stage
                return {"stage": self.current_stage, "transition": "recovery", "reason": reason, "statuses": statuses}
            return {"stage": self.current_stage, "transition": "retry", "reason": reason, "statuses": statuses}

        # Advance only when every predicate is TRUE; a stage without predicates never advances.
        if statuses and all(s is PredicateStatus.TRUE for s in statuses):
            if spec.completes_target and spec.target_id is not None:
                self.ledger.record_completion(spec.target_id)
            idx = self.stage_order.index(spec.name)
            if idx + 1 < len(self.stage_order):
                self.current_stage = self.stage_order[idx + 1]
                return {"stage": self.current_stage, "transition": "advance", "reason": "predicates_true", "statuses": statuses}
            self.done = True
            return {"stage": "done", "transition": "complete", "reason": "predicates_true", "statuses": statuses}

        return {"stage": self.current_stage, "transition": "hold", "reason": "awaiting_evidence", "statuses": statuses}
