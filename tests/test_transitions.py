"""Tests for the three-valued transition predicates E_k and the stage machine delta (Paper Sec. 3.2)."""
import numpy as np

from compass.arbitration import ArmState
from compass.ledger import TaskLedger
from compass.transitions import (
    PredicateStatus,
    StageMachine,
    StageObservation,
    StageSpec,
    appearance_check_predicate,
    grasp_contact_predicate,
    release_in_region_predicate,
)


def _obs(xyz=(0.1, 0.0, 0.2), gripper=-1.5, step=0, visual=None) -> StageObservation:
    return StageObservation(
        arm_state=ArmState(np.asarray(xyz, float), [0.0, 0.0, 0.0, 1.0], gripper),
        step_in_stage=step,
        visual_match_score=visual,
    )


def test_three_valued_predicates_and_stage_machine_transitions():
    ledger = TaskLedger(instances={"item_1": "banana"}, quotas={"banana": 1}, max_retries=2)
    stages = [
        StageSpec(
            name="approach_and_grasp",
            field={"goal": [0.1, 0.0, 0.15]},
            prompt="pack banana",
            predicates=[
                grasp_contact_predicate(closed_thresh=-0.8, empty_thresh=-0.05, min_lift_z=0.18),
                appearance_check_predicate(pos_thresh=0.75, neg_thresh=0.35),
            ],
            timeout_steps=10,
            recovery_stage="approach_and_grasp",
            target_id="item_1",
        ),
        StageSpec(
            name="place_in_bag",
            field={"goal": [-0.2, 0.2, 0.22]},
            prompt="pack banana",
            predicates=[release_in_region_predicate([-0.2, 0.2, 0.22], region_radius=0.08)],
            timeout_steps=10,
            recovery_stage="approach_and_grasp",
            target_id="item_1",
            completes_target=True,
        ),
    ]
    sm = StageMachine(stages, ledger)

    # UNKNOWN evidence never advances the stage.
    res_unknown = sm.step(_obs(xyz=(0.1, 0.0, 0.15), gripper=-0.6, visual=None))
    assert res_unknown["transition"] == "hold"
    assert PredicateStatus.UNKNOWN in res_unknown["statuses"]
    assert sm.current_stage == "approach_and_grasp"

    # FALSE (the gripper closed on nothing) consumes one retry and enters the recovery stage;
    # pausing on an exhausted budget is covered by test_retry_budget_exhaustion_pauses_execution.
    res_empty = sm.step(_obs(xyz=(0.1, 0.0, 0.15), gripper=-0.02, visual=0.8))
    assert res_empty["transition"] == "recovery"
    assert ledger.retry_counts["approach_and_grasp"] == 1

    # Both predicates TRUE (closed on an object, lifted, visual match): the stage advances.
    res_adv = sm.step(_obs(xyz=(0.1, 0.0, 0.20), gripper=-0.5, visual=0.85))
    assert res_adv["transition"] == "advance"
    assert sm.current_stage == "place_in_bag"

    # A release inside the bag completes item_1 and finishes the stage machine.
    res_done = sm.step(_obs(xyz=(-0.2, 0.2, 0.22), gripper=-2.8))
    assert res_done["transition"] == "complete"
    assert sm.done
    assert ledger.is_complete()


def test_retry_budget_exhaustion_pauses_execution():
    ledger = TaskLedger(instances={"item_1": "banana"}, quotas={"banana": 1}, max_retries=1)
    sm = StageMachine(
        [
            StageSpec(
                name="grasp",
                field=None,
                prompt="pack",
                predicates=[grasp_contact_predicate()],
                timeout_steps=5,
                recovery_stage="grasp",
            )
        ],
        ledger,
    )
    assert sm.step(_obs(step=5))["transition"] == "recovery"
    assert sm.step(_obs(step=5))["transition"] == "pause"
    assert sm.paused
