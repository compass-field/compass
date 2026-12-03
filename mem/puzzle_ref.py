"""Reference task-field builder for Puzzle (Paper Sec. 4.1 & Supp. 9.2).

While the left arm stabilizes the anchor piece, the right arm grasps each
target piece in assembly order and fits it into its slot. The field supplies
the piece order, avoidance of distractor pieces and of pieces still to be
placed, and the mating orientation at each slot.
"""
from __future__ import annotations

import numpy as np

from compass.potential import support_radius


def build_puzzle_spec(
    ordered_pieces: list[dict],
    distractors: list[dict],
    table_z: float = 0.0,
    fixed_prompt: str = "puzzle_piece_fit_lh.",
) -> dict:
    """Compile ordered assembly stages with mating SO(3) goals and distractor avoidance.

    Each piece gets a pick stage (field toward the piece; grasp confirmed by
    closure and a lift to 3 cm above the pick centre) and a slot stage (field
    toward the slot with a pose orientation term of 20 degree tolerance; release
    confirmed within 7 cm of the slot).

    Args:
        ordered_pieces: Target pieces in assembly order, ``{"id", "pick_center",
            "slot_center", "slot_quat_xyzw"}``, optionally with ``"half_extents"``.
        distractors: Distractor pieces ``{"id", "center", "half_extents"}``,
            optionally with ``"footprint_xy"``.
        table_z: Height of the support table in metres.
        fixed_prompt: Task prompt of the XR1 puzzle policy.

    Returns:
        The compiled task-field spec.
    """
    stages: list[dict] = []
    for idx, piece in enumerate(ordered_pieces):
        pid = piece["id"]
        pick_goal = [float(v) for v in piece["pick_center"]]
        slot_goal = [float(v) for v in piece["slot_center"]]
        slot_quat = [float(v) for v in piece["slot_quat_xyzw"]]

        # Non-targets: every distractor and every piece later in the assembly order. Pieces with a
        # measured footprint become prisms with a 1.5 cm clearance; the rest become bumps with
        # semi-axes of half-extents plus 1.5 cm, at least 2.5 cm.
        non_targets = list(distractors) + [
            {"id": p["id"], "center": p["pick_center"], "half_extents": p.get("half_extents", [0.03, 0.03, 0.015])}
            for p in ordered_pieces[idx + 1 :]
        ]
        obstacles = []
        repulsors = []
        for nt in non_targets:
            c = [float(v) for v in nt["center"]]
            half = [float(v) for v in nt.get("half_extents", [0.03, 0.03, 0.015])]
            if nt.get("footprint_xy"):
                obstacles.append(
                    {
                        "id": nt["id"],
                        "shape": "footprint_prism",
                        "center": c,
                        "half": half,
                        "footprints": [nt["footprint_xy"]],
                        "clearance": 0.015,
                        "non_target": True,
                    }
                )
            else:
                r = [max(0.025, h + 0.015) for h in half]
                repulsors.append(
                    {
                        "id": nt["id"],
                        "center": c,
                        "radius": r,
                        "weight": 4.0,
                        "support": support_radius(pick_goal, c, r),
                    }
                )

        stages.append(
            {
                "name": f"approach_pick_{pid}",
                "arm": "right",
                "target_id": pid,
                "prompt": fixed_prompt,
                "field": {
                    "goal": pick_goal,
                    "tolerance": [0.05, 0.05, 0.05],
                    "workspace": {"center": pick_goal, "radius": 0.06},
                    "obstacles": obstacles,
                    "repulsors": repulsors,
                    "table_z": float(table_z),
                    "clearance": 0.01,
                    "barrier_weight": 2.0,
                },
                "predicate": {"type": "grasp_contact", "min_lift_z": pick_goal[2] + 0.03},
                "recovery_stage": f"approach_pick_{pid}",
            }
        )
        stages.append(
            {
                "name": f"approach_slot_{pid}",
                "arm": "right",
                "target_id": pid,
                "completes_target": True,
                "prompt": fixed_prompt,
                "field": {
                    "goal": slot_goal,
                    "tolerance": [0.05, 0.05, 0.05],
                    "workspace": {"center": slot_goal, "radius": 0.06},
                    "obstacles": [],
                    "repulsors": [],
                    "orientation": {
                        "mode": "pose",
                        "goal_quat_xyzw": slot_quat,
                        "weight": 1.0,
                        "tolerance_rad": float(np.deg2rad(20.0)),
                    },
                    "table_z": float(table_z),
                    "clearance": 0.01,
                    "barrier_weight": 2.0,
                },
                "predicate": {"type": "release_in_region", "region_center": slot_goal, "region_radius": 0.07},
                "recovery_stage": f"approach_pick_{pid}",
            }
        )

    return {
        "task": "puzzle",
        "prompt": fixed_prompt,
        "runtime": {"horizon": 30, "tau": 0.02, "epsilon": 0.05, "translation_budget_m": 0.10, "rotation_budget_deg": 15.0},
        "stages": stages,
    }
