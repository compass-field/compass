"""Reference task-field builder for Pack Earphone (Paper Sec. 4.1 & Supp. 11.1).

For each earphone set, the right arm picks up the charging case and holds it
open, the left arm picks and inserts the set's two earbuds, and the right arm
closes the case and places it back on the table. The field guides the
approaches and keeps the arms away from other sets, distractor earbuds, and
already packed cases; opening the case, inserting the earbuds, and closing the
case are left to the policy (stages without active field terms).
"""
from __future__ import annotations

from compass.potential import support_radius


def build_pack_earphone_spec(
    sets: list[dict],
    distractors: list[dict] = (),
    table_z: float = 0.0,
    fixed_prompt: str = "pack earphone",
) -> dict:
    """Compile bimanual Pack Earphone stages for several sets with the fixed XR1 task prompt.

    Args:
        sets: Earphone sets ``{"id", "case": {"center", "half_extents"},
            "earbuds": [{"id", "center", "half_extents"}, ...]}``, in packing order.
        distractors: Extra distractor earbuds ``[{"id", "center", "half_extents"}, ...]``.
        table_z: Height of the support table in metres.
        fixed_prompt: Task prompt of the XR1 policy, ``"pack earphone"``.

    Returns:
        The compiled task-field spec.
    """
    stages: list[dict] = []
    packed_cases: list[dict] = []

    for s in sets:
        sid = s["id"]
        case_goal = [float(v) for v in s["case"]["center"]]
        other_cases = [
            {"id": o["id"] + "_case", "center": [float(v) for v in o["case"]["center"]], "radius": [0.04, 0.04, 0.03]}
            for o in sets
            if o["id"] != sid
        ]
        case_repulsors = [
            {**r, "weight": 4.0, "support": support_radius(case_goal, r["center"], r["radius"])}
            for r in other_cases
        ]

        stages.append(
            {
                "name": f"approach_case_{sid}",
                "arm": "right",
                "target_id": f"{sid}_case",
                "prompt": fixed_prompt,
                "field": {
                    "goal": case_goal,
                    "tolerance": [0.05, 0.05, 0.05],
                    "workspace": {"center": case_goal, "radius": 0.06},
                    "obstacles": [],
                    "repulsors": case_repulsors,
                    "table_z": float(table_z),
                    "clearance": 0.008,
                    "barrier_weight": 2.0,
                },
                "predicate": {"type": "grasp_contact", "min_lift_z": case_goal[2] + 0.03},
            }
        )
        stages.append(
            {
                "name": f"pick_open_case_{sid}",
                "arm": "right",
                "prompt": fixed_prompt,
                "field": {"active": False},
                "predicate": {"type": "appearance_check", "pos_thresh": 0.75},
            }
        )

        # Non-target bumps for the earbud approaches: earbuds of the other sets and distractor earbuds,
        # with semi-axes of half-extents plus a 1.5 cm margin, at least 2 cm.
        all_other_earbuds = [
            {
                "id": eb["id"],
                "center": [float(v) for v in eb["center"]],
                "radius": [max(0.02, h + 0.015) for h in eb.get("half_extents", [0.012, 0.012, 0.012])],
            }
            for o in sets
            if o["id"] != sid
            for eb in o["earbuds"]
        ] + [
            {
                "id": d["id"],
                "center": [float(v) for v in d["center"]],
                "radius": [max(0.02, h + 0.015) for h in d.get("half_extents", [0.012, 0.012, 0.012])],
            }
            for d in distractors
        ]

        for eb_idx, eb in enumerate(s["earbuds"]):
            eb_goal = [float(v) for v in eb["center"]]
            eb_reps = [
                {**r, "weight": 4.0, "support": support_radius(eb_goal, r["center"], r["radius"])}
                for r in all_other_earbuds + packed_cases
            ]
            stages.append(
                {
                    "name": f"approach_earbud_{sid}_{eb_idx}",
                    "arm": "left",
                    "target_id": eb["id"],
                    "prompt": fixed_prompt,
                    "field": {
                        "goal": eb_goal,
                        "tolerance": [0.045, 0.045, 0.045],
                        "workspace": {"center": eb_goal, "radius": 0.06},
                        "obstacles": [],
                        "repulsors": eb_reps,
                        "table_z": float(table_z),
                        "clearance": 0.008,
                        "barrier_weight": 2.0,
                    },
                    "predicate": {"type": "grasp_contact", "min_lift_z": eb_goal[2] + 0.03},
                    "recovery_stage": f"approach_earbud_{sid}_{eb_idx}",
                }
            )
            stages.append(
                {
                    "name": f"insert_earbud_{sid}_{eb_idx}",
                    "arm": "left",
                    "target_id": eb["id"],
                    "completes_target": True,
                    "prompt": fixed_prompt,
                    "field": {"active": False},
                    "predicate": {"type": "appearance_check", "pos_thresh": 0.75},
                    "recovery_stage": f"approach_earbud_{sid}_{eb_idx}",
                }
            )

        stages.append(
            {
                "name": f"close_place_case_{sid}",
                "arm": "right",
                "prompt": fixed_prompt,
                "field": {"active": False},
                "predicate": {"type": "release_in_region", "region_center": case_goal, "region_radius": 0.10},
            }
        )
        # A packed case becomes a non-target for the earbud approaches of later sets.
        packed_cases.append({"id": f"{sid}_packed_case", "center": case_goal, "radius": [0.04, 0.04, 0.03]})

    return {
        "task": "pack_earphone",
        "prompt": fixed_prompt,
        "runtime": {"horizon": 30, "tau": 0.02, "epsilon": 0.05, "translation_budget_m": 0.08, "rotation_budget_deg": 15.0},
        "stages": stages,
    }
