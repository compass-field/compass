"""Reference task-field builder for Pack Box (Paper Sec. 3.3 & Supp. 9.4).

Objects are packed into a box in the order the instruction names them. The
same stage prompt is used for every stage; target identity and order are
supplied by the field, which places a non-target bump on every object that is
still to be packed later.
"""
from __future__ import annotations

from compass.potential import support_radius


def build_pack_box_spec(
    ordered_objects: list[dict],
    box: dict,
    fixed_prompt: str,
    table_z: float = 0.0,
    arm: str = "right",
) -> dict:
    """Compile ordered Pack Box stages that share one fixed prompt.

    Each object gets an approach stage (field toward the object, with the box
    body as a clearance obstacle; grasp confirmed by closure and a lift to 4 cm
    above the object centre) and a place stage (field toward a point 3 cm above
    the box opening; release confirmed within 10 cm of the opening).

    Args:
        ordered_objects: Targets in packing order, ``{"id", "center", "half_extents"}``,
            optionally with ``"repulsor_radius"`` (bump semi-axes in metres).
        box: Box ``{"center", "half_extents"}`` in metres; its walls and rim get
            a 1 cm clearance margin.
        fixed_prompt: Training-vocabulary prompt used unchanged in every stage.
        table_z: Height of the support table in metres.
        arm: Arm that executes the pick-and-place stages.

    Returns:
        The compiled task-field spec.
    """
    box_center = [float(v) for v in box["center"]]
    box_half = [float(v) for v in box["half_extents"]]
    box_opening = [box_center[0], box_center[1], box_center[2] + box_half[2]]
    place_goal = [box_center[0], box_center[1], box_center[2] + box_half[2] + 0.03]
    stages: list[dict] = []

    for idx, obj in enumerate(ordered_objects):
        goal = [float(v) for v in obj["center"]]
        # Objects later in the order are non-targets for this approach. Default bump semi-axes are
        # the half-extents plus a 1.5 cm margin, at least 2 cm.
        repulsors = []
        for other in ordered_objects[idx + 1 :]:
            c = [float(v) for v in other["center"]]
            r = [float(v) for v in other.get("repulsor_radius", [max(0.02, h + 0.015) for h in other["half_extents"]])]
            repulsors.append(
                {
                    "id": other["id"],
                    "center": c,
                    "radius": r,
                    "weight": 4.0,
                    "support": support_radius(goal, c, r),
                }
            )

        stages.append(
            {
                "name": f"approach_{obj['id']}",
                "arm": arm,
                "target_id": obj["id"],
                "prompt": fixed_prompt,
                "field": {
                    "goal": goal,
                    "tolerance": [0.06, 0.06, 0.06],
                    "workspace": {"center": goal, "radius": 0.07},
                    "obstacles": [
                        {
                            "id": "box_body",
                            "center": box_center,
                            "half": box_half,
                            "clearance": 0.01,
                            "non_target": False,
                        }
                    ],
                    "repulsors": repulsors,
                    "table_z": float(table_z),
                    "clearance": 0.01,
                    "barrier_weight": 2.0,
                },
                "predicate": {"type": "grasp_contact", "min_lift_z": goal[2] + 0.04},
                "recovery_stage": f"approach_{obj['id']}",
            }
        )
        stages.append(
            {
                "name": f"place_{obj['id']}",
                "arm": arm,
                "target_id": obj["id"],
                "completes_target": True,
                "prompt": fixed_prompt,
                "field": {
                    "goal": place_goal,
                    "tolerance": [0.06, 0.06, 0.06],
                    "workspace": {"center": place_goal, "radius": 0.07},
                    "obstacles": [],
                    "repulsors": [],
                    "table_z": float(table_z),
                    "clearance": 0.01,
                    "barrier_weight": 2.0,
                },
                "predicate": {"type": "release_in_region", "region_center": box_opening, "region_radius": 0.10},
                "recovery_stage": f"approach_{obj['id']}",
            }
        )

    return {
        "task": "pack_box",
        "prompt": fixed_prompt,
        "runtime": {"horizon": 30, "tau": 0.02, "epsilon": 0.05, "translation_budget_m": 0.10, "rotation_budget_deg": 15.0},
        "stages": stages,
    }
