"""Reference task-field builder for Count Fruit (Paper Sec. 4.1 & Supp. 9.2).

The right arm packs items into a bag held open by the left arm until every
category quota is met. Placed items drop out of sight inside the bag, so the
count is kept in the stage ledger: once a category's quota is met, its
remaining instances join N_z and become non-target bumps.
"""
from __future__ import annotations

from compass.ledger import TaskLedger


def build_count_fruit_spec(
    instances: list[dict],
    quotas: dict[str, int],
    bag_center: list[float],
    fixed_prompt: str,
    table_z: float = 0.0,
) -> dict:
    """Compile a quota-tracked Count Fruit task field backed by a :class:`TaskLedger`.

    Each picked item gets an approach stage (field toward the item, grasp
    confirmed by closure and a lift to 4 cm above the item centre) and a place stage (field toward the
    bag, release confirmed within 9 cm of the bag centre). The ledger is
    advanced while compiling, so each approach stage carries the non-targets of
    its point in the plan: ellipsoidal bumps, or footprint prisms for items
    with a measured ``footprint_xy``.

    Args:
        instances: Tabletop items ``{"id", "category", "center", "half_extents"}``,
            optionally with ``"footprint_xy"``.
        quotas: Required count per category, e.g. ``{"banana": 2, "cucumber": 2}``.
        bag_center: Position of the held bag opening ``[x, y, z]`` in metres.
        fixed_prompt: Stage prompt in the style of the policy's training prompts.
        table_z: Height of the support table in metres.

    Returns:
        The compiled task-field spec.

    Raises:
        ValueError: If a category has fewer instances than its quota.
    """
    ledger = TaskLedger(instances={it["id"]: it["category"] for it in instances}, quotas=quotas)
    by_cat: dict[str, list[dict]] = {}
    for it in instances:
        by_cat.setdefault(it["category"], []).append(it)

    # Pick the first instances of each category, in the order the quotas are given.
    pick_plan: list[dict] = []
    for cat, need in quotas.items():
        pool = by_cat.get(cat, [])
        if len(pool) < need:
            raise ValueError(f"Insufficient instances for {cat}: need {need}, found {len(pool)}")
        pick_plan.extend(pool[:need])

    # Bump semi-axes: half-extents plus a 1.5 cm margin, at least 2.5 cm.
    instance_regions = {
        it["id"]: {
            "center": [float(v) for v in it["center"]],
            "radius": [max(0.025, h + 0.015) for h in it.get("half_extents", [0.02, 0.02, 0.02])],
            "weight": 4.0,
        }
        for it in instances
    }

    stages: list[dict] = []
    bag = [float(v) for v in bag_center]
    for it in pick_plan:
        goal = [float(v) for v in it["center"]]
        ledger.active_target_id = it["id"]
        obstacles = []
        for other in instances:
            if other["id"] in ledger.non_target_ids() and other.get("footprint_xy"):
                obstacles.append(
                    {
                        "id": other["id"] + "_prism",
                        "shape": "footprint_prism",
                        "center": [float(v) for v in other["center"]],
                        "half": [float(v) for v in other.get("half_extents", [0.02, 0.02, 0.02])],
                        "footprints": [other["footprint_xy"]],
                        "clearance": 0.015,
                        "non_target": True,
                    }
                )
        repulsors = [
            {"id": nid, **instance_regions[nid]}
            for nid in sorted(ledger.non_target_ids())
            if "footprint_xy" not in next(x for x in instances if x["id"] == nid)
        ]

        stages.append(
            {
                "name": f"approach_{it['id']}",
                "arm": "right",
                "target_id": it["id"],
                "prompt": fixed_prompt,
                "field": {
                    "goal": goal,
                    "tolerance": [0.06, 0.06, 0.06],
                    "workspace": {"center": goal, "radius": 0.07},
                    "obstacles": obstacles,
                    "repulsors": repulsors,
                    "table_z": float(table_z),
                    "clearance": 0.01,
                    "barrier_weight": 2.0,
                },
                "predicate": {"type": "grasp_contact", "min_lift_z": goal[2] + 0.04},
                "recovery_stage": f"approach_{it['id']}",
            }
        )
        stages.append(
            {
                "name": f"place_{it['id']}",
                "arm": "right",
                "target_id": it["id"],
                "completes_target": True,
                "prompt": fixed_prompt,
                "field": {
                    "goal": bag,
                    "tolerance": [0.06, 0.06, 0.06],
                    "workspace": {"center": bag, "radius": 0.07},
                    "obstacles": [],
                    "repulsors": [],
                    "table_z": float(table_z),
                    "clearance": 0.01,
                    "barrier_weight": 2.0,
                },
                "predicate": {"type": "release_in_region", "region_center": bag, "region_radius": 0.09},
                "recovery_stage": f"approach_{it['id']}",
            }
        )
        # Advance the compile-time ledger so later stages see the updated N_z.
        ledger.record_completion(it["id"])

    return {
        "task": "count_fruit",
        "instances": dict(ledger.instances),
        "quotas": dict(quotas),
        "instance_regions": instance_regions,
        "prompt": fixed_prompt,
        "runtime": {"horizon": 30, "tau": 0.02, "epsilon": 0.05, "translation_budget_m": 0.10, "rotation_budget_deg": 15.0},
        "stages": stages,
    }
