"""Command-line entry point that executes a compiled COMPASS task field end to end.

The task field is read from a compiled JSON file (``--field-spec``) or built
from one of the bundled reference layouts (``--demo-task``). The ``offline``
backend runs the closed loop against the in-memory mock robot and policy of
:mod:`compass.runtime`; the ``dry-run`` backend only validates the stages.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compass.arbitration import ArbitrationConfig
from compass.potential import evaluate
from compass.runtime import (
    CompassRunner,
    OfflineMockEnv,
    OfflineMockPolicy,
    OfflineMockVisualChecker,
)


def _demo_spec(task: str) -> dict:
    """Build a small example task field for ``task`` from the reference builders in ``mem/``."""
    from mem.count_fruit_ref import build_count_fruit_spec
    from mem.pack_box_ref import build_pack_box_spec
    from mem.pack_earphone_ref import build_pack_earphone_spec
    from mem.puzzle_ref import build_puzzle_spec

    if task == "pack_box":
        return build_pack_box_spec(
            ordered_objects=[
                {"id": "toothbrush", "center": [0.16, -0.10, 0.08], "half_extents": [0.02, 0.05, 0.02]},
                {"id": "toothpaste", "center": [0.22, 0.08, 0.08], "half_extents": [0.02, 0.05, 0.02]},
            ],
            box={"center": [-0.18, 0.0, 0.08], "half_extents": [0.08, 0.08, 0.05]},
            fixed_prompt="Put toothbrush and toothpaste in the box.",
        )
    if task == "pack_earphone":
        return build_pack_earphone_spec(
            sets=[
                {
                    "id": "blue",
                    "case": {"center": [0.15, 0.10, 0.06], "half_extents": [0.03, 0.03, 0.02]},
                    "earbuds": [
                        {"id": "blue_l", "center": [-0.10, 0.12, 0.05], "half_extents": [0.012, 0.012, 0.01]},
                        {"id": "blue_r", "center": [-0.10, 0.04, 0.05], "half_extents": [0.012, 0.012, 0.01]},
                    ],
                }
            ],
            distractors=[{"id": "black_dist", "center": [-0.02, 0.0, 0.05], "half_extents": [0.012, 0.012, 0.01]}],
        )
    if task == "count_fruit":
        return build_count_fruit_spec(
            instances=[
                {"id": "banana_1", "category": "banana", "center": [0.16, -0.10, 0.08], "half_extents": [0.05, 0.02, 0.02]},
                {"id": "banana_excess", "category": "banana", "center": [0.16, 0.04, 0.08], "half_extents": [0.05, 0.02, 0.02]},
                {"id": "cucumber_1", "category": "cucumber", "center": [0.22, 0.12, 0.08], "half_extents": [0.05, 0.02, 0.02]},
            ],
            quotas={"banana": 1, "cucumber": 1},
            bag_center=[-0.18, 0.15, 0.16],
            fixed_prompt="Pick banana and cucumber in this order and pack them into the bag.",
        )
    if task == "puzzle":
        return build_puzzle_spec(
            ordered_pieces=[
                {
                    "id": "piece_1",
                    "pick_center": [0.16, 0.08, 0.06],
                    "slot_center": [-0.15, 0.0, 0.06],
                    "slot_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                }
            ],
            distractors=[{"id": "dist_1", "center": [0.04, 0.12, 0.06], "half_extents": [0.03, 0.03, 0.015]}],
        )
    raise ValueError(f"Unknown demo task: {task}")


def _dry_run(spec: dict, cfg: ArbitrationConfig) -> None:
    """Print each stage of ``spec`` and the potential at its goal without running the loop."""
    stages = spec["stages"]
    print(f"Validated field spec: task={spec.get('task')} | stages={len(stages)} | tau={cfg.potential_tolerance}")
    for idx, st in enumerate(stages):
        field = st.get("field")
        arm = st.get("arm", "right")
        prompt = st.get("prompt", "")
        if not field or field.get("active", True) is False or field.get("goal") is None:
            print(f"  [{idx:02d}] {st['name']:<24s} arm={arm:<5s} field=OFF (policy control) | prompt={prompt!r}")
        else:
            v_goal = evaluate(field, field["goal"])["value"]
            print(f"  [{idx:02d}] {st['name']:<24s} arm={arm:<5s} field=ON  V(goal)={v_goal:.4f} | prompt={prompt!r}")


def _resolve_config(spec: dict, args: argparse.Namespace) -> ArbitrationConfig:
    """Build the run-time settings: command-line values override the ``runtime`` block of the spec."""
    rt = spec.get("runtime", {})
    horizon = int(rt.get("horizon", 30) if args.horizon is None else args.horizon)
    tau = float(rt.get("tau", 0.02) if args.tau is None else args.tau)
    epsilon = float(rt.get("epsilon", 0.05) if args.epsilon is None else args.epsilon)
    t_budget = float(rt.get("translation_budget_m", 0.10) if args.translation_budget is None else args.translation_budget)
    r_deg = float(rt.get("rotation_budget_deg", 15.0) if args.rotation_budget_deg is None else args.rotation_budget_deg)
    return ArbitrationConfig(
        horizon=horizon,
        potential_tolerance=tau,
        bump_epsilon=epsilon,
        translation_budget_m=t_budget,
        rotation_budget_rad=float(np.deg2rad(r_deg)),
    )


def main() -> None:
    """Parse the command line, then validate or execute the selected task field."""
    parser = argparse.ArgumentParser(description="Execute a compiled COMPASS task field in closed loop.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--field-spec", type=Path, help="Compiled task-field JSON produced from a task skill.")
    group.add_argument("--demo-task", choices=("pack_box", "pack_earphone", "count_fruit", "puzzle"))
    parser.add_argument("--backend", choices=("offline", "dry-run"), default="offline")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--translation-budget", type=float, default=None)
    parser.add_argument("--rotation-budget-deg", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()

    spec = json.loads(args.field_spec.read_text(encoding="utf-8")) if args.field_spec else _demo_spec(args.demo_task)
    cfg = _resolve_config(spec, args)

    if args.backend == "dry-run":
        _dry_run(spec, cfg)
        return

    runner = CompassRunner.from_field_spec(
        spec,
        env=OfflineMockEnv(),
        policy=OfflineMockPolicy(horizon=cfg.horizon),
        cfg=cfg,
        visual_checker=OfflineMockVisualChecker(),
    )
    report = runner.run(max_steps=args.max_steps)
    print(f"Task: {report.task} | steps={report.total_steps} | completed={report.completed} | paused={report.paused}")
    for entry in report.trace:
        det = f" detour={[round(v, 3) for v in entry['detour_goal']]}" if entry["detour_goal"] else ""
        print(
            f"  [{entry['step']:02d}] {entry['stage']:<24s} ({entry['arm']:<5s}) "
            f"-> {entry['mode']:<6s} [{entry['reason']}] | delta={entry['transition']}{det}"
        )
    print(f"Summary: modes={report.mode_counts} | detours={report.detour_count} | counts={report.final_counts}")


if __name__ == "__main__":
    main()
