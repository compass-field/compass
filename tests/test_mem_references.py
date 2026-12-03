"""Tests for the reference task-field builders in ``mem/`` and for ``python -m compass.replay --field-spec``."""
import json
from pathlib import Path
import subprocess
import sys

from compass.potential import evaluate
from mem.count_fruit_ref import build_count_fruit_spec
from mem.pack_box_ref import build_pack_box_spec
from mem.pack_earphone_ref import build_pack_earphone_spec
from mem.puzzle_ref import build_puzzle_spec


def test_mem_reference_builders_produce_valid_specs(tmp_path: Path):
    box_spec = build_pack_box_spec(
        ordered_objects=[
            {"id": "green_tube", "center": [0.1, -0.1, 0.05], "half_extents": [0.02, 0.05, 0.02]},
            {"id": "duck", "center": [0.2, 0.1, 0.05], "half_extents": [0.03, 0.03, 0.03]},
        ],
        box={"center": [-0.2, 0.0, 0.05], "half_extents": [0.1, 0.08, 0.05]},
        fixed_prompt="Put green tube and yellow duck in the box.",
    )
    assert len(box_spec["stages"]) == 4
    assert all(s["prompt"] == box_spec["prompt"] for s in box_spec["stages"])
    assert evaluate(box_spec["stages"][0]["field"], box_spec["stages"][0]["field"]["goal"])["non_target_barrier"] == 0.0

    earphone_spec = build_pack_earphone_spec(
        sets=[
            {
                "id": "white",
                "case": {"center": [0.15, 0.1, 0.03], "half_extents": [0.03, 0.03, 0.02]},
                "earbuds": [
                    {"id": "w_l", "center": [0.05, 0.12, 0.02], "half_extents": [0.01, 0.01, 0.01]},
                    {"id": "w_r", "center": [0.05, 0.06, 0.02], "half_extents": [0.01, 0.01, 0.01]},
                ],
            },
            {
                "id": "blue",
                "case": {"center": [0.22, -0.1, 0.03], "half_extents": [0.03, 0.03, 0.02]},
                "earbuds": [
                    {"id": "b_l", "center": [0.12, -0.12, 0.02], "half_extents": [0.01, 0.01, 0.01]},
                    {"id": "b_r", "center": [0.12, -0.06, 0.02], "half_extents": [0.01, 0.01, 0.01]},
                ],
            },
        ],
        distractors=[{"id": "black_dist", "center": [0.08, 0.0, 0.02], "half_extents": [0.01, 0.01, 0.01]}],
    )
    assert any(s["field"].get("active") is False for s in earphone_spec["stages"])

    fruit_spec = build_count_fruit_spec(
        instances=[
            {"id": "b1", "category": "banana", "center": [0.15, -0.1, 0.04], "half_extents": [0.06, 0.02, 0.02]},
            {"id": "b2", "category": "banana", "center": [0.22, 0.0, 0.04], "half_extents": [0.06, 0.02, 0.02]},
        ],
        quotas={"banana": 1},
        bag_center=[-0.2, 0.2, 0.18],
        fixed_prompt="Pick one banana into the bag.",
    )
    assert fruit_spec["quotas"] == {"banana": 1}

    puzzle_spec = build_puzzle_spec(
        ordered_pieces=[
            {
                "id": "piece_1",
                "pick_center": [0.15, 0.1, 0.03],
                "slot_center": [-0.15, 0.0, 0.03],
                "slot_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            }
        ],
        distractors=[{"id": "dist_1", "center": [0.05, 0.12, 0.03], "half_extents": [0.03, 0.03, 0.015]}],
    )
    assert "orientation" in puzzle_spec["stages"][1]["field"]

    spec_path = tmp_path / "compiled_field.json"
    spec_path.write_text(json.dumps(box_spec), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "compass.replay", "--field-spec", str(spec_path), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Validated field spec:" in proc.stdout
    assert "task=pack_box" in proc.stdout
