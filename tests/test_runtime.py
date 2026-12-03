"""End-to-end closed-loop tests on the four reference tasks and the safety invariants of execution (Paper Alg. 1)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from compass.arbitration import ActionChunk, ArmState
from compass.run import _demo_spec, _resolve_config
from compass.runtime import (
    CompassRunner,
    OfflineMockEnv,
    OfflineMockPolicy,
    OfflineMockVisualChecker,
)


@pytest.mark.parametrize("task", ["pack_box", "pack_earphone", "count_fruit", "puzzle"])
def test_closed_loop_execution_completes_all_tasks(task: str):
    spec = _demo_spec(task)
    runner = CompassRunner.from_field_spec(
        spec,
        env=OfflineMockEnv(),
        policy=OfflineMockPolicy(horizon=30, inject_drift=True),
        visual_checker=OfflineMockVisualChecker(),
    )
    report = runner.run(max_steps=120)
    assert report.completed
    assert not report.paused
    assert report.mode_counts["policy"] > 0
    assert report.mode_counts["field"] > 0
    assert report.mode_counts["replan"] == 0
    if task == "count_fruit":
        assert report.final_counts["banana"] == 1
        assert report.final_counts["cucumber"] == 1
    if task == "pack_earphone":
        assert any(entry["reason"] == "no_active_terms" for entry in report.trace)


def test_replan_never_executes_rejected_chunk():
    spec = {
        "task": "replan_guard",
        "stages": [
            {
                "name": "grasp_in_wk",
                "arm": "right",
                "prompt": "grasp",
                "field": {
                    "goal": [0.0, 0.0, 0.2],
                    "tolerance": [0.06, 0.06, 0.06],
                    "workspace": {"center": [0.0, 0.0, 0.2], "radius": 0.07},
                    "obstacles": [],
                    "repulsors": [],
                    "table_z": 0.0,
                },
                "predicate": {"type": "grasp_contact", "min_lift_z": 0.22},
                "timeout_steps": 3,
                "recovery_stage": "grasp_in_wk",
            }
        ],
    }

    class RecordingEnv(OfflineMockEnv):
        def __init__(self):
            super().__init__(right_start=(0.0, 0.0, 0.2))
            self.executed_positions: list[np.ndarray] = []

        def execute(self, chunks):
            self.executed_positions.append(chunks["right"].positions.copy())
            return super().execute(chunks)

    # Case A: the first proposal leaves W_k too far to repair; the re-query returns a safe grasp.
    class RecoveringPolicy:
        def predict(self, states, prompt, obs=None):
            del prompt
            s = states["right"]
            attempt = (obs or {}).get("replan_attempt", 0)
            if attempt == 0:
                bad_pos = np.repeat(np.array([[0.30, 0.0, 0.2]]), 10, axis=0)
                return {"right": ActionChunk(bad_pos, np.repeat(s.quaternion[None, :], 10, axis=0), np.full(10, -3.0))}
            safe_pos = np.repeat(np.array([[0.0, 0.0, 0.23]]), 10, axis=0)
            return {"right": ActionChunk(safe_pos, np.repeat(s.quaternion[None, :], 10, axis=0), np.full(10, -0.25))}

    env_a = RecordingEnv()
    rep_a = CompassRunner.from_field_spec(spec, env=env_a, policy=RecoveringPolicy()).run(max_steps=5, max_replan_attempts=3)
    assert rep_a.completed
    assert rep_a.mode_counts["replan"] == 1
    assert all(np.max(np.abs(p[:, 0])) < 0.05 for p in env_a.executed_positions)

    # Case B: every proposal leaves W_k too far; the arm must hold in place and never move to x = 0.30.
    class AlwaysUnsafePolicy:
        def predict(self, states, prompt, obs=None):
            del prompt, obs
            s = states["right"]
            bad_pos = np.repeat(np.array([[0.30, 0.0, 0.2]]), 10, axis=0)
            return {"right": ActionChunk(bad_pos, np.repeat(s.quaternion[None, :], 10, axis=0), np.full(10, -3.0))}

    env_b = RecordingEnv()
    rep_b = CompassRunner.from_field_spec(spec, env=env_b, policy=AlwaysUnsafePolicy()).run(max_steps=2, max_replan_attempts=2)
    assert not rep_b.completed
    assert rep_b.mode_counts["replan"] >= 3
    for executed in env_b.executed_positions:
        np.testing.assert_allclose(executed, np.array([[0.0, 0.0, 0.2]] * len(executed)))


def test_missing_visual_checker_never_fabricates_success():
    # Without a visual checker the appearance predicate stays UNKNOWN, so the stage times out
    # until its retry budget is exhausted and execution pauses.
    spec = {
        "task": "missing_evidence_guard",
        "stages": [
            {
                "name": "insert_earbud",
                "arm": "left",
                "prompt": "pack earphone",
                "field": {"active": False},
                "predicate": {"type": "appearance_check", "pos_thresh": 0.75},
                "timeout_steps": 2,
                "recovery_stage": "insert_earbud",
            }
        ],
    }
    runner = CompassRunner.from_field_spec(
        spec,
        env=OfflineMockEnv(),
        policy=OfflineMockPolicy(horizon=10, inject_drift=False),
        visual_checker=None,
    )
    report = runner.run(max_steps=15)
    assert not report.completed
    assert report.paused


def test_cli_respects_spec_runtime_defaults_and_runs_cleanly(tmp_path: Path):
    earphone_spec = _demo_spec("pack_earphone")
    empty_args = argparse.Namespace(horizon=None, tau=None, epsilon=None, translation_budget=None, rotation_budget_deg=None)
    cfg = _resolve_config(earphone_spec, empty_args)
    assert np.isclose(cfg.translation_budget_m, 0.08)

    override_args = argparse.Namespace(horizon=None, tau=None, epsilon=None, translation_budget=0.14, rotation_budget_deg=None)
    cfg_over = _resolve_config(earphone_spec, override_args)
    assert np.isclose(cfg_over.translation_budget_m, 0.14)

    proc = subprocess.run(
        [sys.executable, "-m", "compass.run", "--demo-task", "pack_box"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stderr == ""
    assert "completed=True" in proc.stdout
    assert "'replan': 0" in proc.stdout

    spec_path = tmp_path / "compiled_field.json"
    spec_path.write_text(json.dumps(_demo_spec("count_fruit")), encoding="utf-8")
    proc_spec = subprocess.run(
        [sys.executable, "-m", "compass.run", "--field-spec", str(spec_path), "--backend", "offline"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_spec.stderr == ""
    assert "completed=True" in proc_spec.stdout
