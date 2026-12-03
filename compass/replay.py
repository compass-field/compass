"""Offline replay of a recorded rollout through the task field, without a GPU or robot.

A rollout file stores, for every step, the measured arm state, the chunk the
policy proposed, the stage, and the expected arbitration mode.
:class:`FakeReplayPolicy` serves those chunks in place of the frozen policy and
:class:`ReplayFieldRunner` passes each one through the chunk test (Eq. 3) and
the bounded correction (Eq. 4) while updating the stage ledger.

The bundled ``tests/fixtures/count_fruit_rollout.json`` is a synthetic rollout
that exercises chunk selection, bounded descent, local-minimum detours, and
quota updates in the ledger end to end on the CPU.

Run ``python -m compass.replay`` to replay a rollout, or pass ``--field-spec``
to validate a compiled task field instead.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np

from compass.arbitration import ActionChunk, ArbitrationConfig, ArmState, decide
from compass.ledger import TaskLedger
from compass.potential import evaluate


@dataclass
class RolloutStep:
    """One step of an offline rollout.

    Attributes:
        step_index: Index of the step in the rollout.
        stage: Name of the stage field in effect.
        target_id: Ledger instance targeted by the stage, if any.
        state: Measured arm state s_t.
        policy_chunk: Chunk A_t proposed by the policy.
        expected_mode: Arbitration mode the step is expected to produce.
        release_confirmed: Whether a release of ``target_id`` is confirmed after this step.
    """

    step_index: int
    stage: str
    target_id: str | None
    state: ArmState
    policy_chunk: ActionChunk
    expected_mode: str
    release_confirmed: bool = False


@dataclass
class OfflineRollout:
    """Self-contained rollout bundle: instruction, ledger setup, stage fields, settings, and steps.

    Field parameters and run-time settings follow the typical values of Paper
    Table 3 & Table 4.
    """

    task: str
    instruction: str
    instances: dict[str, str]
    quotas: dict[str, int]
    instance_regions: dict[str, dict]
    stage_fields: dict[str, dict]
    config: ArbitrationConfig
    steps: list[RolloutStep]

    @classmethod
    def load(cls, path: str | Path) -> OfflineRollout:
        """Load a rollout from a JSON file; missing run-time settings take the defaults of ``ArbitrationConfig``."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg_raw = data.get("config", {})
        cfg = ArbitrationConfig(
            horizon=int(cfg_raw.get("horizon", 30)),
            potential_tolerance=float(cfg_raw.get("potential_tolerance", 0.02)),
            bump_epsilon=float(cfg_raw.get("bump_epsilon", 0.05)),
            translation_budget_m=float(cfg_raw.get("translation_budget_m", 0.10)),
            rotation_budget_rad=float(cfg_raw.get("rotation_budget_rad", np.deg2rad(15.0))),
        )
        steps = []
        for raw in data["steps"]:
            st_raw = raw["state"]
            ch_raw = raw["policy_chunk"]
            steps.append(
                RolloutStep(
                    step_index=int(raw["step_index"]),
                    stage=raw["stage"],
                    target_id=raw.get("target_id"),
                    state=ArmState(st_raw["position"], st_raw["quaternion"], st_raw.get("gripper", -3.0)),
                    policy_chunk=ActionChunk(ch_raw["positions"], ch_raw["quaternions"], ch_raw["grippers"]),
                    expected_mode=raw["expected_mode"],
                    release_confirmed=bool(raw.get("release_confirmed", False)),
                )
            )
        return cls(
            task=data["task"],
            instruction=data["instruction"],
            instances=dict(data["instances"]),
            quotas=dict(data["quotas"]),
            instance_regions=dict(data.get("instance_regions", {})),
            stage_fields=dict(data["stage_fields"]),
            config=cfg,
            steps=steps,
        )


class FakeReplayPolicy:
    """Stand-in for the frozen policy that serves the chunks recorded in a rollout.

    Args:
        rollout: Recorded rollout.
        mode: ``sequential`` returns the recorded chunks in order;
            ``nearest_state`` returns the chunk recorded at the state closest
            in position to the query state.

    Raises:
        ValueError: If ``mode`` is not supported.
    """

    def __init__(
        self,
        rollout: OfflineRollout,
        mode: Literal["sequential", "nearest_state"] = "sequential",
    ) -> None:
        if mode not in ("sequential", "nearest_state"):
            raise ValueError(f"Unsupported replay mode: {mode}")
        self.rollout = rollout
        self.mode = mode
        self._cursor = 0

    def reset(self) -> None:
        """Restart sequential replay from the first step."""
        self._cursor = 0

    def predict(self, state: ArmState, prompt: str = "") -> ActionChunk:
        """Return the next recorded chunk, or the one recorded nearest to ``state`` (the prompt is ignored).

        Raises:
            IndexError: If sequential replay runs past the end of the rollout.
        """
        del prompt
        if self.mode == "sequential":
            if self._cursor >= len(self.rollout.steps):
                raise IndexError("Sequential replay cursor exceeded rollout length")
            chunk = self.rollout.steps[self._cursor].policy_chunk
            self._cursor += 1
            return chunk
        idx = min(
            range(len(self.rollout.steps)),
            key=lambda i: float(np.linalg.norm(self.rollout.steps[i].state.position - state.position)),
        )
        return self.rollout.steps[idx].policy_chunk


@dataclass
class ReplayStepResult:
    """Outcome of one rollout step after chunk selection.

    Attributes:
        step_index: Index of the step in the rollout.
        stage: Name of the stage field in effect.
        mode: Arbitration mode reported by :func:`compass.arbitration.decide`.
        reason: Reason reported with the mode.
        expected_mode: Mode recorded in the rollout.
        detour_goal: Detour goal used by the correction, if any.
        selected_chunk: Chunk selected for execution, or None if a re-query was required.
        active_non_target_ids: Ids of the bumps in the stage field.
        non_target_barrier_peak: Largest Phi_z over the frames of the evaluated chunk.
    """

    step_index: int
    stage: str
    mode: str
    reason: str
    expected_mode: str
    detour_goal: list[float] | None
    selected_chunk: ActionChunk | None
    active_non_target_ids: tuple[str, ...]
    non_target_barrier_peak: float


class ReplayFieldRunner:
    """Replay a rollout through chunk selection and stage-ledger updates."""

    def __init__(self, rollout: OfflineRollout, policy: FakeReplayPolicy) -> None:
        self.rollout = rollout
        self.policy = policy
        self.ledger = TaskLedger(
            instances=dict(rollout.instances),
            quotas=dict(rollout.quotas),
        )

    def _build_stage_field(self, step: RolloutStep) -> dict:
        """Return the step's stage field with a bump added for every instance in the current N_z."""
        field =dict(self.rollout.stage_fields[step.stage])
        self.ledger.active_target_id = step.target_id
        repulsors = list(field.get("repulsors", []))
        existing_ids = {r.get("id") for r in repulsors}
        for inst_id in sorted(self.ledger.non_target_ids()):
            if inst_id in self.rollout.instance_regions and inst_id not in existing_ids:
                repulsors.append({"id": inst_id, **self.rollout.instance_regions[inst_id]})
        field["repulsors"] = repulsors
        return field

    def run_all(self) -> tuple[list[ReplayStepResult], TaskLedger]:
        """Replay every step in order.

        Returns:
            The per-step results and the final stage ledger.
        """
        results: list[ReplayStepResult] = []
        for step in self.rollout.steps:
            field = self._build_stage_field(step)
            chunk = self.policy.predict(step.state)
            selected, report = decide(field, step.state, chunk, cfg=self.rollout.config)
            active_non_targets = tuple(r["id"] for r in field.get("repulsors", []) if "id" in r)
            # Measure Phi_z on the chunk that would run: the selected one, or the proposal on a re-query.
            evaluated_chunk = selected if selected is not None else chunk
            phi_peak = max(
                float(evaluate(field, evaluated_chunk.state(i).as_vector())["non_target_barrier"])
                for i in range(len(evaluated_chunk))
            )
            if step.release_confirmed and step.target_id is not None:
                self.ledger.record_completion(step.target_id)
            results.append(
                ReplayStepResult(
                    step_index=step.step_index,
                    stage=step.stage,
                    mode=report["mode"],
                    reason=report["reason"],
                    expected_mode=step.expected_mode,
                    detour_goal=report.get("detour_goal"),
                    selected_chunk=selected,
                    active_non_target_ids=active_non_targets,
                    non_target_barrier_peak=phi_peak,
                )
            )
        return results, self.ledger


def _validate_field_spec(path: Path, cfg: ArbitrationConfig) -> None:
    """Print a summary of a compiled task-field JSON file, with the potential at each stage goal.

    Raises:
        ValueError: If the file contains no stages.
    """
    spec = json.loads(path.read_text(encoding="utf-8"))
    stages = spec.get("stages", [])
    if not stages:
        raise ValueError(f"No stages found in field spec: {path}")
    print(f"Validated field spec: {path} | task={spec.get('task')} | stages={len(stages)}")
    print(
        f"Runtime config: horizon={cfg.horizon}, tau={cfg.potential_tolerance}, "
        f"epsilon={cfg.bump_epsilon}, t_budget={cfg.translation_budget_m:.3f}m, "
        f"r_budget={np.rad2deg(cfg.rotation_budget_rad):.1f}deg"
    )
    for idx, st in enumerate(stages):
        field = st.get("field")
        arm = st.get("arm", "active")
        prompt = st.get("prompt", "")
        if not field or field.get("active", True) is False or field.get("goal") is None:
            print(f"  [{idx:02d}] {st['name']:<24s} arm={arm:<6s} field=OFF (policy control) | prompt={prompt!r}")
            continue
        goal = np.asarray(field["goal"], dtype=float)
        goal_eval = evaluate(field, goal)
        ws = field.get("workspace", {})
        rep_ids = [r.get("id", "bump") for r in field.get("repulsors", [])]
        print(
            f"  [{idx:02d}] {st['name']:<24s} arm={arm:<6s} field=ON  goal={np.round(goal, 3).tolist()} "
            f"W_k={ws.get('radius', ws.get('half_extents'))} bumps={rep_ids} "
            f"V(goal)={goal_eval['value']:.4f} | prompt={prompt!r}"
        )


def main() -> None:
    """Command-line entry point: replay a rollout, or validate a compiled task field with ``--field-spec``."""
    default_rollout = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "count_fruit_rollout.json"
    parser = argparse.ArgumentParser(description="Run an offline COMPASS rollout or validate a compiled field spec.")
    parser.add_argument("--rollout", type=Path, default=default_rollout, help="Path to offline rollout JSON.")
    parser.add_argument("--field-spec", type=Path, default=None, help="Optional compiled field JSON to validate.")
    parser.add_argument("--mode", choices=("sequential", "nearest_state"), default="sequential", help="Replay lookup mode.")
    parser.add_argument("--horizon", type=int, default=30, help="Chunk horizon H.")
    parser.add_argument("--tau", type=float, default=0.02, help="Potential tolerance tau in Eq. 3.")
    parser.add_argument("--epsilon", type=float, default=0.05, help="Inactive bump threshold epsilon.")
    parser.add_argument("--translation-budget", type=float, default=0.10, help="Translation budget (m) per chunk.")
    parser.add_argument("--rotation-budget-deg", type=float, default=15.0, help="Rotation budget (deg) per chunk.")
    parser.add_argument("--dry-run", action="store_true", help="Validate field spec without robot connection.")
    args = parser.parse_args()

    if args.field_spec is not None:
        cfg = ArbitrationConfig(
            horizon=args.horizon,
            potential_tolerance=args.tau,
            bump_epsilon=args.epsilon,
            translation_budget_m=args.translation_budget,
            rotation_budget_rad=float(np.deg2rad(args.rotation_budget_deg)),
        )
        _validate_field_spec(args.field_spec, cfg)
        return

    rollout = OfflineRollout.load(args.rollout)
    policy = FakeReplayPolicy(rollout, mode=args.mode)
    results, ledger = ReplayFieldRunner(rollout, policy).run_all()

    print(f"Task: {rollout.task} | Instruction: {rollout.instruction!r} | Mode: {args.mode}")
    for res in results:
        extras = []
        if res.detour_goal is not None:
            extras.append(f"detour={[round(v, 3) for v in res.detour_goal]}")
        if res.active_non_target_ids:
            extras.append(f"N_z={list(res.active_non_target_ids)}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        print(f"  [{res.step_index:02d}] {res.stage:<20s} -> {res.mode:<6s} [{res.reason}]{suffix}")

    n_policy = sum(1 for r in results if r.mode == "policy")
    n_field = sum(1 for r in results if r.mode == "field")
    print(
        f"Summary: {len(results)} chunks ({n_policy} policy, {n_field} field) | "
        f"counts={ledger.counts} | complete={ledger.is_complete()} | non_target_ids={sorted(ledger.non_target_ids())}"
    )


if __name__ == "__main__":
    main()
