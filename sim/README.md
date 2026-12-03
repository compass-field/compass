# Simulation Benchmark Interfaces

This directory contains the environment side of COMPASS on open simulation benchmarks: the task field
runtime, the runners and the per-layout compile step. The skills that use it are under
[`skills/sim/`](../skills/README.md), one fine skill per task.

The method is the one described in the paper. An agent compiles the instruction and the initial scene once
into a stateful task field. At run time the field tests every action chunk proposed by a frozen visuomotor
policy, executes admissible chunks, corrects deviations, and leaves contact-rich manipulation to the policy
inside each target's policy workspace $W_k$, with **zero VLM queries in the control loop**.

The first supported benchmark is [RoboMME](https://github.com/RoboMME/robomme_benchmark): sixteen
memory-dependent manipulation tasks (counting, remembering a demonstration, reacting to an event that
appears mid-episode, timing), run with a frozen $\pi_{0.5}$ base policy. Installation, the full run guide,
results and cost are in [`robomme/README.md`](robomme/README.md).

---

## Directory Structure

```text
robomme/
  field.py, runtime.py     # Single-arm task field (Eq. 2-5) and field-guided execution of the frozen policy
  stick_runtime.py         # The same for the robot that holds a stick
  perception.py            # 3D regions from the front RGB-D camera and its calibration
  prepare.sh               # Layout dumps: images, depth, regions, numbered overlay
  compile_task.sh          # Per-layout compile step: one model decision, cross-check, second call on a dispute
  arm.sh, heldout_arms.sh  # One arm of the comparison; every arm on the held-out episodes
  tasks/<task>.py          # Task field of one task (stages, ledger, transition predicates)
  tools/<task>/            # Task-specific evidence tools, cross-checks and compile drivers
  tests/                   # Unit tests of the chunk test (Eq. 3) and the correction (Eq. 4)
```

---

## Quick Start

The field depends only on `numpy`; its unit tests run without the simulator:

```bash
python sim/robomme/tests/test_field.py
```

Running a task requires the RoboMME environment and its $\pi_{0.5}$ policy server (see
[`skills/sim/robomme/references/setup.md`](../skills/sim/robomme/references/setup.md), and
[`robomme/README.md`](robomme/README.md) for step-by-step installation):

```bash
cd sim/robomme
export ROBOMME_PYTHON=/path/to/robomme-env/bin/python
export ROBOMME_POLICY_REPO=/path/to/robomme_policy_learning

bash prepare.sh PickXtimes 0-11                          # layout dumps: images, depth, 3D regions, overlay
bash compile_task.sh PickXtimes 0-11                     # one model decision per layout, before control
bash arm.sh PickXtimes 0-11 policy  pickxtimes_policy    # base policy
bash arm.sh PickXtimes 0-11 strict  pickxtimes_fixed     # COMPASS (fixed W_k)
bash arm.sh PickXtimes 0-11 contact pickxtimes_adaptive  # COMPASS (adaptive W_k)
```

Each run records, per episode, the chunk decisions, the stage geometry, a per-step trace and a video, so
that an episode can be replayed with the field drawn on it.

---

## Evaluation Protocol

- **Observations.** The field uses real-robot observations only (RGB, depth as a sensor, camera
  calibration, proprioception, kinematics). Simulator state is never read, neither for control nor for
  calibration.
- **Compilation.** One model decision per layout, made before control by a single model for all results of
  a comparison. Detectors and trackers prepare the evidence and cross-check the decision.
- **Episodes.** Episodes 0-11 of each task form the development set; episodes 12-49 are held out and run
  once.
- **Arms.** Base policy, COMPASS-language, COMPASS-waypoint, COMPASS (fixed $W_k$) and COMPASS (adaptive
  $W_k$), as in the paper's interface comparison.
