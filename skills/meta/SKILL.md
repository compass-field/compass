---
name: compass-on-a-new-task
description: Take the COMPASS paper and a new task, on a real robot or in a simulation benchmark where a frozen visuomotor policy runs, and by exploration and iteration with the user produce the task's fine skill (its compiled task field). Assumes nothing about the task, the robot or the benchmark.
---

# COMPASS on a New Task

## Inputs and Outcome

The inputs are the method ([paper](https://compass-field.github.io/static/paper/COMPASS.pdf), Sec. 3 and
Supp. 6-8), a task, an environment in which a frozen visuomotor policy runs (a real robot or a simulation
benchmark), and a user to work with. Nothing about the task is assumed.

The outcome is the task's **fine skill**: the paper's per-task skill document, built "from the task
description, a few demonstrations, and brief autonomous exploration", together with what compiles a task
field for each new layout and runs the policy under it, and a measured comparison against the base policy.
The field supplies what the task demands beyond contact (which object, how many times, in what order, when),
so a fine skill brings a task toward the policy's own contact success: the rate at which it completes a grasp
or a press once it starts next to the object.

This skill describes how the work proceeds, which decisions belong to the user, and what holds at delivery.
Stages, potential terms and thresholds depend on the task and the policy and are learned from trials.

## Two Starting Points

The paper organizes a skill document in four layers (Supp. 7.3): core interface rules, the robot embodiment
and its calibration, reusable task-family templates, and task-specific semantics. The first three are shared
by all tasks of an environment; only the fourth is new for each task.

- **The environment already has its shared layers.** The real-world tasks under [`../real`](../README.md)
  share the field runtime in `compass/` and the builders in `mem/`; the RoboMME tasks share the benchmark
  layer [`../sim/robomme`](../sim/robomme/SKILL.md) and the runtime in `sim/robomme`. Go to *A New Task*.
- **The environment is new** (a new robot, or a new benchmark). Build its shared layers first
  (*A New Environment*), then continue with the task.

## How to Work

- **Explore, then build.** Try something small, look at what happened (records, frames, videos), form one
  hypothesis, change one thing, try again.
- **Work with the user.** Report at natural points: after the first base-policy trials, after the policy
  tests, after the first working field, before the final comparison, and at the interval the user asks for.
  Bring the decisions listed below with a recommendation, and continue with everything that does not depend
  on the answer.
- **Report precisely.** Every number states which layouts it comes from and which side (policy or field)
  performed each contact.

## Real Robot and Simulation

The procedure is the same; what a trial costs and how it is judged differ.

| | Real robot | Simulation benchmark |
| --- | --- | --- |
| Judging a trial | The user, the transition predicates and the visual checker | The benchmark's automatic evaluator |
| Cost of a trial | Robot time; every motion is the user's decision; exploration is brief and supervised | Free; unlimited resets; iterate on a development set |
| Perception | Promptable segmenter and monocular depth, lifted to the robot frame with the camera-robot calibration (Supp. 7.1-7.2) | The benchmark's cameras, with depth where it is provided as a sensor |
| Checking a compiled field | Project it onto the head-camera image and inspect it before the robot moves (Supp. 7.3) | The same projection, and replay of recorded runs |
| Layouts kept for the comparison | Test layouts that were not used during development | Held-out episodes |
| Privileged information | None exists | Exists in the simulator and is never used |

## A New Environment

Done once per robot or benchmark; the result is the shared layer every later task starts from.

1. **Read the paper for the interface.** What the field decides (stages, targets, non-target regions,
   ledger, transition predicates, stage prompts), what stays with the policy (contact-rich manipulation
   inside the policy workspace $W_k$), and what the agent does once per task, once per layout, and never
   during control.
2. **Run the policy unchanged** on a few layouts and compare with its known success.
3. **Test the policy before designing a field.** Place the end-effector and release control to the policy:
   from which poses does it complete a grasp or a press, how does that vary with distance and lateral
   offset, how does it behave next to a look-alike object, how much does its timing vary, how does it
   respond to a prompt that names a single step. The measurements set the hand-over pose and the policy
   workspace, and show which objects need a non-target region.
4. **Connect the field runtime** (chunk test, bounded correction with detour, policy workspace, stage
   ledger) to the environment's observations and actions, and record every chunk decision, stage geometry
   and step so that a trial can be replayed and drawn.
5. **Package the shared layer:** setup, calibration, library reference, ground rules, and after the first
   few tasks, worked examples.

## A New Task

1. **Task contract.** The instruction, what counts as success (the user's definition, or the evaluator's
   rules read from the benchmark source), what is known before the first action, what appears only during
   execution, and which objects look alike.
2. **Base policy.** Collect the frozen policy's failures on a few layouts and group them by cause (wrong
   object, wrong count, wrong order, timing). The field is built against these causes.
3. **Compile-time and run-time information.** What the initial scene and the instruction show is decided by
   the per-layout compile step; what a demonstration shows is compiled with the help of a tracker; what
   changes or appears during execution is detected by a predicate compiled into the field.
4. **Stages.** One stage per decision the field takes over: a goal at the hand-over pose, a policy
   workspace, non-target regions on everything the stage must not touch, a stage prompt in the policy's
   training vocabulary, and a transition predicate from measured feedback. Terms are added selectively, only
   for observed failure causes.
5. **Verify, run, iterate.** Check the compiled field on the image, run it, read the records, change one
   thing. In simulation iterate on the development set; on a robot agree each batch of trials with the user.
6. **Compare.** On layouts kept aside, once: the base policy, the COMPASS-language and COMPASS-waypoint
   interfaces, and COMPASS.

## Decisions That Belong to the User

Raise these early, each with a recommendation.

| Decision | Default |
| --- | --- |
| Robot motion | On a real robot nothing moves without the user's go-ahead for that batch of trials |
| What counts as privileged information | Only what a real robot has (cameras, depth as a sensor, calibration, proprioception, kinematics); in simulation, no simulator state for control or for calibration |
| Cues an environment renders into the camera image | May be used: the observation budget equals that of the policy and of the other methods compared |
| Contact | Belongs to the policy inside $W_k$; COMPASS (fixed $W_k$) and COMPASS (adaptive $W_k$) are reported side by side with the share of contacts made by each side |
| Who compiles a layout | The model, as in the paper; tools prepare evidence and cross-check; one model for all results of a comparison |
| Stage prompts | One prompt per stage in the policy's training vocabulary |
| Reporting | The comparison arms, the layouts kept aside, where results are shown, and the interval of progress notes |

## Delivery Conditions

- The fine skill runs on a fresh layout with a fixed sequence of commands: observe the layout, compile (one
  model decision per layout, before execution), run.
- Zero model queries during control; real-robot observations only.
- The skill document states what is shared by all layouts of the task and what the model decides per layout,
  in the format of the skills under [`../real`](../README.md) and [`../sim`](../README.md).
- The comparison covers every arm on layouts kept aside and reports which side made each contact and the
  compile cost per layout.
