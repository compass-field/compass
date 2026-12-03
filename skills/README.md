# COMPASS Skills

Skills are organized in three levels, following the skill hierarchy of the paper (Supp. 7.3):

| Level | Location | Scope |
| --- | --- | --- |
| **Meta skill** | [`meta`](meta/SKILL.md) | Any task, on a real robot or in simulation: how an agent, working with the user, gets from the paper to the task's fine skill, building the shared layers first in a new environment |
| **Benchmark layer** | [`sim/robomme`](sim/robomme/SKILL.md) | One benchmark: embodiment, observations, field library, ground rules shared by its tasks |
| **Fine skill** | `real/<task>`, `sim/robomme/<task>` | One task: stage templates, prompts, potential terms and transition predicates shared by its layouts |

## Real-World Tasks (`real/`)

Each skill covers one of the four real-world tasks of the paper and defines its **stage-by-stage field activation map**, its **compilation procedure**, the **parameter schema** of Tables 3 and 4 of the paper, and its **deliverable contract**: a `compiled_field.json` and a `run_<task>.sh` launch script for the hardware-free `offline` and `dry-run` backends of `compass.run`. The table also links the control-split and memory notes of each task in `mem/`.

| Task | Skill | Control Split & Memory Notes | Base Policy |
| --- | --- | --- | --- |
| **Pack box** | [`pack_box`](real/pack_box/SKILL.md) | [`mem/pack_box.md`](../mem/pack_box.md) | $\pi_{0.5}$ |
| **Pack earphone** | [`pack_earphone`](real/pack_earphone/SKILL.md) | [`mem/pack_earphone.md`](../mem/pack_earphone.md) | XR1 |
| **Count fruit** | [`count_fruit`](real/count_fruit/SKILL.md) | [`mem/count_fruit.md`](../mem/count_fruit.md) | $\pi_{0.5}$ |
| **Puzzle** | [`puzzle`](real/puzzle/SKILL.md) | [`mem/puzzle.md`](../mem/puzzle.md) | XR1 |

## Simulation Tasks (`sim/`)

Each skill covers one task of a simulation benchmark and defines its **task contract**, its **stage-by-stage control map**, its **per-layout compilation pipeline** and its **deliverable format**; the code that runs it is in [`sim/`](../sim/README.md). The table lists the sixteen RoboMME skills, all run with a frozen $\pi_{0.5}$ base policy, and the capability the field supplies in each task:

| Task | Skill | Capability Supplied by the Field |
| --- | --- | --- |
| **PickXtimes** | [`pickxtimes`](sim/robomme/pickxtimes/SKILL.md) | Repetition count and instance selection |
| **BinFill** | [`binfill`](sim/robomme/binfill/SKILL.md) | Per-colour quotas with objects revealed mid-episode |
| **SwingXtimes** | [`swingxtimes`](sim/robomme/swingxtimes/SKILL.md) | Alternating targets and landing count |
| **StopCube** | [`stopcube`](sim/robomme/stopcube/SKILL.md) | Timing a press on a moving object's k-th pass |
| **PickHighlight** | [`pickhighlight`](sim/robomme/pickhighlight/SKILL.md) | Binding targets from a transient highlight |
| **VideoUnmask** | [`videounmask`](sim/robomme/videounmask/SKILL.md) | Binding hidden objects from a demonstration |
| **VideoUnmaskSwap** | [`videounmaskswap`](sim/robomme/videounmaskswap/SKILL.md) | Tracking hidden objects through a demonstration |
| **ButtonUnmask** | [`buttonunmask`](sim/robomme/buttonunmask/SKILL.md) | Binding hidden objects seen only before they are covered |
| **ButtonUnmaskSwap** | [`buttonunmaskswap`](sim/robomme/buttonunmaskswap/SKILL.md) | Tracking hidden objects through swaps during control |
| **VideoRepick** | [`videorepick`](sim/robomme/videorepick/SKILL.md) | Re-identifying a demonstrated instance among identical objects |
| **VideoPlaceButton** | [`videoplacebutton`](sim/robomme/videoplacebutton/SKILL.md) | Recalling a placement relative to an event |
| **VideoPlaceOrder** | [`videoplaceorder`](sim/robomme/videoplaceorder/SKILL.md) | Recalling a placement order through an exchange of identical disks |
| **MoveCube** | [`movecube`](sim/robomme/movecube/SKILL.md) | Reproducing a demonstrated manner of moving an object |
| **InsertPeg** | [`insertpeg`](sim/robomme/insertpeg/SKILL.md) | Demonstrated grasp end and insertion side; alignment of the carried peg with the hole |
| **PatternLock** | [`patternlock`](sim/robomme/patternlock/SKILL.md) | Ordered node sequence from a demonstration (stick tool) |
| **RouteStick** | [`routestick`](sim/robomme/routestick/SKILL.md) | Route with demonstrated passing sides (stick tool) |

Every skill is run as **COMPASS (fixed $W_k$)** and **COMPASS (adaptive $W_k$)**; StopCube and InsertPeg also deliver an empty-$W_k$ setting for their press and insert stages (`opts_empty.json`).

Symlinks under [`.agents/skills/`](../.agents/skills) point to the meta skill, the four real-world task directories and the RoboMME benchmark layer, so that coding agents discover them.
