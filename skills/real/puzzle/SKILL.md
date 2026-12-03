---
name: puzzle
description: Compile a spatial planning and SO(3)-guided task field for assembling a jigsaw puzzle while avoiding distractor pieces, producing compiled_field.json and a runnable launch shell script.
---

# Puzzle

**Capability focus:** Spatial planning, assembly ordering, and mating orientation (Paper Sec. 4.1 and Supp. 9.2).
**Judgment & builder reference:** [`mem/puzzle.md`](../../../mem/puzzle.md) and [`mem/puzzle_ref.py`](../../../mem/puzzle_ref.py).

## Where Field Guidance Happens (Stage-by-Stage Control Map)

| Stage (per target piece $p_i$) | Active Arm | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Policy Prompt $\ell_k$ | Transition Predicate $E_k$ & Recovery |
| --- | --- | --- | --- | --- | --- |
| Anchor stabilization | Left arm | **OFF** — XR1 stabilizes anchor piece throughout trial | Full policy control | `"puzzle_piece_fit_lh."` | Held steady until assembly complete |
| `approach_pick_<p_i>` | Right arm | **ON** — Target well on piece $p_i$ handle; concave `footprint_prism` barriers + $C^2$ bumps on distractor pieces and unpicked pieces (`find_detour_goal` triggers if blocked) | `radius = 0.06` m around pick point; inside $W_k$, XR1 grasps piece handle unimpeded | `"puzzle_piece_fit_lh."` | `grasp_contact_predicate` (empty grasp retries pick) |
| `approach_slot_<p_i>` | Right arm | **ON** — Target well $(p_k^\ast, R_k^\ast)$ above slot with $\mathrm{SO}(3)$ mating orientation penalty (`weight = 1.0`, `tolerance_rad = 20 deg`); **OFF inside $W_k$** so XR1 performs contact-rich tab seating unimpeded | `radius = 0.06` m over mating slot | `"puzzle_piece_fit_lh."` | `release_in_region_predicate` + seating check $\to$ `TaskLedger.record_completion(p_i)` |

## Compilation Pipeline (Offline Once Before Execution)

1. **Filter & sequence pieces:** Identify valid puzzle pieces vs. distractors from $o_0$, choose assembly sequence relative to the anchor, and compute mating $(p_k^\ast, R_k^\ast)$.
2. **Ground 3D extents & concave contours:** Lift masks with `compass.perception.lift_mask_to_3d` so irregular distractor contours use `footprint_prism` SDFs.
3. **Compile stages & mating poses:** Call `mem/puzzle_ref.py::build_puzzle_spec(...)`.
4. **Verify overlay:** Project compiled slots and distractor footprints via `compass.perception.project_field_to_image`.

## Deliverable Format (Required Agent Output)

Output **`compiled_field.json`** (from `build_puzzle_spec`) and an executable **`run_puzzle.sh`**:

```bash
#!/usr/bin/env bash
set -euo pipefail

# Compiled offline by COMPASS agent for Puzzle
TASK="puzzle"
FIELD_SPEC="compiled_field.json"
BACKEND="${BACKEND:-offline}"
POLICY_PROMPT="puzzle_piece_fit_lh."
HORIZON=30
TAU=0.02
EPSILON=0.05
T_BUDGET=0.10
R_BUDGET_DEG=15.0

python -m compass.run \
  --field-spec "$FIELD_SPEC" \
  --backend "$BACKEND" \
  --horizon "$HORIZON" \
  --tau "$TAU" \
  --epsilon "$EPSILON" \
  --translation-budget "$T_BUDGET" \
  --rotation-budget-deg "$R_BUDGET_DEG"
```
