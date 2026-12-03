---
name: count-fruit
description: Compile a quota-tracked task field for packing requested counts of fruit and vegetables into a held opaque bag, producing compiled_field.json and a runnable launch shell script.
---

# Count Fruit

**Capability focus:** Long-horizon category quota memory under visual occlusion (Paper Sec. 4.1, Supp. 9.2 and Supp. 11.1).
**Judgment & builder reference:** [`mem/count_fruit.md`](../../../mem/count_fruit.md) and [`mem/count_fruit_ref.py`](../../../mem/count_fruit_ref.py).

## Where Field Guidance Happens (Stage-by-Stage Control Map)

| Stage (per item) | Active Arm | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Policy Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- | --- |
| Held bag support | Left arm | **OFF** — $\pi_{0.5}$ holds opaque bag open throughout trial | Full policy control | Same fixed prompt | Held open until `TaskLedger.is_complete()` |
| `approach_<item_id>` | Right arm | **ON** — Target well on next requested item; dynamic non-target set $\mathcal{N}_z$ (`TaskLedger.non_target_ids()`) adds $C^2$ bumps & concave `footprint_prism` barriers on unrequested or quota-met categories | `radius = 0.07` m around item; once inside $W_k$, $\pi_{0.5}$ grasps & lifts unimpeded | Fixed training prompt matching requested items | `grasp_contact_predicate` (`TRUE` on closed contact + lift; `FALSE` triggers retry) |
| `place_<item_id>` | Right arm | **ON until bag $W_k$** — Target well over bag opening (`clearance = 0.01` m); unimpeded release inside bag | `radius = 0.07` m over bag opening | Fixed training prompt | `release_in_region_predicate` inside bag $\to$ `TaskLedger.record_completion(item_id)` dynamically adds excess category items to $\mathcal{N}_z$ |

## Compilation Pipeline (Offline Once Before Execution)

1. **Parse category quotas:** Initialize `TaskLedger(instances, quotas)` from $L$.
2. **Ground 3D produce extents & concave footprints:** Extract 3D bounding extents and `footprint_xy` contours via `compass.perception.lift_mask_to_3d` (for bananas, cucumbers, corn, etc.).
3. **Compile quota-linked stages:** Call `mem/count_fruit_ref.py::build_count_fruit_spec(...)`.
4. **Verify visually & dry-run:** Confirm overlay with `project_field_to_image` and validate via `python -m compass.replay`.

## Deliverable Format (Required Agent Output)

Output **`compiled_field.json`** (from `build_count_fruit_spec`) and an executable **`run_count_fruit.sh`**:

```bash
#!/usr/bin/env bash
set -euo pipefail

# Compiled offline by COMPASS agent for Count Fruit
TASK="count_fruit"
FIELD_SPEC="compiled_field.json"
BACKEND="${BACKEND:-offline}"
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
