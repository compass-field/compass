---
name: pack-earphone
description: Compile a multi-set bimanual task field for packing 2–3 earphone sets while avoiding similar-looking distractors, producing compiled_field.json and a runnable launch shell script.
---

# Pack Earphone

**Capability focus:** Robustness to visually similar distractors (Paper Sec. 4.1, Supp. 9.2 and Supp. 11.1).
**Judgment & builder reference:** [`mem/pack_earphone.md`](../../../mem/pack_earphone.md) and [`mem/pack_earphone_ref.py`](../../../mem/pack_earphone_ref.py).

## Where Field Guidance Happens (Stage-by-Stage Control Map)

| Stage (per set $i$) | Active Arm | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Policy Prompt $\ell_k$ | Transition Predicate $E_k$ & Recovery |
| --- | --- | --- | --- | --- | --- |
| `approach_case_<i>` | Right arm | **ON** — Target well on `case_i`; $C^2$ bumps $\phi_j$ on other sets' cases | `radius = 0.06` m around `case_i` | `"pack earphone"` | `grasp_contact_predicate` on case lift |
| `pick_open_case_<i>` | Right arm | **OFF (`active: false`)** — Unimpeded XR1 case opening | Full contact control | `"pack earphone"` | `appearance_check_predicate` (open lid confirmed) |
| `approach_earbud_<i>_<1,2>` | Left arm | **ON** — Target well on matching earbud; $C^2$ bumps $\phi_j$ on other sets' earbuds, extra distractors, and packed cases | `radius = 0.06` m around active earbud | `"pack earphone"` | `grasp_contact_predicate` (empty grasp triggers retry) |
| `insert_earbud_<i>_<1,2>` | Left arm | **OFF (`active: false`)** — Unimpeded XR1 slot insertion (0/5,030 contact chunks modified in paper Supp. 11.1) | Full contact control | `"pack earphone"` | `appearance_check_predicate` (earbud seated in slot) |
| `close_place_case_<i>` | Right arm | **OFF (`active: false`)** — Unimpeded XR1 lid closing & table placement | Full contact control | `"pack earphone"` | `release_in_region_predicate` on table $\to$ protect closed case in $\mathcal{N}_z$ |

## Compilation Pipeline (Offline Once Before Execution)

1. **Bind earphone sets:** Group each charging case and its matching left/right earbuds; tag extra distractors.
2. **Ground 3D extents:** Lift head-camera masks via `compass.calibration` + `compass.perception.lift_mask_to_3d`.
3. **Compile selective stages:** Call `mem/pack_earphone_ref.py::build_pack_earphone_spec(...)` so bumps act *only* during pre-contact approach and contact stages run unconstrained under XR1.
4. **Visual verification:** Check overlay via `compass.perception.project_field_to_image`.

## Deliverable Format (Required Agent Output)

Output **`compiled_field.json`** (from `build_pack_earphone_spec`) and an executable **`run_pack_earphone.sh`**:

```bash
#!/usr/bin/env bash
set -euo pipefail

# Compiled offline by COMPASS agent for Pack Earphone
TASK="pack_earphone"
FIELD_SPEC="compiled_field.json"
BACKEND="${BACKEND:-offline}"
POLICY_PROMPT="pack earphone"
HORIZON=30
TAU=0.02
EPSILON=0.05
T_BUDGET=0.08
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
