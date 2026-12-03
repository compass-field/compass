---
name: pack-box
description: Compile a sequential task field for packing 3–6 tabletop objects into a box in the exact requested order, producing compiled_field.json and a runnable launch shell script.
---

# Pack Box

**Capability focus:** Instruction following and ordered target binding (Paper Sec. 4.1, Supp. 9.2 and Supp. 9.4).
**Judgment & builder reference:** [`mem/pack_box.md`](../../../mem/pack_box.md) and [`mem/pack_box_ref.py`](../../../mem/pack_box_ref.py).

## Where Field Guidance Happens (Stage-by-Stage Control Map)

| Stage (per object $i = 1 \dots m$) | Active Arm | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Policy Prompt $\ell_k$ | Transition Predicate $E_k$ & Recovery |
| --- | --- | --- | --- | --- | --- |
| `approach_<obj_i>` | Active arm | **ON** — Target well $(p_k^\ast, R_k^\ast)$ on object $i$, table & box-wall clearance barriers, $C^2$ bumps $\phi_j$ on remaining out-of-order objects $\{i+1 \dots m\}$ | `radius = 0.07` m around object $i$; inside $W_k$, $\pi_{0.5}$ executes grasping unimpeded | **Fixed full-list prompt** across all stages (Supp. 9.4) | `grasp_contact_predicate` (`TRUE` on contact closure + lift $\to$ advance; `FALSE` / timeout $\to$ retry pre-grasp) |
| `place_<obj_i>` | Active arm | **ON during carry** above box rim; **OFF inside $W_k$** for drop | `radius = 0.07` m above box interior | **Same fixed full-list prompt** | `release_in_region_predicate` inside box interior $\to$ `TaskLedger.record_completion(obj_i)` |

> **Key claim (Supp. 9.4):** COMPASS keeps one fixed training-vocabulary prompt listing all requested targets for the entire episode; ordering is enforced strictly by the compiled field, never by per-stage prompt switching.

## Compilation Pipeline (Offline Once Before Execution)

1. **Parse instruction:** Resolve user request $L$ into ordered object list `[obj_1, ..., obj_m]` and map it to one fixed training-vocabulary prompt $\ell$.
2. **Ground 3D geometry:** Using calibrated extrinsics (`compass.calibration.calibrate_arm`) and anchored depth (`compass.perception.anchor_depth_to_plane`), lift object and box masks into robot-frame 3D extents (`compass.perception.lift_mask_to_3d`).
3. **Assemble stages & predicates:** Call `mem/pack_box_ref.py::build_pack_box_spec(...)` (or follow its schema) to compile $V_z, W_k, E_k$.
4. **Visual self-verification:** Project compiled goals, $W_k$ rings, and bumps back onto the head image (`compass.perception.project_field_to_image`) before generating outputs.

## Output Parameters (Paper Table 3 & Table 4)

| Parameter | Key in JSON / Script | Typical Range |
| --- | --- | --- |
| Target tolerance $\Sigma_k$ | `field.tolerance` | `[0.06, 0.06, 0.06]` (4–8 cm) |
| Clearance margin $r_j$ | `field.clearance` | `0.008`–`0.012` m |
| Policy workspace $W_k$ | `field.workspace.radius` | `0.06`–`0.08` m |
| Chunk horizon $H$ | `HORIZON` | `30` frames |
| Potential tolerance $\tau$ | `TAU` | `<= 0.02` |
| Inactive bump threshold $\epsilon$ | `EPSILON` | `0.05` |
| Per-chunk translation / rotation budget | `T_BUDGET`, `R_BUDGET_DEG` | `0.05`–`0.20` m, `10`–`20` deg |

## Deliverable Format (Required Agent Output)

When asked to pack objects using this skill, output **two runnable artifacts**:

1. **`compiled_field.json`** matching `mem/pack_box_ref.py::build_pack_box_spec` output.
2. **`run_pack_box.sh`** filling in all compiled paths and Table 3/4 runtime parameters:

```bash
#!/usr/bin/env bash
set -euo pipefail

# Compiled offline by COMPASS agent for Pack Box
TASK="pack_box"
FIELD_SPEC="compiled_field.json"
BACKEND="${BACKEND:-offline}"   # "offline" runs closed-loop Algorithm 1 end-to-end; "dry-run" validates fields only
POLICY_PROMPT="Put manual toothbrush, electric toothbrush and toothpaste in the box."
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
