---
name: video-place-button
description: Compile a placement field for RoboMME VideoPlaceButton (place the named cube on the disk it was dropped on right before or after the button press in the demonstration video) from the demonstration and the reset layout, and run it on the frozen pi0.5 policy.
---

# VideoPlaceButton

**Capability focus:** Memory of a demonstration: which of several identical disks received the cube right before
or after the button press, followed through an exchange of disk places that comes after it.
**Task module:** `sim/robomme/tasks/videoplacebutton.py` (`VideoPlaceButtonField`)  ·  **Benchmark source:** `robomme_env/VideoPlaceButton.py`

## Task Contract
- Instruction: "watch the video carefully, then place the <colour> cube on the target right <before|after> the
  button was pressed".
- Scene: purple-and-white ring disks (8 cm across, top at 9 mm), red / green / blue cubes (one per colour), a
  button. Easy: 1 cube, 3 disks; medium: 3 cubes, 4 disks; hard: as medium, plus one exchange of two disks.
- Demonstration (before control): pick the cube -> drop it on a first disk -> press the button -> pick -> drop it
  on a second disk -> pick -> put it down on the bare table -> (hard) two disks exchange places by sliding.
  "Before" names the first disk, "after" the second.
- Success: the named cube is picked (centre above 0.05 m, grasped), then released within 0.05 m (xy) of the
  right disk (not grasped, cube below 0.2 m, TCP above 0.05 m). No button press is needed. Step limit 1300.
- Failure: picking up another cube; the same release condition met at any other disk.
- Known at reset: the instruction, the reset frame and every demonstration frame. Nothing new appears later.
- Look-alikes: the disks, which are identical.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON**: target 5 cm above the named cube; non-target bumps on the other cubes (cube + 2 cm, half-height 7 cm) and the button (half 4 x 4 x 7 cm); gripper term open | 6 cm cylinder around the target, z <= 0.30 m | instruction | fingers hold a cube (opening 0.010-0.033) for 5 steps and the gripper rose 3 cm -> `place`; ledger: grasp and who closed |
| `place` | **ON**: target over the compiled disk at z 0.099; low bumps on the other disks (half 5.5 x 5.5 x 5 cm at table height: the evaluator's 5 cm radius plus 5 mm), bumps on the other cubes and the button; gripper term closed | 3 cm cylinder around the target, z <= 0.30 m, guard 0.5: any release inside it lands within 5 cm of the disk | instruction | gripper opened within 5 cm of the disk -> `retreat` (ledger: release); opened elsewhere -> `pick` at the release point; closed on nothing -> `pick` |
| `retreat` | **ON**: target 10 cm above the release point; bumps on the other cubes and the button; gripper term keeps the gripper open | 4 cm cylinder, z <= 0.40 m | instruction | episode ends at the evaluator's success |

Ledger $m$: grasps (closed by the policy, by the policy at the grasp pose, or by the field) and releases (xy
error to the disk, distance to the nearest other disk, released by the policy or the field).

Recovery stages:
- **Pick retry ladder:** after two departures from $W_k$ without a grasp, the field brings the open gripper to the
  grasp pose and hands over again (the policy closes). With adaptive $W_k$ the next level is an empty $W_k$ in which
  the field closes the gripper and lifts 8 cm.
- **Place timeout:** after 64 steps holding the cube within 3 cm (xy) of the disk, the field lowers it over the
  disk to its grasp height plus 1.2 cm and opens (release over the placement goal).

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump:** `prepare.sh` writes the reset frame, `overlay.png`, the region table and the demonstration
   (`demo.npz` with RGB-D frames, `demo_sheet.png`) to `$O/resets/VideoPlaceButton/ep<i>/`.
2. **Evidence tool** (`tools/videoplacebutton/prepare_extra.py` -> `place_tracks.py`, demonstration RGB-D only):
   disks are purple regions below 2 cm, fragments within 3 cm merged, sizes normalised by the squared camera
   distance; disk tracks over all frames, with the exchange read from the two initial places left empty longest
   while disks move (cross-read by frame-by-frame following); rests of the named cube (still at cube height for at
   least 6 frames) and the disk track under each. Writes `vpb_tracks.txt` / `vpb_tracks.json` and
   `vpb_track_sheet.jpg` (key frames with disk track ids and cube rests).
3. **Model decision** (`tools/videoplacebutton/model_compile.py`; prompt `compile_prompt.md`, schema
   `compiled.schema.json`, extra inputs in `compile.json`: `demo_sheet.png`, `vpb_track_sheet.jpg`,
   `vpb_tracks.txt`): `target_cube`, `place_target` (the disk to place on, after the exchange), `other_targets`,
   `non_target_cubes`, `button` (region ids), `tracker_agrees`, `notes`.
4. **Cross-check and second call** (same driver): the target region has the instruction's colour, the disks bound
   are the disk regions of the table, the other cubes and the button are regions of their kind, `place_target`
   equals the tracker's choice (when it has one), `tracker_agrees` is true. Any difference goes to
   `disagreement.txt` and one second model call, whose answer is used.
5. **Disk positions** (`attach_xy.py`): `place_xy` is the tracker's disk centre nearest the model's
   `place_target` region (within 4 cm, else that region's centre), `other_disk_xy` the other tracker disks;
   `compiled.json` also records `decided_by: "model"` and the cross-check. Positions only: the disk is the model's.
6. **Layout verification at run time:** the runner refuses the episode if any reset region moved by more than 5 mm;
   the field refuses a decision not made by the model.

## Runtime Perception (No Model Calls)
- **Cube re-localisation** (front RGB-D frame, before each `pick` query while the gripper is at least 3 cm above
  the cube top): the raised region of the cube's colour nearest the believed position; the belief moves when the
  region is at least 8 mm away. After a release off the disk the belief is the release position.

## Deliverable Format
Files: `skills/sim/robomme/videoplacebutton/`: `compile_prompt.md`, `compiled.schema.json`, `compile.json`,
`opts.json`; `sim/robomme/tools/videoplacebutton/`: `prepare_extra.py`, `place_tracks.py` (evidence tool),
`model_compile.py` and `attach_xy.py` (compile driver).
```
cd sim/robomme
source paths.sh                                       # $O runs root, $PY interpreter
bash prepare.sh VideoPlaceButton 0-49                 # layout dumps + demonstration tracker into $O/resets/VideoPlaceButton/ep<i>/
COMPILE_MODEL=gpt-6.1-sol python3 tools/videoplacebutton/model_compile.py $O/resets/VideoPlaceButton 0-49
                                                      # model decision, cross-check, second call on a dispute, disk positions
bash arm.sh VideoPlaceButton 0-49 <arm> <out>         # arm: policy | language | waypoint | strict | contact
```
`strict` runs **COMPASS (fixed $W_k$)** (the policy makes every contact), `contact` runs **COMPASS (adaptive $W_k$)**.

| Option | Delivered | Meaning |
| --- | --- | --- |
| `field_contact` | true (default) | allows the field-closing level of the retry ladder; with a fixed $W_k$ the runtime stops the ladder at the re-hand-over either way |
| `place_radius`, `guard` | 0.03, 0.5 | radius and guard of the place workspace |
| `relocalise_cube`, `retreat` | true, true | cube re-localisation; `retreat` stage after a release on the disk |

## Notes
- Compile with `model_compile.py`, not `compile_task.sh`: the field runs only decisions that carry
  `decided_by: "model"` and the tracker's disk positions.
- The tracker needs the demonstration frames that `prepare.sh` stores in `demo.npz`; it reads the benchmark's
  fixed demonstration order (first rest on a disk = before the press, second = after) and at most one exchange.
- `model_compile.py` takes the model, parallel calls, timeout and retries from `COMPILE_MODEL`, `COMPILE_JOBS`,
  `COMPILE_TIMEOUT`, `COMPILE_RETRIES`, as `compile_task.sh` does.
