# Judgment Reference: Pack Earphone

## Key Compilation Rules

1. **Per-set instance binding (no mismatched case insertion):**
   Each earphone set consists of `(case, left_earbud, right_earbud)`. Extra distractor earbuds (e.g. black earbuds) and earbuds belonging to *other* sets must never be cleared until their own set becomes active.
2. **Sharp separation of Field-Guided Approach vs. Policy-Only Contact (Supp. 11.1):**
   In physical trials, 865/1,407 corrections occur purely during pre-contact approach; **all 5,030 chunks during case opening, earbud slot insertion, and lid closing execute unimpeded under XR1**:
   - `approach_case_<i>` (**Right arm, Field ON**): target well on `set_i.case`, $C^2$ repulsors on other sets' cases (`set_j.case`).
   - `pick_open_case_<i>` (**Right arm, Field OFF / `active=False`**): XR1 picks and holds the case open unimpeded.
   - `approach_earbud_<i>_<1,2>` (**Left arm, Field ON**): target well on the matching earbud, $C^2$ repulsors on other sets' earbuds, distractor earbuds, and already-packed cases.
   - `insert_earbud_<i>_<1,2>` & `close_place_case_<i>` (**Field OFF / `active=False`**): XR1 completes tight slot seating and lid closing with zero field interference.
3. **Transition predicates $E_k$:**
   - Case opened (`appearance_check_predicate` on wrist/head view) $\to$ Earbud grasped (`grasp_contact_predicate`) $\to$ Seated in matching slot (`release_in_region_predicate` + visual check) $\to$ Lid closed and case placed back on table.

See [`pack_earphone_ref.py`](pack_earphone_ref.py) for the executable reference builder.
