# Judgment Reference: Count Fruit

## Key Compilation Rules

1. **Quota memory ledger $z = (k, m)$ (`TaskLedger`):**
   Packed fruit/vegetables disappear inside the deep opaque bag held by the left arm. Maintain exact per-category `quotas` and update `counts[category]` **only when `release_in_region_predicate` confirms a drop inside the bag**.
2. **Dynamic non-target set $\mathcal{N}_z$ & concave `footprint_prism` geometry:**
   - Whenever `remaining_quota(category) == 0`, every remaining tabletop instance of that category (plus any unrequested categories) automatically joins $\mathcal{N}_z$ (`TaskLedger.non_target_ids()`).
   - For elongated items (bananas, cucumbers, corn), attach `footprint_xy` extracted by `compass.perception.lift_mask_to_3d` so concave `footprint_prism` SDFs prevent accidental hits near curved stems/tips.
3. **Where field guidance is active (Supp. 11.1):**
   - **Pre-grasp transit (`approach_<id>`):** Field ACTIVE on the right arm with $C^2$ repulsors on $\mathcal{N}_z$ (and local-minima detours if an already-satisfied item blocks the straight path).
   - **Grasp inside $W_k$, lift, and bag drop (`place_<id>`):** Policy-controlled by $\pi_{0.5}$ inside $W_k$ (no field chunk modification once grasping/lifting/dropping into the bag).

See [`count_fruit_ref.py`](count_fruit_ref.py) for the executable reference builder.
