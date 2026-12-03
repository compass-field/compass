# Judgment Reference: Puzzle

## Key Compilation Rules

1. **Piece filtering, assembly ordering & mating orientation:**
   From $o_0$, separate the 2–5 true puzzle pieces from the 2–4 incompatible distractor pieces, determine the feasible assembly sequence relative to the anchor piece held by the left arm, and compute each piece's pick pose and mating pose $(p_k^\ast, R_k^\ast)$.
2. **Where field guidance is active (Supp. 11.1):**
   - **Pre-grasp transit (`approach_pick_<id>`):** Field ACTIVE on the right arm. Use concave `footprint_prism` obstacles / $C^2$ repulsors on all distractor pieces and unpicked target pieces so XR1 never drifts toward an incompatible piece; `find_detour_goal` routes cleanly around blocking pieces.
   - **Approach to mating slot (`approach_slot_<id>`):** Field ACTIVE on the right arm with both position well $p_k^\ast$ and $\mathrm{SO}(3)$ orientation term `orientation` ($\lambda_R \in [0.25, 2.0]$, $\theta_{\text{tol}} \in [10^\circ, 45^\circ]$) so the carried piece arrives aligned with its slot before contact.
   - **Tab seating & grasping inside $W_k$:** Once inside $W_k$ (6–8 cm), XR1 retains full 6-DoF control for physical tab insertion while the left arm holds the anchor piece (`active=False`).
3. **Transition predicates $E_k$:**
   - Piece lifted (`grasp_contact_predicate`) $\to$ Piece seated & released at slot (`release_in_region_predicate` + visual alignment check).

See [`puzzle_ref.py`](puzzle_ref.py) for the executable reference builder.
