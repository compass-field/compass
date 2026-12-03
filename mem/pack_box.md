# Judgment Reference: Pack Box

## Key Compilation Rules

1. **Fixed full-list policy prompt (Paper Supp. 9.4):**
   Translate the requested target order `[o_1, ..., o_m]` into a single training-vocabulary prompt (e.g., `"Put green tube, pink tube and yellow duck in the box."`) and keep this **identical prompt across all stages**. Do not update the prompt dynamically per object—the task field alone enforces the sequential order.
2. **Where field guidance is active (Supp. 11.1):**
   - **Pre-grasp transit (`approach_<i>`):** Field ACTIVE on the active arm. Put the attraction well $(p_k^\ast, R_k^\ast)$ on the $i$-th requested object (`tolerance=[0.06, 0.06, 0.06]`, `workspace.radius=0.07`), clearance barriers (`0.01 m`) on the table and box walls, and $C^2$ non-target bumps $\phi_j$ on all remaining out-of-order objects and distractors.
   - **Contact grasp & box release (`place_<i>`):** Once inside $W_k$ (6–8 cm around the object or box slot), hand full control to $\pi_{0.5}$ (`workspace` repair only on small exits). No VLM queries occur during execution.
3. **Transition predicates $E_k$ & recovery:**
   - Leave `approach_<i>` when measured position enters $W_k$ (`grasp_contact_predicate` confirms contact closure + lift before switching to placement).
   - Advance from `place_<i>` only on `release_in_region_predicate` inside the box interior; never treat `UNKNOWN` as packed. If empty grasp or timeout occurs, transition to pre-grasp clearance recovery within the retry budget.

See [`pack_box_ref.py`](pack_box_ref.py) for the executable reference builder.
