# Offset-from-Rest Verlet Spring Chain

**Summary**: Deterministic 2D spring-chain solver for secondary parts that simulates only the offset from the drawn rest pose, so frame 0 matches the approved frame exactly and identical inputs give identical bakes.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(h.2) steps 4–6, §(h.4) `secondary_motion.json`, Evidence #19
**Last updated**: 2026-12-14

---

## State and inputs

- Chain of 4–8 nodes in parent-local pixels; rest positions = the drawn shape (already "contains" gravity).
- Parent joint transform per frame from `motion_keyframes.json`.
- Params per chain: `stiffness`, `damping`, `inertia`, `max_bend_deg`, `wind_scale`, `colliders`.

## Step (fixed 120 Hz = 5 substeps per 24 fps frame)

1. Inertial force on each node = −`inertia` × parent acceleration (world → parent-local).
2. Seeded wind noise × `wind_scale` (seed from the bake; **no** wall-clock or frame-time input).
3. Verlet integrate the **offset**: `o_new = o + (o − o_prev)·(1 − damping) + a·dt²`.
4. Spring toward rest: `o_new −= stiffness · o_new`.
5. Fixed number of constraint iterations: segment lengths (position-based distance), per-joint `max_bend_deg`, optional capsule colliders. Node 0 stays pinned.
6. float64 throughout (NumPy).

At frame 0 the parent is at rest ⇒ offset 0 ⇒ render equals the Gate 1 frame.

## Bake & determinism

`input_hash = sha256(motion keyframes + chain params + seed + solver constants)`. Identical hash ⇒ identical `secondary_motion.json`. Optional `override_keys` add hand-keyed offset curves on top. Format: [[patterns/contracts/motion-json]].

## Tests to write

Frame-0 identity; settle to zero offset after the parent stops; same hash ⇒ byte-identical bake; no explosion under a step input.

## As implemented (TASK-026, 2026-12-15)

Code: `layered_engine/motion/secondary.py`, CLI `lve secondary <project> <shot> [--chains FILE] [--seed N]`, validator `contracts.validate_secondary_motion`, 20 tests in `tests/test_secondary.py`. Output goes to `shots/<id>/motion/secondary_vNNN/secondary_motion.json` (+ `report.json`); a bake whose `input_hash` equals the newest version's writes nothing new.

- **Inertia is the parent's acceleration, not its velocity.** Each node feels `-inertia × a`, where `a` is the acceleration of the node's *rest point as carried by the parent* (world, then rotated into parent axes). So a character walking at constant speed gives zero offset; the hair lags only while the parent speeds up, slows down or turns, which is what a lock of hair does. Because it is per node, a turning head throws the tip more than the root.
- **The parent is sampled at the substeps**, from the same splines the renderer uses at fractional frames (`articulated.pose_for_frames`), so there is no 24 fps staircase in the force. The first and last samples assume no acceleration (a clip that starts mid-move has no jolt).
- **Frame 0 is exactly zero by construction**: the state starts at zero and frame 0 is written as `0.0` (never `-0.0`), whatever the parent is doing. Offsets are also zero at every frame when nothing moves (the constraint maths reproduces the rest lengths bit for bit).
- **Defaults** (per 1/120 s step): `stiffness 0.01` (≈1.6 Hz spring), `damping 0.05`, `inertia 0.8`, `max_bend_deg 60`, `wind_scale 0`. Stiffness is the fraction of the offset pulled back each substep, so 0.01 is slow and floppy; 0.05 is stiff.
- **Constraints**, 8 passes per substep: bend limit (segment 0 against its rest direction, the others against the rest turn), segment length, capsule colliders `{a, b, radius}` in parent pixels. **Then one exact reprojection** that puts every node one rest length from the one before along the direction it has. Eight Gauss-Seidel passes alone left up to 4.5 % stretch after a violent step input; with the reprojection stretch is below 1e-6 and the bends are unchanged.
- **Wind**: random knots 3 times a second (seeded from `sha256(seed:chain_id)`, so each chain has its own wind and renaming a chain changes it), cosine-eased, scaled by `wind_scale × 2000 px/s²`.
- **`override_keys`**: `[{node, keys: [{f, v: [dx, dy]}]}]`, Catmull-Rom between the keys, nothing before the first or after the last; a key at frame 0 must be `[0, 0]`.
- **`input_hash`** covers the parent chain's motion channels (plus `root_x`, `root_y`), the rig's pivots and rest angles, every chain parameter, the seed and the solver constants. Offsets are rounded to 6 decimals before writing, so the file is byte-identical, not just numerically close.
- Chains come from `--chains FILE` (`{id: {parent, nodes, stiffness, ...}}`, nodes in the parent's rest-image pixels with node 0 on its pivot) or from the `secondary` layers of the newest manifest.

**Not done yet** (outside this task): the auto-chain from a part's alpha (skeletonize → 4–8 nodes), the rope/grid mesh skinning that *draws* the bake, the Gate 2 swing test and the Gate 3 sliders. Measured on the synthetic head (5-node, 120 px lock, parent moving 0.1 of the frame width over 12 frames then stopping): peak offset 3.6 px at frame 22 (the tip trails left by 2.9 px), 0.04 px left at frame 95; one chain bakes 96 frames in 0.03 s, four in 0.09 s, so Gate 3 re-bakes are instant. Real hair on real footage was not tuned.

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-026-secondary-motion-bake-verlet|TASK-026]] · Secondary motion bake (Verlet) · P2
<!-- llm-wiki:tasks:end -->

## Related pages

- [[concepts/secondary-motion]]
- [[decisions/own-verlet-solver-instead-of-spine]]
- [[concepts/failure-modes]]
