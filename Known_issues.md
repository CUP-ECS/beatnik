# Known Issues

Defects deferred to a later session: what fails, how it reproduces, and whether
it predates the work that found it, with the task where it was observed. When
an issue is fixed, remove it. Performance refinements belong in
[Optimizations.md](Optimizations.md); the README's design-limitation
subsections describe intended behavior and are not repeated here. Entries
marked *[Canopy-side]* or *[Tessera-side]* need a change in that library.

## FMM accuracy, reproducibility and verification

- **`compare_output.py`'s vertex pairing fails silently once the two files
  disagree by more than `--match-eps`, and the FMM path crosses that threshold
  by step 25.** *Pre-existing in the comparator; first reached by current work
  (task T5).* Neither a Beatnik checkpoint nor a Python `.npz` records a vertex
  correspondence, so the comparator recovers one by quantizing coordinates onto
  a grid of cell size `--match-eps` (default `1e-9`) and lexsorting. Its
  docstring states the precondition — the cell must be much larger than the
  coordinate disagreement between the files. A `direct` run satisfies it by nine
  decades (it tracks the gold set to `8.5e-13`). An **`fmm`** run does not: at
  the measured `5.0e-4` per-evaluation velocity error the trajectories separate
  to `1.5e-7` by step 25, 100x the cell. The files then quantize into different
  cells and **vertices pair with the wrong partners**, reporting `max|e| ≈ 0.5`
  on a radius-0.25 sphere where the true disagreement is `1.5e-7`.
  **Reproduce:** run `Beatnik_Test_Milestone0Run <L> 2000 25 fmm 8 3`, then
  `milestone0_ladder.py pair --run <dir> --ref <gold>`; it reports a
  first-failing step of 25 at every rung while the two meshes agree to `1e-7` in
  centroid, bounding box and radial extent, and the run's volume drift is
  `3.3e-9`. **The failure is silent**: `n_ambiguous` stays `0`, because it counts
  rows sharing a cell with their predecessor *within one file* and so sees a
  within-file collision but never a cross-file mis-pairing. **Raising
  `--match-eps` is not a fix** — each step needs a larger cell than the last and
  by step 1000 the window between "larger than the disagreement" and "smaller
  than the vertex spacing" has closed. Workaround in tree:
  `tests/regression_tests/fmm_divergence_ladder.py`, which pairs by bijective
  nearest neighbour and refuses a step whose pairing is not a bijection; it
  reproduces `pair`'s ladder exactly on a `direct` run. A durable fix wants
  `gid` in the gold files, or a pairing that does not go through coordinates.
- **The FMM per-step cost grows along the trajectory, so a short probe
  under-predicts a long run.** *Not a correctness defect; a budgeting hazard
  that has already cost one truncated sweep plan.* At level 4 with `ncrit = 8`
  the `fmm` path measures `0.434` s/step over the first 25 steps and `1.14`
  s/step cumulative by step 1700 of 2000 — a factor of 2.6 — as the bubble
  deforms and the tree deepens. Any walltime estimate taken from a 25-step probe
  is therefore low by that factor, which is how a budget-guarded sweep ends up
  starting a row it cannot finish. The cost model is
  `tasks/canopy_profiling.md` task T3: at level 4 HIP np1 the `fmm` step grows
  from 0.33 s (step 50) to 1.2–1.25 s (steps 1000–2000), 38x then 120–140x the
  estimated `direct` step; at levels 5 and 6 it is 16–84x. There is no
  crossover between levels 4 and 6. Numbers, and the phases the growth sits in,
  are in `tasks/canopy_profiling-progress-log.md`, `## T3`.
- **The FMM's velocity error grows with vertex count at fixed `ncrit`; the
  reference treecode's does not.** *Pre-existing; found by canopy_profiling.*
  Claim A's metric (`max|u_fmm − u_direct| / max|u_direct|`) at order 3,
  θ 0.3, on early states of the frozen-mesh bubble: at `ncrit 8` it is 5.1e-4
  at level 4, **1.6e-3 at level 5 and 2.7e-3 at level 6**, past the milestone
  bound τ_A = 1.5e-3, which was set at level 4. At production `ncrit 64` it is
  1.7e-4, 5.4e-4 and 1.5e-3. The Python reference treecode (order 2, θ 0.3,
  `ncrit 64`) holds 5e-4, 9.2e-4 and 9.3e-4 on the same states. Most of the gap
  is leaf size; the remaining growth with N is consistent with the FMM's
  two-sided truncation accumulating over a deeper tree, and order 4 removes it
  (3.8e-4 at level 6, `ncrit 8`) for about 2x the cost, but order 4 waits on
  Canopy's `tasks/02_oracle_extension.md`. **Reproduce:**
  `scripts/tuolumne/cprof_ref_levels.flux` and
  `scripts/tuolumne/cprof_knob_arms.flux`; numbers in
  `tasks/canopy_profiling-progress-log.md`, "L5/L6 accuracy check". Accepted
  for now: canopy_profiling optimizes at `ncrit 8` and guards every level
  against regression: no optimization may raise the worst error over a
  level's measured states. One ruled exception: O1's root-width quantization
  (`FmmParams::quantize_root_half_width`, now default on) raised level 4's
  worst state from 1.10e-3 to 1.40e-3 (still under τ_A) while lowering levels
  5 and 6, and was adopted for its 1.3-2.2x HIP speedup. **Not yet
  re-verified:** the `milestone` FMM members run at the default, so they now
  run quantized, and their claim A (≤ 1.5e-3 at 81 states to step 2000) has
  not been re-run; canopy_profiling V1 owns that and is deferred to the end of
  Phase O. **They may fail, and that is accepted by ruling:** the fix is to
  raise `kTauA` to the measured worst, not to turn quantization off.
- **The Phase O FMM build has not been through the milestone tier or the
  gate.** *Introduced by canopy_profiling Phase O; V1 deferred by decision.*
  Since O1, the defaults O8, O5, O9 and O6's `forward_route_from_reverse` have
  also been turned on, and O6 edited `src/Beatnik_FarFieldInterface.hpp`.
  Neither the milestone FMM members nor the regression gate has been re-run on
  that build, the final speedup at `ncrit 64` has not been re-measured, the
  README speedup/crossover statement is unwritten, the production env has not
  been updated, and the milestone `-t` values are not tightened for the 13–32 %
  lower FMM walls. Owned by canopy_profiling V1 (`tasks/canopy_profiling.md`,
  "### V1").
- **The invalid-record path of `forward_route_from_reverse` has never run.**
  *Introduced by canopy_profiling O6.* When the row count changes, or the
  previous evaluation threw, the adapter falls back to `setup()`. No O6 run took
  that path (the profiling mesh is frozen), so it is verified by construction
  only; FMM with dynamic remeshing would exercise it. Source:
  `tasks/canopy_profiling-progress-log.md`, `## O6`.
- **There is no SERIAL FMM-versus-direct check.** *Pre-existing.*
  `Beatnik_Test_FmmVsDirect` instantiates only `Kokkos::DefaultExecutionSpace`
  (`tests/unit_tests/Beatnik_Test_FmmVsDirect.cpp:1193-1195`), so on tuolumne it
  runs on HIP only, and SERIAL FMM accuracy rests on the probe's `[acc]` rows.
  Observed in canopy_profiling O1 (`## O1`, "**Gap:**").
- **Trajectories are not bit-reproducible run to run on one binary.**
  *Pre-existing.* The timestep differs by 1–2e-15 of field RMS between runs, and
  the count of exactly-zero-displacement vertices varies (31/30/32) because the
  vertex-normal assembly is an atomic scatter. The level-3 claim-A trajectory on
  HIP matches across runs through step 175 at np 1 (step 125 at np 4), then
  diverges; per-state Canopy columns then move (`unique_ops` differs in 369 of
  405 rows between two runs, job `f3bQmUaxP3eP`; five draws of peak key demand
  span 5,586–6,624). No test may assert bitwise equality downstream of a
  timestep, and a numeric band drawn from two runs can fail on a third. The HIP
  device-reduction part is in Canopy's `Known_issues.md`; the atomic scatter is
  Beatnik's. Observed in add-canopy T3 and add-canopy-t6 T4/T5, framework T4c.
- **Level-4 FMM checkpoints at steps 1350–1900 cannot be paired to the reference
  by position.** *Pre-existing.* `fmm_divergence_ladder.py` (bijective nearest
  neighbour) refuses 23 checkpointed steps in that window identically in every
  run (add-canopy T5, add-canopy-t6 T6 and T9b), so claim B's horizon
  assertions do not cover it. This is the limit of the replacement for
  `compare_output.py`'s pairing, above. Source:
  `tasks/canopy/add-canopy-progress-log.md`, `## T5`, Affects (f).

## Test coverage

- **The ship gate does not cover coarsening or the rest of the remesh
  repair.** *Not a defect in the gate's construction; a statement of how far
  the solver has been rebuilt.* The `regression` tier has five members, 60
  launches on tuolumne: `Beatnik_Test_InitialConditions` (a `--steps 0` run
  against a Python gold checkpoint, T1c), `Beatnik_Test_BirkhoffRott` (the
  vertex quadrature and the direct BR sum, T2c), ten TVD-RK3 timesteps against
  the T2a gold set (T2d), `Beatnik_Test_RefineSplitEdges` (twenty timesteps of
  indicator-driven refinement through `Tessera::splitEdges()`, T4a) and
  `Beatnik_Test_DynamicRemeshSplit` (twenty timesteps of metric-driven dynamic
  remeshing with only the split third live, T4b). All five are green as of the
  T4c sweep, which runs the gate's own configuration
  (`--smooth-iters 0 --redistribute-every 0`; the two sentinel members' check
  counts are 86/86 and 377/377). A green gate proves that mesh generation, the
  initial condition, the checkpoint write, the seven surface operators, the
  direct Birkhoff-Rott sum, ten fixed-mesh timesteps and **both adaptivity
  paths' refinement halves** reproduce the reference, and that the refine
  branch's flips (`MeshQuality::improveConnectivityByFlips`, T4d3) flip at
  `--flip-passes 2` without breaking Euler or conformity
  (`Beatnik_Test_RefineSplitEdges` check 6). Tangential relaxation (T4c) is
  covered by the `unit` member `Beatnik_Test_TangentialRelaxation`. The gate
  does not cover edge collapse (`DynamicRemesh::collapseShortEdges`, T4d2),
  quality flips (`DynamicRemesh::flipEdgesForQuality`, T4d3), guarded
  tangential smoothing (`DynamicRemesh::tangentialSmooth`, T4d4) or the
  isotropic cleanup (`MeshQuality::isotropicCleanup` and
  `valenceEqualizingFlips`, T4d5). They are implemented, run at the reference's
  defaults in a `Solver` run, and are covered by the `unit` member
  `Beatnik_Test_MeshEdits`; the gate's dynamic-remesh member configures all
  four off, because its gold counts were measured that way. Every-step coverage
  of the default configuration is the `milestone` member
  `Beatnik_Test_Milestone1Bubble` (`tasks/milestone1.md`, M1-T2j and M1-A1j:
  step 0 field-wise, then time-matched mesh statistics against the reference
  through step 1610), which also asserts the cleanup flipped
  (`Solver::cleanupFlips()`). The cleanup's valence flips test each new face
  against the old one with the winding Tessera writes, where the reference's
  literal `(c,d,a)`, `(d,c,b)` inverts the pair on every edge whose
  first-indexed face runs `a -> b` and so never flips those edges; Beatnik
  therefore accepts flips the reference does not (deliberate,
  `tasks/milestone1.md`). Resolves as T4 adds its remaining regression tests.
  See [CLAUDE.md](CLAUDE.md#minimum-test-set) and `tasks/framework.md`.

- **The ship gate needs a shared filesystem for its scratch directory.** *Not a
  defect in Beatnik; a launch requirement, found when T2d first ran the gate.*
  `scripts/tuolumne/run_regression_minset.flux` writes checkpoints through
  parallel HDF5 (MPI-IO), so `BEATNIK_TEST_SCRATCH` must be visible to every
  rank. Pointing it at a node-local path (`/tmp` on tuolumne is a per-node
  tmpfs) makes every launch that spans more than one node — ranks 5 and 6 — die
  in `H5FD__mpio_open` with "File does not exist", while ranks 1-4 pass; the
  failure therefore reads like a multi-rank solver bug and is not one. Use a
  parallel filesystem path (`/p/lustre*/...`) or leave the default, which is the
  submitting directory. Resolves if the wrapper ever validates the path.

- **The `unit` tier is red at any rank count above 1.** *Pre-existing (T2b's
  design).* `Beatnik_Test_T2bOperators` asserts `comm_size == 1`
  (`tests/unit_tests/Beatnik_Test_T2bOperators.cpp:183-195`), so
  `BEATNIK_UNIT_RANKS=4 flux batch scripts/tuolumne/unit_tests.flux` reports
  `[unit] SUMMARY: FAIL (4/5 tests)` (job `f3SrSdtmU4As`), and the design docs'
  "ranks 1 and 4" unit criteria cannot be met as written. Turning the guard
  into a reduced skip changes T2b's test and is left to the user. Observed in
  framework T4c and grouped-io T2.
- **Three of the six dt controls have never executed.** *Pre-existing.*
  `--max-sheet-dt-product`, `--dt-switch-time` and `--t-end` are pinned inert by
  every test (e.g. `Beatnik_Test_DirectSolve10Steps.cpp:355-356`,
  `Beatnik_Milestone1Params.hpp:125-126`), so the `max_sheet_dt_product` branch
  and both caller-side clamps are untested. A clamp set outside its binding
  window (above `--dt` 0.003, or below `--min-dt` 2.5e-4,
  `src/Beatnik_TimeIntegrator.hpp:293-298`) reproduces T2a's trajectory exactly,
  so an unimplemented clamp would pass a gold comparison too. Owned by framework
  T5e/T5f, not started (`tasks/framework.md`, risk R15).
- **A `~canopy` build has never been built or run.** *Introduced with
  add-canopy T2/T4.* The guarded instantiation and `runChecksNoCanopy` (which
  asserts that `computeInterfaceVelocity` throws naming
  `BEATNIK_ENABLE_CANOPY`) are compiled in and never executed, because tuolumne
  builds `+canopy` only. Source: `tasks/canopy/add-canopy-progress-log.md`,
  `## T2`, `## T4`.
- **The OPENMP backend runs in no tier.** *Pre-existing.* The
  `*_MPI_OPENMP` binaries are built and installed, but the gate and the
  milestone tier run SERIAL and HIP only. Source:
  `tasks/canopy/add-canopy-progress-log.md`, `## T6`.
- **`Beatnik_Test_MeshEdits` leaves three remesh paths untested and one margin
  tight.** *Introduced with T4d2–T4d4.* (a) No sub-case shows
  `ReferenceCollapsePolicy` rejecting a collapse: all 236 losses are
  `rejectedConflict`. (b) `flipEdgesForQuality`'s early stop after an empty
  sweep is never reached (case 4d flips 44, 10, 2). (c) No case covers
  `tangentialSmooth` rejecting after an accepted iteration. (d) Case 5b's
  second-iteration tangency ratio is `6.73e-14` against a `1e-13` bound; read a
  failure there as rounding first. Source: `tasks/milestone1-progress-log.md`,
  `## T4d2 review`, `## T4d3 review`, `## T4d4 review`.

## Driver, restart and chained runs

- **`examples/01_rising_bubble` does not build.** *Pre-existing as of the
  redesign.* `rocketrig.cpp` includes `Solver.hpp` and `BoundaryCondition.hpp`,
  which do not exist in `src/`, and `InputFile.hpp` targets a parameter struct
  the solver does not define.
  Reproduces with `-DBeatnik_ENABLE_EXAMPLES=ON
  -DBeatnik_EXAMPLES_ALLOW_BROKEN=ON` (a compile error on the missing headers).
  Without that opt-in the example is skipped with a status message, so an
  examples-enabled build still succeeds. Resolves when the driver is ported to
  the solver API — and its accepted arguments must be synced into `README.md`
  at the same time.

- **The SIGINT handler in `adaptive_mesh_bubble` sets a flag nothing reads.**
  *Pre-existing (driver port); found by large_rollup V1j.* `handleInterrupt`
  sets `g_interrupted`
  (`examples/02_adaptive_mesh_bubble/adaptive_mesh_bubble.cpp:78-83`), and no
  code reads it, so a run killed at its walltime cap writes no final checkpoint
  and loses everything after its last cadence checkpoint. The comments at
  `src/Beatnik_Solver.hpp:89` and `adaptive_mesh_bubble.cpp:72-77` describe the
  Python `KeyboardInterrupt` behaviour as ported. Reproduces in any capped
  segment (V1 seg2–seg9, rc 142, `end=cap`). Source:
  `tasks/large_rollup-progress-log.md`, `## V1j`.
- **A chained segment can loop without progress.** *Introduced by large_rollup
  V1j.* `scripts/tuolumne/large_rollup_segment.flux` (about `:211`) exits 0 on a
  cap kill whenever `checkpoint_latest.h5` exists, without checking that it
  advanced. If one checkpoint interval takes longer than the launch cap, every
  segment restarts from the same file. `--checkpoint-every-steps 20` (V1c)
  bounds the interval but the script has no guard. Source:
  `tasks/large_rollup-progress-log.md`, `## D1 — re-cost after V1`.
- **`resumeSeries` accepts an equal-time restart from a different run.**
  *Introduced by T5b.* The `same_frame` test
  (`src/Beatnik_IOInterface.hpp`, about `:1213`) compares only the time and the
  frame basename, so a restart from another run's checkpoint at the same time
  and step as the target directory's last frame silently rewrites that frame.
  It needs two runs sharing a `--checkpoint-dir`. Source:
  `tasks/large_rollup-progress-log.md`, `## T5b review`, follow-up 2.
- **A checkpoint/build mismatch that the pre-checks miss is an uncatchable
  `MPI_Abort`.** *[Tessera-side]; pre-existing.* `readHeader`'s checks throw
  before `Tessera::readMesh`, but any structural mismatch they do not catch
  aborts the job inside it (`src/Beatnik_IOInterface.hpp:936-942`). Source:
  `tasks/large_rollup.md`, "Current state".
- **A new example binary is missing from the spack views.** *Pre-existing spack
  behaviour; found by steve-large-rollup T1.* A `spack develop` spec keeps its
  hash when its source changes, so a reinstall adds no view link for a new
  executable and `spack env view regenerate` does nothing;
  `beatnik_exe refine_checkpoint` then fails with "not on PATH"
  (`scripts/lib/beatnik_env.sh:267-277`). Workaround: copy it from
  `$(spack location -i beatnik)/bin`. Source:
  `tasks/steve-large-rollup-progress-log.md`, `## T1`.
- **Non-sphere initial conditions throw.** *Pre-existing; pending task T5a.*
  `applyShapeDeformation`, `applyPolarMode` and `seedInitialVorticity`
  (`src/Beatnik_InitialCondition.hpp:76-80`) are unimplemented, so any
  `--initial-shape` other than sphere, a non-zero
  `--initial-potential-strength` or a non-zero `--polar-amp` fails. Source:
  `tasks/rising_bubble_python_beatnik-progress-log.md`, `## T0`.

## Dynamic remeshing

- **At 4 ranks on HIP, per-rank resident memory grows slowly at constant face
  count during a dynamic-remesh run.** *Pre-existing; not the gid space and not
  the gid-renumbering cadence (task T4d6).* Over a 600-step milestone-defaults
  run (about 1040 faces), every rank's `VmRSS` rises in about 264 kB increments.
  Without checkpoints it grows 6.4–9.5 MB per rank (3.7–7.7 MB of it while the face
  count is unchanged, mostly after step 300, often on the same steps on every
  rank and on steps that make no remesh edit). It grows as much with
  renumbering off as at cadence 50, and the gid space stays flat. With a checkpoint every 10
  steps it grows 12.8–21.7 MB per rank, 11.6–17.3 MB of that on checkpoint
  steps. At 1 rank the same runs change RSS only 3–5 times in 600 steps
  (about 1 MB in total). About 1 % of a rank's ~1 GB footprint over 600 steps;
  whether it plateaus over a longer run is unmeasured.
  **Reproduce:** `scripts/tuolumne/t4d6_gid_cadence.flux` — the `cadence_HIP_np4`
  launch of the default `measure` selector (with checkpoints), or the `diag`
  selector's `diag` and `diag0` launches (no checkpoints; renumbering every 50
  and never), reading the `rss_kb=` field of the `[m1run]` lines.
  At large-rollup pilot scale (np 4 HIP, 41k–137k vertices) the growth is much
  faster: 7–10 GB per rank per hour of process life, reset at each restart
  (seg1 rank 3 went 1.1 → 12.8 GB in 70 min), so a 12 h segment would reach
  about 80–120 GB per rank against a 128 GB APU
  (`tasks/large_rollup-progress-log.md`, `## V1`, "Memory (R6)").
- **Beatnik's collapse pass accepts fewer collapses than the reference's in
  one pass, so a dynamic-remesh run's mesh departs from the reference's from
  step 2.** *Pre-existing, by design (Tessera's edit model; not a regression).*
  `DynamicRemesh::collapseShortEdges` hands Tessera its whole candidate mask
  and Tessera accepts one deterministic **independent set** per pass, one
  round: no two accepted collapses share a vertex. The reference's serial walk
  (`dynamic_remesh.py:388-401`) skips an edge only if an endpoint was already
  removed, so it can collapse several edges into one surviving vertex in a
  single pass. On the milestone-1 configuration at step 2 both see the same 44
  candidates; Beatnik accepts 8 (36 lose the independent-set round, none fails
  a geometric test) and the reference 31. The meshes then follow different
  trajectories: Beatnik settles at 518/1032 (V/F) at step 3, the reference at
  547/1090 at step 9, and the field-wise comparison against the reference
  reaches step 0 only. Beatnik's mesh is a fixed point of the reference's own
  remesh rules from step 3 on, so the difference is one of selection, not of
  rules; the milestone test compares mesh statistics at matched time beyond
  step 0 instead. A multi-round collapse would narrow the gap and is not
  planned. Late in the run the different meshes carry a measurable drift in
  the statistics: at gold step 1610 Beatnik's total area is `1.063e-2`
  relative above the gold's and its rise `2.545e-3` behind. This is a
  mesh-selection discretisation gap, not a defect: the reference's own
  solver, restarted from Beatnik's step-10 mesh, misses its gold by area
  `1.047e-2` and rise `2.808e-3` at the same step (`## M1-D3` in the progress
  log). The milestone test's rise and area bands are therefore `1e-3` through
  gold step 1050 and `4e-3` / `1.5e-2` from 1060. **Reproduce:** `scripts/tuolumne/m1d2_split_ab.flux` (part `diag`),
  reading the step-2 `[m1rem]` line's `collapse_requested`,
  `collapse_rejected_conflict` and `collapses`; the measurement is in
  `tasks/milestone1-progress-log.md`, `## M1-D2`.
- **A capped refinement or split pass is not rank-count invariant and loses the
  shape bound.** *Inherent to the threshold search; measured in T4a/T4b.* On
  the T4a configuration capped pass 3 gives 1372 faces at ranks 1–4 and 1390 at
  ranks 5–6 on both backends: the threshold sits between two adjacent scores,
  and a 1-ulp cross-rank reduction difference flips a mark. With
  `--remesh-max-splits 300` the surviving top-N mask drops the minimum radius
  ratio to 0.204 at pass 1 and leaves faces below 0.25 for the rest of the run;
  `kMinRadiusRatioFloor` = 0.119 holds only for that configuration. Tests assert
  `!split_capped` rather than face counts. The mitigations (Rivara mask
  promotion, a shape filter) are deferred. Source: `tasks/framework.md`, risks
  R4 and R12.
- **The flip variant is unstable late, and np 1 and np 4 diverge under flips.**
  *Pre-existing.* Python flip runs stop on `nonfinite mesh-RHS state` at
  t = 3.0163 and 3.0987 (jobs `f3jj5zi3hNyV`, `f3jj62YjqhEo`); Beatnik's np 4
  flip run ends at max|S| 1.725 and minQ 0.184 against np 1's 0.784 and 0.65
  (jobs `f3jj64zQ751q`, `f3jj64TLp7cs`). np 1 and np 4 agree bitwise until
  t ≈ 3.09, then flip decisions amplify reduction-order differences to a
  101-vertex difference by t = 3.3. Source:
  `tasks/rising_bubble_python_beatnik-progress-log.md`, `## T3`, `## Sweep`.
- **No per-pass split/collapse counts, and no report of whether the
  `--remesh-max-splits`/`--remesh-max-collapses` caps bound.** *Pre-existing.*
  Beatnik and the Python reference differ by about 110 (no-flip) and 67 (flip)
  vertices from the first remesh passes (t = 0.0315); the gap is attributed to
  collapse selection (see the collapse entry above) but unproven without these
  counts. Source: `tasks/rising_bubble_python_beatnik.md`, risk R4.
- **`Diagnostics::compute` reports placeholders for the AMR indicators and the
  nonlocal gap.** *Pre-existing since T2d.* `max_area_change`,
  `max_curvature_change`, `max_curvature_resolution` and `max_curvature` are
  NaN, `min_nonlocal_distance` and `gap_edge_ratio` are `+inf`, and the exact
  gap fields are NaN (`src/Beatnik_Diagnostics.hpp:165-175`, `:312-319`);
  `--exact-gap-diagnostics` is accepted and ignored. So `minGap=inf` on every
  progress line means "not measured", and with proximity refinement (task T4e)
  unimplemented, nothing detects sheet self-approach before a nonfinite stop.
  Progress-line only; nothing checkpointed or compared depends on it. Source:
  `tasks/framework-progress-log.md`, `## T4a`; `tasks/large_rollup.md`, risk
  R3.

## Large-scale runs

- **FMM large-scale crash: GTL dreg-cache exhaustion in the Canopy `Rebalance`
  particle migrate (MITIGATED 2026-06-22; durable fix tracked in Canopy #22).**
  *Pre-existing.* A 256-rank / 64-node 1536² full-rollup run deadlocked at step
  307 of 8400 during the first significant `Rebalance`, with
  `(GTL DEBUG) dreg_evict returned NO_SPACE ... more than 10000 active memory
  regions`. One rank's GPU comm died and the other 255 blocked in the next
  collective, so the job hung (flux still reported it running for ~19 h until
  cancelled). **Root cause:** `dreg_evict NO_SPACE` is a peak-*simultaneity*
  failure — all 10000 GTL registration-cache entries active at once — not a leak.
  Canopy's `RegisteredBufferPool` bounds the `solve()` exchanges (coalesced M2L +
  P2P) to one registered region per direction, but the `Rebalance` particle
  migration (`TreePartitioner::migrate_particles` → `Cabana::Distributor` /
  `Cabana::migrate`) is **not** pooled; at 256 ranks the many-way scatter hands
  O(peers) device buffers to GPU-aware MPI at once, blowing the default.
  **Stopgap (deployed):** `GTL_DREG_CACHE_SIZE=262144` (≈26× headroom), now set
  in [scripts/tuolumne/runtime_env.sh](scripts/tuolumne/runtime_env.sh) so every
  run on the system picks it up. This is out-provisioning only — the peak likely
  grows as the core densifies, so it may not survive to full rollup. **Durable
  fix:** route the rebalance migrate through a pool-backed coalesced exchange,
  one registered region per direction, mirroring the `solve()` fix — **Canopy
  #22**. Once that lands and Beatnik picks up the new Canopy, the env bump becomes
  belt-and-suspenders.

## Scripts and documentation

- **The dev env's view misses binaries added after it was generated.**
  *Pre-existing; found in ff-evaluate-overheads T1.* With `spack develop`, the
  beatnik spec's hash does not change when the source does, so neither `spack
  install` nor `spack env view regenerate` relinks the view, and an executable
  added to an `install(TARGETS …)` since the view was built (Oct 12) is in the
  install prefix's `bin/` but not on the view's `PATH`: `beatnik_exe
  profile_bubble` failed in the dev env (job `f3qx4UaGczpF`). Worked around by
  linking `profile_bubble` and `refine_checkpoint` into
  `~/spack_envs/tuolumne_beatnik/.spack-env/view/bin/` by hand. The real fix is
  removing and regenerating the view while no job reads the env; a binary
  added later fails the same way until then. Source:
  `tasks/ff-evaluate-overheads-progress-log.md`, `## T1`.
- **Comments and docs describe T4d passes as unimplemented.** *Stale since
  T4d2–T4d6j landed.* `scripts/tuolumne/run_regression_minset.flux:219-224`
  calls collapse, flips and the isotropic cleanup blocked on Tessera gaps;
  `scripts/tuolumne/run_milestone.flux:370-376` gives four members and sixteen
  launches (there are five and twenty); `docs/dataflow.html:64-68` says the
  defaults do not run and that `--source-quadrature face` is the default (it is
  `vertex`); `docs/dataflow.html:868` says restart is not implemented. Source:
  `tasks/milestone1-progress-log.md`, `## Sweep`, `## C1 review`;
  `tasks/large_rollup-progress-log.md`, `## T5b review`.
- **`scripts/tuolumne/test_template.flux` carries two traps.** *Pre-existing.*
  `:5` has `# flux: --time=15`, which `flux batch` rejects (job
  `f3T3V6SDq8JB`), and `:40` falls back to a `BASH_SOURCE`-based
  `BEATNIK_REPO` that resolves to the `/var/tmp` spool copy (job
  `f3T3cdLxTFvf`). Use `-t Nm` and the `beatnik_find_repo()` walk-up from `PWD`
  as in `unit_tests.flux`. `systems/tuolumne/claude.md` still lists
  `--time=15`. Source: `tasks/completed/grouped-io-progress-log.md`, `## T1`.
- **Gold-set READMEs cite gitignored job logs.**
  *Introduced by M1-G1 and M1-G2.*
  `tests/regression_tests/direct-solve-600-steps/README.md:16-17` and
  `tests/regression_tests/milestone1-bubble/README.md:19-22` name job logs in the
  repository root that `*.log` keeps out of git, and the latter quotes facts
  only that log holds. Source: `tasks/milestone1-progress-log.md`,
  `## M1-G1 review`, `## M1-G2 review`.
- **Smaller script defects.** None affects a recorded result.
  - `scripts/tuolumne/sp_run.flux:207` matches `### BEATNIK_PROFILE done`
    unanchored, so `--help` output counts as done (steve-profiling T2).
  - `scripts/tuolumne/steve_profiling/check_profile.py:131-132` prints 0 for a
    missing series instead of failing (steve-profiling T4 review).
  - `scripts/tuolumne/m1d2_split_ab.flux:257-258` takes `tee`'s exit status, so a
    crashed probe would not fail the job (M1-D2 review).
  - `tests/regression_tests/fmm_profile_reduce.py:583-589` leaves `partition` out
    of the timed maintenance, so step 1's "untimed maintenance" reads 0.8–4.4 %
    of the HIP step (canopy_profiling O5).
  - `Beatnik_Test_Milestone0Frozen.cpp:960-971` prints the `MPI_MAX` comparator
    seconds beside the local invocation count, so non-zero ranks print
    `comparator 35.8759 s in 0 invocation(s)` (M0-T3).
  - `${FLUX_JOB_ID:-unknown}` prints `unknown` in batch shells in
    `sl_compare.flux:90` and the `large_rollup_probe*.flux` scripts;
    `flux getattr jobid` works (steve-large-rollup T4 review).
  - `sl_compare.py:14` and `:334` label the run "(login node)" although it runs in
    pbatch; `sl_refine.flux:143` greps an appended `refine.log`, and `:103` prints
    the production spec in a dev-stage run (steve-large-rollup T1/T3 reviews).
  - `systems/tuolumne/claude.md:67-69` says "the two differ in exactly two
    places" after a three-env table (steve-profiling T2 review).
