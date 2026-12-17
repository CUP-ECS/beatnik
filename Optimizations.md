# Optimization Opportunities

Performance and scalability refinements noticed and not yet taken. None is a
correctness issue; defects belong in [Known_issues.md](Known_issues.md). Each
entry names the task where it was observed. When one is implemented, remove it.
Entries marked *[Canopy-side]* or *[Cabana-side]* need a change in that
library, and are listed here because they cost Beatnik measurably and are not
recorded in that library's own lists.

## Build and profiling

- **Track header dependencies in the `Beatnik` INTERFACE target.**
  `add_library(Beatnik INTERFACE)` in [src/CMakeLists.txt](src/CMakeLists.txt)
  means consumer object files do not depend on `HEADERS_PUBLIC`. When only a
  header changes, `make` sees nothing to rebuild and `spack install` reports a
  sub-second build; the workaround is to `touch` a consumer `.cpp` first. Fix:
  use `target_sources(Beatnik INTERFACE FILE_SET HEADERS BASE_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR} FILES ${HEADERS_PUBLIC})`, or attach a
  `PUBLIC_HEADER` property, so consumers track them as real dependencies.
- **Instantiate the six Canopy basis/order arms once.** Each arm instantiates
  TreeBuilder, TreePartitioner, CommunicationPlan, UpwardSweep, DownwardSweep
  and P2P (289–290 symbols) in every translation unit that creates a BR solver.
  Over the same 29 translation units `~canopy` builds in 30m25 CPU and `+canopy`
  in 77m59 (2.56x, about 8 CPU-minutes per arm), and any touch of
  `Beatnik_FarFieldInterface.hpp` is a 10–11 min, 90–100 CPU-min rebuild.
  Explicit instantiation in one dedicated translation unit would pay that once.
  Observed in add-canopy T2 (`tasks/canopy/add-canopy-progress-log.md`, `## T2`
  and `## T5`).
- **Higher profiling levels (1, 3).** Level 2 times the ten phases of
  `FarFieldSolver::evaluate` (`src/Profiling.hpp`, `ff_*` keys, read by
  `Beatnik_Probe_FmmCost`). Level 1 compiles no timer, and level 3 is reserved.
  Natural additions: an unfenced per-evaluation total at level 1, cheap enough
  for production, and per-rank particle counts per phase at level 3. Mirror
  Canopy's `[Canopy Diagnostics] solve() phase breakdown` format for
  consistency.
- **Time what the step spends outside the timed phases.** Three remainders have
  no timer: (a) the non-BR part of the step at HIP np 4 grows along the
  trajectory, 2.4 % of the step at step 50 to 8.4 % at step 2000 at level 4
  (≤ 0.7 % at np 1), which inflates `direct_step_est` from 0.020 to 0.082
  s/step and understates the np 4 fmm/direct ratios (canopy_profiling T3,
  `tasks/canopy_profiling-progress-log.md`, `## T3`); (b) the `beatnik` phase
  set at np 32 steady leaves 5.5 % of `ff_evaluate_total` (24.4 ms per
  evaluation) in no `ff_*` phase on the 483k bubble, absent at np 16 and np 64
  (steve-profiling T5, [reports/steve_profiling/README.md](reports/steve_profiling/README.md));
  (c) the grouped XDMF master write is outside `TIMER_WRITE_MESH` (see the
  checkpoint entry below).

## Far-field (FMM) evaluation

- **Balance near-field work, not vertex count, across ranks.** Strong scaling of
  the 483,074-vertex bubble stops at np 32: steady s/step is 4.306, 2.139,
  1.445, 1.355 and 1.385 at np 1, 4, 16, 32 and 64. Owned vertices are balanced
  (6,881–8,270 per rank at np 64) but P2P work is not: the slowest rank's
  `p2p_total` is 0.729, 0.702, 0.689 and 0.518 s at np 4, 16, 32 and 64 while
  the mean falls from 0.407 to 0.123 s, and `ff_rev_distribute` (ranks waiting
  on the slowest solve) rises from 0.332 to 0.583 s/step. *[Canopy-side]* The
  ParMETIS vertex weight is the leaf's `global_count`
  (`../canopy/src/Canopy_TreePartitioner.hpp:601`); weighting leaves by their
  near-field pair work would target the imbalance. Jobs `f3octk77hg9M`,
  `f3octkNNnHPD`, `f3ozRorDGgUo`, `f3ozTXmzX23h`. Observed in steve-profiling
  T4/T5 ([reports/steve_profiling/README.md](reports/steve_profiling/README.md),
  "Beatnik's share of the step outside `ff_solve`").
- **Cold-evaluation communication setup grows with node count.** In the `first`
  sample of the 483k bubble, from np 16 to np 64 P2P ghost comm grows 6.6 →
  157.3 ms and L2L comm 15 → 120 ms per evaluation, and the M2L shared-locals
  and M2M Allreduces are 100–150 ms each from np 4. Steady communication is flat
  at about 42 ms per evaluation from np 16 to np 64 (about 38 % of the mean
  solve at np 64), so it stops shrinking while compute keeps shrinking. Maintain
  rises again at np 64 (0.273 → 0.412 s/step) with `repartition` 0.080 →
  0.257 s. Observed in steve-profiling T5 (risk R5; `## T5`). canopy_profiling
  Phase S (S0, S1…, V2, `tasks/canopy_profiling.md`, "## Phase S") is the
  planned campaign at 16–64 ranks and is not started.
- **The cold operator-table build (S4) does not scale.** In the `first` sample
  S4 is 137.7 ms at np 1 and still 72.4 ms at np 64 (1.9x), the largest part of
  the cold interaction-list build from np 16; in steady state it is ≤ 0.05 ms.
  canopy_profiling O4 (parallelize the host operator-table build) was not taken
  on steady-state shares only, so this cold-start cost is uncovered. Observed in
  steve-profiling T5.
- **The range-guard M2L fallback has met O3's reopen trigger.** canopy_profiling
  O3 was not taken at T3, to be reopened if `m2l_kernel` (which contains the
  fallback) exceeded 5 % of the HIP step. After O9 and O6 it is 6.4–11.0 %
  (median) in every HIP run, and `fb_range_guard` is 85,858–94,638 pairs per
  evaluation on the 483k bubble at every np. Routes: batch the fallback on the
  device (*[Canopy-side]*, already in Canopy's README "Batch the per-pair M2L
  fallback on the device") or widen `M2L_KEY_OFFSET_MAX`. Observed in
  canopy_profiling O6 (`## O6`, "Out of scope") and steve-profiling T5.
- **Maintenance left after the indexed comm plan (canopy_profiling O11, not
  started).** After O6, at level 4 np 1 / level 4 np 4 / level 5 np 1 / level 5
  np 4 on HIP, `ff_maintain` is 43.2 / 38.5 / 49.6 / 45.1 % of the step and
  `comm_plan_build` 23.4 / 7.6 / 33.9 / 18.3 %; `maint_sweep_setup` is 6.3 /
  5.2 / 8.1 / 6.4 %. Canopy's opt-exact-maintain replaces the second
  tree build (`maint_compare_build`) with `TreeBuilder::rebin`, so re-measure
  before acting and re-read O11's Canopy `file:line` references. Observed in
  canopy_profiling O5/O6 (`tasks/canopy_profiling.md`, "### O11").
- **Downward-sweep communication and the per-depth loop at np > 1
  (canopy_profiling O10, not started).** `downward_total − dn_build_ilist −
  m2l_kernel − l2p` is 9.4 % (level 4) and 6.0 % (level 5) of the HIP np 4 step
  after O6. Of it, `m2l_comm` is 37–42 %, `dn_post_m2l` 47–48 % and
  `dn_pre_m2l` 11–13 %. The loop visits all 11 depths although only 5–8 are
  occupied; skipping depths with no shared cells and coalescing the per-depth
  collectives address about 60 % of it. Observed in canopy_profiling O6
  (`tasks/canopy_profiling.md`, "### O10").
- **SERIAL FMM runs run host kernels on 24 OpenMP threads (canopy_profiling
  O7; cause found, remedy open).** `scripts/tuolumne/runtime_env.sh:46` exports
  `OMP_NUM_THREADS=24`, and the Cabana route's distributor and migrate kernels
  run on `HostSpace`'s execution space, `Kokkos::OpenMP`, inside a Serial
  program. With the Cabana route at level 4 that makes np 4 slower than np 1
  (3.78 against 1.72 s/step in canopy_profiling O6; 2398.3 against
  1507.9 ms/step in ff-adapter-comm T1, the four distribute/migrate phases
  91.7 % and 67.5 % of the step). At `OMP_NUM_THREADS=1` T1 measured the four
  phases at 0.41 ms per evaluation at np 1 and 0.93 ms at np 4 (0.27 % and
  1.63 % of the step) and the step at 450.3 and 172.7 ms, an np 4 / np 1 ratio
  of 0.384. ff-adapter-comm V1, one thread, 500 level-4 steps per launch in one
  job: the np 4 / np 1 ratio of the summed step wall is 0.354 with the plan
  route (`persistent_comm_plan=1`; 88.85 / 251.34 s) and 0.361 with the Cabana
  route (`=0`; 90.15 / 249.76 s), and the four phases are 0.16 % (np 1) and
  0.37 % (np 4) of the summed step wall with the plan route against 0.29 % and
  1.61 % with Cabana. Open: every one of those one-thread rows set
  `launch_env OMP_NUM_THREADS=1`; no run has measured the plan route, which
  runs its own kernels on Beatnik's `ExecutionSpace`, at the default 24
  threads, so whether it alone removes the np 4 slowdown there is unknown, and
  SERIAL launches that do not override `OMP_NUM_THREADS` still run at 24. T1
  also saw `ff_solve` fall 5.8 % / 4.8 % and `ff_maintain` 25 % / 40 % (np 1 /
  np 4) going from 24 threads to one, which the phases do not separate (OpenMP
  work elsewhere in the step or idle spinning threads). Remedy candidates:
  measure the plan route on SERIAL at 24 threads, and set
  `OMP_NUM_THREADS=1` for SERIAL launches. Observed in canopy_profiling T3 and
  add-canopy T6; cause in ff-adapter-comm T1, numbers in ff-adapter-comm V1
  (`tasks/ff-adapter-comm-progress-log.md`, `## T1`, `## V1`).
- **`FarFieldCommPlan::build()` is launch- and sync-bound on HIP.** Under
  `persistent_comm_plan` the HIP L4 np 4 forward and reverse distributes are
  0.197 and 0.188 ms per evaluation, and at np 1 the forward one (0.181 ms) is
  above the Cabana route's (0.165 ms), for 2562 tuples: each build is a fill,
  a count kernel, a fence and device-to-host copy, the `MPI_Alltoall`, a
  host-to-device copy of the slot map and three steering kernels, so its cost
  is fixed overhead, not volume. Fusing the count into the block-count kernel,
  keeping the counts and slot map in host-pinned memory, and skipping the
  steering kernels when there is a single export neighbour would cut the
  launches and syncs. `buildTransposed()`, the forward build on the route
  path, shares the same count and steering kernels (`countExports()`,
  `finishBuild()`) without the `MPI_Alltoall`, and its HIP L4 forward
  distribute is still 0.130 / 0.149 ms per evaluation at np 1 / np 4, so the
  kernels and syncs are most of it. Observed in ff-adapter-comm T2 and T3
  (`tasks/ff-adapter-comm-progress-log.md`, `## T2`, `## T3`).
- **`recordForwardRoute` allocates four Views per evaluation.** Two host
  Views of block ends and ranks and their device copies
  (`src/Beatnik_FarFieldInterface.hpp:1426-1445`), inside `ff_scatter`, at
  every evaluation under `forward_route_from_reverse`, though the plan route
  otherwise allocates only on growth. Grow-only members would remove them.
  Observed in ff-adapter-comm T2 (`## T2`).
- **The indexed comm plan's mark arrays grow with cells × ranks.**
  *[Canopy-side]* `_m2l_send_mark` and `_p2p_send_mark`
  (`../canopy/src/Canopy_CommunicationPlan.hpp:376-378`) are `cells × nprocs`
  bytes on every rank over the replicated global cell list. Negligible on one
  node; canopy_profiling O5 expects it not to be at production rank counts, and
  S0 is to measure it, with `indexed_comm_plan=0` as the fallback. Observed in
  canopy_profiling O5 (`## O5`).
- **Untimed `dn_build_ilist` remainder.** *[Canopy-side]* After O9, the part of
  `dn_build_ilist` outside its stage timers is 3.5–8.3 % of the HIP step (8.3 %
  at level 4 np 1). Canopy's opt-ilist-build may have reduced it; re-measure
  first. Observed in canopy_profiling O9 (`## O9`).
- **Profiling builds' demanded-key set costs 11–33 % of stage 3.**
  *[Canopy-side]* Median per state 11.1 % (level 5 np 1) to 32.6 % (level 4
  np 4) on HIP, 1.3–6.6 s per run, so a profiling build overstates
  production's stage 3. The dense merge already holds the distinct keys, so the
  count could be read from it. Observed in canopy_profiling O9 (`## O9`).
- **Canopy always computes the potential.** *[Canopy-side]* Canopy allocates,
  zeroes and accumulates the potential although Beatnik's velocity and Riesz
  paths use only the `NComps=3` gradient. A switch to skip it would save that
  work. Observed in framework T3a (`tasks/framework-progress-log.md`, `## T3a —
  Canopy survey`, item 2).

## Direct Birkhoff-Rott sum

- **`BRSolverDirect` scales poorly with ranks below about 164k vertices.** At
  level 6 (40,962 vertices) np 1 and np 4 both take about 0.12 s/step; at level
  7 (163,842) np 4 is 2.57x np 1 (1.134 against 0.442 s/step), and np 8 buys 3 %
  over np 4 (0.428 against 0.440). At 483,074 vertices np 4 is 3.25x np 1
  (2.841 against 9.230 s/step). At small N more ranks are slower: 162 vertices
  SERIAL take 6.35 s at np 4 against 3.06 s at np 1, and level 4 HIP (2562
  vertices) 0.0194 against 0.0093 s/step, since the mesh does not fill one
  MI300A and the ring (`ringAccumulate`, `src/Beatnik_BRSolverDirect.hpp:274`)
  is pure overhead. A small-N single-rank or single-device fallback was never
  considered. Observed in large_rollup P1/P1c, steve-large-rollup T4, M0-D1 and
  M1-D1 (`tasks/large_rollup-progress-log.md`, `## P1c`;
  `tasks/milestone1-progress-log.md`, `## M1-D1`).

## Dynamic remeshing at large vertex counts

- **About 97 % of a large remeshing step is outside the direct sum, in an
  unmeasured phase.** In large_rollup's V1 pilot (np 4 HIP, level 6,
  `h_max` 4.1e-3) s/step rose from 0.12 at 40,962 vertices to 35 at 136,952,
  about `V^2.37` for V ≥ 65,000, while the direct sum alone scales to about
  1.3 s/step at 137k. Which phase holds the rest (remesh passes,
  `rebuildState`, checkpoint, diagnostics) is unmeasured, and it sets the
  production estimate (67.9 h on np 4; 2,426 h for level 7). D1 proposed a
  profiling run (about 20 steps in pdebug from
  `V1/out/checkpoint_t00002p208576_step0003566.h5`), not run. Jobs
  `f3jBPQzmiXhq` … `f3jGiqL31AFH`. Observed in large_rollup V1/D1
  (`tasks/large_rollup-progress-log.md`, `## V1`, `## D1 — re-cost after V1`).
- **Skip the collapse sizing field when collapse is off.** `DynamicRemesh::remesh`
  (`src/Beatnik_DynamicRemesh.hpp:1398-1402`) allocates `collapse_target` and
  runs `vertexTargetEdgeLength`, with its halo exchanges and reductions, on
  every pass, then `collapseShortEdges` returns at `collapse_factor <= 0`. Every
  split-only run, the T4b gate member included, pays one extra sizing-field
  evaluation per remesh. Guard it on `collapse_factor > 0`. Observed in T4d2
  (`tasks/milestone1-progress-log.md`, `## T4d2`).
- **Do not re-request quality flips already rejected as duplicates.** The
  `flipEdgesForQuality` mask does not test whether the new diagonal exists, and
  a rejected flip touches no face, so it is requested again in every later round
  of the sweep (all 8 duplicate rejections of case 4d's sweep 2 repeat round 1),
  and an empty-mask round still builds one `faceAdjacency()` and does one
  reduction. Observed in T4d3 (`tasks/milestone1-progress-log.md`, `## T4d3`,
  `## T4d3 review`).
- **Hoist `tangentialSmooth`'s per-iteration allocations.** The `displacement`
  and `saved` Views (`src/Beatnik_DynamicRemesh.hpp`, about `:1271` and
  `:1278`) are allocated inside the iteration loop although their sizes are
  fixed within a call. Harmless at the default `--remesh-smooth-iters 1`.
  Observed in T4d4 review (nit 1).

## Checkpoint output

- **The grouped XDMF master is rewritten in full every frame.** Each checkpoint
  rewrites the whole master `.xmf` on rank 0, O(frames) per frame and
  O(frames²) over a run (2560 → 7430 bytes over three frames, job
  `f3T3fdHDWBQT`). `TIMER_WRITE_MESH` does not cover it, so its cost in long
  runs is unmeasured. The full rewrite is `Tessera::MeshSeries` behaviour and
  keeps the master valid when a run is killed. Observed in grouped-io T1
  (`tasks/completed/grouped-io.md`, risk R4).
- **Work is lost at every walltime kill of a chained run.** Over V1's nine
  segments about 6,200 of 42,600 s (15 %) were re-run after cap kills, 2,200 s
  in seg9 alone, because the driver writes no checkpoint on a signal (see
  Known_issues.md, the SIGINT handler). `--checkpoint-every-steps 20` bounds the
  loss to one interval (0.32–0.79 h at projected rates) but does not remove it.
  Observed in large_rollup V1/V1j (`## V1`, `## V1j`).

## Test and analysis tooling

- **Batch `compare_output.py` invocations.** The comparator costs about 0.43 s
  per invocation, a flat 35–36 s per milestone launch at any level, backend or
  rank count: 34.9 of 41.8 s on the cheap HIP level-3 launches, and 26–30 s of
  each M1-T2 compare launch. One Python process per launch would remove most
  of it. Observed in M0-T3 (`tasks/completed/milestone0-progress-log.md`,
  `## M0-T3`) and M1-T2.
- **`sl_compare.py` is slow on refined meshes.** Job `f3oSrwEkBbuH` took
  27.5 min, 1.48 GB peak RSS and 19,043 CPU-s; each shape pair (`ld4–lf4`,
  `ld1–ld4`) is about 800 s, mostly the raycast over 966,144 faces × 864 rays
  plus numpy `rollup_observables`. Observed in steve-large-rollup T4
  (`tasks/steve-large-rollup-progress-log.md`, `## T4`).
