# Far-field evaluation overheads: the M2L op-count cap default and the diagnostics phase

**Status:** IN PROGRESS

## Problem

Two per-evaluation costs of `FarFieldSolver::evaluate`
(`src/Beatnik_FarFieldInterface.hpp`) sit on the Beatnik side of the
far-field adapter, and both are listed under "Far-field (FMM) evaluation" in
[Optimizations.md](../Optimizations.md):

1. **`FmmParams::m2l_op_count_cap` defaults to 32768**
   (`src/Beatnik_Params.hpp:439`), Canopy's own `M2L_OP_COUNT_CAP`
   (`../canopy/src/Canopy_DownwardSweep.hpp:714`). On the 483,074-vertex
   bubble at np 4 that cap overflows on every BR evaluation: the overflowing
   pairs take Canopy's per-pair fallback (`fb_count_cap` 1,834,924 pairs per
   evaluation) and the cache is emptied and refilled (`overflow_clears_max` 3
   per step), for 3.981 s/step against 2.157 s/step at a cap of 262,144
   (steve-profiling T3, `tasks/steve-profiling-progress-log.md:367-388`). The
   production run `lf4` printed 600 `M2L op count exceeded cap 32768`
   warnings in 50 steps. Every production-size run that does not pass
   `--br-fmm-m2l-op-count-cap` pays this.
2. **The diagnostics phase (`ff_diagnostics`) costs 2–9 ms per evaluation**
   on HIP at np 1: 2.10 % of the step at icosphere level 4 and 5.46 % at level
   5, `ncrit 8` (`tasks/canopy_profiling.md:1398-1410`, after O9). Splitting
   the pair count's neighbour lookups over the host threads
   (`FmmParams::parallel_p2p_pair_count`) made the phase 10–101 % *slower*
   (canopy_profiling O6, `tasks/canopy_profiling.md:1472-1478`), so where the
   time goes inside the phase is unmeasured.

End state: the default cap does not overflow on the production bubble; the
diagnostics phase is split by sub-timers; its dominant part, the near-field
pair count, is computed only when a caller requests it; and both
`Optimizations.md` entries are deleted.

**Out of scope:**
- Canopy-side eviction in place of the full cache clear on overflow. It is the
  complementary route to item 1 and is designed in
  `../canopy/tasks/downward-sweep-opt2.md`. This design changes only
  Beatnik's default; it needs nothing from that design, and that design needs
  nothing from this one.
- Canopy's own `M2L_OP_COUNT_CAP` default.
- Every other adapter phase (`ff_fwd_*`, `ff_rev_*`, the SERIAL np 4
  slowdown): those are other `Optimizations.md` entries.
- The `OMP_WAIT_POLICY=PASSIVE` setting (`scripts/tuolumne/runtime_env.sh:49`),
  a likely reason the threaded pair count was slower (each region wakes 24
  parked threads). It is not changed here; the threaded path is deleted
  (`a2b7068`).

## Approach

### Item 1: a fixed default of 262,144

`FmmParams::m2l_op_count_cap` defaults to **262,144** (2¹⁸). The choice and
its reasoning:

- **The measured demand grows weakly with N, so a default scaled with N is not
  warranted.** At 2,562 vertices (icosphere level 4, `ncrit 8`) the worst
  demanded key count is 37,846 (`Beatnik_Test_Milestone0Fmm.cpp:566-576`); at
  483,074 vertices (`ncrit 64`) it is 57,626 at np 1 (steve-profiling T3,
  recorded in `scripts/tuolumne/steve_profiling/profile.args:16-17`). A 189x
  increase in N raised demand 1.5x: under `CartesianTaylor` the keys are
  translation offsets per occupied depth, so demand follows the occupied-depth
  count, which grows like `log N`. There is no N-model to fit, and any fixed
  formula would be extrapolated from two points.
- **The cache accumulates keys across trees** (it survives every evaluation
  without an octave crossing, `FmmParams::quantize_root_half_width`), so the
  cap must cover the accumulated peak, not one tree's demand. Over 1,000
  sampled steps at np 4 the cache peaked at 58,302 keys under a cap of 262,144
  with no clear (steve-profiling T5). 262,144 is the smallest power of two at
  least 4x the worst demand measured (57,626), which is how `profile.args`
  chose it, and it is the value every steve-profiling and steve-profiling2
  run has used.
- **Raising the cap costs memory only for keys actually built.** Canopy grows
  the cache to the realized count (`_grow_m2l_op_cache`,
  `../canopy/src/Canopy_DownwardSweep.hpp:3192-3195`) and never preallocates
  to the cap; at order 3 a key is 3,200 B, so the measured 58,302-key peak is
  178 MiB per rank and a full 262,144-key cache would be 800 MiB, inside the
  2 GiB byte budget (`FmmParams::m2l_op_table_byte_budget`, 671,088 columns
  at order 3). At orders 4 and 5 the byte budget binds first, as it does now,
  through `m2l_effective_op_cap()`.
- **How overflow behaves, which is what the default is avoiding.** In the
  stage-3 merge, keys past `effective_op_cap` get op index -1 and route to the
  per-pair fallback, with one `[Canopy] M2L op count exceeded cap` line per
  build (`Canopy_DownwardSweep.hpp:2645-2668`, `:2985-3001`). In stage 4, if
  the resident cache plus this tree's missing keys exceed the cap, the whole
  cache is cleared and every key of this tree rebuilt
  (`Canopy_DownwardSweep.hpp:3176-3190`); a cache already over the cap is
  cleared outright (`:3164-3165`).

**What it changes numerically.** A run whose demand or accumulated cache
exceeded 32,768 moves pairs from the fallback to the table path, which is the
same mathematics bitwise different (`Beatnik_Params.hpp:420-424`), so its
velocities change at round-off-to-truncation level. A run that never reached
32,768 keys is bit-identical. No test in the `regression` tier is affected:
all five members run `--br-approximation direct`
(`Beatnik_Test_InitialConditions.cpp:205`,
`Beatnik_Test_DirectSolve10Steps.cpp:341`,
`Beatnik_Test_RefineSplitEdges.cpp:282`,
`Beatnik_Test_DynamicRemeshSplit.cpp:318`,
`Beatnik_Test_BirkhoffRott.cpp:393`) and never construct a `FarFieldSolver`.
The `milestone` FMM members set the cap explicitly (`kM2LOpCountCap`, 32768
at level 3 and 65536 at level 4, `Beatnik_Test_Milestone0Fmm.cpp:488`, `:593`,
applied at `:1089`), so they keep their overflow sets. Those members are under
the standing `kTauA` ruling in [CLAUDE.md](../CLAUDE.md) (raise `kTauA` if
claim A fails; never turn quantization off); nothing here re-runs them.
`Beatnik_Probe_FmmCost` pins its own default of 65536
(`Beatnik_Probe_FmmCost.cpp:178`) and is unaffected.
`Beatnik_Probe_FmmKeyDemand` without `argv[2]` uses the `FmmParams` default
and so moves to 262,144.

### Item 2: measure, then compute the pair count only on request

The phase (`Beatnik_FarFieldInterface.hpp:1798` to the end of `evaluate`)
does three things before its bookkeeping:

| Part | Code | What it costs, as far as reading shows |
| --- | --- | --- |
| `readDiagnostics` | `:964-1027`, called at `:1807` | Accessor reads (`Canopy_DownwardSweep.hpp:1346-1366`, `:1523-1571`): scalars and one by-value `std::vector<int>` of per-depth counts (`:1606-1612`). Expected negligible. |
| `p2pPairCountLocal` | `:1489`, called at `:1831` | One serial pass over the globally replicated cell list (`builder().cells()`) building a local `std::unordered_map` from key to `global_count`, then one lookup per owned leaf of `p2p_plan().neighbor_lists` (an `std::unordered_map<MortonKey, std::vector<MortonKey>>`, `../canopy/src/Canopy_CommunicationPlan.hpp:123`) and one per near-field neighbour, summing counts during the lookups. Rebuilt on every evaluation. |
| `MPI_Allreduce` | `:1847`, 9 `long long` | Trivial at np 1. At np > 1 it also absorbs waiting on the slowest rank's preceding phases. |

The `Optimizations.md` plan is followed: **T2 adds level-2 sub-timers and
measures; the pair count is changed only where the sub-timers put the time.**
T2 put 99.9 % of the phase in `ff_diag_pair_count` at level 5 np 1 (5.992 of
6.000 ms; log `## T2`).

**An index of the pair count is measured and rejected.** The counts
(`CellInfo::global_count`, `../canopy/src/Canopy_TreeBuilder.hpp:125`)
change at every maintenance, but a `Migrate` keeps the cell keys, their
positions in `cells()` and the neighbour lists, so a host CSR of positions
could be reused across `Migrate` evaluations and rebuilt on every other.
Every rebuild measured costs more than T2's per-evaluation map, which builds
a key-to-count `std::unordered_map` over `cells()` and sums the counts during
its lookups. Level 5 np 1, ms per evaluation of `ff_diag_pair_count`:

| Pair count | step-40 window (53 `Migrate`, 64 `Rebalance`) | step-120 window (120 `Rebalance`) | median |
| --- | --- | --- | --- |
| per-evaluation map (T2) | 5.568 | 5.992 | 5.992 |
| per-evaluation map, restored (T3) | 5.172 | 4.857 | 4.906 |
| index, `std::lower_bound` over `CellInfo` (T3, stopped) | 10.009 | 18.464 | 16.630 |
| index, hash rebuild (T3a) | 7.478 | 12.379 | 11.216 |
| index, flat-key rebuild (T3a) | 11.490 | 20.598 | 18.561 |

(logs `## T3 (stopped …)`, `## T3a`). Even the hash rebuild costs about 2x
the map in an all-`Rebalance` window: it builds the same map, then appends
the CSR's five arrays and makes a second, key-checked pass to count. On
the probe most evaluations are `Rebalance` (115–120 of 120 in the later
windows), so reuse cannot recover that; even the most `Migrate`-heavy window
loses. So:

- **T3 — restore the per-evaluation map.** `p2pPairCountLocal` computes the
  count as T2's job measured it: one serial pass building the map, one
  lookup per target and neighbour. The index, its rebuild strategies and
  their selector are deleted.
- **T4 — compute the count only when a caller asks.** The count is the only
  part of the phase no caller in production reads, so not computing it
  removes about 99.9 % of the phase from every production evaluation, which
  no index can match. A caller that reads it requests it and pays T2's cost.
  The reduction itself stays, because the same `MPI_Allreduce` carries the
  round-trip check (`global[4]`, `:1850-1856`) that throws on a dropped or
  duplicated source.

### Build budget

Waiting on binaries dominates. In spack mode one `spack install` of the dev
env rebuilds every target, and any touch of `Beatnik_FarFieldInterface.hpp`
or `Beatnik_Params.hpp` is a 10–11 min, 90–100 CPU-min rebuild
(`Optimizations.md`, "Instantiate the six Canopy basis/order arms once").
So:

| Task | Installs | Jobs (all `pdebug`, dev env) |
| --- | --- | --- |
| T1 | 1 | `ffo_cap_default.flux` (~3 min) + `t4_fmm_vs_direct.flux 1` |
| T2 | 1 | `ffo_diag_probe.flux` (~10 min) |
| T3a | 1 | `ffo_pair_index_arms.flux` (~6 min) |
| T3 | 1 | `ffo_diag_probe.flux t3` + `t4_fmm_vs_direct.flux` (ranks 1–6) |
| T4 | 1 | `ffo_diag_probe.flux t4` + `t4_fmm_vs_direct.flux 1` |

Rules (Conventions repeats them as checkable rows):
- **One install per task**, after the task's last code commit. T1 and T2 are
  independent; a session implementing both may verify both from one install,
  with separate commits per task.
- **Header-only rebuild caveat** (`systems/tuolumne/claude.md` §3): before the
  install, `touch` the consumer `.cpp` of every binary the task runs —
  `examples/02_adaptive_mesh_bubble/profile_bubble.cpp`,
  `tests/regression_tests/Beatnik_Probe_FmmCost.cpp`,
  `tests/unit_tests/Beatnik_Test_FmmVsDirect.cpp` — and confirm in each job
  log that `exe mtime` is later than the task's last code commit.
- **No task runs the `regression` gate**: no gate member reaches the changed
  code (all five run `--br-approximation direct`, see Item 1). **No task runs
  the `milestone` tier**: it takes hours, and T1 and T3 do not change its
  members' numerics (explicit caps; an exact integer count). T1 and T4 edit
  milestone sources (comments; a request line), and the one install proves
  they compile.
- **No task builds anything to learn whether a failure predates it.** Read
  `Known_issues.md` and the log, record the failure, and stop for the user if
  that does not settle it.
- **Reviews reuse the implementing session's binaries and job outputs.** A
  reviewing session does not rebuild unless
  `git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake`
  is non-empty; the commits and job IDs are on the log's `**Commits:**` and
  `**Jobs:**` lines, and the job logs are the evidence.

### Order with ff-adapter-comm and the Canopy designs

This design and [ff-adapter-comm.md](ff-adapter-comm.md) edit the same file
(`src/Beatnik_FarFieldInterface.hpp`), add `ff_*` keys to the same probe
(`Beatnik_Probe_FmmCost`) and install into the same dev env prefix, so the
two run one task at a time, in this order:

1. T1 (this design), then T2. T1 goes first because it changes the step every
   later share is measured against: at np 4 on the 483k bubble the default
   cap overflows on every evaluation, and raising it cut the step from 3.981
   to 2.157 s (Item 1). The level-4 icosphere runs also exceed 32768 keys
   (33,534 at np 1, canopy_profiling O1), so the small-mesh SMS rows move too.
2. ff-adapter-comm T1, which depends on T1 here for that baseline.
3. T3a, T3, then T4.
4. ff-adapter-comm T2 onward, which depends on T3 and T4 here being DONE, so its larger edit of the adapter starts from the
   final diagnostics phase.

**Shared install.** T1, T2 and ff-adapter-comm T1 may be verified from one
`spack install`, with separate commits per task. A session doing that writes
the install's commit and job IDs into both progress logs, under each task's
own section.

**Canopy develop is held fixed while this design runs.** No task here depends
on a Canopy change. Three Canopy designs touch this design's code when they
merge into develop:
- `../canopy/tasks/solve-work-trim.md` T1 replaces `Solver::solve`'s
  `bool compute_gradient` with a `SolveOutputs` enum, so Beatnik's `+canopy`
  build fails until that design's T2 updates the adapter's `solve` calls.
- `../canopy/tasks/solve-work-trim.md` T2 and
  `../canopy/tasks/near-field-balance.md` T3 edit
  `Beatnik_FarFieldInterface.hpp` and `FmmParams` (`Beatnik_Params.hpp`).
- `../canopy/tasks/downward-sweep-opt2.md` T2 (operator-cache eviction)
  changes what an overflow costs, though not when one happens; the overflow
  checks in T1's exit criterion still hold.

If a Canopy merge lands while a task here is open, the task records the
Canopy commit its install carried and takes a fresh baseline in its own job
rather than comparing against a job from before the merge.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| Build only with `spack install` in the dev env (`~/spack_envs/tuolumne_beatnik`); never `cmake`/`make`, never the production or profiling env | The checkout is spack mode; the profiling env may hold queued steve-profiling2 jobs, and reinstalling an env under a live job SIGBUSes it | `BEATNIK_ENV_DRY_RUN=1 source scripts/lib/beatnik_env.sh` reports `spack`; the log's install line names the dev env |
| One install per task; touch the run binaries' `.cpp` first; job logs show `exe mtime` after the last code commit | Build budget above | Log `**Jobs:**` lines; `exe mtime` lines in the job logs |
| A reviewing session does **not** recompile when `git diff <impl-commits>..HEAD -- src tests examples CMakeLists.txt cmake` is empty; it re-reads the recorded job logs instead. It recompiles only when that diff is non-empty | Builds are the bottleneck; an unchanged tree reproduces the same binary | The review section quotes the diff command and its (empty) output |
| New batch scripts source `scripts/lib/beatnik_env.sh` first, resolve binaries with `beatnik_exe`, refuse `BEATNIK_USE_PROD=1`, and carry the BSD-3-Clause header block | CLAUDE.md; the jobs measure the dev build (level-2 timers) | `head -20` shows the header; `grep -n 'beatnik_exe\|BEATNIK_USE_PROD' scripts/tuolumne/ffo_*.flux` |
| Jobs are submitted with `flux batch` from the login node; nothing is launched interactively | `flux run` on a login node blocks forever | Log `**Jobs:**` lines carry flux job IDs |
| Timer keys are `static constexpr const char*` constants in `src/Profiling.hpp` named `TIMER_FF_DIAG_*`, strings `ff_diag_*`, timed with `BEATNIK_SCOPED_TIMER_DETAILED` (level 2) | Matches the ten `ff_*` phases (`src/Profiling.hpp:69-79`) | `grep -n 'ff_diag_' src/Profiling.hpp src/Beatnik_FarFieldInterface.hpp` |
| The `ff_diag_*` keys are sub-phases: listed in `fmm_phase_entries()` at indent 2 under "Diagnostics", **not** added to the probe's `kFfPhases` (which tile `ff_evaluate_total`) nor to the reducer's `ADAPTER` tuple | Adding them there double-counts the phase in every share | `grep -n 'ff_diag' tests/regression_tests/Beatnik_Probe_FmmCost.cpp tests/regression_tests/fmm_profile_reduce.py`, read against `kFfPhases` and `ADAPTER` |
| The 9-element `MPI_Allreduce` runs on every rank on every evaluation, whatever T4's setting; any branch on the request setting is on `FmmParams`, which every rank holds identically | A collective behind a rank-dependent branch deadlocks | By reading: no `MPI_` call inside a branch on a local quantity in the diagnostics phase |
| The pair count is serial host code over a `std::unordered_map<Canopy::MortonKey, long long>` local to `p2pPairCountLocal`, rebuilt on every evaluation that computes the count; no member state, no Kokkos View, no kernel, no `parallel_`, no `deep_copy` | The inputs (`cells()`, `neighbor_lists`) are host containers; the threaded lookup (O6) and every index (T3, T3a) measured slower | `grep -n unordered_map src/Beatnik_FarFieldInterface.hpp` hits only the include and `p2pPairCountLocal`; the task's `git diff` shows no `Kokkos::View`, `KOKKOS_LAMBDA` or `parallel_` there |
| An unrequested pair count (T4) reports `global_p2p_pair_count == -1` and `p2p_pair_fraction` a quiet NaN, documented on the declarations | NaN fails every `<`/`>` bound check, so a reader that forgot to request fails rather than passes; -1 is not a count | By reading the two declarations and their assignment |
| Comments say what the code does now; no history words | CLAUDE.md | `git diff -U0 \| grep -nE 'used to\|previously\|no longer\|is gone\|the old'` prints nothing |
| No formatter; untouched lines stay byte-identical | CLAUDE.md | The diff contains no whitespace-only hunks |
| The task that implements an optimization deletes its `Optimizations.md` entry in the same change; README rows for a changed default or a deleted knob change in the same change | CLAUDE.md | `grep -n 'm2l_op_count_cap\|diagnostics phase' Optimizations.md`; `grep -n 'parallel_p2p_pair_count\|32768' README.md` |
| Units, signs, sentinels and per-rank/global scope are stated on each new or changed declaration | They are not recoverable from code | By reading |

### Deliberate deviations

- **Beatnik's default cap differs from Canopy's.** Canopy keeps 32768
  (`Canopy_DownwardSweep.hpp:714`); Beatnik's `FmmParams` carries its own
  member, so the two may differ, and the sheet geometry Beatnik runs is what
  the 262,144 measurement is of.
- **`scripts/tuolumne/steve_profiling/profile.args` keeps its explicit
  `--br-fmm-m2l-op-count-cap 262144`.** Measurement configurations pin every
  value they depend on, as the probes do; the line is redundant with the new
  default, not wrong.
- **The pair count is neither threaded nor indexed.** The parallel lookup
  measured slower (O6), and so did every index rebuild (Item 2). T4 removes
  the count from the evaluations no caller reads instead, and no hybrid
  (count directly on a rebuild, reuse an index on a `Migrate`) is designed:
  it could only beat T2's map on `Migrate`-dominated runs, and under T4 those
  runs compute no count unless a caller asks.

## Current state

- `FmmParams::m2l_op_count_cap = 32768` (`src/Beatnik_Params.hpp:439`),
  documented at `:411-438`; the same 32768 is named in comments at
  `Beatnik_Params.hpp:280`, `:397`, and `Beatnik_FarFieldInterface.hpp:210`,
  `:312`, `:338`; in example 02's help text
  (`examples/02_adaptive_mesh_bubble/InputFile.hpp:1175-1177`); in README
  rows `README.md:467`, `:508`, `:509`, `:513`; in
  `Beatnik_Probe_FmmKeyDemand.cpp:115-118` and `:319`; in the milestone
  test's comments `Beatnik_Test_Milestone0Fmm.cpp:484-488`, `:566-590`,
  `:1086-1089` (which call 65536 "raised above `FmmParams`' 32768 default");
  and as the expected default in `scripts/tuolumne/t7_cap_knob.flux:32`,
  `:51`, `:251`.
- `profile_bubble` (`examples/02_adaptive_mesh_bubble/profile_bubble.cpp`)
  prints a `### BEATNIK_PROFILE config` line carrying `m2l_op_count_cap=` and,
  per sample, `op_cap_min=`, `overflow_clears_max=`, `fb_count_cap=`
  (`:50-72`); stderr carries Canopy's `exceeded cap` line on overflow.
  `scripts/tuolumne/steve_profiling/` and `sp_run.flux` run it from the
  **profiling** env; nothing runs it from the dev env.
- The production bubble checkpoint is
  `/p/lustre5/stewartj/beatnik/rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`
  (483,074 vertices). A 3-step np 4 restart of it took 25.7 s wall
  (`verify_np04`, steve-profiling T3), with args
  `/p/lustre5/stewartj/beatnik/sp/stage/t3_verify.args`.
- `ff_diagnostics` (`Beatnik_FarFieldInterface.hpp:1812`) carries three
  level-2 sub-timers: `ff_diag_read` (`:1820`), `ff_diag_pair_count`
  (`:1850`) and `ff_diag_reduce` (`:1868`). Level-2 timers fence on exit
  (`src/Profiling.hpp:126-131`).
- `p2pPairCountLocal` (`Beatnik_FarFieldInterface.hpp:1503`, `const`) is
  serial host code: it builds a local
  `std::unordered_map<Canopy::MortonKey, long long>` from key to
  `global_count` over `cells()` (`reserve( cells.size() * 2 )`) on every
  call, then sums, per entry of `neighbor_lists`, the target's count times
  its neighbours' counts, one `find` each. A target or neighbour key absent
  from `cells()` contributes zero. It keeps no member state. `evaluate`
  calls it only when `FmmParams::p2p_pair_count`
  (`FarFieldPairCount`, `src/Beatnik_Types.hpp:195-205`; default `Off`)
  is `EveryEvaluation`, inside the `ff_diag_pair_count` scope; under `Off`
  the rank contributes 0 to the unchanged 9-element `MPI_Allreduce` and the
  adapter publishes `global_p2p_pair_count = -1` and a quiet-NaN
  `p2p_pair_fraction` (`:1902-1917`).
- `FmmParams::parallel_p2p_pair_count`, its probe key and its README row are
  deleted (`a2b7068`).
- `Beatnik_Probe_FmmCost` prints `p2p_frac` and the integer `p2p_pairs`
  (`:982`) in every `[cost]` row; its key `p2p_pair_count=<0|1>` (default 1)
  sets the request, and `ffo_diag_probe.flux` runs one level 5 np 1 launch
  with it 0.
- `_diagnostics.maintenance` is set before the diagnostics phase: `Setup` at
  `:1658`, the `autoMaintain` result at `:1637`.
- Readers of `global_p2p_pair_count` / `p2p_pair_fraction`, each setting
  `FarFieldPairCount::EveryEvaluation` on the `FmmParams` it reads:
  `examples/02_adaptive_mesh_bubble/profile_bubble.cpp` (`main`, `:520`),
  `tests/regression_tests/Beatnik_Probe_FmmCost.cpp` (`makeParams`, by its
  key), `Beatnik_Probe_FmmKeyDemand.cpp` (`makeFmmParams`),
  `Beatnik_Test_FmmScan.cpp` (the arm's `FmmParams`, `:819`),
  `Beatnik_Test_Milestone0Fmm.cpp` and `Beatnik_Test_Milestone0FmmL4.cpp`
  (`makeFmmParams`, shared by inclusion),
  `tests/unit_tests/Beatnik_Test_FmmVsDirect.cpp` (`makeFmmParams`), whose
  group 9 checks the `Off` sentinels (found by
  `grep -rn 'p2p_pair_fraction\|global_p2p_pair_count' src tests examples`).

## Progress log

Session record: [ff-evaluate-overheads-progress-log.md](ff-evaluate-overheads-progress-log.md).
Consult it before implementing a task, changing a signature, or reopening a
question this design treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

**Reviews do not recompile unchanged code.** A reviewing session runs
`git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake`.
If it is empty, the review judges the exit criterion from the job logs on the
task's `**Jobs:**` line and the binaries the implementing session built, and
runs no install and no job. It installs and re-runs only the task's own jobs
when that diff is non-empty.

## Task sequence

### T1 — Default `FmmParams::m2l_op_count_cap` to 262,144 — **DONE**
**Depends on:** none.
**Fill in:**
- `src/Beatnik_Params.hpp:439` → `int m2l_op_count_cap = 262144;` and the
  member's comment `:411-438`: state the default, the measured demands and
  accumulated peak (Item 1), and that Canopy's own default is 32768. Rewrite
  `:280` and `:397` to name `m2l_op_count_cap` rather than "the 32768-key
  cap", with the byte-budget factor recomputed (671,088 / 262,144 = 2.56).
- `src/Beatnik_FarFieldInterface.hpp:210`, `:312`, `:338`: name
  `FmmParams::m2l_op_count_cap` instead of "Canopy's 32768-key cap".
- `examples/02_adaptive_mesh_bubble/InputFile.hpp:1177`: `(262144)`.
- `README.md:467`, `:508`, `:509`, `:513` (the 32768 figures and the "1.150x
  this default" / "already past this member's default cap" sentences). Read
  `:581` and leave it if it names Canopy's own cap.
- `tests/regression_tests/Beatnik_Probe_FmmKeyDemand.cpp:115-118`, `:319`.
- `tests/regression_tests/Beatnik_Test_Milestone0Fmm.cpp:484-488`, `:566-590`,
  `:1086-1089`: comments only, restated as "level 3 pins 32768 and level 4
  pins 65536, both below the `FmmParams` default"; `kM2LOpCountCap` values
  unchanged.
- `scripts/tuolumne/t7_cap_knob.flux:32`, `:51`, `:251`: the expected default
  becomes 262144.
- New `scripts/tuolumne/ffo_cap_default.flux`: one node, `-q pdebug`,
  `-t 15m`, dev env. Two `profile_bubble` launches at np 4, each restarting
  from the split4 checkpoint with `t3_verify.args` (3 steps) read from
  `/p/lustre5/stewartj/beatnik/sp/stage/`, minus its
  `--br-fmm-m2l-op-count-cap 262144`: launch **A** adds nothing; launch **B**
  adds `--br-fmm-m2l-op-count-cap 32768`. Shape from `sp_run.flux` (launch
  line, binding, `restarted from` mark) but resolving `profile_bubble` with
  `beatnik_exe` from the dev env. Output under
  `/p/lustre5/stewartj/beatnik/ffo/T1/`.
- `Optimizations.md`: delete "Raise `FmmParams::m2l_op_count_cap`'s default
  for production-size meshes".

**Removes:** every statement that `FmmParams`' default is 32768 (list above);
the `Optimizations.md` entry.
**Reference:** Item 1; Canopy overflow behaviour at
`../canopy/src/Canopy_DownwardSweep.hpp:2645-2668`, `:3160-3195`.
**Do:**
1. Edit, commit, `touch` the three consumer `.cpp`, one `spack install`.
2. Submit `ffo_cap_default.flux` and `t4_fmm_vs_direct.flux 1`.

**Exit criterion:** in the `ffo_cap_default.flux` log, launch **A**'s
`### BEATNIK_PROFILE config` line reads `m2l_op_count_cap=262144`, its `end`
lines read `fb_count_cap=0` and `overflow_clears_max=0`, and its output has no
`exceeded cap` line; launch **B**'s config reads `m2l_op_count_cap=32768`, it
prints `exceeded cap 32768`, and its `fb_count_cap` is non-zero (the failure
direction: the explicit option still binds, so A's clean run is the default
and not a broken cap). `t4_fmm_vs_direct.flux 1` exits 0 on HIP.
`grep -rn '32768' src examples README.md` shows only statements about
Canopy's own default or the milestone pins.

**Met.** Job `f3qx61PDhiEB` (`ffo_cap_default.flux`, dev-env binary built
from `a98f7bd`, `exe mtime` after it) printed PASS on all twelve clauses:
launch A's config reads `m2l_op_count_cap=262144`, all three `end` lines read
`fb_count_cap=0` and `overflow_clears_max=0`, and it printed no `exceeded
cap`; launch B's config reads `m2l_op_count_cap=32768`, it printed `exceeded
cap 32768` and its `fb_count_cap` is 1,834,924–1,841,005. Job `f3qx4UidQwy1`
(`t4_fmm_vs_direct.flux 1`) exited 0, 39/39 checks on HIP. The grep shows
only Canopy-default statements (`Beatnik_Params.hpp:280`, `:415`;
`README.md:509`, `:513`, `:581`); `t7_cap_knob.flux` names 32768 only as
Canopy's constant, and `Optimizations.md` has no `m2l_op_count_cap` entry.

### T2 — Split `ff_diagnostics` with level-2 sub-timers and measure it — **DONE**
**Depends on:** none.
**Fill in:**
- `src/Profiling.hpp`: constants `TIMER_FF_DIAG_READ = "ff_diag_read"`,
  `TIMER_FF_DIAG_PAIR_COUNT = "ff_diag_pair_count"`,
  `TIMER_FF_DIAG_REDUCE = "ff_diag_reduce"` after `TIMER_FF_DIAGNOSTICS`
  (`:79`); three rows at indent 2 after "Diagnostics" in
  `fmm_phase_entries()` (`:165-179`); the level comment (`:28-31`) names them.
- `src/Beatnik_FarFieldInterface.hpp`, diagnostics phase (`:1813-1855`): a
  scope around `readDiagnostics` (`:1823`); hoist `p2pPairCountLocal()` out of
  the `local[9]` initializer into a `const long long` computed in its own
  scope; a scope around the `MPI_Allreduce` (`:1854`). Behaviour unchanged.
- `tests/regression_tests/Beatnik_Probe_FmmCost.cpp`: a `kFfDiagSubphases`
  list beside `kFfPhases` (`:185-190`), emitted per evaluation (mean and
  `.max`) in `[cost]` rows by the same loops as `kFfPhases` (`:867-930`),
  absent from `[cost-total]`'s share list; and a `p2p_pairs` key (the integer
  `global_p2p_pair_count` of the window's last evaluation) beside `p2p_frac`
  (`:953`). Header doc (`:85-115`) names both.
- `tests/regression_tests/fmm_profile_reduce.py`: a `DIAG_SPLIT` tuple of the
  three keys beside `ADAPTER` (`:607`), outside it, and a `--self-test` case
  (`self_test`, `:695`) showing a row with the keys reduces to the same
  adapter sum as one without.
- New `scripts/tuolumne/ffo_diag_probe.flux`: one node, `-q pdebug`,
  `-t 20m`, dev env, shape from `scripts/tuolumne/cprof_knob_arms.flux`.
  `Beatnik_Probe_FmmCost` on HIP at (level 4, np 1), (level 5, np 1),
  (level 4, np 4), (level 5, np 4), each `120 40` (steps, sample_every) with
  `ncrit=8 order=3 mac_theta=0.3 m2l_op_count_cap=65536` passed explicitly, and
  one `bogus=1` launch that must exit non-zero naming `bogus`. Its first
  argument is a run label (`run=<label>_L<l>_np<n>`), so T3 and T4 re-run the
  same script. Estimated wall under 10 min (level 5 np 1 is about 0.33 s/step
  from O9's shares).

**Removes:** nothing.
**Reference:** the phase table in Item 2; O6's probe-key pattern
(`tasks/canopy_profiling.md:1424-1446`).
**Do:**
1. Edit, commit, `python3 tests/regression_tests/fmm_profile_reduce.py --self-test`,
   `touch` the probe `.cpp`, one `spack install`.
2. Submit `ffo_diag_probe.flux t2`; reduce with
   `fmm_profile_reduce.py --format probe <log>`.
3. Record in the log, per run, the medians over `[cost]` rows after step 1 of
   `ff_diagnostics` and each `ff_diag_*` (ms per evaluation and share of the
   step as `3 × phase / step_wall`), the remainder
   `ff_diagnostics − Σ ff_diag_*`, and the `p2p_pairs` series (T3 compares
   against it).
4. Apply the **decision rule** and record the verdict:
   - `ff_diag_pair_count` is at least half of `ff_diagnostics` at level 5
     np 1 → T3 runs.
   - Otherwise T3 does not apply as written. Record which part holds the time
     and stop for a design change (`design-doc-writer` adds the task that
     targets it); T3 and T4 stay NOT STARTED.
   - `ff_diag_reduce` at np 4 is reported as synchronization on earlier
     phases, not as diagnostics work, and does not count toward either branch.

**Exit criterion:** `fmm_profile_reduce.py --self-test` prints `self-test: OK`;
the `ffo_diag_probe.flux t2` log has the `bogus=1` launch exiting non-zero with
a message naming `bogus`, and every `[cost]` row of the four runs carries the
three `ff_diag_*` keys with non-negative values (not the `-1` sentinel) whose
sum does not exceed `ff_diagnostics`, plus a `p2p_pairs` key; the log records
the split and the decision-rule verdict.

**Met.** `fmm_profile_reduce.py --self-test` prints `self-test: OK`. Job
`f3qx4UrCFHP5` (`ffo_diag_probe.flux t2`) ended rc 0: the `bogus=1` launch
exited 1 with `unknown key 'bogus'`; all 16 `[cost]` rows of the four runs
carry the three `ff_diag_*` keys non-negative, their sum at most
`ff_diagnostics` (remainder ≤ 3 µs), and `p2p_pairs`; the reducer's count
check passed every row. Verdict: `ff_diag_pair_count` is 99.9 % of
`ff_diagnostics` at level 5 np 1, so T3 runs.

### T3a — Measure the two index-rebuild strategies and pick the faster — **DONE**
**Depends on:** T2.
**Fill in:**
- `src/Beatnik_Types.hpp`, after `FarFieldBasis` (`:189-193`):
  `enum class FarFieldPairIndexBuild { HashMap, FlatKeys };`, each enumerator
  documented (Item 2's **hash** and **flat**). It exists for this measurement
  and T3 deletes it.
- `src/Beatnik_Params.hpp`, `FmmParams` after `forward_route_from_reverse`
  (`:575`): `FarFieldPairIndexBuild pair_index_build =
  FarFieldPairIndexBuild::HashMap;`, commented as the rebuild strategy of
  the near-field pair-count index, with no CLI option.
- `src/Beatnik_FarFieldInterface.hpp`, `buildPairIndex` (`:1548`): the
  strict-ascending check stays; the `std::lower_bound` over `CellInfo`
  records is replaced by the two arms, selected by
  `_params.pair_index_build`:
  - `HashMap`: a local `std::unordered_map<Canopy::MortonKey, int>`,
    `reserve( cells.size() )`, filled in one pass over `cells()`; each key is
    then one `find`.
  - `FlatKeys`: a `std::vector<Canopy::MortonKey>` of `cells()`' keys, filled
    in one pass (kept as a member so a rebuild does not reallocate); each key
    is then one `std::lower_bound` over it.
  Both produce the same `_pair_*` arrays, so `p2pPairCountLocal` (`:1499`)
  and the per-read key check are unchanged. Keep `<algorithm>`; add
  `<unordered_map>` back to the includes.
- `tests/regression_tests/Beatnik_Probe_FmmCost.cpp`: a
  `pair_index_build=<hash|flat>` key beside `forward_route_from_reverse`
  (header doc `:63-66`, option `:336-337`, parse `:447-455`, accepted list
  `:478`, `makeParams` `:528`); any other value throws naming the key; the
  `[fmmcost] header` line (`:760`, `:772`) echoes it.
- New `scripts/tuolumne/ffo_pair_index_arms.flux`: one node, `-q pdebug`,
  `-t 20m`, dev env, preamble, provenance and binding copied from
  `scripts/tuolumne/ffo_diag_probe.flux`, the same knobs (`ncrit=8 order=3
  mac_theta=0.3 m2l_op_count_cap=65536`) and the same four configurations
  (`120 40`). For each configuration it launches arm `hash` then arm `flat`
  back to back (`run=t3a_<arm>_L<l>_np<n>`), so drift over the job hits both
  arms alike. Then two failure launches that must exit non-zero, each named
  in the message: `pair_index_build=sorted` (naming `pair_index_build`) and
  `bogus=1` (naming `bogus`). Output under
  `/p/lustre5/stewartj/beatnik/ffo/diag/`. Expected wall about 4.5 min (two
  of T2's 122 s four-run set).

**Removes:** the `std::lower_bound` over `cells()`' `CellInfo` records in
`buildPairIndex`.
**Reference:** Item 2 (the two arms and why); log `## T3 (stopped …)` for
the measured cost of the `CellInfo` search; `buildPairIndex`'s current body
for the skip semantics, which both arms keep.
**Do:**
1. Edit, commit, `touch` the probe `.cpp`, one `spack install`.
2. Submit `ffo_pair_index_arms.flux`.
3. Record in the log, per arm and run, the `ff_diag_pair_count` and
   `ff_diagnostics` medians over the steps after 1 (ms per evaluation, and
   `ff_diagnostics` as `3 × phase / step_wall`), and each arm's level 5
   np 1 step-120 row (all `Rebalance`: the rebuild cost) and step-40 row
   (53 `Migrate`).
4. **Decision rule:** the arm with the lower `ff_diag_pair_count` median at
   level 5 np 1 is the winner. Record the verdict and both medians. If the
   winner's median is not below T2's 5.992 ms, T3 cannot meet its criterion:
   record that and stop for a design change.

**Exit criterion:** the `ffo_pair_index_arms.flux` log shows both failure
launches exiting non-zero with messages naming `pair_index_build` and `bogus`;
every `[cost]` row of all eight runs carries `p2p_pairs` equal to T2's row for
the same run and step (job `f3qx4UrCFHP5`), so both arms count correctly;
and the log records both arms' medians and the decision-rule verdict naming
the winner.

**Met.** Job `f3qy9fRTPWZV` (`ffo_pair_index_arms.flux`, commit `b70cfa6`,
dirty 0, canopy `c5b448f`, `exe mtime` 15:26:32 after the commit) exited 0.
`pair_index_build=sorted` exited 1 with "pair_index_build must be hash or
flat, got 'sorted'", and `bogus=1` exited 1 with "unknown key 'bogus'".
`p2p_pairs` equals T2's row (job `f3qx4UrCFHP5`) in all 32 `[cost]` rows of
the eight runs, step 1 included. `ff_diag_pair_count` median at level 5
np 1: `hash` 11.216 ms, `flat` 18.561 ms; **the winner is `hash`**, slower
than `flat` in every window. The winner is **not** below T2's 5.992 ms, so
by Do step 4 no index meets T3's time clause, and T3 restores the
per-evaluation map instead (Item 2; log `## T3a`).

### T3 — Restore the per-evaluation map pair count; delete the index — **DONE**
**Depends on:** T3a.
**Fill in:**
- `src/Beatnik_FarFieldInterface.hpp`, `p2pPairCountLocal` (`:1500`): the
  serial computation of T2's binary, the code after the
  `if ( _params.parallel_p2p_pair_count )` block in
  `git show 769467d:src/Beatnik_FarFieldInterface.hpp` (`:1483-1540`, the
  serial loop from `:1525`): a local `std::unordered_map<Canopy::MortonKey, long long>` from key to
  `global_count`, `reserve( cells.size() * 2 )`, filled in one pass over
  `cells()`; then, per entry of `neighbor_lists`, one `find` for the target
  and one per neighbour, a target or neighbour key absent from the map
  contributing zero. The function is `const` again. Its doc comment keeps
  the opening paragraphs (Canopy has no such counter; the sum over owned
  leaves; why the count matters) and states the cost model: one map build
  over every cell of the replicated list and one lookup per target and
  neighbour, per evaluation. It says nothing of threads or an index.
  `<unordered_map>` stays; drop `<algorithm>` only if no other
  `<algorithm>` name remains in the file.
- Same file: delete `buildPairIndex` (`:1536-1628`, with its doc comment),
  the `_pair_*` members, `_pair_flat_keys`, `_pair_cells_size`,
  `_pair_neighbor_lists_size` and `_pair_index_valid` (`:2061-2091`, with
  their doc comments), and with them the stale-index and non-ascending
  `std::runtime_error` throws.
- `src/Beatnik_Types.hpp`: delete `FarFieldPairIndexBuild` (`:195-209`).
- `src/Beatnik_Params.hpp`: delete `FmmParams::pair_index_build`
  (`:577-583`).
- `tests/regression_tests/Beatnik_Probe_FmmCost.cpp`: delete the
  `pair_index_build` key: header doc (`:67-71`), option member (`:343-344`),
  parse branch (`:463-475`), its name in the accepted list (`:498`),
  `makeParams` (`:550`) and the header echo (`:783`, `:795-798`).
- Delete `scripts/tuolumne/ffo_pair_index_arms.flux`.
- `tasks/ff-evaluate-overheads.md`: Item 2's `p2pPairCountLocal` row and
  Current state's `p2pPairCountLocal` bullet describe the restored map, with
  line numbers re-read after the edit.
- `Optimizations.md`, "Find and cut the cost of the far-field adapter's
  diagnostics phase" (`:140-155`): delete the sentence naming
  `FmmParams::parallel_p2p_pair_count` and the "drop the per-evaluation map"
  sub-option; state T2's split (`ff_diag_pair_count` 99.9 % of the phase at
  level 5 np 1) and that indexing the count measured slower
  (ff-evaluate-overheads T3, T3a). The entry stays; T4 deletes it.

**Removes:** `buildPairIndex`; the `_pair_*` members, `_pair_flat_keys`,
`_pair_cells_size`, `_pair_neighbor_lists_size`, `_pair_index_valid`;
`FarFieldPairIndexBuild`; `FmmParams::pair_index_build`; the probe's
`pair_index_build` key, accepted-list entry and header echo;
`ffo_pair_index_arms.flux`; the `Optimizations.md` text above.
`FmmParams::parallel_p2p_pair_count`, its probe key and its README row are
already deleted (`a2b7068`) and are not restored.
**Reference:** `769467d`'s `p2pPairCountLocal` (above); Item 2; log `## T2`
(the medians and `p2p_pairs` series it must match).
**Do:**
1. Implement, commit, `touch` `Beatnik_Probe_FmmCost.cpp` and
   `Beatnik_Test_FmmVsDirect.cpp`, one `spack install`.
2. Submit `ffo_diag_probe.flux t3` and `t4_fmm_vs_direct.flux` (ranks 1–6:
   the count is a cross-rank sum, and odd counts change the decomposition).
3. Record in the log each run's `ff_diag_pair_count` and `ff_diagnostics`
   medians beside T2's.

**Exit criterion:** `p2p_pairs` in every `[cost]` row of
`ffo_diag_probe.flux t3` equals T2's row for the same run and step (job
`f3qx4UrCFHP5`); `ff_diag_pair_count`'s median at level 5 np 1 is at most
6.591 ms (T2's 5.992 ms + 10 %), with both medians in the log; the job's
`bogus=1` launch exits non-zero naming `bogus`; `t4_fmm_vs_direct.flux` exits
0 at ranks 1–6 on HIP; and
`grep -rn 'parallel_p2p_pair_count\|pair_index_build\|FarFieldPairIndexBuild\|buildPairIndex\|_pair_index_valid' src tests examples scripts README.md Optimizations.md`
prints nothing.

**Met.** Commit `6cd29e2`, one `spack install` of the dev env (85 build
warnings, all in Kokkos' `Kokkos_HIP_KernelLaunch.hpp`). Job `f3r94tAANQvB`
(`ffo_diag_probe.flux t3`; commit `6cd29e2`, dirty 0, canopy `c5b448f`,
`exe mtime` 12:28:37 after the commit's 12:11:32) exited 0: `p2p_pairs`
equals T2's row (job `f3qx4UrCFHP5`) in all 16 `[cost]` rows, step 1
included, with `particles` and `m2l_pairs` equal too; `ff_diag_pair_count`'s
median at level 5 np 1 is 4.906 ms against T2's 5.992 ms (bound 6.591), and
`ff_diagnostics`' 4.913 against 6.000 ms; `bogus=1` exited 1 with "unknown
key 'bogus'", its accepted list no longer naming `pair_index_build`. Job
`f3r94tHw4eb1` (`t4_fmm_vs_direct.flux`, ranks 1–6, same binary) exited 0,
PASS at every rank count on HIP. Both removal greps print nothing, and
`grep -n unordered_map src/Beatnik_FarFieldInterface.hpp` hits only the
include and `p2pPairCountLocal` (log `## T3`).

### T4 — Compute the pair count only on request — **DONE**
**Depends on:** T3.
**Fill in:**
- `src/Beatnik_Types.hpp`, beside `FarFieldBasis` (`:189-193`):
  `enum class FarFieldPairCount { Off, EveryEvaluation };`.
- `src/Beatnik_Params.hpp`, `FmmParams`: `FarFieldPairCount p2p_pair_count =
  FarFieldPairCount::Off;` with a comment naming what `Off` reports.
- `src/Beatnik_FarFieldInterface.hpp`: under `Off`, skip
  `p2pPairCountLocal()` and contribute 0 to its `local[]` slot; after the
  reduction publish `global_p2p_pair_count = -1` and `p2p_pair_fraction =
  std::numeric_limits<double>::quiet_NaN()`. The `MPI_Allreduce` is
  unchanged. The two declarations (`:290-306`) document the sentinels. Add
  `#include <limits>` to the alphabetical block (`:182-190`): T3 removed it.
- Each reader sets `p2p_pair_count = FarFieldPairCount::EveryEvaluation` on
  the `FmmParams` it builds: `profile_bubble.cpp` (`main`, `:520`),
  `Beatnik_Probe_FmmCost.cpp` (`makeParams`, `:549`),
  `Beatnik_Probe_FmmKeyDemand.cpp` (`makeFmmParams`, `:313-337`),
  `Beatnik_Test_FmmScan.cpp` (the arm's `FmmParams`, `:819`),
  `Beatnik_Test_Milestone0Fmm.cpp` (`makeFmmParams`, `:1081-1095`;
  `Milestone0FmmL4.cpp` includes that file), `Beatnik_Test_FmmVsDirect.cpp`
  (`makeFmmParams`, `:483-497`).
  Re-run the reader `grep` from Current state first; a new hit is a reader.
- `tests/unit_tests/Beatnik_Test_FmmVsDirect.cpp`: one added check (group
  9, np 1): a solver built with `Off` reports `global_p2p_pair_count == -1`
  and a NaN `p2p_pair_fraction` after one evaluation, and its velocities are
  finite and within `kPairCountRequestTolerance` (1e-12 of the field scale)
  of the `EveryEvaluation` solver's, beside a reported request-on control.
  Two separate solves of one state are not bit-identical on HIP (log
  `## T4`), so the clause is a round-off tolerance, by the user's decision.
- `tests/regression_tests/Beatnik_Probe_FmmCost.cpp`: the probe key
  `p2p_pair_count=<0|1>`, default `1`, any other value throwing with the
  key named; listed in the header doc and the accepted list, and echoed in
  the `[fmmcost] header` line.
- `scripts/tuolumne/ffo_diag_probe.flux`: one more launch, level 5, np 1,
  `p2p_pair_count=0`, `run=<label>_L5_np1_off`, between the four runs and
  the `bogus=1` launch; the header comment describes it.
- README: a `p2p_pair_count` row in the FMM tunables table.
- `Optimizations.md`: delete the diagnostics-phase entry.

**Removes:** the `Optimizations.md` entry.
**Reference:** Item 2; the sentinel handling for the fallback breakdown
(the comment at `:1809` and its reset block) is the pattern for an unavailable global field.
**Do:** check every reader's comparison on these fields by reading: each must
fail on NaN (a plain `<`, `<=`, `>` or `>=` does; a negated comparison does
not). One install; submit `ffo_diag_probe.flux t4` and
`t4_fmm_vs_direct.flux 1`.

**Exit criterion:** `t4_fmm_vs_direct.flux 1` exits 0 on HIP, including the new
`Off` check (sentinels reported, velocities within
`kPairCountRequestTolerance` of the requested solver's); `ffo_diag_probe.flux t4`
`[cost]` rows show `p2p_pairs` equal to T3's (the probe requests the count) and
`ff_diag_pair_count` present; `ff_diagnostics`' level-5 np 1 median under
`Off` is below 1 % of that launch's step (`3 × phase / step_wall`) and is
recorded in the log, measured by one extra launch of the probe with
`p2p_pair_count` left `Off` (a probe key `p2p_pair_count=<0|1>` added for it,
echoed in the header).

**Met.** Commits `8a5c39c` (code), `2aa6f1b` (FmmVsDirect control),
`501c1c3` (group 9's velocity clause a round-off tolerance, by the user's
decision after the control). Job `f3r9XzG2gyiF` (`t4_fmm_vs_direct.flux 1`;
commit `501c1c3`, `exe mtime` 13:28:03) exited 0, 44/44 on HIP: the `Off`
solver reports `-1` and `nan`, its velocity is finite and within 3.4e-16 of
the field scale of the production arm's (bound 1e-12), and the request-on
control differs by the same 3.4e-16. Job `f3r9LRrW1QuD`
(`ffo_diag_probe.flux t4`; commit `8a5c39c`, dirty 0, canopy `c5b448f`,
`exe mtime` 13:02:30; the later commits change only FmmVsDirect) exited 0:
`p2p_pairs` equals T3's (job `f3r94tAANQvB`) in all 16 requested rows,
every row carries `ff_diag_pair_count`, the `Off` run's 4 rows read
`p2p_pairs=-1` and `p2p_frac=nan`, its `ff_diagnostics` median at level 5
np 1 is 0.00602 ms, 0.005 % of the step (bound 1 %), and `bogus=1` exited 1
naming `bogus` with `p2p_pair_count` in the accepted list;
`fmm_profile_reduce.py --format probe` passes its count check 4/4 on every
run, the `Off` run included. The `Optimizations.md` entry is gone and the
history-word grep prints nothing (log `## T4`).

## Known risks

**R1. The dev env is rebuilt by another session between install and job.**
Presents as `exe mtime` in the job log later than expected, or results from
someone else's code. The `exe mtime` and `commit` lines in each job log are
the check; if they disagree with the task's commits, reinstall and resubmit.

**R2. T1's launch A still overflows.** Possible only if the 3-step window
already exceeds 262,144 keys, which contradicts the 58,302 measured peak.
Distinguish a real demand rise (the `end` line's `demanded_max` above
262,144) from the default not reaching Canopy (`op_cap_min` still 32768 with
`m2l_op_count_cap=262144` in the config): the second is a routing bug in
`buildConfig` (`Beatnik_FarFieldInterface.hpp:1150`), not a demand problem.

**R3. The probe's trajectory is not reproducible across jobs at np 4.**
T3's exact `p2p_pairs` comparison assumes the same tree at the same step in
two jobs. O6 found `[acc]` bit-identical across jobs at every state, np 4
included (`tasks/canopy_profiling.md:1484`), so a mismatch is presumed a
counting bug. To tell them apart: if level 4 np 1 matches and only np 4
differs, compare `particles` and `m2l_pairs` in the same rows — if those
differ too, the trajectory moved and the pair count is not at fault; if they
match and only `p2p_pairs` differs, the count is wrong.

**R5. Sub-timer fences move cost between phases.** Each level-2 scope fences
on exit. The phase is host code after `ff_scatter`'s fence
(`Beatnik_FarFieldInterface.hpp:1788`), so the added fences should find no
device work; a remainder `ff_diagnostics − Σ ff_diag_*` above about 10 % of
the phase is the sign that something else is being timed, and is recorded,
not hidden.
