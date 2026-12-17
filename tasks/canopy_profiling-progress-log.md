# Canopy profiling and optimization — progress log

Session record for canopy_profiling. Companion to
[`canopy_profiling.md`](canopy_profiling.md), which holds the design, the task
sequence and the risks; this file holds what actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `canopy_profiling.md` can cite
it by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

**End each section with `**Affects:**`** — the later task IDs whose stated plan
this entry changes, one clause each on how, or `none`. A finding that
invalidates a later task is worthless if the session starting that task has to
read the whole log to notice it; this line is the index that makes it findable.

Worth recording, because none of it is recoverable from the code afterwards:
semantic decisions and what forced them, signature changes and why they could
not stay as they were, bugs that only running revealed, measured numbers, and
approaches tried that did not work. Record too where the implementation
departed from the task's stated **Do** steps, and why — a task marked `**DONE**`
that was done differently than it was written is the quietest way for a design
to stop describing the code.

Two things this programme specifically wants in every measuring entry, because
its numbers are only comparable when they are pinned:

- the **Canopy commit hash** the measured binary was built from (and that
  `git -C ../canopy status --porcelain` was empty), plus the flux job IDs;
- the **(level, np, backend, steps, `sample_every`, FmmParams overrides)** of
  every row quoted, and the build-and-queue cost of the task (install wall,
  queue wait, job wall), so later tasks can budget from measurements rather
  than estimates.

## T0

**Inputs, pinned.** The four T9b FMM logs: `Fmm_HIP` (job `f3d7zP5no6pf`),
`Fmm_SERIAL` (`f3d7zNwy8tb9`), `FmmL4_HIP` (`f3d7zPLmZqxj`) and `FmmL4_SERIAL`
(`f3d7zPD9mXyy`). All four were built from Beatnik `0411c47` (12 files dirty)
and Canopy `bd10c8f`, branch `investigate-m2l-cap`, clean. The build was
`canopy +profiling` at level 1 and `beatnik profiling_level=2`; every
`print_*` table was printing. The configuration is CartesianTaylor, order 3,
`ncrit 8`, `mac_theta 0.3`, `max_depth 10`, 2000 steps, np1 and np4 in one
allocation per log. T0 itself had no build, no job and no queue cost; the
reducer reads a 37 MB log in about 0.5 s on the login node.

**Decisions.**
- **T0 owns the probe's row format.** `[cost]`, `[acc]` and `[cost-total]`
  rows are one line each: `[<tag>] key=value key=value ...`, whitespace
  separated, in the style of `[t6] COST`. Keys match `[A-Za-z_][A-Za-z0-9_.]*`
  and appear once per row. Values are numbers where they parse, else strings.
  A value that is not available is printed as `-1`, never omitted; it is
  excluded from statistics and counted as a sentinel. `run=` is required on
  every row, and `step=` on `[cost]` and `[acc]`. `run` groups one launch's
  rows, so a script that runs several configurations in one log gives each its
  own `run`. All other keys are read generically, so T2 can add fields without
  changing the reducer. Canopy breakdown blocks in a probe log
  (`canopy_report=1`) need `--format probe`. That mode parses and counts them
  but does not attribute them; without it they are unattributable and the
  reducer fails.
- **Block rules.** A block is the `solve() phase breakdown (N MPI rank[s])`
  header followed by the rows `Total solve`, `Upward sweep`, `Downward sweep`
  and `P2P`, in that order. Any other line inside a block is skipped. It is
  **truncated** when the next header, a launch boundary or EOF arrives first,
  which exits 1 naming the header's line. Other fatal errors: a block that
  cannot be attributed, a rank count different from the launch's, rows out of
  order, and `|Total − (Up + Down + P2P)| > 2.5e-3` s, which is the rounding
  of four `%.3f` values.

**Attribution, as the logs actually are.**
- Each claim-A state prints `claim A step S comparator exit`, then the
  standalone `fmm.computeInterfaceVelocity` runs. Each state's single block
  therefore follows its comparator note, and blocks are attributed to the most
  recent such note. There are 81 states with one block each.
- Claim B starts at the first `claim B step 0 relative drift` note. Block `k`
  (0-based) is step `k//3 + 1`, RK3 stage `k%3`.
- **The `+1` evaluation is the final probe:** the standalone `fmm_type probe`
  that `Beatnik_Test_Milestone0Fmm.cpp` builds on claim B's final state, after
  the loop, to read the realized P2P fraction. It is not a timestep, and it is
  excluded from claim-B sums. Hence 6082 = 81 + 3 × 2000 + 1.
- Each `claim B step S` note's first occurrence is cross-checked against
  `3S` blocks. All 80 notes per launch hold at both np. At np4 every rank
  prints each note, so boundaries are de-duplicated by (claim, step); a
  non-rank-0 copy never preceded rank 0's blocks in these logs.

**Verified.**
- Every log reduces to 12164 blocks, equal to `grep -c`, with 0 errors.
- The `FmmL4_HIP` np4 block with the `[H2SCR]` line at 344082, and the three
  intrusions in `Fmm_HIP`, reduce cleanly.
- Deleting block 3000's last two rows (scratch copy) exits 1:
  `trunc.log:126009: breakdown block truncated (next block header at line
  126047 before its four rows; got total, upward)`.
- Cutting the log at line 126015 exits 1 on the claim-B count (2919, not 6000
  or 6001).
- The Frozen logs reduce to 0 blocks, exit 0.
- `--self-test` covers the grammar's four rejection cases, the sentinel count,
  and the truncated, missing-evaluation and outside-launch block cases.

**Per-launch tables.** Times are seconds per `solve()`, as Canopy's rank-mean
print gives them. **P2P, and Upward at level 3, sit at the `%.3f` print
resolution (1 ms) and are not measurements at that size.** Claim A is the 81
direct-driven states; claim B excludes the final probe. The claim-A Upward
maxima of 0.150–0.317 s on HIP are each launch's first block, the cold first
evaluation; SERIAL has no such outlier.

| level | backend | np | claim | Total med / p90 / max (s) | Upward med / p90 / max | Downward med / p90 / max | P2P med / p90 / max | Downward share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | HIP | 1 | A | 0.036 / 0.053 / 0.217 | 0.001 / 0.001 / 0.194 | 0.034 / 0.050 / 0.064 | 0.001 / 0.001 / 0.001 | 88.2 % |
| 3 | HIP | 1 | B | 0.027 / 0.044 / 0.063 | 0.001 / 0.001 / 0.002 | 0.025 / 0.042 / 0.062 | 0.001 / 0.001 / 0.001 | 93.7 % |
| 3 | HIP | 4 | A | 0.024 / 0.032 / 0.225 | 0.002 / 0.002 / 0.192 | 0.018 / 0.025 / 0.031 | 0.004 / 0.006 / 0.006 | 68.0 % |
| 3 | HIP | 4 | B | 0.017 / 0.023 / 0.032 | 0.002 / 0.002 / 0.003 | 0.014 / 0.019 / 0.029 | 0.002 / 0.003 / 0.006 | 79.4 % |
| 3 | Serial | 1 | A | 0.034 / 0.054 / 0.069 | 0.001 / 0.001 / 0.001 | 0.031 / 0.051 / 0.066 | 0.002 / 0.002 / 0.002 | 90.8 % |
| 3 | Serial | 1 | B | 0.030 / 0.047 / 0.069 | 0.001 / 0.001 / 0.001 | 0.027 / 0.044 / 0.066 | 0.002 / 0.002 / 0.002 | 89.8 % |
| 3 | Serial | 4 | A | 0.017 / 0.025 / 0.030 | 0.001 / 0.002 / 0.002 | 0.015 / 0.023 / 0.028 | 0.001 / 0.001 / 0.001 | 88.7 % |
| 3 | Serial | 4 | B | 0.014 / 0.020 / 0.033 | 0.001 / 0.001 / 0.004 | 0.012 / 0.018 / 0.031 | 0.001 / 0.001 / 0.001 | 88.4 % |
| 4 | HIP | 1 | A | 0.331 / 0.371 / 0.627 | 0.002 / 0.002 / 0.150 | 0.327 / 0.367 / 0.623 | 0.002 / 0.003 / 0.003 | 98.1 % |
| 4 | HIP | 1 | B | 0.325 / 0.371 / 0.404 | 0.002 / 0.002 / 0.002 | 0.321 / 0.366 / 0.399 | 0.002 / 0.003 / 0.003 | 98.7 % |
| 4 | HIP | 4 | A | 0.196 / 0.221 / 0.576 | 0.007 / 0.008 / 0.317 | 0.180 / 0.205 / 0.566 | 0.006 / 0.010 / 0.011 | 90.8 % |
| 4 | HIP | 4 | B | 0.194 / 0.223 / 0.251 | 0.006 / 0.008 / 0.012 | 0.176 / 0.201 / 0.222 | 0.010 / 0.018 / 0.038 | 90.8 % |
| 4 | Serial | 1 | A | 0.422 / 0.483 / 0.498 | 0.003 / 0.004 / 0.004 | 0.404 / 0.465 / 0.480 | 0.015 / 0.016 / 0.017 | 95.6 % |
| 4 | Serial | 1 | B | 0.429 / 0.489 / 0.539 | 0.003 / 0.003 / 0.004 | 0.410 / 0.471 / 0.520 | 0.015 / 0.016 / 0.017 | 95.7 % |
| 4 | Serial | 4 | A | 0.199 / 0.222 / 0.241 | 0.005 / 0.007 / 0.008 | 0.191 / 0.213 / 0.230 | 0.004 / 0.005 / 0.005 | 95.3 % |
| 4 | Serial | 4 | B | 0.223 / 0.245 / 0.270 | 0.005 / 0.007 / 0.013 | 0.213 / 0.235 / 0.258 | 0.004 / 0.005 / 0.006 | 95.4 % |

**Share of a claim-B timestep inside `solve()`**: summed claim-B `solve()`
divided by the `[t6] COST claimB=` wall. That wall also holds `auto_maintain`,
the adapter's distribute and migrate phases, the non-BR step work, 80 volume
checks, the checkpoints, and every level-1 Canopy table print with its
`MPI_Reduce`.

| level | backend | np | claim B summed `solve()` (s) | `[t6] COST claimB` (s) | ratio |
| --- | --- | --- | --- | --- | --- |
| 3 | HIP | 1 | 170.0 | 222.4 | 0.765 |
| 3 | HIP | 4 | 101.9 | 215.1 | 0.474 |
| 3 | Serial | 1 | 181.1 | 2789.0 | 0.065 |
| 3 | Serial | 4 | 84.7 | 6392.4 | 0.013 |
| 4 | HIP | 1 | 1753.5 | 1966.0 | 0.892 |
| 4 | HIP | 4 | 1067.5 | 1361.1 | 0.784 |
| 4 | Serial | 1 | 2369.0 | 4905.7 | 0.483 |
| 4 | Serial | 4 | 1210.0 | 8162.1 | 0.148 |

**Trend over claim B.** Each cell is summed `solve()` per step (s/step) in a
250-step bin (`--bin-steps 250`; 25-step bins are available from the same
command), with that bin's downward share of summed `solve()` in parentheses.

| level | backend | np | 1-250 | 251-500 | 501-750 | 751-1000 | 1001-1250 | 1251-1500 | 1501-1750 | 1751-2000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | HIP | 1 | 0.039 (90.6 %) | 0.108 (95.5 %) | 0.075 (92.9 %) | 0.063 (91.4 %) | 0.079 (92.8 %) | 0.110 (94.6 %) | 0.110 (94.8 %) | 0.097 (93.8 %) |
| 3 | HIP | 4 | 0.029 (74.1 %) | 0.059 (83.9 %) | 0.046 (78.4 %) | 0.041 (75.5 %) | 0.050 (78.9 %) | 0.063 (81.1 %) | 0.062 (79.8 %) | 0.058 (79.1 %) |
| 3 | Serial | 1 | 0.044 (80.9 %) | 0.117 (92.7 %) | 0.083 (89.0 %) | 0.066 (85.9 %) | 0.083 (88.7 %) | 0.115 (91.6 %) | 0.115 (91.6 %) | 0.101 (90.7 %) |
| 3 | Serial | 4 | 0.024 (84.5 %) | 0.052 (91.8 %) | 0.037 (86.8 %) | 0.032 (84.7 %) | 0.040 (87.4 %) | 0.054 (89.7 %) | 0.051 (89.6 %) | 0.047 (88.7 %) |
| 4 | HIP | 1 | 0.347 (97.6 %) | 0.653 (98.4 %) | 0.812 (98.6 %) | 0.974 (98.8 %) | 1.073 (98.8 %) | 1.096 (98.8 %) | 1.031 (98.8 %) | 1.027 (98.7 %) |
| 4 | HIP | 4 | 0.268 (91.7 %) | 0.406 (92.1 %) | 0.492 (91.4 %) | 0.553 (91.1 %) | 0.651 (91.0 %) | 0.640 (90.9 %) | 0.624 (90.0 %) | 0.635 (89.3 %) |
| 4 | Serial | 1 | 0.573 (92.9 %) | 0.927 (95.8 %) | 1.093 (95.5 %) | 1.257 (95.5 %) | 1.395 (96.0 %) | 1.456 (96.2 %) | 1.383 (95.8 %) | 1.393 (96.0 %) |
| 4 | Serial | 4 | 0.324 (94.0 %) | 0.470 (94.7 %) | 0.565 (94.9 %) | 0.643 (95.1 %) | 0.735 (95.4 %) | 0.717 (96.0 %) | 0.692 (95.9 %) | 0.694 (95.8 %) |

**Does the downward share grow with step count?**
- **At level 4, the downward *time* grows and the share barely moves.**
  - At HIP np1, the median Downward rises from 0.103 to 0.362 s per
    evaluation, 3.5x, from bin 1-250 to bin 1251-1500. Upward stays at
    0.001–0.002 s. The share goes from 97.6 % to 98.8 %; it starts near
    saturation, so the share cannot show the growth.
  - At HIP np4 the share falls slightly, from 91.7 % to 89.3 %, because P2P
    grows from 0.003 to 0.017 s while Downward grows 2.4x.
  - Per-step `solve()` grows 3.2x (np1), 2.4x (np4), 2.5x (SERIAL np1) and
    2.3x (SERIAL np4). It plateaus from about step 1000, matching the
    occupied-depth-7 onset.
- **At level 3 the growth is not monotone.** It peaks at 251-500, dips at
  751-1000 and rises again.
- **This is consistent with, but does not isolate, the operator-rebuild
  prediction.** A rebuild-dominated Downward should grow with the number of
  unique operators, which grows with tree depth, and so should the M2L kernel.
  Level-1 timers cannot separate `ilist_s4_op_table_build` from the M2L
  kernel. T3's level-2 split is what decides it.

**What only reading the logs revealed.**
- **On SERIAL, most of a claim-B step is outside `solve()`.** The share inside
  `solve()` is 6.5 % at level 3 np1, 1.3 % at level 3 np4, 48 % at level 4 np1
  and 15 % at level 4 np4. HIP's share is 47–89 %.
  - SERIAL np4's claim-B wall exceeds np1's (2.29x at level 3, 1.66x at
    level 4), while its `solve()` sum is *lower* (0.47x, 0.51x).
  - **The SERIAL rank-scaling problem is therefore not in `solve()`.** It is
    in `auto_maintain`, the adapter phases or the non-BR step: one or more of
    the parts the level-1 `solve()` breakdown cannot see.
- **HIP np4 also loses about half of a level-3 step outside `solve()`**:
  101.9 s inside against 215.1 s wall. The same holds, smaller, at level 4
  (0.78).
- **The level-1 reporting cost is inside every one of these walls.** Each
  evaluation prints the UpwardSweep, DownwardSweep, P2P and `solve()` tables,
  each behind an `MPI_Reduce`, plus about 2.5 M2L operator-table lines (30 410
  per log); about 37 MB per log. T2's `canopy_report` ratio is what bounds this part of
  the outside-`solve()` share.

**Affects:**
- T2 — the probe must emit [cost]/[acc]/[cost-total] in T0's key=value
  grammar, with field names matching what the reducer reads.
- T2 — `run=` is required on every row, and `step=` on `[cost]` and `[acc]`;
  missing values print `-1`.
- T2 — a `canopy_report=1` launch's log is read with `--format probe`.
- T3 — the per-row maintenance-count check (counts = 3 × steps) is not in the
  reducer yet; T3 adds it once T2 fixes the field names.
- T3 and O5 — the outside-`solve()` share is large: 11–53 % on HIP, 52–99 %
  on SERIAL. The `ff_maintain` split and the adapter phases need the same
  weight as `ff_solve` when ranking.
- O7 — SERIAL np4's slowdown is entirely outside `solve()`: its `solve()` sum
  is about half np1's.

## T1

**Canopy commits.** `aa56e64` (the switch, the test case, the README
subsection), `2dc4072` (the test job script) and `c182348` (two more gated
prints, below), all on `profiling-canopy`, not pushed.

**Signatures added** (`../canopy/src/Canopy_Profiling.hpp`, outside the
`#ifdef CANOPY_ENABLE_PROFILING` block, so they exist in every build):
`inline bool Canopy::Profiling::reporting_enabled()` and
`inline void Canopy::Profiling::set_reporting( bool )`. Default on. In a
build without profiling `set_reporting` is ignored and `reporting_enabled()`
returns `false`. The declaration comment states the collective precondition
(identical on every rank; a mismatch deadlocks and is not detected).

**Gated.** `print_solve_breakdown` and `print_timing_table` return before their
`MPI_Reduce`, on every rank, so every `CANOPY_PRINT_*` macro is silenced. The
three `auto_maintain` `[Canopy diag]` lines and the per-rank M2L operator-table
line are gated as the task says.

**Departure: three more prints gated than the task named.** All are rank-0
`fprintf`s with no collective around them:
- `TreePartitioner::partition_cells`'s `[Canopy diag] partition` line, with its
  `[H2SCR]` scratch line inside the same block. That is 4719 lines each in the
  T9b L4 HIP log. Gated in `aa56e64`; `Canopy_TreePartitioner.hpp` now
  includes `Canopy_Profiling.hpp`.
- `TreePartitioner::refresh_ownership`'s `[Canopy diag] refresh_ownership`
  line, and P2P's level-3 `[Canopy diag] p2p_inter_leaf_pairs` line. Both were
  gated in `c182348`. Only running revealed them: the first test job
  (`f3diBYPMfS4X`) failed `LaplaceSolve.reportingSwitch` at np 1–6 on one
  `refresh_ownership` line from rank 0. The first smoke job (`f3diBaGUea6b`)
  showed 15–24 of the same lines per `canopy_report=0` launch.

After `c182348`, no `[Canopy diag]` or `[Canopy Diagnostics]` print in `src/`
is ungated.

**The test case.** `LaplaceSolve.reportingSwitch` in `tests/tstLaplaceSolve.hpp`
does the following:
- Builds the `with_laplace_solve` particle set and runs one `setup()` and one
  `solve()` with reporting off.
- Captures stdout and stderr with gtest's `CaptureStdout` / `CaptureStderr`.
- Asserts zero `[Canopy Diagnostics]` and zero `[Canopy diag]` lines on every
  rank, and that `timer_totals()` gained `downward_total` (and that it is
  > 0).
- Restores the flag through an RAII guard.

It checks `[Canopy diag]` as well as `[Canopy Diagnostics]`, which is stricter
than the exit criterion; that is what caught the `refresh_ownership` line.

**Verified** (job `f3diM2F6p3YB`, Canopy `c182348`, clean, `build-profiling/`
at `Canopy_PROFILING_LEVEL=2`, queue wait 0 s, wall 6.8 min):
- `Canopy_Test_{LaplaceSolve,CartesianTaylorSolve}_MPI_SERIAL_np_[1-6]` all
  completed through `canopy_ctest` against the existing budget rows.
- The new case printed `canopy_diagnostics_lines=0 canopy_diag_lines=0` on all
  21 ranks of np 1–6, with `downward_total` 0.015–0.036 s.
- The existing cases still print: 8917 `[Canopy Diagnostics]` lines in the
  log.
- **Failure direction**, run once in the same job: a LaplaceSolve binary built
  from `aa56e64` with the `print_solve_breakdown` gate deleted
  (`tests/Canopy_Test_LaplaceSolve_MPI_SERIAL.nogate`, built by hand, never
  committed) fails `reportingSwitch` at np1. Its captured output carries the
  `[Canopy Diagnostics] solve() phase breakdown (1 MPI rank)` block. The
  gate is in the committed source.

Each Canopy stem build was about 160 s (`make -j 32`, both stems).

**Affects:** none.

## T2

**Beatnik signatures changed** (uncommitted when measured; committed with this
entry):
- `src/Profiling.hpp`: the eleven stale `FmmBRSolver` keys are replaced by
  `TIMER_FF_EVALUATE_TOTAL` and the ten phase keys `TIMER_FF_{PACK,
  FWD_DISTRIBUTE, FWD_MIGRATE, MAINTAIN, SOLVE, CONTRACT, REV_DISTRIBUTE,
  REV_MIGRATE, SCATTER, DIAGNOSTICS}` (strings `ff_*`).
  - New: a never-reset `timer_totals()` and `reset_timer_totals()`;
    `accumulate` feeds both.
  - `fmm_phase_entries()` and `BEATNIK_PRINT_FMM_TIMERS` now name the new
    phases; nothing calls them.
- `FarFieldDiagnostics`: `static constexpr int num_maintenance = 4`,
  `long long evaluations`, and `long long
  maintenance_counts[num_maintenance]`.
  - They are cumulative over the solver's life and indexed by
    `static_cast<int>( Maintenance )`.
  - They are incremented at the end of a completed `evaluate`.
- `Solver::brSolver() const` returns `const br_solver_type&`.
- `Beatnik_Probe_FmmCost` (new), in `BEATNIK_DRIVER_SOURCES`.

**Where each phase's timer sits in `evaluate`:**
- `ff_maintain` includes `createSolver` on the first call, as well as
  `setup` / `autoMaintain`.
- `ff_fwd_migrate` includes the setup path's `resize` + `deep_copy`.
- `ff_fwd_distribute` includes the `MPI_LAND` reduce.
- `ff_diagnostics` covers everything from `readDiagnostics` to the end.

The forward-distributor and reverse-migrate scopes are immediately-invoked
lambdas, the idiom the reverse distributor already used.

**Probe decisions.**
- **A sixth key, `run=<label>`.** The default is
  `L<level>_<space>_np<N>_ncrit<n>_order<p>_rep<r>`. The smoke script passes
  its own label.
- **Max and mean.** Rank-local time and count fields print as `<key>` (mean
  over ranks) and `<key>.max`.
- **Last evaluation of the window.** The global fields of `[cost]`
  (`fb_range_guard`, `fb_count_cap`, `fb_dropped`, `m2l_pairs`,
  `m2l_fallback`, `p2p_frac`, `particles`) are the window's last evaluation,
  since `FarFieldDiagnostics` holds only the last one.
- **`direct_step_est` uses maxima over ranks.** It is `3 * direct_wall +
  (last step wall − last step's ff_evaluate_total)`, with each term the max
  over ranks.
- **Extra Canopy keys.** `builder_build` and `sort_by_leaf` were added to the
  task's list, because T3 has to split `ff_maintain` into tree build,
  partition, comm plan and migrate.
- **Sentinels.** Canopy keys timed only by `CANOPY_SCOPED_TIMER_DETAILED`
  (`dn_build_ilist`, `ilist_*`, `commplan_dtt_traversal`) print `-1` below
  Canopy level 2.
- **A non-row header line.** One `[fmmcost] header` line per launch records
  the configuration. The reducer ignores it.
- **Scheduler.** `flux batch --flags=waitable` is refused on this machine
  ("only the instance owner can submit with FLUX_JOB_WAITABLE"); submit plain
  and wait with `flux job status`.

**README.** The user approved the "Future Optimizations" → "Higher profiling
levels" line. The existing entry was stale, since level 2 is now in use, so it
was rewritten: level 2 times the ten `ff_*` phases; level 1 (an unfenced
per-evaluation total) and level 3 (per-rank counts per phase) remain the
opportunity.

**Env.** `canopy@develop +profiling profiling_level=2` in
`~/spack_envs/tuolumne_beatnik/spack.yaml:16` and the snapshot
`systems/tuolumne/spack.yaml`. `systems/tuolumne/claude.md` §1 says so.
Canopy's `profiling_level` reaches Beatnik's translation units through the
exported `Canopy` INTERFACE target (`../canopy/src/CMakeLists.txt:29-31`).

**Departure: two installs, not one.**
- The first (`spack concretize -f` + `spack install`, 662 s wall; Beatnik
  10 min 25 s) built Canopy `aa56e64`.
- The `refresh_ownership` line (T1 above) failed the strict diagnostic checks
  in both first jobs, so Canopy `c182348` needed a second `spack install`
  (576 s; Beatnik 9 min 14 s).
- Both were real rebuilds, not header no-ops. The installed Canopy headers
  were checked for the new gates before submitting.

**Verified** (job `f3diM2PdyufM`, `pdebug`, one node, Beatnik `93b8847` plus
this task's uncommitted edits, Canopy `c182348` clean, queue wait 2 s, job wall
2.75 min, launch walls 13–37 s). Binding was `t6b_key_demand.flux`'s:
`--gpus-per-task=1 --cores-per-task=24 --setopt=mpibind=verbose:1`, one node at
np 1 and 4. HIP, CartesianTaylor order 3, `ncrit 8`, `mac_theta 0.3`,
`m2l_op_count_cap 65536`.
- **`bogus=1`** exits 1 with `unknown key 'bogus'`.
- **All 20 `[cost]` rows** (L4 np1 ×2 launches at steps 1/20/40/60, and
  L5/L6 at np1 and np4 at steps 1/5/10) pass every check:
  - no `-1` in any field;
  - the ten phases sum to `ff_evaluate_total` within 0.28 % (worst row);
  - `ff_solve` is within 0.24 % of `upward_total + downward_total +
    p2p_total`;
  - the maintenance counts equal `evals` equal 3 × `steps`.
- **`[acc]` at L4**: `acc_rel` 5.01e-4 to 5.07e-4 at all 8 rows.
- **Canopy lines.** Zero `[Canopy Diagnostics]` and zero `[Canopy diag]` lines
  in all five `canopy_report=0` launches. 1290 and 200 in the
  `canopy_report=1` launch.
- **Reduction.** `fmm_profile_reduce.py --format probe` reduces the log.

**Measured.** These are early states only (steps 1–60 at L4, 1–10 at L5/L6).
Per-step cost grows along the trajectory (T0, R3), so none of these numbers is
a long-run figure.

| run | s/step (wall/steps) | `ff_evaluate_total` / step wall | `ff_solve` / eval | `ff_maintain` / eval | op-build share of `ff_solve` | actions (setup/migrate/rebalance) | `[acc]` rel | direct est s/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L4 np1 rep0 | 0.310 | 0.991 | 0.092 | 0.0086 | 0.579 | 1/166/13 | 5.07e-4 | 0.0087–0.0108 |
| L5 np1 | 0.830 | 0.995 | 0.228 | 0.024 | 0.485 | 1/18/11 | 1.62e-3 | 0.028–0.029 |
| L5 np4 | 0.685 | 0.987 | 0.178 | 0.019 | 0.403 | 1/18/11 | 1.62e-3 | 0.036–0.043 |
| L6 np1 | 2.907 | 0.998 | 0.651 | 0.388 | 0.367 | 1/9/20 | 2.71e-3 | 0.108–0.110 |
| L6 np4 | 1.837 | 0.994 | 0.439 | 0.192 | 0.418 | 1/9/20 | 2.71e-3 | 0.114–0.120 |

(`ff_solve` and `ff_maintain` are the last window's per-evaluation means. The
op-build share and the actions are run totals.)

- **Reporting overhead (R1).** The `canopy_report=1` / `=0` step-wall ratio at
  L4 np1 is 1.018 on the run totals (18.957 / 18.628 s), and 1.020 in the last
  window.
- **The operator table is rebuilt at every evaluation.** At L4, every 20-step
  window has `keys_built_delta` = 449880 = 60 × `cache_size` 7498. At L5 np1 it
  is 208080 = 15 × 13872, and at L6 np1 435960 = 15 × 29064.
  - `ilist_s4_op_table_build` is 37–58 % of `ff_solve`.
  - `dn_build_ilist` is about 93 % of `downward_total` at L4 (0.084 of
    0.090 s per eval). `m2l_kernel` is only 4 ms.
  - The prior is confirmed on Beatnik's tree.
- **`ff_evaluate_total` is 98.7–99.8 % of step wall.** The non-BR step work is
  negligible on HIP at these sizes.
- **Maintenance grows with N.** `ff_maintain` is 8.5 % of eval time at L4,
  14–16 % at L5 and 24–30 % at L6. At L6, rebalance is 20 of 30 actions.
  `comm_plan_build` (0.13–0.29 s/eval) dominates it, and
  `commplan_dtt_traversal` is 0.10–0.19 s of that.
- **Range-guard fallback first appears at L6**: 3328–3360 pairs, with
  `fb_count_cap = 0`. There is none at L4 or L5 in these windows.
- **Adapter phases are small but grow with ranks.** Everything outside
  `ff_solve` and `ff_maintain` is 1.4–3.2 % of `ff_evaluate_total` at np1 and
  2.7–4.7 % at np4. The worst case is L5 np4, where the forward and reverse
  distribute and migrate phases are 4.2 % together. `ff_diagnostics` is
  0.5–2.9 %.
- **No crossover in range.** `fmm` over estimated `direct` per step is about
  33x at L4, 29x at L5 np1, 16x at L5 np4, 27x at L6 np1 and 16x at L6 np4.
  The direct sum on HIP scales better than N² over this range.
- **R7.** The L4 np1 direct estimate (0.0087–0.0094 s/step at steps 20–60)
  is 1.02–1.11x M0-D1's measured 0.0085 s/step. Step 1's 0.0108 s carries the
  first step's setup.
- **R8: level 6 fits one MI300A at np1**, at 2.9 s/step early.

**What only running revealed.**
- **Claim A's metric exceeds $\tau_A$ at L5 and L6 on the unoptimized
  build:** 1.62e-3 and 2.71e-3, against `kTauA = 1.5e-3`.
  - At L5 there is no fallback at all. The error grows as the P2P pair
    fraction falls (0.25 at L4, 0.06 at L5, 0.015 at L6), i.e. as more of the
    field is carried by truncated order-3 expansions.
  - $\tau_A$ was established at L3/L4 only.
- **Canopy's `migrate_total`, `rebalance_total`, `setup_total`, `partition`
  and `redistribute` read 0 in every row.**
  - `auto_maintain` runs `_finish_topology_{change,stable}` directly, which time
    only `builder_build`, `repartition`, `sort_by_leaf` and `comm_plan_build`.
    `migrate()` / `rebalance()` / `setup()`, which own those totals, are not
    on its path.
  - Its own comparison `_builder.build` and its `redistribute` call are
    untimed. At L4 the timed children account for only about 40 % of
    `ff_maintain` (0.0034 of 0.0086 s).

**Affects:**
- T3 — the sizing rates above are early-state rates, so size the matrix
  with T0's growth factors (up to 3.2x at L4). The whole matrix is far cheaper
  than the design feared: L6 np1 fits at 2.9 s/step.
- T3 and Conventions — "`[acc]` ≤ 1.5e-3 at every SMS state" cannot hold at L5,
  which the SMS must include: the baseline itself is 1.62e-3 there. The accuracy
  bound needs restating for L5/L6 (e.g. no regression against T3's baseline)
  before any O task. **This needs the user's decision.**
- T3 and O5 — `ff_maintain`'s Canopy split is incomplete. `migrate_total` and
  `rebalance_total` never fire under `auto_maintain`, and about 60 % of L4
  `ff_maintain` is in untimed code. O5 may need timers for the comparison
  build and `redistribute` first.
- O1 — confirmed: the operator table is rebuilt at every evaluation, at 37–58 %
  of `ff_solve`.
- O3 — range-guard fallback is absent at L4/L5 in early states and about
  3.3e3 pairs at L6.
- O6 — the adapter phases are at most 4.7 % of `ff_evaluate_total` (L5 np4),
  just under its 5 % trigger at these states, and rising with rank count.

## L5/L6 accuracy check (after T2)

T2 measured Beatnik's claim-A metric above `kTauA` = 1.5e-3 at L5 (1.62e-3)
and L6 (2.71e-3). This topic asks two things: does the Python reference lose
the same accuracy at those sizes, and which knob closes the gap. No code under
`src/` changed. The new files are
`tests/regression_tests/reference_treecode_levels.py`, a reference-error tool
that reads Beatnik `.h5` checkpoints, and two `pdebug` runners,
`scripts/tuolumne/cprof_ref_levels.flux` and
`scripts/tuolumne/cprof_knob_arms.flux`.

**Provenance.**
- Beatnik `86c32ac` and Canopy `c182348`, clean. Dev env as installed at T2.
- Reference `zmodel3d-amr` `ec7d7bf`, clean `zmodel3d/`; `/usr/tce/bin/python3`.
- Job `f3dipDdn7yZZ` (reference, 574 s wall) and job `f3dipDmkg7V9` (knob
  arms, 885 s wall). Both rc 0, both submitted together, queue wait under
  1 min.
- HIP, binding as T2.

**The reference on Beatnik's own states.** These are direct-driven
`Beatnik_Test_Milestone0Run` checkpoints at steps 25 and 50, HIP np1. The
reference runs θ 0.3, order 2. The value is claim A's metric.

| vertices | step | reference `ncrit` 64 (its default) | reference `ncrit` 8 |
| --- | --- | --- | --- |
| 2562 (L4) | 25 / 50 | 5.45e-4 / 5.03e-4 | 1.73e-3 / 1.59e-3 |
| 10242 (L5) | 25 / 50 | 9.18e-4 / 9.25e-4 | 1.17e-3 / 1.19e-3 |
| 40962 (L6) | 25 / 50 | 9.29e-4 / 9.42e-4 | 1.02e-3 / 9.57e-4 |

The L4 `ncrit` 64 value matches T9r's step-25 figure, 5.83e-4. That run was
on the gold state rather than this checkpoint.

**The reference does not lose accuracy with N.** At its default it sits at
about 9.3e-4 at L5 and L6. At `ncrit` 8 it is *worse* at L4 and *better* at L6.
So Beatnik's growth (5.1e-4 → 1.6e-3 → 2.7e-3 at `ncrit` 8) is not shared by
the reference. By the user's acceptance rule ("acceptable if the Python
suffers the same loss"), Beatnik at `ncrit` 8 is **not** acceptable at L5/L6.

**Beatnik knob arms.** These come from `Beatnik_Probe_FmmCost`, FMM-driven,
50 steps, `[acc]` at steps 1/25/50. L4 runs at np1 and L5/L6 at np4. One knob
is changed per row from the baseline of `ncrit` 8, order 3, θ 0.3.

| arm | `[acc]` 1 / 25 / 50 | s/step | P2P frac | `fb_range_guard` (last) |
| --- | --- | --- | --- | --- |
| L4 base | 5.01e-4 / 5.06e-4 / 5.07e-4 | 0.319 | 0.250 | 0 |
| L4 `ncrit` 64 | 1.74e-4 / 1.72e-4 / 1.71e-4 | **0.057** | 0.852 | 0 |
| L4 order 4 | 5.6e-5 / 5.6e-5 / 5.7e-5 | 0.881 | 0.250 | 0 |
| L4 θ 0.2 | 1.16e-4 / 1.16e-4 / 1.17e-4 | 0.469 | 0.563 | 0 |
| L5 base | 1.63e-3 / 1.63e-3 / 9.43e-4 | 0.734 | 0.058 | 0 |
| L5 `ncrit` 64 | 5.44e-4 / 5.40e-4 / 4.97e-4 | **0.330** | 0.424 | 0 |
| L5 order 4 | 1.90e-4 / 1.92e-4 / 1.72e-4 | 1.619 | 0.058 | 0 |
| L5 θ 0.2 | 2.06e-4 / 2.00e-4 / 1.82e-4 | 1.473 | 0.127 | 31614 |
| L6 base | 2.71e-3 / 2.71e-3 / 2.77e-3 | 1.904 | 0.015 | 15652 |
| L6 `ncrit` 64 | 1.45e-3 / 1.49e-3 / 1.50e-3 | **0.817** | 0.092 | 0 |
| L6 order 4 | 3.8e-4 / 3.8e-4 / 3.7e-4 | 3.707 | 0.015 | 15652 |
| L6 θ 0.2 | 5.2e-4 / 5.2e-4 / 5.6e-4 | 3.608 | 0.034 | 252066 |

The direct-cost estimates per step were 0.006 (L4 np1), 0.034 (L5 np4) and
0.110 s (L6 np4).

**What it shows.**
- **`ncrit` 64 is both more accurate and 2.2–5.6x faster** at every level.
  - At L4 and L5 it is better than the reference's own default.
  - At L6 it is 1.5e-3, still 1.6x the reference's 9.3e-4.
- **Leaf size explains most of the gap but not all of it.** At fixed
  `ncrit`, Beatnik's error grows with N (`ncrit` 64: 1.7e-4 → 5.4e-4 →
  1.5e-3); the reference's does not.
  - That residual is consistent with the FMM's two-sided truncation
    accumulating over a deeper tree. This was not isolated here.
  - Order 4 removes it: 3.8e-4 at L6 even at `ncrit` 8, for about 2x the
    cost.
  - **Caveat:** the CartesianTaylor derivative ladder is validated only to
    |k| = 6 (`../canopy/tasks/02_oracle_extension.md`), so order-4 numbers are
    from an arm that is not yet oracle-checked.
- **Production already defaults to `ncrit` 64** (`FmmParams::ncrit`,
  `src/Beatnik_Params.hpp:256`). Two things run at 8:
  - The milestone FMM members, deliberately: at 2562 vertices, 64 makes
    85 % of pairs P2P. That fails the L4 member's liveness bound
    `kP2PFractionBound = 0.75`. At L3 the M2L count is exactly 0.
  - This document's probe default and every canopy_profiling measurement so
    far.
- **Cost at production `ncrit`.** `fmm` over estimated `direct` per step is
  9x at L4, 10x at L5 np4 and 7x at L6 np4, against 33x, 22x and 17x at
  `ncrit` 8. There is still no crossover in range. The operator build is
  39–49 % of `ff_solve` at `ncrit` 64.

**Affects:**
- T3 — the cost model should be measured at production `ncrit` 64, perhaps
  with an `ncrit` 8 arm for the milestone configuration. At 64 the costs and
  the phase shares differ materially (L4 is 5.6x cheaper). **User decision
  pending.**
- Conventions (accuracy bound) — at `ncrit` 64, `[acc]` is ≤ 1.5e-3 at L4
  and L5, and at L6 it is 1.45–1.50e-3, at the bound. The L5/L6 τ_A problem
  largely disappears if T3 measures at 64.
- add-canopy milestone tier — unchanged by this. Its `ncrit` 8 is a
  deliberate far-field stress configuration (header of
  `Beatnik_Test_Milestone0Fmm.cpp`), and changing it fails the liveness bound.
  **User decision pending.**
- O1–O5 — any optimization should be judged at production `ncrit` 64 as well.
  The residual N-growth of the error at fixed `ncrit` is a candidate follow-up,
  with order 4 as the measured fix.

## Decision: optimize at `ncrit 8`, accept the L5/L6 accuracy loss

The user decided, after the L5/L6 accuracy check:
- **All canopy_profiling measurement stays at `ncrit 8`.** At `ncrit 64` much
  of the far field becomes P2P and would hide the unoptimized code the
  programme targets.
- **The accuracy loss above level 4 is accepted.** It comes from leaf size and
  order, not from any planned optimization. Only O1 (a quantized root box
  changes the tree) can move it, and the guard catches that.

Design changes made with this entry:
- Conventions' accuracy row and the common O criterion: ≤ 1.5e-3 at level 4,
  and no regression beyond T3's run-to-run spread against T3's baseline at
  levels 5 and 6.
- A deliberate deviation records the `ncrit 8` choice.
- V1 gains a step re-measuring the final speedup at production `ncrit 64`.
- README Known Issues records the N-growth of the error against the
  reference.

**Affects:**
- T3 — the `[acc]` baseline at L5/L6 is the regression reference. Record the
  spread (R2) at L5 as well as L4.
- O1–O7 — use the new accuracy criterion.
- V1 — the extra `ncrit 64` measurement.

## T3

**Provenance, pinned.**
- **Code.** Beatnik `d45aeed` checked out. The installed dev binary is
  `beatnik-develop-ckhvawf` (installed at T2, 11:14 the same day), built from
  `86c32ac`; every later commit is docs or scripts. Canopy `c182348`, clean
  porcelain in every job.
- **Toolchain.** `canopy@develop +profiling profiling_level=2`, cce@20.0.0,
  dev env `~/spack_envs/tuolumne_beatnik`.
- **No install** in this task. The Beatnik porcelain the jobs logged is
  `.claude/settings.json`, two untracked files, and this task's uncommitted
  reducer and script, none of them compiled.
- **Configuration.** HIP and SERIAL, CartesianTaylor order 3, θ 0.3,
  `ncrit 8`, `m2l_op_count_cap 65536`, `canopy_report 0`, except the named
  `ncrit` arm.
- **Binding.** `launch()` copied from `cprof_knob_arms.flux`: `flux run
  --ntasks=<np> --nodes=1 --exclusive --gpus-per-task=1 --cores-per-task=24
  --setopt=mpibind=verbose:1`, for both backends. mpibind gave each np4 rank
  its own GPU and a disjoint 24-core set.

All jobs are `pdebug`, one node, `-t 58m`, budget 3300 s. All exited rc 0 with
no `SKIPPED` or `FAIL` line. Submitted together at 12:45:16–19; queue wait
1–2 s each.

| job | `BEATNIK_CPB_SET` | runs (level steps sample_every) | launch walls | job wall |
| --- | --- | --- | --- | --- |
| `f3dj4QS4bmGB` | `hip_np1_l4` | L4 np1 2000 50 | 2018 s | 34.0 min |
| `f3dj4QaHyn1D` | `hip_np1_l5l6` | L6 np1 250 25; L5 np1 800 50 | 915 + 1406 s | 39.1 min |
| `f3dj4QiSupuD` | `hip_np4_l4` | L4 np4 2000 50 | 1411 s | 23.9 min |
| `f3dj4Qt8o8hu` | `hip_np4_l5l6` | L6 np4 250 25; L5 np4 800 50 | 564 + 1025 s | 26.9 min |
| `f3dj4R2EmD3D` | `hip_np4_ncrit` | L5 np4 800 50 at `ncrit` 64 and 32 | 277 + 458 s | 12.7 min |
| `f3dj4RASfEVu` | `serial_np1` | L4 np1 500 25 | 885 s | 15.9 min |
| `f3dj4RJLmQaT` | `serial_np4` | L4 np4 500 25 | 1931 s | 32.6 min |
| `f3dj4RSg5NSs` | `spread_hip_np4` | SMS L5 np4 300 25 ×2; SMS L4 np4 1200 50 ×2 | 301 + 293 + 744 + 744 s | 35.1 min |
| `f3djNiFw5apw` | `sms_hip_np1` | SMS L5 np1 300 25; SMS L4 np1 1200 50 | 384 + 1038 s | 24.1 min |

The last job was submitted at 13:25, after the matrix, for the reason under
"Departures".

**Decisions, made before this task and recorded here.**
- **Every measurement runs at `ncrit 8`**, order 3, θ 0.3,
  `m2l_op_count_cap 65536`, the probe's defaults. `ncrit` 32 and 64 appear
  only in the level-5 arm, which informs V1's production-`ncrit` statement.
- **The accuracy baseline is per state.** Level 4 is held to ≤ 1.5e-3; levels
  5 and 6 are recorded as they are and guarded by "no regression beyond the
  measured spread". So the spread was measured at level 4 and level 5.
- **The per-row count check lives in the reducer** (below).
- **Untimed maintenance is reported as untimed.** T3 adds no timer; O5 owns
  that.
- **No new probe key.** None was needed for (a)–(f). O10's split does need
  keys the probe lacks, so O10 adds them.

**Decisions made in this task.**
- **One script with named sets**, `canopy_profiling_baseline.flux`, selected
  by `BEATNIK_CPB_SET`. It has nine T3 sets and four SMS sets; the
  `BEATNIK_CPS_SWEEP` row override and the budget guard are as in
  `cprof_knob_arms.flux`. A row is `label level np steps sample_every space
  knob estimate`; `space` picks `Beatnik_Probe_FmmCost_MPI_{HIP,SERIAL}`.
- **Eight jobs, not one or two.** Each holds at most about 2300 s of
  estimated work, so no row depended on another finishing early. pdebug had
  12 free nodes and ran all eight at once.
- **The spread is measured at HIP np4**, which carries both the partitioner
  and device-reduction sources of non-reproducibility. It uses the SMS rows
  exactly, twice in one allocation. The matrix's own np4 runs, on other nodes,
  give a cross-node comparison at level 4.
- **Level 6 is outside the SMS.** Its spread is unmeasured and its rows cost
  540–891 s. A tree-changing O task adds T3's level-6 rows instead (design,
  "SMS definition").
- **O-task IDs are kept, not renumbered.** Earlier log entries cite O1, O3 and
  O6 by ID, so the sections were reordered in place, O8–O10 added, and O3
  marked NOT TAKEN.

**The reducer change** (`tests/regression_tests/fmm_profile_reduce.py`).
- **`cost_count_check`** runs on every `[cost]` row at parse time. It needs
  `steps`, `evals` and the four `maint_*` keys as non-negative integers;
  anything else is malformed and fatal (`ReduceError`, exit 1).
- **A well-formed row failing `maint sum == evals == 3*steps`** goes to
  `rows["excluded"]`. It never enters `reduce_probe`'s statistics, and
  `print_probe` reports it as `EXCLUDED [cost] run=<r> step=<s>: <reason>`
  beside a per-run `count check: N passed, M excluded` line. It does not
  change the exit status.
- **The `[acc]` row at the same step is kept.** It is a standalone evaluation
  outside the window.
- **`--states`** prints one line per `[cost]` row, joined to its `[acc]` row:
  - s/step, `3×ff_evaluate_total / step_wall`, `ff_solve` and `ff_maintain`
    per evaluation;
  - **untimed maintenance** (`ff_maintain − builder_build − repartition −
    sort_by_leaf − comm_plan_build`);
  - op-build share of `ff_solve`, adapter share, the action counts, P2P
    fraction, `fb_range_guard`, `acc_rel` and `direct_step_est`.

  It is the per-state before/after view the common O criterion asks for.
- **`--self-test`** gains a passing fixture (the existing probe rows, now
  with counts), a failing row (maint sum 59 against `evals` 60), and two
  malformed rows (a missing `maint_rebuild`, `evals=-1`). The failing row's
  `step_wall=9.99` must not reach any statistic.
- **Verified.**
  - The self-test passes.
  - A copy with the equality forced true fails it with an `AssertionError`.
  - The T2 smoke log, the knob-arms log and the T9b milestone log all still
    reduce, rc 0.
  - Every one of the nine T3 logs reduces, rc 0, with
    **328 `[cost]` rows passing and none excluded**.

**What only running revealed.**
- **The time step is not fixed:** the input enables adaptive timestepping,
  deliberately (see the decision below). At level 4, dt is 0.003 to about step
  100, then falls steadily to 0.00035 by step 1150 and stays near 0.0004 to
  step 2000. So t = 1.573 at step 1000 and only 1.962 at step 2000.
  - dt's plateau coincides with the per-step cost plateau (T0, R3).
  - Per unit of physical time, the late trajectory costs about 30x the
    early one.

  **Last states, R3:**
  - L4 2000 steps → t = 1.962; L4 1200 (SMS) → t = 1.646;
  - L5 800 → t = 1.540, which matches L4 at about step 990, the plateau
    onset; L5 300 (SMS) → t = 0.800;
  - L6 250 → t = 0.688; SERIAL L4 500 → t = 1.154.
- **`[acc]` is bit-reproducible.** `acc_rel` agrees to all nine printed
  digits, at every matched state, between:
  - the two repetitions in one job, at L4 and L5;
  - runs on different nodes;
  - np1 and np4;
  - SERIAL and HIP.

  The action histogram (e.g. 1/1363/4636/0 at L4) is identical at np1 and np4
  and on both backends. **R2's premise does not hold for the accuracy metric;
  only the step wall varies.**
- **Range-guard fallback is not a level-6-only effect.** It appears at level
  4 from step 250 (36 of 41 rows non-zero, peak 6166 pairs) and at level 5 from
  step 200 (peak 16018). T2's "none at L4/L5" was a statement about steps
  1–60. It costs little: `m2l_kernel`, which contains the fallback, is at most
  4.3 % of any HIP row.
- **The operator-table copy is a separate 9–18 %.** `ilist_s4_op_table_copy`
  re-copies every unique column on the host and re-uploads the whole table at
  every interaction-list build, so O1's retention does not shrink it
  (`Canopy_DownwardSweep.hpp:2142-2172`).
- **SERIAL's cost is the adapter's distributors**, not maintenance:
  `ff_fwd_distribute` + `ff_rev_distribute` are 52 % (np1) and 87 % (np4) of
  the step. T0 could only say "outside `solve()`".
- **The non-BR step grows at HIP np4.** It is 2.4 % of the step at step 50
  and 8.4 % at step 2000 (L4), against ≤ 0.7 % at np1. `direct_step_est`
  inherits it, because it adds the FMM step's non-BR time: L4 np4 is 0.020 →
  0.082 s/step. **The np4 `fmm`/`direct` ratios are therefore understated;**
  the np1 ratios are the clean ones.
- **Level 5 grows like level 4.** At np1 it goes from 0.98 to 2.40 s/step
  over 800 steps (2.5x); at np4 from 0.76 to 1.77. The sizing's early rates
  (0.83, 0.69) held only for the first 50 steps.
- **`auto_maintain` rebalances almost every evaluation:** 77 % at L4, 98 % at
  L5 and L6. Rebuild never fires.

**(a) Phase split per step, % of step wall** (each per-evaluation phase × 3 /
step wall), early, middle and late rows.
- *op build* is `ilist_s4_op_table_build`; *op copy* is
  `ilist_s4_op_table_copy`.
- *classify + rest of ilist* is `dn_build_ilist` minus those two: mostly
  `ilist_s3_classify_pairs`, plus 1–4 % untimed between stages.
- *rest of downward + L2P* is `downward_total − dn_build_ilist − m2l_kernel`.
- *maint untimed* is `ff_maintain` minus the four timed children.
- *non-BR* is `step_wall − 3 × ff_evaluate_total`.

Per evaluation, divide by 3.

| run | step (t) | s/step | maint timed | maint untimed | op build | op copy | classify + rest of ilist | `m2l_kernel` | rest of downward + L2P | up + P2P | adapter + diag | non-BR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L4 HIP np1 | 50 (0.15) | 0.327 | 2.8 | 4.6 | 51.7 | 15.5 | 15.7 | 3.7 | 1.5 | 2.0 | 1.7 | 0.7 |
| L4 HIP np1 | 1050 (1.59) | 1.248 | 4.5 | 4.4 | 54.4 | 18.5 | 13.3 | 1.9 | 0.8 | 1.0 | 0.9 | 0.2 |
| L4 HIP np1 | 2000 (1.96) | 1.200 | 4.7 | 4.7 | 53.2 | 18.1 | 14.4 | 1.8 | 0.9 | 1.1 | 1.0 | 0.2 |
| L4 HIP np4 | 50 (0.15) | 0.307 | 3.8 | 5.8 | 38.4 | 13.0 | 7.5 | 2.2 | 13.8 | 6.2 | 6.7 | 2.4 |
| L4 HIP np4 | 1050 (1.59) | 0.795 | 6.1 | 4.5 | 41.3 | 14.2 | 6.6 | 1.5 | 11.1 | 6.7 | 3.2 | 4.8 |
| L4 HIP np4 | 2000 (1.96) | 0.825 | 6.1 | 4.9 | 40.3 | 13.9 | 6.5 | 1.3 | 7.5 | 7.8 | 3.3 | 8.4 |
| L5 HIP np1 | 50 (0.15) | 0.978 | 17.1 | 5.2 | 35.2 | 11.1 | 21.7 | 3.8 | 0.8 | 2.3 | 2.3 | 0.3 |
| L5 HIP np1 | 450 (1.08) | 1.854 | 14.4 | 4.8 | 41.4 | 14.7 | 18.1 | 2.8 | 1.1 | 0.9 | 1.5 | 0.2 |
| L5 HIP np1 | 800 (1.54) | 2.404 | 12.8 | 5.0 | 42.6 | 16.2 | 16.8 | 3.4 | 0.7 | 1.1 | 1.3 | 0.1 |
| L5 HIP np4 | 50 (0.15) | 0.756 | 14.3 | 4.6 | 31.2 | 10.7 | 10.5 | 2.0 | 15.0 | 5.5 | 4.8 | 1.2 |
| L5 HIP np4 | 450 (1.08) | 1.274 | 15.2 | 5.0 | 37.5 | 13.9 | 11.1 | 1.8 | 7.2 | 3.7 | 2.7 | 1.9 |
| L5 HIP np4 | 800 (1.54) | 1.770 | 13.0 | 5.1 | 37.7 | 13.9 | 10.9 | 1.9 | 9.5 | 3.7 | 2.4 | 1.8 |
| L6 HIP np1 | 25 (0.07) | 3.096 | 26.6 | 7.6 | 23.4 | 8.2 | 25.9 | 3.9 | 0.5 | 0.7 | 2.9 | 0.1 |
| L6 HIP np1 | 150 (0.44) | 3.587 | 26.7 | 7.4 | 24.9 | 9.1 | 23.7 | 3.9 | 0.6 | 1.0 | 2.5 | 0.1 |
| L6 HIP np1 | 250 (0.69) | 4.161 | 24.0 | 7.8 | 28.1 | 9.9 | 22.5 | 3.7 | 0.6 | 0.9 | 2.3 | 0.1 |
| L6 HIP np4 | 25 (0.07) | 1.927 | 21.5 | 6.2 | 30.1 | 11.4 | 14.0 | 2.4 | 8.2 | 2.9 | 2.7 | 0.5 |
| L6 HIP np4 | 150 (0.44) | 2.176 | 23.3 | 6.3 | 30.3 | 11.6 | 13.3 | 2.4 | 6.3 | 2.8 | 2.8 | 0.7 |
| L6 HIP np4 | 250 (0.69) | 2.482 | 21.4 | 6.5 | 32.4 | 12.6 | 12.8 | 2.2 | 5.8 | 2.9 | 2.6 | 0.7 |
| L4 SERIAL np1 | 25 (0.07) | 1.515 | 0.9 | 1.4 | 10.4 | 2.3 | 4.5 | 14.3 | 0.9 | 2.6 | 62.4 | 0.4 |
| L4 SERIAL np1 | 275 (0.75) | 1.632 | 3.6 | 1.7 | 17.6 | 4.7 | 4.4 | 14.3 | 1.3 | 2.4 | 49.6 | 0.3 |
| L4 SERIAL np1 | 500 (1.15) | 2.027 | 3.3 | 2.6 | 22.2 | 6.2 | 4.3 | 13.8 | 1.2 | 2.0 | 44.0 | 0.3 |
| L4 SERIAL np4 | 25 (0.07) | 3.483 | 0.4 | 0.6 | 3.6 | 1.0 | 0.7 | 1.7 | 2.1 | 0.6 | 89.0 | 0.3 |
| L4 SERIAL np4 | 275 (0.75) | 3.553 | 1.9 | 0.6 | 4.6 | 1.2 | 0.9 | 2.1 | 2.3 | 0.6 | 85.5 | 0.3 |
| L4 SERIAL np4 | 500 (1.15) | 4.228 | 1.4 | 0.6 | 5.3 | 1.5 | 0.9 | 2.4 | 2.8 | 0.7 | 84.0 | 0.3 |
| L5 HIP np4 `ncrit 32` | 50 (0.15) | 0.332 | 4.3 | 5.9 | 34.9 | 11.3 | 6.4 | 2.2 | 15.9 | 8.4 | 7.8 | 2.7 |
| L5 HIP np4 `ncrit 32` | 450 (1.08) | 0.563 | 10.6 | 4.5 | 36.1 | 12.6 | 6.7 | 2.0 | 10.8 | 7.6 | 5.2 | 3.6 |
| L5 HIP np4 `ncrit 32` | 800 (1.54) | 0.712 | 8.7 | 4.8 | 41.6 | 13.5 | 7.4 | 1.5 | 6.4 | 8.1 | 3.6 | 4.2 |
| L5 HIP np4 `ncrit 64` | 50 (0.15) | 0.321 | 11.2 | 5.4 | 34.3 | 11.0 | 4.7 | 1.6 | 13.0 | 9.1 | 6.8 | 2.6 |
| L5 HIP np4 `ncrit 64` | 450 (1.08) | 0.268 | 10.9 | 6.7 | 25.8 | 7.8 | 4.2 | 4.8 | 11.2 | 13.4 | 8.7 | 6.1 |
| L5 HIP np4 `ncrit 64` | 800 (1.54) | 0.401 | 7.8 | 5.3 | 34.7 | 11.7 | 4.6 | 1.4 | 9.7 | 12.5 | 5.6 | 6.5 |

**Untimed maintenance, explicitly.** As a share of `ff_maintain` (per-eval
seconds in log rows):
- **L4:** 42–62 %, which is 4.4–5.8 % of step wall at np1 and np4.
- **L5:** 23–28 %; **L6:** 21–24 %.
- **SERIAL:** 23–62 %.

The timed part is dominated by `comm_plan_build`, and
`commplan_dtt_traversal` is about two-thirds of that. At L6 np1 they are 0.26
and 0.17 s per evaluation of a 0.35–0.44 s `ff_maintain`. `builder_build` +
`repartition` + `sort_by_leaf` are under 3 % of step wall everywhere.

**(b) and (c) Actions, operator build, retention, depth and fallback.**
- **Retention is about zero at every row past step 1.** Keys built per
  evaluation equal `unique_ops` (per-run medians 0.96–1.01). At step 1 it is
  exactly 2/3: one of the first three evaluations reuses the setup's table.
- **Occupied depth reaches 7** at level 4 by step 700 (np1; 800 as an np4
  rank mean) and at level 5 by step 200. Level 6 starts at 7.

| run | actions setup/migrate/rebalance/rebuild | op build / `ff_solve` min–med–max | keys built per eval / `unique_ops` (median) | occupied depths (first ≥ 7) | `fb_range_guard` max (rows > 0) |
| --- | --- | --- | --- | --- | --- |
| L4 HIP np1 | 1/1363/4636/0 | 0.57–0.61–0.63 | 1.00 | 5–8 (step 700) | 6166 (36/41) |
| L4 HIP np4 | 1/1363/4636/0 | 0.43–0.50–0.54 | 1.01 | 5–8 (step 800) | 6166 (36/41) |
| L5 HIP np1 | 1/45/2354/0 | 0.47–0.52–0.55 | 0.96 | 6–8 (step 200) | 16018 (13/17) |
| L5 HIP np4 | 1/45/2354/0 | 0.42–0.47–0.50 | 0.98 | 6–8 (step 200) | 16018 (13/17) |
| L6 HIP np1 | 1/10/739/0 | 0.37–0.39–0.43 | 0.99 | 7–8 (step 1) | 21768 (11/11) |
| L6 HIP np4 | 1/10/739/0 | 0.44–0.45–0.47 | 0.99 | 7–8 (step 1) | 21768 (11/11) |
| L4 SERIAL np1 | 1/358/1141/0 | 0.30–0.38–0.45 | 1.00 | 5–6 (never) | 2000 (11/21) |
| L4 SERIAL np4 | 1/358/1141/0 | 0.34–0.37–0.41 | 1.00 | 5–6 (never) | 2000 (11/21) |
| L5 HIP np4 `ncrit 32` | 1/546/1853/0 | 0.43–0.48–0.53 | 0.99 | 5–7 (step 800) | 2128 (11/17) |
| L5 HIP np4 `ncrit 64` | 1/638/1761/0 | 0.38–0.46–0.48 | 1.00 | 5–6 (never) | 504 (8/17) |

**(d) `fmm` against estimated `direct` per step, and the crossover.**
`direct_step_est` is from `[acc]`, the median over the run's states.

| run | fmm s/step early / mid / late | direct est s/step (median) | fmm / direct early / mid / late | P2P fraction early / late |
| --- | --- | --- | --- | --- |
| L4 HIP np1 | 0.327 / 1.248 / 1.200 | 0.0089 | 38.0 / 139.7 / 123.2 | 0.250 / 0.362 |
| L4 HIP np4 | 0.307 / 0.795 / 0.825 | 0.0508 | 15.1 / 14.5 / 10.1 | 0.250 / 0.362 |
| L5 HIP np1 | 0.978 / 1.854 / 2.404 | 0.0278 | 35.7 / 66.0 / 84.3 | 0.057 / 0.078 |
| L5 HIP np4 | 0.756 / 1.274 / 1.770 | 0.0569 | 18.1 / 21.7 / 26.7 | 0.057 / 0.078 |
| L6 HIP np1 | 3.096 / 3.587 / 4.161 | 0.1078 | 28.5 / 32.9 / 38.6 | 0.015 / 0.016 |
| L6 HIP np4 | 1.927 / 2.176 / 2.482 | 0.1253 | 15.6 / 17.4 / 19.5 | 0.015 / 0.016 |
| L4 SERIAL np1 | 1.515 / 1.632 / 2.027 | 0.6444 | 2.4 / 2.5 / 3.1 | 0.252 / 0.263 |
| L4 SERIAL np4 | 3.483 / 3.553 / 4.228 | 0.1886 | 18.6 / 18.9 / 22.2 | 0.252 / 0.263 |
| L5 HIP np4 `ncrit 32` | 0.332 / 0.563 / 0.712 | 0.0541 | 7.9 / 10.3 / 10.4 | 0.254 / 0.372 |
| L5 HIP np4 `ncrit 64` | 0.321 / 0.268 / 0.401 | 0.0485 | 7.7 / 5.7 / 6.8 | 0.424 / 0.623 |

- **No crossover in range, at any `ncrit` measured.**
  - At matched early states (step 50, or 25 at L6) the clean np1 ratio is
    38, 36 and 29 at levels 4, 5 and 6. Late states are worse: 123 at L4,
    84 at L5.
  - The direct estimate scales as N^0.82 from L4 to L5 and N^0.98 from L5
    to L6; the GPU is not saturated, so it is not yet N². The early FMM
    step scales as N^0.79 and N^0.83.
  - So the early-state ratio falls by about 0.87x per level. Extrapolated,
    that reaches 1 only after about 25 more levels: not a crossover in any
    reachable range.
- **Leaf size changes the ratio, not its sign.** At level 5 np4 the late
  ratio is 26.7 at `ncrit 8`, 10.4 at 32 and 6.8 at 64.
- **The `ncrit 64` arm** extends the "L5/L6 accuracy check" point along the
  trajectory: 0.27–0.40 s/step, and `[acc]` 3.9e-4 to 7.9e-4 at every state,
  under τ_A.

**(e) Outside `solve()`, medians, % of step wall.**

| run | `ff_solve` | `ff_maintain` | adapter + `ff_diagnostics` | non-BR | adapter + diag / `ff_evaluate_total` |
| --- | --- | --- | --- | --- | --- |
| L4 HIP np1 | 89.0 | 9.8 | 1.0 | 0.2 | 1.0 |
| L4 HIP np4 | 78.7 | 11.8 | 3.4 | 4.8 | 3.6 |
| L5 HIP np1 | 78.7 | 19.6 | 1.5 | 0.2 | 1.5 |
| L5 HIP np4 | 75.4 | 19.9 | 2.8 | 1.7 | 2.8 |
| L6 HIP np1 | 62.9 | 34.2 | 2.6 | 0.1 | 2.6 |
| L6 HIP np4 | 67.1 | 29.5 | 2.8 | 0.7 | 2.8 |
| L4 SERIAL np1 | 40.7 | 5.0 | 54.2 | 0.3 | 54.4 |
| L4 SERIAL np4 | 10.8 | 2.0 | 86.8 | 0.3 | 87.0 |
| L5 HIP np4 `ncrit 32` | 77.6 | 14.2 | 4.8 | 3.4 | 5.0 |
| L5 HIP np4 `ncrit 64` | 73.0 | 15.9 | 7.2 | 5.6 | 7.6 |

- On HIP the adapter phases plus `ff_diagnostics` are 1.0–3.4 % (medians);
  the single-state maximum is 6.7 % at L4 np4, step 50.
- On SERIAL they are the step (O7).
- `ff_maintain` is the larger outside-`solve()` share on HIP: 10–34 %.

**(f) The accuracy baseline, `acc_rel` at every state.** Identical at np1 and
np4 and on SERIAL and HIP, so one list per level is the baseline for every SMS
row. The lists are rounded to three digits for reading; because `[acc]`
reproduces exactly, an O task compares against the full nine-digit values in
the job logs.
- **Level 4** (2000 steps, every 50): max **1.099e-3** (step 1000), min
  5.01e-4. **≤ τ_A = 1.5e-3 at all 41 states.**
  1: 5.01e-04, 50: 5.07e-04, 100: 5.17e-04, 150: 6.09e-04, 200: 5.47e-04, 250: 6.04e-04, 300: 5.15e-04, 350: 7.62e-04, 400: 5.28e-04, 450: 5.85e-04, 500: 6.32e-04, 550: 6.16e-04, 600: 8.15e-04, 650: 6.62e-04, 700: 7.56e-04, 750: 8.10e-04, 800: 7.76e-04, 850: 7.46e-04, 900: 6.56e-04, 950: 8.28e-04, 1000: 1.10e-03, 1050: 5.87e-04, 1100: 5.74e-04, 1150: 7.47e-04, 1200: 6.02e-04, 1250: 7.94e-04, 1300: 8.66e-04, 1350: 1.08e-03, 1400: 7.67e-04, 1450: 9.23e-04, 1500: 6.03e-04, 1550: 7.09e-04, 1600: 9.03e-04, 1650: 7.96e-04, 1700: 6.73e-04, 1750: 5.28e-04, 1800: 6.77e-04, 1850: 8.12e-04, 1900: 5.37e-04, 1950: 5.30e-04, 2000: 5.33e-04
- **Level 5** (800 steps, every 50, and the SMS's every 25 to 300): max
  **1.634e-3** (step 1), min 8.27e-4.
  1: 1.63e-03, 50: 9.43e-04, 100: 1.57e-03, 150: 1.36e-03, 200: 9.44e-04, 250: 8.90e-04, 300: 9.09e-04, 350: 1.40e-03, 400: 1.26e-03, 450: 8.27e-04, 500: 1.18e-03, 550: 1.17e-03, 600: 1.16e-03, 650: 1.16e-03, 700: 1.14e-03, 750: 1.38e-03, 800: 1.44e-03
  SMS states not in the line above: 25: 1.63e-03, 75: 1.36e-03, 125: 1.15e-03, 175: 1.12e-03, 225: 8.35e-04, 275: 1.31e-03
- **Level 6** (250 steps, every 25): max **2.771e-3** (step 50), min 1.591e-3,
  falling along the trajectory.
  1: 2.71e-03, 25: 2.71e-03, 50: 2.77e-03, 75: 2.62e-03, 100: 2.58e-03, 125: 2.36e-03, 150: 2.18e-03, 175: 2.03e-03, 200: 1.95e-03, 225: 1.82e-03, 250: 1.59e-03

**Run-to-run spread (R2)**, HIP np4, the SMS rows.
- **`[acc]`: zero** at every state, at both levels, within the job and across
  nodes.
- **Step wall, L4 1200 steps, rep0 against rep1 in one job:**
  - summed wall over the run 730.0 against 728.9 s, −0.15 %;
  - per state, median |Δ| 0.70 %, max 4.6 % (step 800).
- **Step wall, L4, rep0 against the matrix run on another node** (25 matched
  states): summed −0.31 %; per state, median 1.6 %, max 4.6 % (step 250).
- **Step wall, L5 300 steps, rep0 against rep1:**
  - summed 282.3 against 280.0 s, −0.83 %;
  - per state, median 1.6 %, max 6.9 % at step 1 (4.4 % excluding step 1).
- The L5 matrix run (`sample_every 50`) is not a matched-window comparison
  with the SMS's 25-step windows, so no cross-node L5 figure is quoted.
- **Gain threshold (twice the spread):**
  - run level: 0.6 % at L4 (cross-node), 1.7 % at L5;
  - per state: 9 % at L4, 14 % at L5.

**R1 — instrumentation against the milestone tier.** T0 has no per-step
claim-B wall, so two comparisons were made against T9b's FmmL4 logs, at the same
configuration and trajectory.
- **Summed `solve()` per step in T0's 250-step bins.** Probe `ff_solve` over
  T9b `solve()`:
  - np1: 0.95, 1.00, 1.00, 1.01, 1.01, 1.02, 1.01, 1.03;
  - np4: 1.02, 1.02, 1.06, 1.04, 1.01, 1.01, 1.01, 1.02.
- **The 2000-step wall.** The probe's summed step wall is 1993.8 s against
  `[t6] COST claimB` 1966.0 s at np1 (1.014), and 1383.5 against 1361.1 s at
  np4 (1.016).
- **The gap is under 10 %,** so O-task gains may be quoted from the probe.
- The two builds differ in both directions: T9b printed level-1 tables, worth
  about 2 % (T2), and the probe fences and runs level-2 timers. Their sum is
  1.4–1.6 %. V1's tier walls bound the fence part alone.

**R7 — the direct estimate.** At L4 HIP np1, `direct_step_est` has a median
of 0.0089 s/step over 40 states (range 0.0086–0.0097), against M0-D1's
0.0085. The ratio is **1.05** (1.01–1.14), within 10 %, so it is **not
applied**. No `fmm`/`direct` statement above would change with it: every HIP
ratio is at least 10.

**SMS, measured.**
- **`sms_hip_np1`** (job `f3djNiFw5apw`): 384 + 1038 s, job wall 24.1 min.
  - Against the matrix's L4 np1 run on another node: `[acc]` is identical
    at all 25 states, summed wall +0.29 %, per state median 1.0 % and max
    4.7 %. That is the np1 cross-node spread, consistent with np4's.
  - Two copies are about 2.85 ks against the 3.3 ks budget, so an np1 on/off
    control fits one job with 14 % margin.
- **`sms_hip_np4`** is the spread job's rep0/rep1: 297 + 744 s.
- **SERIAL** is T3's own rows: 885 s (np1), 1931 s (np4).
- The design's "SMS definition" carries the arguments.

**Departures from the task's Do steps.**
- **A ninth job.** The HIP np1 SMS baseline needed one: the matrix ran L5
  np1 at `sample_every 50`, so the SMS's 25-step states had no np1 wall
  baseline. `sms_hip_np1` was run once, after the matrix, as that baseline.
- **Step 3's deletion rule removed O3.** Step 3's "add an O task for any
  phase above 10 %" added three (O8, O9, O10).
- **O6 now depends on the tasks that shrink the rest of the step.** Its
  trigger is a share, and those tasks raise it.

**Affects:**
- **O1** — first in the sequence. The operator build is 25–54 % of HIP step
  wall and is rebuilt at every evaluation over the full trajectory. Its
  failure direction is restated to T3's measured keys-built pattern. Its job
  adds T3's level-6 rows.
- **O1, O2 and the Conventions accuracy row** — the measured `[acc]` spread
  is **zero**, so "no regression beyond T3's spread" at levels 5 and 6 forbids
  any increase at any state. A task that changes the tree cannot pass that
  literally. **The user must rule on the L5/L6 bound before O1 closes.**
  (Ruled: see "Decision: no accuracy regression in any O task".)
- **O2, O4** — unchanged triggers, sequenced directly after O1.
- **O3** — NOT TAKEN: `m2l_kernel`, which contains the fallback, is at most
  4.3 % of any HIP row.
- **O5** — scope set by measurement. The comm-plan DTT is the first target
  (53–73 % of `ff_maintain` at L5/L6). Untimed maintenance is 42–62 % of
  `ff_maintain` (about 5 % of step wall) at L4 and 21–28 % at L5/L6, so new
  timers are needed only if O5 targets level 4. Rebalance is chosen on 77–98 %
  of evaluations.
- **O6** — trigger not met (1.0–3.4 %). It now depends on O1, O5, O8, O9 and
  O10 and is re-evaluated after them.
- **O7** — target identified: the adapter's forward and reverse distributors
  on SERIAL (52 % of the step at np1, 87 % at np4).
- **O8 (new)** — operator-table assembly copy and upload, 9–18 %.
- **O9 (new)** — pair classification, `ilist_s3_classify_pairs`, 4–17 %.
- **O10 (new)** — downward exchange and per-depth loop at np4, 6–11 % (max
  18 %). It adds the probe keys T3 could not.
- **V1** — the crossover statement is "none between levels 4 and 6 at `ncrit`
  8, 32 or 64". R1's gap is 1.4–1.6 %. The `ncrit 64` L5 np4 trajectory is
  0.27–0.40 s/step with `[acc]` ≤ 7.9e-4.
- **S0** — O10's share is zero at np1 and 6–18 % at np4, so it grows with rank
  count. HIP np4's non-BR step also grows to 8 % late.

## Decision: no accuracy regression in any O task

The user ruled after T3, answering the question its **Affects:** line raised.
- **Every optimization task holds accuracy from pre- to post-optimization,
  in aggregate.**
  - At every level, the maximum `acc_rel` over that level's SMS states after
    the task is ≤ the maximum before it. "Before" is the previous O task's
    value, or T3's for the first.
  - Individual states may move either way.
  - Because `[acc]` is bit-reproducible (T3), the comparison is exact; no
    spread allowance applies to accuracy.
  - This entry was first written as a per-state rule. The user clarified that
    "no regression" means in aggregate, and chose the worst state per level
    as the aggregate.
  - T3's maxima over the SMS states: **L4 1.099e-3** (step 1000) and **L5
    1.634e-3** (step 1). For a task that adds level 6: **L6 2.771e-3**
    (step 50, 250 steps).
  - Level 4's ≤ τ_A = 1.5e-3 still holds, implied by T3's baseline (max
    1.099e-3).
- **This replaces the relative guard above level 4** ("Decision: optimize at
  `ncrit 8`"), which allowed "no regression beyond T3's spread" at levels 5
  and 6 only. It now applies at every level, including tree-changing tasks.
  Their individual states may move as the MAC sees different cells (R4), but
  the level's worst state may not rise.
- **Adaptive timestepping is enabled in the input on purpose,** to evolve the
  simulation quickly enough. T3's falling dt (0.003 to about 0.0004 at level
  4) is that, not a defect. Physical-time and step-count comparisons are
  therefore not interchangeable. The SMS compares at matched steps, which are
  matched states because the trajectory is bit-reproducible.

Design changes made with this entry: the Conventions accuracy row, the common O
exit criterion, the SMS definition's accuracy bullet, R2 and R4, and README
Known Issues ("guards every level against regression").

**Affects:**
- O1–O10 — per level, the maximum `[acc]` over the SMS states must not rise
  against the previous task, exactly.
- O1, O2 — a quantized or retained tree may move individual states, but fails
  if it raises any level's worst state; there is no τ_A or spread allowance.
- V1 — unchanged; it re-asserts claim A on the milestone tier.

## O1

**Provenance, pinned.**
- **Code.** Beatnik `58937d2` "canopy_profiling O1: quantize_root_half_width
  from Beatnik, with counters", the exact code every job ran (each logs
  `beatnik commit = 58937d2`, dirty 4 files: `.claude/settings.json`, this
  doc, two untracked non-compiled files). Canopy `c182348`, 0 porcelain lines
  in every job. **No Canopy file changed.**
- **Toolchain.** `canopy@develop +profiling profiling_level=2`, cce@20.0.0,
  dev env `~/spack_envs/tuolumne_beatnik`, `profile.local.sh` (spack mode).
- **Install.** One `spack install`, 15:03:44, 11 min 37 s wall (Beatnik
  10 min 53 s; Canopy re-staged in 41 s, unchanged source). It was a real
  rebuild, about 110 CPU-min: every `.cpp` under `src tests examples` was
  touched first, per the header-only caveat in `systems/tuolumne/claude.md`
  §3. The installed `Beatnik_Params.hpp` has `= true`. The later edit to that
  header's doc comment (this section's ruling) changed no code and was not
  reinstalled.
- **Configuration.** As T3: CartesianTaylor order 3, θ 0.3, `ncrit 8`,
  `m2l_op_count_cap 65536`, `canopy_report 0`. Binding is
  `canopy_profiling_baseline.flux`'s `launch()`, unmodified.

All jobs `pdebug`, submitted 15:04:42, queue waits 0–86 s, all rc 0, no
`SKIPPED` or `FAIL`. The reducer's count check (`fmm_profile_reduce.py
--format probe --states`) passed every `[cost]` row with 0 excluded.

| job | name | rows (label level steps every) | launch walls | job wall |
| --- | --- | --- | --- | --- |
| `f3dk9yN1mqFM` | `beatnik_t4_fmm_vs_direct` | `t4_fmm_vs_direct.flux`, 2 nodes | — | 1.18 min |
| `f3dk9xouhPJF` | `beatnik_o1_hip_np4_l6` | `l6q0`, `l6q1` L6 np4 250 25 | 557 + 442 s | 17.1 min |
| `f3dk9xfGba3h` | `beatnik_o1_hip_np4` | `smsl5q0` 5 300 25, `smsl4q0` 4 1200 50, then `q1` | 297 + 722 + 190 + 383 s | 27.0 min |
| `f3dk9xY4X4aT` | `beatnik_o1_hip_np1` | same rows at np1 | 391 + 1052 + 302 + 493 s | 37.7 min |
| `f3dk9xwujWWB` | `beatnik_o1_serial_np1` | `smsl4q0`, `smsl4q1` 4 500 25 | 1056 + 829 s | 31.8 min |
| `f3dk9y61haqV` | `beatnik_o1_serial_np4_q0` | `smsl4q0` 4 500 25 | 1913 s | 32.4 min |
| `f3dk9yE6BftT` | `beatnik_o1_serial_np4_q1` | `smsl4q1` 4 500 25 | 1773 s | 30.0 min |

T3 bases: `f3dj4RSg5NSs` rep0 (HIP np4), `f3djNiFw5apw` (HIP np1),
`f3dj4Qt8o8hu` (L6 np4), `f3dj4RASfEVu` and `f3dj4RJLmQaT` (SERIAL np1, np4).

**Decisions, made before this task and recorded here.**
- The SMS keeps cap 65536, T3's configuration.
- Overflow clears are counted, not avoided, and their windows are exempt from
  the 90 % retention criterion.
- The counters are Beatnik-only; O1 changes no Canopy file.
- FmmVsDirect runs as its own two-node job in the same sitting.
- The accuracy guard is the per-level aggregate ("Decision: no accuracy
  regression in any O task").
- The knob is passed explicitly in both arms (`quantize_root_half_width=0`
  or `=1`), so the measurement does not depend on the installed default.

**Decisions made in this task.**
- **Installed with default `true`,** so FmmVsDirect exercises the quantized
  path.
- **A separate L6 job.** The SMS definition adds T3's level-6 rows for a
  tree-changing task; two L6 np4 arms plus the np4 SMS pair (about 3.2 ks)
  did not fit one 3.3 ks budget.
- **`Impl::readDiagnostics` returns the root half-width,** so `evaluate` can
  compare it without a second accessor.
- **The default stays `true` despite the level-4 `[acc]` rise,** by the
  user's ruling (next section).
- **The first evaluation stays uncounted** by the width counter, by the
  user's ruling (below, "Bugs only running revealed").

**Signatures.**
- `FmmParams::quantize_root_half_width` (`bool`, default `true`), after
  `m2l_op_count_cap` in `src/Beatnik_Params.hpp`; mapped in `buildConfig` to
  `FmmConfig::quantize_root_half_width`.
- `FarFieldDiagnostics::root_width_changes` and `op_cache_overflow_clears`,
  `long long`, cumulative, rank-local, no collective. They are counted at the
  end of `evaluate` for `evaluations > 0`. A width change is a width that
  differs from the member `_root_half_width`. Otherwise an overflow clear is
  `cache_after != cache_before + keys_built_delta`.
- `Impl::readDiagnostics` now returns `double` (`down.root_half_width()`).
- Probe: key `quantize_root_half_width=<0|1>` (default `FmmParams{}`'s),
  echoed in the header line; `[cost]` keys `width_changes`,
  `overflow_clears` and their `.max`, after `occupied_depths`.

**Bugs only running revealed.**
- **The step-1 window cannot reach 90 % retention by construction.** With
  the knob on it reads $r = 0.66$ even after discounting crossings. The first
  evaluation's cold table fill lies inside that window, and the counter never
  counts the first evaluation, so the 0 → w width is not a "change". Canopy's
  own `set_root_half_width` does treat it as one (it clears an empty cache).
  Discounting the cold fill as one full build gives $r = 1.000$. **Ruled:**
  the first evaluation stays uncounted (no rebuild), and the criterion is
  read as excluding the cold fill.

**Results.**
- **Retention, knob on.** Discounted $r \ge 0.993$ in every window after
  step 1 at every level, backend and rank count. `width_changes` is **0** and
  `overflow_clears` **0** in every row, so the rebuilt keys are all
  "remainder" (new keys in a surviving cache): crossings 0, clears 0. The
  caches grew without a clear to 30 975 (L4 np4), 33 534 (L4 np1), 19 797 (L5
  np4), 24 528 (L5 np1), 32 511 (L6 np4), 27 582 (SERIAL np1) and 22 266
  (SERIAL np4) keys, against the cap of 65 536. L4 np1's 33 534 is already past
  `FmmParams`' own default cap of 32 768.
- **Failure direction, knob off.** `[acc]` is bit-identical to T3 at every
  state of every run. Per-run `kb/ev/uo` medians are 0.955–1.000, exactly
  0.667 at step 1. `width_changes` is ≥ 0.96 × evals and `overflow_clears`
  is 0 in every window after step 1. The step wall is within T3's per-state
  spread on HIP except L4 step 1 (+12.5 % np1, −13.4 % np4). Run-level it is
  −3.5 % at L4 np4, outside T3's 0.6 %, in the faster direction. SERIAL np1 is
  +19.2 % on another node (`tuolumne1015` against T3's `1016`), and T3 has no
  SERIAL spread. Gains are therefore quoted only from on/off pairs inside one
  job.
- **Depth (R4).** Knob on: occupied depth starts one level deeper (L4 6, L5
  7, L6 8 throughout). `max_depth 10` never binds, and `fb_dropped` is 0 in
  every row.
- **Accuracy.** Per-level max, knob on against knob off (= T3):
  - L4 **1.402e-3** (step 800) against 1.099e-3; over SERIAL's 500 steps,
    1.134e-3 (step 1) against 8.13e-4.
  - L5 1.212e-3 (step 75) against 1.634e-3.
  - L6 2.248e-3 (step 250) against 2.771e-3.

  **The guard fails at level 4.** Mean over the SMS states: L4
  6.63e-4 → 9.31e-4, L5 1.203e-3 → 1.066e-3, L6 2.301e-3 → 2.146e-3.
  Knob-on `[acc]` is bit-identical across HIP/SERIAL and np1/np4. It is
  geometry (R4), not a wrong-width column (R5): the rise is already full at
  step 1, before any column is reused. Knob on, the error sits flat at about
  0.9–1.1e-3 (L4), 1.0–1.2e-3 (L5) and 2.0–2.25e-3 (L6) along the trajectory.
- **FmmVsDirect: PASS at ranks 1–6** (39/39 checks at np1, 41/41 per rank
  otherwise), HIP, installed default `true`. **Gap:** the binary
  instantiates only `Kokkos::DefaultExecutionSpace`
  (`tests/unit_tests/Beatnik_Test_FmmVsDirect.cpp:1193-1195`), so there is
  no SERIAL FmmVsDirect. SERIAL's evidence is the SERIAL probe `[acc]` rows.

**Per-state numbers.** `op build/eval` is `ilist_s4_op_table_build` per
evaluation. `r (disc.)` is the crossing-discounted retention. Both arms ran
in the same job except SERIAL np4.

**L4_HIP_np4** — summed step wall off 709.1 s → on 372.5 s (-47.5 %); summed op build 268.3 → 0.3 s.

| step | T3 s/step | off s/step | on s/step | on vs T3 | op build/eval off → on (s) | on: r (disc.) | on: depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.726 | 0.628 | 0.636 | -12.4 % | 0.0304 → 0.01893 | 0.662 | 6 |
| 50 | 0.316 | 0.318 | 0.208 | -34.2 % | 0.0399 → 0.00001 | 1.000 | 6 |
| 100 | 0.329 | 0.324 | 0.216 | -34.3 % | 0.0393 → 0.00003 | 1.000 | 6 |
| 150 | 0.348 | 0.347 | 0.213 | -38.8 % | 0.0406 → 0.00001 | 1.000 | 6 |
| 200 | 0.358 | 0.357 | 0.221 | -38.3 % | 0.0395 → 0.00006 | 0.999 | 6 |
| 250 | 0.427 | 0.423 | 0.217 | -49.2 % | 0.0467 → 0.00001 | 1.000 | 6 |
| 300 | 0.494 | 0.491 | 0.214 | -56.7 % | 0.0600 → 0.00002 | 1.000 | 6 |
| 350 | 0.545 | 0.544 | 0.234 | -57.1 % | 0.0673 → 0.00012 | 0.998 | 6.25 |
| 400 | 0.537 | 0.530 | 0.260 | -51.6 % | 0.0643 → 0.00029 | 0.996 | 7 |
| 450 | 0.533 | 0.521 | 0.257 | -51.8 % | 0.0638 → 0.00020 | 0.997 | 7 |
| 500 | 0.557 | 0.543 | 0.272 | -51.2 % | 0.0693 → 0.00018 | 0.998 | 7 |
| 550 | 0.619 | 0.579 | 0.306 | -50.6 % | 0.0748 → 0.00009 | 0.999 | 7 |
| 600 | 0.672 | 0.624 | 0.318 | -52.7 % | 0.0768 → 0.00011 | 0.999 | 7 |
| 650 | 0.689 | 0.642 | 0.344 | -50.1 % | 0.0827 → 0.00007 | 0.999 | 7 |
| 700 | 0.679 | 0.638 | 0.349 | -48.6 % | 0.0826 → 0.00004 | 1.000 | 7 |
| 750 | 0.649 | 0.606 | 0.354 | -45.5 % | 0.0799 → 0.00003 | 1.000 | 7 |
| 800 | 0.648 | 0.634 | 0.351 | -45.8 % | 0.0833 → 0.00004 | 1.000 | 7 |
| 850 | 0.663 | 0.639 | 0.389 | -41.3 % | 0.0817 → 0.00003 | 1.000 | 7 |
| 900 | 0.745 | 0.732 | 0.379 | -49.1 % | 0.0921 → 0.00001 | 1.000 | 7 |
| 950 | 0.783 | 0.770 | 0.395 | -49.6 % | 0.1017 → 0.00002 | 1.000 | 7 |
| 1000 | 0.741 | 0.728 | 0.369 | -50.2 % | 0.0957 → 0.00003 | 1.000 | 7 |
| 1050 | 0.809 | 0.788 | 0.375 | -53.6 % | 0.1018 → 0.00002 | 1.000 | 7 |
| 1100 | 0.829 | 0.801 | 0.408 | -50.8 % | 0.1010 → 0.00004 | 1.000 | 7 |
| 1150 | 0.796 | 0.772 | 0.398 | -50.0 % | 0.0985 → 0.00001 | 1.000 | 7 |
| 1200 | 0.842 | 0.824 | 0.394 | -53.2 % | 0.1058 → 0.00001 | 1.000 | 7 |

**L5_HIP_np4** — summed step wall off 280.4 s → on 179.1 s (-36.1 %); summed op build 91.1 → 0.2 s.

| step | T3 s/step | off s/step | on s/step | on vs T3 | op build/eval off → on (s) | on: r (disc.) | on: depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.149 | 1.069 | 1.156 | +0.6 % | 0.0550 → 0.04097 | 0.666 | 7 |
| 25 | 0.720 | 0.712 | 0.448 | -37.8 % | 0.0751 → 0.00001 | 1.000 | 7 |
| 50 | 0.781 | 0.787 | 0.527 | -32.5 % | 0.0761 → 0.00002 | 1.000 | 7 |
| 75 | 0.787 | 0.785 | 0.560 | -28.8 % | 0.0806 → 0.00004 | 1.000 | 7 |
| 100 | 0.803 | 0.791 | 0.580 | -27.8 % | 0.0799 → 0.00003 | 1.000 | 7 |
| 125 | 0.799 | 0.789 | 0.587 | -26.5 % | 0.0774 → 0.00003 | 1.000 | 7 |
| 150 | 0.881 | 0.869 | 0.610 | -30.8 % | 0.0823 → 0.00003 | 1.000 | 7 |
| 175 | 0.878 | 0.866 | 0.617 | -29.7 % | 0.0860 → 0.00008 | 0.999 | 7 |
| 200 | 0.970 | 0.953 | 0.631 | -34.9 % | 0.1039 → 0.00011 | 0.999 | 7 |
| 225 | 1.061 | 1.051 | 0.657 | -38.1 % | 0.1154 → 0.00007 | 1.000 | 7 |
| 250 | 1.077 | 1.073 | 0.652 | -39.5 % | 0.1279 → 0.00008 | 1.000 | 7 |
| 275 | 1.192 | 1.181 | 0.636 | -46.6 % | 0.1462 → 0.00006 | 1.000 | 7 |
| 300 | 1.372 | 1.345 | 0.633 | -53.9 % | 0.1652 → 0.00012 | 0.999 | 7 |

**L4_HIP_np1** — summed step wall off 1040.6 s → on 484.3 s (-53.5 %); summed op build 549.4 → 0.3 s.

| step | T3 s/step | off s/step | on s/step | on vs T3 | op build/eval off → on (s) | on: r (disc.) | on: depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.381 | 0.428 | 0.438 | +15.0 % | 0.0419 → 0.02908 | 0.667 | 6 |
| 50 | 0.343 | 0.346 | 0.243 | -29.2 % | 0.0561 → 0.00001 | 1.000 | 6 |
| 100 | 0.352 | 0.359 | 0.263 | -25.3 % | 0.0561 → 0.00001 | 1.000 | 6 |
| 150 | 0.384 | 0.390 | 0.269 | -29.9 % | 0.0605 → 0.00000 | 1.000 | 6 |
| 200 | 0.394 | 0.399 | 0.268 | -32.0 % | 0.0609 → 0.00000 | 1.000 | 6 |
| 250 | 0.490 | 0.514 | 0.246 | -49.8 % | 0.0858 → 0.00000 | 1.000 | 6 |
| 300 | 0.676 | 0.680 | 0.242 | -64.2 % | 0.1211 → 0.00002 | 1.000 | 6 |
| 350 | 0.810 | 0.811 | 0.252 | -68.9 % | 0.1409 → 0.00019 | 0.998 | 7 |
| 400 | 0.755 | 0.762 | 0.267 | -64.6 % | 0.1308 → 0.00028 | 0.998 | 7 |
| 450 | 0.716 | 0.733 | 0.289 | -59.6 % | 0.1282 → 0.00034 | 0.998 | 7 |
| 500 | 0.781 | 0.801 | 0.320 | -59.0 % | 0.1418 → 0.00016 | 0.999 | 7 |
| 550 | 0.870 | 0.887 | 0.385 | -55.7 % | 0.1540 → 0.00008 | 1.000 | 7 |
| 600 | 0.912 | 0.925 | 0.436 | -52.2 % | 0.1627 → 0.00005 | 1.000 | 7 |
| 650 | 0.918 | 0.932 | 0.487 | -46.9 % | 0.1645 → 0.00006 | 1.000 | 7 |
| 700 | 0.936 | 0.956 | 0.502 | -46.4 % | 0.1683 → 0.00004 | 1.000 | 7 |
| 750 | 0.962 | 0.968 | 0.520 | -45.9 % | 0.1729 → 0.00002 | 1.000 | 7 |
| 800 | 1.016 | 1.023 | 0.481 | -52.7 % | 0.1846 → 0.00004 | 1.000 | 7 |
| 850 | 1.029 | 1.036 | 0.517 | -49.8 % | 0.1850 → 0.00002 | 1.000 | 7 |
| 900 | 1.129 | 1.147 | 0.501 | -55.6 % | 0.2066 → 0.00001 | 1.000 | 7 |
| 950 | 1.181 | 1.201 | 0.517 | -56.2 % | 0.2144 → 0.00001 | 1.000 | 7 |
| 1000 | 1.097 | 1.100 | 0.504 | -54.1 % | 0.1999 → 0.00001 | 1.000 | 7 |
| 1050 | 1.230 | 1.243 | 0.515 | -58.1 % | 0.2244 → 0.00000 | 1.000 | 7 |
| 1100 | 1.199 | 1.221 | 0.571 | -52.4 % | 0.2173 → 0.00002 | 1.000 | 7 |
| 1150 | 1.139 | 1.148 | 0.550 | -51.7 % | 0.2044 → 0.00000 | 1.000 | 7 |
| 1200 | 1.225 | 1.229 | 0.537 | -56.2 % | 0.2216 → 0.00001 | 1.000 | 7 |

**L5_HIP_np1** — summed step wall off 376.9 s → on 293.5 s (-22.1 %); summed op build 147.6 → 0.2 s.

| step | T3 s/step | off s/step | on s/step | on vs T3 | op build/eval off → on (s) | on: r (disc.) | on: depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.040 | 1.027 | 1.226 | +17.9 % | 0.0765 → 0.05778 | 0.667 | 7 |
| 25 | 0.922 | 0.918 | 0.770 | -16.5 % | 0.1156 → 0.00002 | 1.000 | 7 |
| 50 | 1.001 | 0.992 | 0.922 | -7.9 % | 0.1161 → 0.00004 | 1.000 | 7 |
| 75 | 1.032 | 1.030 | 0.980 | -5.0 % | 0.1249 → 0.00003 | 1.000 | 7 |
| 100 | 1.031 | 1.035 | 0.998 | -3.2 % | 0.1240 → 0.00002 | 1.000 | 7 |
| 125 | 1.002 | 1.004 | 0.998 | -0.4 % | 0.1164 → 0.00001 | 1.000 | 7 |
| 150 | 1.065 | 1.080 | 1.043 | -2.1 % | 0.1286 → 0.00002 | 1.000 | 7 |
| 175 | 1.103 | 1.136 | 1.028 | -6.8 % | 0.1422 → 0.00011 | 0.999 | 7 |
| 200 | 1.257 | 1.296 | 1.029 | -18.1 % | 0.1700 → 0.00013 | 0.999 | 7 |
| 225 | 1.351 | 1.398 | 1.046 | -22.6 % | 0.1940 → 0.00005 | 1.000 | 7 |
| 250 | 1.472 | 1.524 | 1.002 | -31.9 % | 0.2153 → 0.00004 | 1.000 | 7 |
| 275 | 1.733 | 1.755 | 0.965 | -44.3 % | 0.2503 → 0.00003 | 1.000 | 7 |
| 300 | 1.870 | 1.902 | 0.942 | -49.6 % | 0.2725 → 0.00005 | 1.000 | 7 |

**L6_HIP_np4** — summed step wall off 538.4 s → on 427.3 s (-20.6 %); summed op build 164.2 → 0.3 s.

| step | T3 s/step | off s/step | on s/step | on vs T3 | op build/eval off → on (s) | on: r (disc.) | on: depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.178 | 2.161 | 2.239 | +2.8 % | 0.1268 → 0.08543 | 0.666 | 8 |
| 25 | 1.927 | 1.929 | 1.637 | -15.0 % | 0.1931 → 0.00002 | 1.000 | 8 |
| 50 | 1.985 | 1.965 | 1.645 | -17.1 % | 0.1938 → 0.00003 | 1.000 | 8 |
| 75 | 2.032 | 2.021 | 1.758 | -13.5 % | 0.2005 → 0.00003 | 1.000 | 8 |
| 100 | 2.090 | 2.070 | 1.823 | -12.8 % | 0.2055 → 0.00001 | 1.000 | 8 |
| 125 | 2.058 | 2.038 | 1.793 | -12.9 % | 0.2007 → 0.00005 | 1.000 | 8 |
| 150 | 2.176 | 2.158 | 1.696 | -22.1 % | 0.2207 → 0.00005 | 1.000 | 8 |
| 175 | 2.217 | 2.197 | 1.679 | -24.3 % | 0.2229 → 0.00003 | 1.000 | 8 |
| 200 | 2.324 | 2.323 | 1.682 | -27.6 % | 0.2413 → 0.00007 | 1.000 | 8 |
| 225 | 2.323 | 2.321 | 1.692 | -27.2 % | 0.2456 → 0.00006 | 1.000 | 8 |
| 250 | 2.482 | 2.504 | 1.662 | -33.0 % | 0.2683 → 0.00004 | 1.000 | 8 |

**L4_SERIAL_np1** — summed step wall off 1026.5 s → on 806.4 s (-21.4 %); summed op build 138.0 → 0.2 s.

| step | T3 s/step | off s/step | on s/step | on vs T3 | op build/eval off → on (s) | on: r (disc.) | on: depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.377 | 1.557 | 1.726 | +25.3 % | 0.0398 → 0.02754 | 0.667 | 6 |
| 25 | 1.515 | 1.842 | 1.650 | +8.9 % | 0.0524 → 0.00001 | 1.000 | 6 |
| 50 | 1.527 | 1.853 | 1.492 | -2.3 % | 0.0528 → 0.00001 | 1.000 | 6 |
| 75 | 1.434 | 1.912 | 1.554 | +8.4 % | 0.0523 → 0.00002 | 1.000 | 6 |
| 100 | 1.481 | 1.862 | 1.553 | +4.9 % | 0.0523 → 0.00001 | 1.000 | 6 |
| 125 | 1.436 | 1.854 | 1.640 | +14.2 % | 0.0524 → 0.00001 | 1.000 | 6 |
| 150 | 1.534 | 1.919 | 1.439 | -6.2 % | 0.0596 → 0.00000 | 1.000 | 6 |
| 175 | 1.463 | 1.867 | 1.444 | -1.3 % | 0.0534 → 0.00000 | 1.000 | 6 |
| 200 | 1.430 | 1.933 | 1.602 | +12.0 % | 0.0595 → 0.00000 | 1.000 | 6 |
| 225 | 1.538 | 1.887 | 1.468 | -4.6 % | 0.0638 → 0.00000 | 1.000 | 6 |
| 250 | 1.592 | 1.909 | 1.456 | -8.5 % | 0.0986 → 0.00000 | 1.000 | 6 |
| 275 | 1.632 | 2.096 | 1.617 | -0.9 % | 0.0956 → 0.00003 | 1.000 | 6 |
| 300 | 1.952 | 2.106 | 1.579 | -19.1 % | 0.1258 → 0.00002 | 1.000 | 6 |
| 325 | 1.936 | 2.097 | 1.838 | -5.1 % | 0.1372 → 0.00031 | 0.997 | 7 |
| 350 | 2.058 | 2.376 | 1.843 | -10.4 % | 0.1364 → 0.00005 | 0.999 | 7 |
| 375 | 2.393 | 2.400 | 1.843 | -23.0 % | 0.1311 → 0.00035 | 0.997 | 7 |
| 400 | 1.874 | 2.227 | 1.799 | -4.0 % | 0.1087 → 0.00020 | 0.998 | 7 |
| 425 | 1.875 | 2.093 | 1.836 | -2.1 % | 0.1184 → 0.00026 | 0.998 | 7 |
| 450 | 1.784 | 2.126 | 1.586 | -11.1 % | 0.1153 → 0.00037 | 0.997 | 7 |
| 475 | 1.891 | 2.293 | 1.553 | -17.9 % | 0.1279 → 0.00015 | 0.999 | 7 |
| 500 | 2.027 | 2.419 | 1.462 | -27.9 % | 0.1468 → 0.00016 | 0.999 | 7 |

**L4_SERIAL_np4** — summed step wall off 1875.5 s → on 1736.5 s (-7.4 %); summed op build 78.2 → 0.2 s.

| step | T3 s/step | off s/step | on s/step | on vs T3 | op build/eval off → on (s) | on: r (disc.) | on: depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.820 | 2.686 | 2.754 | -2.3 % | 0.0280 → 0.01854 | 0.662 | 6 |
| 25 | 3.483 | 3.554 | 3.526 | +1.2 % | 0.0415 → 0.00001 | 1.000 | 6 |
| 50 | 3.706 | 3.553 | 3.536 | -4.6 % | 0.0385 → 0.00001 | 1.000 | 6 |
| 75 | 3.695 | 3.297 | 3.560 | -3.7 % | 0.0387 → 0.00002 | 1.000 | 6 |
| 100 | 3.581 | 3.467 | 3.587 | +0.2 % | 0.0379 → 0.00004 | 0.999 | 6 |
| 125 | 3.666 | 3.631 | 3.598 | -1.9 % | 0.0381 → 0.00001 | 1.000 | 6 |
| 150 | 3.732 | 3.601 | 3.379 | -9.5 % | 0.0413 → 0.00001 | 1.000 | 6 |
| 175 | 3.821 | 3.807 | 3.304 | -13.5 % | 0.0386 → 0.00001 | 1.000 | 6 |
| 200 | 3.658 | 3.785 | 3.618 | -1.1 % | 0.0386 → 0.00011 | 0.998 | 6 |
| 225 | 3.636 | 3.863 | 3.350 | -7.9 % | 0.0403 → 0.00001 | 1.000 | 6 |
| 250 | 3.928 | 3.822 | 3.157 | -19.6 % | 0.0501 → 0.00000 | 1.000 | 6 |
| 275 | 3.553 | 3.716 | 3.189 | -10.2 % | 0.0541 → 0.00002 | 1.000 | 6 |
| 300 | 3.737 | 3.744 | 3.390 | -9.3 % | 0.0620 → 0.00002 | 1.000 | 6 |
| 325 | 3.886 | 3.851 | 3.476 | -10.6 % | 0.0665 → 0.00021 | 0.996 | 6.25 |
| 350 | 3.787 | 3.729 | 3.498 | -7.6 % | 0.0654 → 0.00004 | 0.999 | 6.25 |
| 375 | 3.986 | 3.804 | 3.468 | -13.0 % | 0.0658 → 0.00045 | 0.993 | 7 |
| 400 | 3.778 | 3.895 | 3.533 | -6.5 % | 0.0596 → 0.00014 | 0.998 | 7 |
| 425 | 3.791 | 3.849 | 3.524 | -7.0 % | 0.0634 → 0.00017 | 0.997 | 7 |
| 450 | 3.947 | 3.925 | 3.540 | -10.3 % | 0.0633 → 0.00022 | 0.997 | 7 |
| 475 | 4.045 | 4.051 | 3.618 | -10.6 % | 0.0660 → 0.00018 | 0.998 | 7 |
| 500 | 4.228 | 4.109 | 3.641 | -13.9 % | 0.0736 → 0.00017 | 0.998 | 7 |

**L4 `[acc]`** (knob off = T3 at every state, bit-identical)

| step | T3 | O1 (on) | change |
| --- | --- | --- | --- |
| 1 | 5.0076e-04 | 1.1338e-03 | +126.4 % |
| 25 | 5.0618e-04 | 1.1244e-03 | +122.1 % |
| 50 | 5.0700e-04 | 1.1144e-03 | +119.8 % |
| 75 | 5.1582e-04 | 1.0797e-03 | +109.3 % |
| 100 | 5.1726e-04 | 1.0380e-03 | +100.7 % |
| 125 | 5.2790e-04 | 1.0660e-03 | +101.9 % |
| 150 | 6.0878e-04 | 1.0114e-03 | +66.1 % |
| 175 | 5.0836e-04 | 9.5737e-04 | +88.3 % |
| 200 | 5.4742e-04 | 8.7885e-04 | +60.5 % |
| 225 | 5.8915e-04 | 8.6536e-04 | +46.9 % |
| 250 | 6.0439e-04 | 8.1017e-04 | +34.0 % |
| 275 | 5.3496e-04 | 8.3881e-04 | +56.8 % |
| 300 | 5.1550e-04 | 8.5650e-04 | +66.1 % |
| 325 | 6.0725e-04 | 9.3266e-04 | +53.6 % |
| 350 | 7.6153e-04 | 9.4444e-04 | +24.0 % |
| 375 | 8.1324e-04 | 1.0166e-03 | +25.0 % |
| 400 | 5.2754e-04 | 1.0679e-03 | +102.4 % |
| 425 | 4.5806e-04 | 1.0547e-03 | +130.3 % |
| 450 | 5.8536e-04 | 4.5554e-04 | -22.2 % |
| 475 | 6.2214e-04 | 3.6193e-04 | -41.8 % |
| 500 | 6.3220e-04 | 1.1160e-03 | +76.5 % |
| 550 | 6.1619e-04 | 1.1877e-03 | +92.8 % |
| 600 | 8.1491e-04 | 8.1949e-04 | +0.6 % |
| 650 | 6.6159e-04 | 6.6914e-04 | +1.1 % |
| 700 | 7.5563e-04 | 6.2743e-04 | -17.0 % |
| 750 | 8.0964e-04 | 7.5714e-04 | -6.5 % |
| 800 | 7.7639e-04 | 1.4025e-03 | +80.6 % |
| 850 | 7.4588e-04 | 7.7219e-04 | +3.5 % |
| 900 | 6.5644e-04 | 8.9084e-04 | +35.7 % |
| 950 | 8.2779e-04 | 9.3676e-04 | +13.2 % |
| 1000 | 1.0994e-03 | 8.6207e-04 | -21.6 % |
| 1050 | 5.8722e-04 | 7.4657e-04 | +27.1 % |
| 1100 | 5.7386e-04 | 1.1242e-03 | +95.9 % |
| 1150 | 7.4691e-04 | 1.0894e-03 | +45.9 % |
| 1200 | 6.0176e-04 | 9.6332e-04 | +60.1 % |

**L5 `[acc]`** (knob off = T3 at every state, bit-identical)

| step | T3 | O1 (on) | change |
| --- | --- | --- | --- |
| 1 | 1.6337e-03 | 9.9253e-04 | -39.2 % |
| 25 | 1.6290e-03 | 1.1482e-03 | -29.5 % |
| 50 | 9.4280e-04 | 1.0225e-03 | +8.5 % |
| 75 | 1.3560e-03 | 1.2115e-03 | -10.7 % |
| 100 | 1.5696e-03 | 1.2073e-03 | -23.1 % |
| 125 | 1.1468e-03 | 1.0647e-03 | -7.2 % |
| 150 | 1.3600e-03 | 1.1266e-03 | -17.2 % |
| 175 | 1.1184e-03 | 1.1143e-03 | -0.4 % |
| 200 | 9.4368e-04 | 1.0901e-03 | +15.5 % |
| 225 | 8.3459e-04 | 9.8452e-04 | +18.0 % |
| 250 | 8.8988e-04 | 9.9999e-04 | +12.4 % |
| 275 | 1.3101e-03 | 9.9609e-04 | -24.0 % |
| 300 | 9.0874e-04 | 9.0339e-04 | -0.6 % |

**L6 `[acc]`** (knob off = T3 at every state, bit-identical)

| step | T3 | O1 (on) | change |
| --- | --- | --- | --- |
| 1 | 2.7071e-03 | 2.2306e-03 | -17.6 % |
| 25 | 2.7075e-03 | 2.1532e-03 | -20.5 % |
| 50 | 2.7711e-03 | 2.2300e-03 | -19.5 % |
| 75 | 2.6176e-03 | 2.1874e-03 | -16.4 % |
| 100 | 2.5796e-03 | 2.0923e-03 | -18.9 % |
| 125 | 2.3586e-03 | 2.0673e-03 | -12.4 % |
| 150 | 2.1782e-03 | 2.0423e-03 | -6.2 % |
| 175 | 2.0270e-03 | 2.0557e-03 | +1.4 % |
| 200 | 1.9477e-03 | 2.1975e-03 | +12.8 % |
| 225 | 1.8242e-03 | 2.1028e-03 | +15.3 % |
| 250 | 1.5914e-03 | 2.2484e-03 | +41.3 % |

**Affects:**
- **O2** — its trigger (crossing rebuilds over 5 % of SMS wall) is **not
  met**: zero octave crossings in 1200 (L4), 300 (L5) and 250 (L6) steps at
  every rank count.
- **O4** — its trigger is **not met**. After O1, `ilist_s4_op_table_build`
  is 0.2–0.3 s summed per run, under 0.1 % of SMS step wall.
- **O8** — the operator-table copy is unchanged by retention. It now carries
  a larger share of a shorter step.
- **V1** — **triggered, before the next O task**: `[acc]` moved more than
  20 % at states at every level (L4 −42 to +130 %, L5 −39 to +18 %, L6
  −20.5 to +41.3 %). The milestone FMM members leave this knob at its
  default, so they now run quantized. Their claim A (≤ τ_A at 81 states to
  step 2000, level 4) has not been re-run, and the SMS already reaches
  1.402e-3 of the 1.5e-3 at level 4.
- **Overflow-clear follow-up** — none occurred at cap 65 536, so no
  follow-up is opened. But a surviving cache accumulates keys: at `FmmParams`'
  default cap 32 768, L4 np1 would have overflowed by step 1200. A larger
  default cap, or eviction instead of a full clear, is the follow-up if a
  run at the default shows clears.
- **Every later O task** — the accuracy baseline is now O1's maxima: L4
  1.402e-3, L5 1.212e-3, L6 2.248e-3.

## Decision: adopt O1 despite the level-4 `[acc]` rise

The user ruled after O1's measurements, on being shown the speedup and the
accuracy change side by side:
- **The accuracy trade-off is worth the speedup.** `quantize_root_half_width`
  is adopted with default `true`, and O1 is DONE.
- **This is an exception for O1, not a change to the guard.** "Decision: no
  accuracy regression in any O task" still binds every later task. Its
  "before" is now O1's values: L4 1.402e-3 (1.134e-3 on SERIAL's 500-step
  SMS), L5 1.212e-3, L6 2.248e-3.
- **What was traded.** L4's worst SMS state rose 28 % (1.099e-3 to
  1.402e-3), still under τ_A, and its mean rose 40 %. L5's and L6's worst
  states fell 26 % and 19 %. In return the summed HIP step wall fell 47–53 %
  at L4, 22–36 % at L5 and 21 % at L6.
- **The step-1 retention reading.** The width counter keeps not counting the
  first evaluation; the 90 % retention criterion excludes the cold fill.

**Affects:**
- O2–O10 — the accuracy baseline is O1's maxima above, compared exactly.
- V1 — must re-assert claim A on the milestone tier with the quantized
  default; level 4 has only a 7 % margin on the SMS states.
- README — "FMM tunables" carries the knob's row; Known Issues records the
  exception and the un-re-run milestone claim.

## Decision: defer V1; a milestone failure from O1 is accepted

The user ruled after O1 closed:
- **The milestone FMM members may fail claim A because of O1, and that is
  acceptable.** They inherit `quantize_root_half_width = true` and have not
  been re-run. Level 4's worst SMS state is 1.402e-3, 7 % under `kTauA`
  1.5e-3, and the milestone checks 81 states to step 2000, past the SMS's
  1200.
- **If they fail, increase the allowable error.** Raise `kTauA`
  (`tests/regression_tests/Beatnik_Test_Milestone0Fmm.cpp`) to cover the
  measured worst. Record the run, the step and the new value here. Do not
  turn quantization off to make the old bound pass. This overrides that
  file's "do not loosen this literal" for this cause, and its comment now
  says so.
- **V1 is deferred.** O1's 20 % rule triggered V1 before the next O task. The
  user chose not to run the multi-hour milestone tier now and to continue
  with optimizations. V1 runs at the end of Phase O as originally sequenced.

Recorded where a session cannot miss it: `CLAUDE.md` (milestone tier),
the `kTauA` comment, V1's entry and the status line in
`canopy_profiling.md`, and README Known Issues.

**Affects:**
- V1 — runs at the end of Phase O. Its step 1 may need a raised `kTauA`;
  "16/16 green" is then met at the raised bound.
- Every O task until V1 — no milestone run is required by the 20 % rule. The
  per-level SMS accuracy guard (O1's maxima as baseline) still binds.

## Decision: O2 and O4 not taken; O8 before O5

The user ruled after O1, on its measured triggers and post-O1 shares:
- **O2 NOT TAKEN.** Zero octave crossings in every O1 knob-on run, so the
  crossing-rebuild cost is 0 % against its 5 % trigger.
- **O4 NOT TAKEN.** `ilist_s4_op_table_build` is 0.02–0.11 % of summed SMS
  step wall after O1, against its 5 % trigger.
- **O8 runs before O5.** These are post-O1 shares of HIP step wall, as
  medians of `3 × phase / step_wall` over each knob-on run's `[cost]` rows:

  | target | L4 np1 | L4 np4 | L5 np1 | L5 np4 | L6 np4 |
  | --- | --- | --- | --- | --- | --- |
  | `ilist_s4_op_table_copy` (O8) | 43.2 | 28.4 | 19.8 | 20.8 | 17.8 |
  | `ff_maintain` (O5) | 17.7 | 23.2 | 34.9 | 35.3 | 42.6 |
  | `comm_plan_build` (in O5) | 10.5 | 9.3 | 26.2 | 22.2 | 28.2 |
  | `ilist_s3_classify_pairs` (O9) | 17.9 | 6.1 | 21.0 | 14.8 | 14.6 |

  On SERIAL the forward and reverse distributors (O7) are 67 % of the step
  at np1 and 92 % at np4.

  O8 leads at level 4, and O1 makes it more tractable: the cache now persists
  across evaluations, so most of the per-evaluation host copy and full
  upload is redundant. Its exit criterion is a bitwise-equal table, so it
  cannot move `[acc]`. O5 leads at levels 5 and 6 and comes next.

**Affects:**
- O8 — next. Its dependency "O4 resolved" is met.
- O5 — after O8; its T3 shares are superseded by the table above.

## O8

**Provenance, pinned.**
- **Code.** Canopy `046fdc6` "DownwardSweep: assemble the M2L operator table
  on the device (O8)" plus `56f3932` (the test-job script only). Every job ran
  HEAD `56f3932` with **0 porcelain lines**. Beatnik `40fc8c7`
  "canopy_profiling O8: device_op_table_assembly from Beatnik", logged by
  every SMS job (dirty 6 files, none compiled: `.claude/settings.json`, this
  task's design doc, and four untracked notes/scripts).
- **Toolchain.** `canopy@develop +profiling profiling_level=2`, cce@20.0.0,
  dev env `~/spack_envs/tuolumne_beatnik`, `profile.local.sh` (spack mode).
  Canopy standalone: `build-profiling/` under `tuolumne_trilinos`; the four
  stem targets built in 7 min 5 s on the login node.
- **Install.** One `spack install`, 12:33:05–12:44:12, **11 min 7 s** wall,
  108 CPU-min (Beatnik 10 min 35 s; Canopy and tessera re-staged in about
  30 s). Every `.cpp` under `src tests examples` was touched first
  (`systems/tuolumne/claude.md` §3). The installed `Canopy_Solver.hpp`,
  `Canopy_DownwardSweep.hpp` and `Beatnik_Params.hpp` carry the knob.
- **Configuration.** As O1: CartesianTaylor order 3, θ 0.3, `ncrit 8`,
  `m2l_op_count_cap 65536`, `canopy_report 0`. Both arms pass
  `quantize_root_half_width=1` and `device_op_table_assembly=0|1`
  explicitly. Binding is `canopy_profiling_baseline.flux`'s `launch()`,
  unmodified.

All jobs `pdebug`, rc 0, no `SKIPPED` or `FAIL`, every `[cpb] total wall`
present. The reducer's count check (`fmm_profile_reduce.py --format probe
--states`) passed every `[cost]` row with 0 excluded.

| job | name | node | rows (label level steps every) | launch walls | queue wait | job wall |
| --- | --- | --- | --- | --- | --- | --- |
| `f3dvCN5tgncw` | `canopy-cprof-o8` | — | Canopy stems + stale check | — | 1 s | 10.0 min |
| `f3dvNa7ovPnF` | `beatnik_o8_hip_np1` | 1016 | `smsl5a1`, `smsl5a0` 5 300 25; `smsl4a1`, `smsl4a0` 4 1200 50 | 247 + 301 + 256 + 499 s | 1 s | 22.2 min |
| `f3dvNaGqG2Fy` | `beatnik_o8_hip_np4` | 1042 | same rows at np4 | 139 + 195 + 236 + 376 s | 49 s | 16.1 min |
| `f3dvNaQDiShd` | `beatnik_o8_serial_np1` | 1011 | `smsl4a1`, `smsl4a0` 4 500 25 | 801 + 838 s | 80 s | 27.7 min |
| `f3dvNaYRcUAK` | `beatnik_o8_serial_np4_a1` | 1015 | `smsl4a1` 4 500 25 | 1808 s | 177 s | 30.5 min |
| `f3dvNafzSoaP` | `beatnik_o8_serial_np4_a0` | 1014 | `smsl4a0` 4 500 25 | 1681 s | 177 s | 28.4 min |

`a1` is the knob on (the new path), `a0` off (the host-copy path). O1 bases,
all knob-on (`q1`): `f3dk9xY4X4aT` (HIP np1, node 1026), `f3dk9xfGba3h` (HIP
np4, 1019), `f3dk9xwujWWB` (SERIAL np1, 1015), `f3dk9yE6BftT` (SERIAL np4,
1012). The SMS jobs were submitted together at 12:44:33; the Canopy job went
out at 12:22, before the install. It uses the trilinos env and
`build-profiling/`, not the dev env, so it could not collide with the install,
and a failure there would have saved one.

**Decisions, made before this task and recorded here.**
- **O8 gets a runtime knob,** so the failure-direction arm runs in the same
  job and on the same node as the change. O1 showed cross-node walls moving
  19 % on SERIAL np1, where T3 measured no spread. The knob:
  - Canopy `FmmConfig::device_op_table_assembly`, default **on**, beside
    `quantize_root_half_width`, reaching `DownwardSweep` through
    `set_device_op_table_assembly()` in the `Solver` constructor, as
    `m2l_op_count_cap` does (`quantize_root_half_width` itself goes to
    `TreeBuilder`, not the sweep);
  - Beatnik `FmmParams::device_op_table_assembly`, default on, mapped in
    `buildConfig`;
  - probe key `device_op_table_assembly=<0|1>`, echoed in `[fmmcost]
    header`;
  - a README "FMM tunables" row, and the Canopy README `FmmConfig` table row.

  Off is the previous host-copy path, unchanged.
- **The "before" is O1's knob-on SMS**, with `quantize_root_half_width=1`
  passed explicitly in both arms.
- **Accuracy baseline is O1's per-level maxima, compared exactly:** L4
  1.402e-3 (1.134e-3 over SERIAL's 500 steps), L5 1.212e-3. The table must
  be bitwise equal, so `[acc]` must be bit-identical to O1 at every state.
- **No level-6 rows.** O8 does not change the tree.
- **The milestone tier is not run** (V1 deferred), and `kTauA` is untouched.

**Decisions made in this task.**
- **Device copy of the cache, not "upload only new columns into the table".**
  `_m2l_op_cache_device` (`memory_space`, same extents as the host cache)
  holds the first `_m2l_op_cache_device_size` columns bit for bit. Each build
  uploads only `[device_size, cache_size)` (one contiguous LayoutLeft
  `deep_copy`), uploads the `n_unique_ops` source-column indices looked up in
  `_m2l_op_cache_index` (never by position: `ops[]` order is the stage-3 merge
  order), and gathers with a flat-index functor (`M2LOpTableGather`, t
  fastest), then fences inside the `ilist_s4_op_table_copy` timer so the
  phase stays comparable with the host path, whose `deep_copy` fenced.
- **Lifecycle.** `clear_m2l_op_cache()` drops the device copy with the host
  cache. That covers all three clear sites: `set_m2l_kernel_params`,
  `set_root_half_width`, and stage 4's cap checks (`_m2l_op_cache_size >
  effective_op_cap` and the overflow refill). `_grow_m2l_op_cache()` grows the
  device copy alongside, preserving its uploaded prefix device to device.
- **A disagreement throws instead of re-uploading.** `_sync_m2l_op_cache_device`
  allocates only when there is no copy. Extents that differ from the host
  cache, or a device size above the host size, throw `std::logic_error`
  ("out of step with the host cache"). A full re-upload on mismatch would
  have hidden a missed invalidation.
- **Host backends keep no copy.** Where
  `SpaceAccessibility<execution_space, HostSpace>::accessible` (SERIAL), "on"
  gathers straight from the host cache with the same functor. SERIAL
  therefore never exercises the device copy; HIP covers it, in the unit case
  and in the SMS.
- **Toggling the knob neither dirties the interaction list nor empties the
  cache.** The table is identical either way.
- **The baseline script's knob column accepts a comma-separated list**
  (`${_knob//,/ }`), so one row passes both keys. Single-knob rows (T3, O1)
  are unchanged.

**Signatures.**
- Canopy: `FmmConfig::device_op_table_assembly` (`bool`, default `true`);
  `DownwardSweep::set_device_op_table_assembly(bool)` and
  `device_op_table_assembly()`; private `_m2l_op_cache_device`,
  `_m2l_op_cache_device_size`, `_sync_m2l_op_cache_device()`,
  `M2LOpTableGather<CacheView>`.
- Beatnik: `FmmParams::device_op_table_assembly` (`bool`, default `true`)
  after `quantize_root_half_width` in `src/Beatnik_Params.hpp`, mapped in
  `buildConfig`.
- Probe: key `device_op_table_assembly=<0|1>` (default `FmmParams{}`'s),
  echoed in the header after `quantize_root_half_width`. No `[cost]` field
  changed.

**Canopy unit case.** `DownwardSweepCaching.deviceOpTableAssemblyBitwise`
(`tests/tstDownwardSweep.hpp`) builds one tree (the caching fixture,
LaplaceKernel P = 6, 1000 particles) through two sweeps, knob off and on, in
lock-step. After each build it matches columns **by key** and `memcmp`s every
column. The steps:
1. a first fill at cap 1;
2. the default cap, so the cache **grows** (`_grow_m2l_op_cache` with a
   non-empty prefix; asserted `cache_size > 1`);
3. a rebuild that realizes no new key (asserted `keys_built` unchanged);
4. an explicit `clear_m2l_op_cache()` and refill;
5. a cap of half the cache, which empties it at stage 4's cap check.

At np1 that is 612 keys, then 306.

**Canopy tests, job `f3dvCN5tgncw`: all PASS.** `DownwardSweep` and
`CartesianTaylorSolve` at SERIAL np 1–6 and HIP np 1–4, every entry
`completed` within budget. The new case is `[ OK ]` on every rank of every
DownwardSweep entry.

**Stale-column check, by hand, not committed.** Two HIP DownwardSweep
binaries, built from deliberately broken sources and run in the same job on
the bitwise case only, at np 1 and 2. **Both fail.**
- **`.stale_grow`** (the device copy's growth skips its prefix copy) **fails
  the bitwise comparison** itself: `countOpTableMismatches` = 1 at np1 (at
  two stages), and 4 failures over the two ranks at np2.
- **`.stale_clear`** (`clear_m2l_op_cache()` leaves the device copy in place)
  fails, but **not** at the bitwise comparison. After the explicit clear, the
  refill of the same tree puts the same keys in the same positions (612,
  merge order), so the stale columns happen to hold the right bits and step 4
  compares equal. It fails at step 5: the refill there is 306 columns, and
  `_grow_m2l_op_cache` copies the stale 612-column prefix into the new
  306-column view, which HIP rejects (`hipMemcpyAsync ... hipErrorInvalidValue`,
  an exception in the test body).

  So a skipped clear is caught as a hard error, not as a wrong table. A
  skipped clear whose refill differed in key order but not in extent would
  reach the bitwise comparison. This fixture cannot produce one, because one
  tree's merge order is stable.

**Bugs only running revealed.**
- **The device gather is slightly slower than the host loop on SERIAL np1.**
  It is a copy-phase regression, not a step-wall one. `ilist_s4_op_table_copy`
  is consistently 3–5 % slower per evaluation knob-on (e.g. 14.08 → 14.80 ms
  at step 25), plus outlier windows (steps 125, 325, 350: +6 to +9 ms). Summed
  over the run it is 32.4 → 35.9 s (+11 %), about +0.45 % of the 775 s step
  wall. The same-job step wall is nonetheless 4.9 % *lower* knob-on, and
  SERIAL's per-state spread here is ±25 %, so it is not visible at step
  level. SERIAL np4's copy is unchanged (16.7 → 16.8 s). The likely cause is
  the flat-index functor's per-element 64-bit div/mod, where the old host
  loop indexed directly. The fix is a column-per-iteration functor on host
  backends. Not done in O8: it would need a second install.
- **Step 1 at L5 is 25–30 % slower knob-on, and it is launch order, not the
  knob.** The L5 `a1` run was the first launch in each HIP job. Its step-1
  excess sits in `m2l_kernel` (+0.28 s/step at np4) and `upward_total`
  (+0.17 s), which O8 does not touch, while its s4 copy is 5.2 against
  42.7 ms. At L4, where `a1` ran third, step 1 is 14–24 % *faster* knob-on.

**Results.**
- **Gain (on against off, same job).** Summed SMS step wall:
  - L4 HIP np1 **−49.0 %** (490.8 → 250.5 s), np4 **−38.0 %** (366.0 →
    226.9 s);
  - L5 HIP np1 **−22.2 %** (292.0 → 227.3 s), np4 **−30.5 %** (181.4 →
    126.1 s).

  Per state after step 1: L4 np1 −35.6 to −54.2 %, np4 −28.8 to −44.3 %; L5
  np1 −18.3 to −25.8 %, np4 −28.9 to −35.5 %. Every HIP state after step 1
  clears the per-state thresholds (9 % L4, 14 % L5) and every run the
  run-level ones. SERIAL np1 −4.9 % (same job) and np4 +7.6 % (two jobs, two
  nodes) are not claimed: T3 measured no SERIAL spread, and O1 saw 19 %
  across nodes.
- **The targeted phase.** Summed `ilist_s4_op_table_copy`, off → on: L4 np1
  202.1 → 5.15 s (−97.5 %), L4 np4 115.9 → 1.96 s (−98.3 %), L5 np1 59.9 →
  5.31 s (−91.1 %), L5 np4 39.4 → 0.95 s (−97.6 %). Per evaluation it is
  0.27–0.89 ms at np4 against 17–49 ms, and grows slowly along the trajectory
  with `n_unique_ops`. Step 1 holds the cold fill's full upload (1.5–5.2 ms).
- **`ilist_s5_device_upload` did not grow.** Summed, off → on: L4 np1 1.40 →
  1.21 s, L4 np4 0.82 → 0.76, L5 np1 1.53 → 1.21, L5 np4 0.45 → 0.36, SERIAL
  np1 1.36 → 1.35, np4 0.72 → 0.76. It is 0.0–0.5 % of the step in every arm.
  Stage 5's uploads were not absorbing deferred work from stage 4.
- **Accuracy: bit-identical.** `[acc]` is identical, as printed, to O1's
  knob-on value at **every** state of **every** run, in **both** arms: 25
  states × 2 HIP runs at L4, 13 × 2 at L5, 21 × 2 SERIAL. Per-level maxima
  are unchanged: L4 **1.4025e-3** (step 800), SERIAL's 500 steps 1.1338e-3
  (step 1), L5 **1.2115e-3** (step 75). No state moved, so V1 is not
  triggered by O8.
- **Failure direction (off against O1's on).**
  - **`[acc]`:** bit-identical at every state.
  - **Step wall, run level:** L4 np1 +1.3 %, np4 −1.8 %; L5 np1 −0.5 %,
    np4 +1.3 %. L5 is within T3's 1.7 %. L4 is outside T3's 0.6 % in both
    directions, as O1's own control was (−3.5 % at L4 np4), on different
    nodes from O1's (1016 against 1026, 1042 against 1019).
  - **Step wall, per state after step 1:** L4 −5.6 to +4.0 % (np1) and −3.3
    to +0.6 % (np4); L5 −4.1 to +1.6 % and −1.4 to +3.5 %. All within T3's
    9 % and 14 %.
  - **Step 1 off against O1:** +0.1 % (L4 np1), −1.2 % (L5 np1), −29.4 % (L4
    np4), −15.1 % (L5 np4). The np4 values are outside the per-state spread,
    like O1's own step-1 outliers.
  - **`s4 copy`, off against O1:** within ±3 % per run on HIP (np1 202.1
    against 207.7 s). The gain therefore vanishes with the knob off, and it
    is quoted only from the same-job pairs.
  - **SERIAL, cross-node:** np1 +1.1 % run level (1011 against 1015; per
    state −20 to +37 %), np4 −5.2 % (1014 against 1012).
- **Post-O8 shares** (medians of `3 × phase / step_wall` over each knob-on
  run's `[cost]` rows, HIP; off arm in brackets):

  | target | L4 np1 | L4 np4 | L5 np1 | L5 np4 |
  | --- | --- | --- | --- | --- |
  | `ilist_s4_op_table_copy` (O8) | 2.0 (41.6) | 0.9 (31.0) | 2.2 (20.0) | 0.7 (21.6) |
  | `ff_maintain` (O5) | 38.0 (20.7) | 39.0 (25.1) | 44.4 (35.1) | 46.7 (35.7) |
  | `comm_plan_build` (in O5) | 20.8 (11.6) | 16.4 (10.4) | 34.3 (26.5) | 30.0 (21.3) |
  | `ilist_s3_classify_pairs` (O9) | 28.0 (18.6) | 9.1 (6.7) | 27.4 (21.5) | 18.5 (13.8) |

  The off-arm shares reproduce O1's knob-on shares, computed the same way
  from O1's logs, within 2.1 points (copy 43.4 / 30.7 / 20.8 / 22.2,
  `ff_maintain` 18.6 / 25.0 / 34.8 / 34.9). The table in "Decision: O2 and O4
  not taken; O8 before O5" differs from both by up to 2.6 points, so its
  reduction differs in detail; compare like with like.

**Per-state numbers.** `on vs off` is within one job (two jobs for SERIAL
np4); `off vs O1` is the failure direction. `[acc]` is the knob-on value.
`=` means off, on and O1 agree to every printed digit.

**L4_HIP_np1** — summed step wall O1 484.3 s, off 490.8 s, on 250.5 s (on vs off -49.0 %; off vs O1 +1.3 %); summed s4 copy O1 207.7, off 202.1, on 5.15 s; summed s5 upload O1 1.25, off 1.40, on 1.21 s.

| step | O1 s/step | off s/step | on s/step | on vs off | off vs O1 | s4 copy/eval O1 → off → on (ms) | s5 upload/eval off → on (ms) | `[acc]` (on) | vs O1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.438 | 0.438 | 0.331 | -24.3 % | +0.1 % | 29.48 → 28.30 → 2.251 | 0.61 → 0.40 | 1.1338e-03 | = |
| 50 | 0.243 | 0.251 | 0.154 | -38.8 % | +3.4 % | 29.17 → 28.78 → 0.614 | 0.37 → 0.32 | 1.1144e-03 | = |
| 100 | 0.263 | 0.270 | 0.167 | -38.0 % | +2.4 % | 29.49 → 29.15 → 0.663 | 0.41 → 0.33 | 1.0380e-03 | = |
| 150 | 0.269 | 0.272 | 0.176 | -35.6 % | +1.3 % | 29.56 → 29.15 → 0.645 | 0.38 → 0.33 | 1.0114e-03 | = |
| 200 | 0.268 | 0.269 | 0.171 | -36.6 % | +0.4 % | 29.62 → 28.92 → 0.655 | 0.37 → 0.34 | 8.7885e-04 | = |
| 250 | 0.246 | 0.252 | 0.156 | -38.2 % | +2.4 % | 29.03 → 28.32 → 0.591 | 0.34 → 0.32 | 8.1017e-04 | = |
| 300 | 0.242 | 0.252 | 0.151 | -39.9 % | +4.0 % | 28.92 → 28.37 → 0.532 | 0.34 → 0.30 | 8.5650e-04 | = |
| 350 | 0.252 | 0.260 | 0.160 | -38.3 % | +3.2 % | 28.29 → 28.09 → 0.591 | 0.36 → 0.31 | 9.4444e-04 | = |
| 400 | 0.267 | 0.276 | 0.163 | -41.0 % | +3.4 % | 32.97 → 32.74 → 0.694 | 0.32 → 0.28 | 1.0679e-03 | = |
| 450 | 0.289 | 0.297 | 0.163 | -45.0 % | +2.8 % | 37.71 → 38.01 → 0.710 | 0.33 → 0.29 | 4.5554e-04 | = |
| 500 | 0.320 | 0.327 | 0.174 | -46.8 % | +2.0 % | 44.87 → 44.26 → 0.766 | 0.34 → 0.28 | 1.1160e-03 | = |
| 550 | 0.385 | 0.393 | 0.194 | -50.7 % | +2.1 % | 57.10 → 56.14 → 1.072 | 0.35 → 0.30 | 1.1877e-03 | = |
| 600 | 0.436 | 0.431 | 0.218 | -49.3 % | -1.3 % | 63.01 → 59.74 → 1.338 | 0.38 → 0.33 | 8.1949e-04 | = |
| 650 | 0.487 | 0.472 | 0.238 | -49.7 % | -2.9 % | 70.42 → 65.46 → 1.677 | 0.39 → 0.35 | 6.6914e-04 | = |
| 700 | 0.502 | 0.474 | 0.232 | -51.1 % | -5.6 % | 74.47 → 67.98 → 1.876 | 0.42 → 0.37 | 6.2743e-04 | = |
| 750 | 0.520 | 0.492 | 0.237 | -51.7 % | -5.5 % | 79.06 → 71.38 → 1.928 | 0.40 → 0.36 | 7.5714e-04 | = |
| 800 | 0.481 | 0.479 | 0.227 | -52.7 % | -0.4 % | 73.85 → 71.07 → 1.727 | 0.38 → 0.36 | 1.4025e-03 | = |
| 850 | 0.517 | 0.533 | 0.245 | -54.1 % | +3.3 % | 80.58 → 79.51 → 2.097 | 0.42 → 0.35 | 7.7219e-04 | = |
| 900 | 0.501 | 0.516 | 0.237 | -54.1 % | +2.9 % | 78.84 → 77.42 → 2.104 | 0.43 → 0.36 | 8.9084e-04 | = |
| 950 | 0.517 | 0.537 | 0.255 | -52.5 % | +3.9 % | 78.48 → 77.31 → 2.105 | 0.43 → 0.37 | 9.3676e-04 | = |
| 1000 | 0.504 | 0.520 | 0.245 | -52.8 % | +3.3 % | 76.89 → 76.22 → 2.022 | 0.44 → 0.35 | 8.6207e-04 | = |
| 1050 | 0.515 | 0.533 | 0.255 | -52.1 % | +3.5 % | 78.19 → 77.68 → 2.092 | 0.43 → 0.35 | 7.4657e-04 | = |
| 1100 | 0.571 | 0.589 | 0.277 | -52.9 % | +3.1 % | 87.16 → 86.20 → 2.599 | 0.47 → 0.38 | 1.1242e-03 | = |
| 1150 | 0.550 | 0.566 | 0.259 | -54.2 % | +2.8 % | 84.55 → 83.85 → 2.649 | 0.40 → 0.37 | 1.0894e-03 | = |
| 1200 | 0.537 | 0.553 | 0.254 | -54.0 % | +2.9 % | 82.59 → 81.83 → 2.553 | 0.40 → 0.37 | 9.6332e-04 | = |

**L4_HIP_np4** — summed step wall O1 372.5 s, off 366.0 s, on 226.9 s (on vs off -38.0 %; off vs O1 -1.8 %); summed s4 copy O1 116.2, off 115.9, on 1.96 s; summed s5 upload O1 0.87, off 0.82, on 0.76 s.

| step | O1 s/step | off s/step | on s/step | on vs off | off vs O1 | s4 copy/eval O1 → off → on (ms) | s5 upload/eval off → on (ms) | `[acc]` (on) | vs O1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.636 | 0.449 | 0.387 | -13.8 % | -29.4 % | 20.07 → 20.06 → 1.488 | 0.29 → 0.24 | 1.1338e-03 | = |
| 50 | 0.208 | 0.209 | 0.142 | -31.8 % | +0.6 % | 18.75 → 19.28 → 0.274 | 0.23 → 0.22 | 1.1144e-03 | = |
| 100 | 0.216 | 0.216 | 0.147 | -32.1 % | -0.1 % | 18.84 → 19.21 → 0.272 | 0.23 → 0.21 | 1.0380e-03 | = |
| 150 | 0.213 | 0.213 | 0.147 | -31.0 % | +0.1 % | 18.68 → 18.98 → 0.257 | 0.23 → 0.22 | 1.0114e-03 | = |
| 200 | 0.221 | 0.218 | 0.154 | -29.1 % | -1.4 % | 18.15 → 18.42 → 0.288 | 0.23 → 0.22 | 8.7885e-04 | = |
| 250 | 0.217 | 0.212 | 0.147 | -30.3 % | -2.3 % | 17.30 → 17.47 → 0.278 | 0.23 → 0.22 | 8.1017e-04 | = |
| 300 | 0.214 | 0.212 | 0.149 | -29.9 % | -0.9 % | 17.52 → 17.56 → 0.278 | 0.22 → 0.21 | 8.5650e-04 | = |
| 350 | 0.234 | 0.232 | 0.165 | -28.8 % | -0.9 % | 18.40 → 18.49 → 0.289 | 0.22 → 0.21 | 9.4444e-04 | = |
| 400 | 0.260 | 0.255 | 0.178 | -30.5 % | -1.7 % | 20.55 → 20.68 → 0.337 | 0.21 → 0.20 | 1.0679e-03 | = |
| 450 | 0.257 | 0.249 | 0.168 | -32.6 % | -3.0 % | 22.43 → 22.39 → 0.392 | 0.21 → 0.20 | 4.5554e-04 | = |
| 500 | 0.272 | 0.266 | 0.174 | -34.7 % | -2.4 % | 25.45 → 25.31 → 0.411 | 0.21 → 0.20 | 1.1160e-03 | = |
| 550 | 0.306 | 0.299 | 0.185 | -38.0 % | -2.3 % | 29.72 → 29.42 → 0.457 | 0.21 → 0.20 | 1.1877e-03 | = |
| 600 | 0.318 | 0.312 | 0.197 | -36.6 % | -2.0 % | 32.56 → 32.20 → 0.540 | 0.22 → 0.21 | 8.1949e-04 | = |
| 650 | 0.344 | 0.337 | 0.207 | -38.6 % | -2.3 % | 37.56 → 37.29 → 0.631 | 0.23 → 0.21 | 6.6914e-04 | = |
| 700 | 0.349 | 0.340 | 0.204 | -40.0 % | -2.8 % | 38.42 → 38.16 → 0.644 | 0.23 → 0.21 | 6.2743e-04 | = |
| 750 | 0.354 | 0.342 | 0.203 | -40.6 % | -3.3 % | 40.19 → 39.72 → 0.688 | 0.23 → 0.21 | 7.5714e-04 | = |
| 800 | 0.351 | 0.343 | 0.203 | -40.8 % | -2.4 % | 39.90 → 39.55 → 0.691 | 0.23 → 0.21 | 1.4025e-03 | = |
| 850 | 0.389 | 0.378 | 0.211 | -44.2 % | -2.9 % | 46.01 → 45.52 → 0.762 | 0.23 → 0.21 | 7.7219e-04 | = |
| 900 | 0.379 | 0.371 | 0.206 | -44.3 % | -2.3 % | 46.24 → 45.97 → 0.757 | 0.23 → 0.21 | 8.9084e-04 | = |
| 950 | 0.395 | 0.389 | 0.222 | -42.9 % | -1.7 % | 45.94 → 45.72 → 0.767 | 0.23 → 0.21 | 9.3676e-04 | = |
| 1000 | 0.369 | 0.364 | 0.214 | -41.1 % | -1.4 % | 41.35 → 41.12 → 0.709 | 0.23 → 0.21 | 8.6207e-04 | = |
| 1050 | 0.375 | 0.371 | 0.222 | -40.2 % | -1.1 % | 42.65 → 42.53 → 0.785 | 0.23 → 0.21 | 7.4657e-04 | = |
| 1100 | 0.408 | 0.406 | 0.233 | -42.5 % | -0.6 % | 48.14 → 48.04 → 0.868 | 0.24 → 0.22 | 1.1242e-03 | = |
| 1150 | 0.398 | 0.393 | 0.227 | -42.3 % | -1.2 % | 45.03 → 44.92 → 0.847 | 0.23 → 0.21 | 1.0894e-03 | = |
| 1200 | 0.394 | 0.390 | 0.228 | -41.6 % | -1.0 % | 44.99 → 44.80 → 0.823 | 0.24 → 0.21 | 9.6332e-04 | = |

**L5_HIP_np1** — summed step wall O1 293.5 s, off 292.0 s, on 227.3 s (on vs off -22.2 %; off vs O1 -0.5 %); summed s4 copy O1 61.9, off 59.9, on 5.31 s; summed s5 upload O1 1.61, off 1.53, on 1.21 s.

| step | O1 s/step | off s/step | on s/step | on vs off | off vs O1 | s4 copy/eval O1 → off → on (ms) | s5 upload/eval off → on (ms) | `[acc]` (on) | vs O1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.226 | 1.211 | 1.509 | +24.7 % | -1.2 % | 62.38 → 60.53 → 11.166 | 1.54 → 1.94 | 9.9253e-04 | = |
| 25 | 0.770 | 0.773 | 0.580 | -24.9 % | +0.4 % | 61.74 → 60.19 → 3.659 | 1.48 → 1.22 | 1.1482e-03 | = |
| 50 | 0.922 | 0.937 | 0.720 | -23.1 % | +1.6 % | 63.93 → 62.40 → 4.765 | 1.66 → 1.30 | 1.0225e-03 | = |
| 75 | 0.980 | 0.974 | 0.770 | -21.0 % | -0.6 % | 65.00 → 62.83 → 5.260 | 1.79 → 1.54 | 1.2115e-03 | = |
| 100 | 0.998 | 1.002 | 0.798 | -20.3 % | +0.3 % | 65.41 → 63.18 → 5.673 | 1.89 → 1.53 | 1.2073e-03 | = |
| 125 | 0.998 | 1.008 | 0.785 | -22.1 % | +1.0 % | 65.66 → 63.16 → 5.676 | 1.94 → 1.39 | 1.0647e-03 | = |
| 150 | 1.043 | 1.001 | 0.818 | -18.3 % | -4.1 % | 65.89 → 61.42 → 5.741 | 1.85 → 1.49 | 1.1266e-03 | = |
| 175 | 1.028 | 1.007 | 0.812 | -19.3 % | -2.0 % | 67.25 → 63.16 → 5.737 | 1.92 → 1.45 | 1.1143e-03 | = |
| 200 | 1.029 | 1.027 | 0.794 | -22.7 % | -0.2 % | 71.31 → 69.53 → 6.327 | 1.78 → 1.39 | 1.0901e-03 | = |
| 225 | 1.046 | 1.015 | 0.793 | -21.8 % | -3.0 % | 73.92 → 70.12 → 6.337 | 1.60 → 1.39 | 9.8452e-04 | = |
| 250 | 1.002 | 1.002 | 0.759 | -24.3 % | +0.1 % | 74.81 → 73.69 → 7.599 | 1.61 → 1.30 | 9.9999e-04 | = |
| 275 | 0.965 | 0.976 | 0.726 | -25.6 % | +1.2 % | 75.14 → 74.35 → 7.214 | 1.57 → 1.05 | 9.9609e-04 | = |
| 300 | 0.942 | 0.941 | 0.698 | -25.8 % | -0.1 % | 75.18 → 74.35 → 6.564 | 1.35 → 1.02 | 9.0339e-04 | = |

**L5_HIP_np4** — summed step wall O1 179.1 s, off 181.4 s, on 126.1 s (on vs off -30.5 %; off vs O1 +1.3 %); summed s4 copy O1 40.4, off 39.4, on 0.95 s; summed s5 upload O1 0.47, off 0.45, on 0.36 s.

| step | O1 s/step | off s/step | on s/step | on vs off | off vs O1 | s4 copy/eval O1 → off → on (ms) | s5 upload/eval off → on (ms) | `[acc]` (on) | vs O1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.156 | 0.981 | 1.272 | +29.7 % | -15.1 % | 45.52 → 42.69 → 5.179 | 0.63 → 0.54 | 9.9253e-04 | = |
| 25 | 0.448 | 0.452 | 0.292 | -35.5 % | +0.8 % | 41.84 → 40.68 → 0.873 | 0.47 → 0.40 | 1.1482e-03 | = |
| 50 | 0.527 | 0.529 | 0.367 | -30.6 % | +0.4 % | 41.84 → 40.72 → 0.883 | 0.50 → 0.42 | 1.0225e-03 | = |
| 75 | 0.560 | 0.553 | 0.392 | -29.0 % | -1.4 % | 42.37 → 41.12 → 0.854 | 0.51 → 0.41 | 1.2115e-03 | = |
| 100 | 0.580 | 0.586 | 0.413 | -29.5 % | +1.0 % | 42.34 → 41.32 → 0.876 | 0.53 → 0.43 | 1.2073e-03 | = |
| 125 | 0.587 | 0.603 | 0.428 | -29.0 % | +2.8 % | 42.15 → 41.04 → 0.890 | 0.51 → 0.41 | 1.0647e-03 | = |
| 150 | 0.610 | 0.621 | 0.442 | -28.9 % | +1.9 % | 42.31 → 41.60 → 0.903 | 0.51 → 0.43 | 1.1266e-03 | = |
| 175 | 0.617 | 0.632 | 0.446 | -29.5 % | +2.5 % | 42.83 → 41.97 → 1.007 | 0.51 → 0.41 | 1.1143e-03 | = |
| 200 | 0.631 | 0.648 | 0.446 | -31.1 % | +2.6 % | 46.31 → 45.04 → 1.004 | 0.50 → 0.39 | 1.0901e-03 | = |
| 225 | 0.657 | 0.654 | 0.449 | -31.4 % | -0.4 % | 48.65 → 47.01 → 1.113 | 0.53 → 0.41 | 9.8452e-04 | = |
| 250 | 0.652 | 0.666 | 0.451 | -32.2 % | +2.1 % | 50.31 → 48.75 → 1.381 | 0.49 → 0.38 | 9.9999e-04 | = |
| 275 | 0.636 | 0.659 | 0.443 | -32.7 % | +3.5 % | 49.51 → 48.62 → 1.390 | 0.46 → 0.35 | 9.9609e-04 | = |
| 300 | 0.633 | 0.635 | 0.436 | -31.3 % | +0.2 % | 48.49 → 47.13 → 1.319 | 0.45 → 0.35 | 9.0339e-04 | = |

**L4_SERIAL_np1** — summed step wall O1 806.4 s, off 815.0 s, on 775.3 s (on vs off -4.9 %; off vs O1 +1.1 %); summed s4 copy O1 28.3, off 32.4, on 35.91 s; summed s5 upload O1 1.41, off 1.36, on 1.35 s.

| step | O1 s/step | off s/step | on s/step | on vs off | off vs O1 | s4 copy/eval O1 → off → on (ms) | s5 upload/eval off → on (ms) | `[acc]` (on) | vs O1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.726 | 2.018 | 1.517 | -24.8 % | +16.9 % | 19.59 → 20.31 → 21.682 | 1.13 → 1.07 | 1.1338e-03 | = |
| 25 | 1.650 | 1.884 | 1.826 | -3.1 % | +14.2 % | 14.24 → 14.08 → 14.801 | 0.87 → 0.90 | 1.1244e-03 | = |
| 50 | 1.492 | 1.689 | 1.876 | +11.1 % | +13.2 % | 14.07 → 13.86 → 14.636 | 0.88 → 0.90 | 1.1144e-03 | = |
| 75 | 1.554 | 1.501 | 1.542 | +2.7 % | -3.4 % | 14.39 → 14.18 → 14.849 | 0.92 → 0.94 | 1.0797e-03 | = |
| 100 | 1.553 | 1.607 | 1.689 | +5.1 % | +3.5 % | 19.08 → 14.46 → 15.463 | 1.00 → 0.97 | 1.0380e-03 | = |
| 125 | 1.640 | 1.736 | 1.719 | -1.0 % | +5.8 % | 21.74 → 14.57 → 22.763 | 1.01 → 0.96 | 1.0660e-03 | = |
| 150 | 1.439 | 1.718 | 1.437 | -16.4 % | +19.4 % | 18.60 → 14.33 → 15.566 | 0.94 → 0.95 | 1.0114e-03 | = |
| 175 | 1.444 | 1.971 | 1.467 | -25.6 % | +36.6 % | 18.60 → 14.60 → 19.659 | 0.98 → 0.94 | 9.5737e-04 | = |
| 200 | 1.602 | 1.822 | 1.525 | -16.3 % | +13.7 % | 16.32 → 14.48 → 15.293 | 0.95 → 0.91 | 8.7885e-04 | = |
| 225 | 1.468 | 1.605 | 1.352 | -15.8 % | +9.4 % | 14.72 → 14.72 → 15.257 | 0.93 → 0.90 | 8.6536e-04 | = |
| 250 | 1.456 | 1.472 | 1.539 | +4.5 % | +1.1 % | 14.56 → 14.37 → 14.921 | 0.83 → 0.88 | 8.1017e-04 | = |
| 275 | 1.617 | 1.465 | 1.416 | -3.3 % | -9.4 % | 14.71 → 14.43 → 14.967 | 0.84 → 0.87 | 8.3881e-04 | = |
| 300 | 1.579 | 1.476 | 1.588 | +7.6 % | -6.5 % | 15.30 → 14.88 → 15.381 | 0.89 → 0.90 | 8.5650e-04 | = |
| 325 | 1.838 | 1.637 | 1.385 | -15.4 % | -10.9 % | 17.16 → 16.86 → 25.867 | 0.92 → 0.89 | 9.3266e-04 | = |
| 350 | 1.843 | 1.477 | 1.395 | -5.5 % | -19.9 % | 19.18 → 18.99 → 28.301 | 0.91 → 0.91 | 9.4444e-04 | = |
| 375 | 1.843 | 1.468 | 1.426 | -2.8 % | -20.3 % | 21.92 → 30.33 → 31.925 | 0.87 → 0.88 | 1.0166e-03 | = |
| 400 | 1.799 | 1.584 | 1.436 | -9.4 % | -11.9 % | 21.11 → 34.02 → 35.625 | 0.87 → 0.89 | 1.0679e-03 | = |
| 425 | 1.836 | 1.656 | 1.509 | -8.9 % | -9.8 % | 22.79 → 36.87 → 38.166 | 0.87 → 0.88 | 1.0547e-03 | = |
| 450 | 1.586 | 1.743 | 1.429 | -18.0 % | +9.9 % | 25.18 → 36.50 → 37.629 | 0.88 → 0.85 | 4.5554e-04 | = |
| 475 | 1.553 | 1.565 | 1.740 | +11.2 % | +0.7 % | 25.53 → 41.14 → 42.210 | 0.88 → 0.87 | 3.6193e-04 | = |
| 500 | 1.462 | 1.519 | 1.728 | +13.8 % | +3.9 % | 27.29 → 44.39 → 45.213 | 0.88 → 0.86 | 1.1160e-03 | = |

**L4_SERIAL_np4** — summed step wall O1 1736.5 s, off 1646.8 s, on 1772.4 s (on vs off +7.6 %; off vs O1 -5.2 %); summed s4 copy O1 15.7, off 16.7, on 16.80 s; summed s5 upload O1 0.74, off 0.72, on 0.76 s.

| step | O1 s/step | off s/step | on s/step | on vs off | off vs O1 | s4 copy/eval O1 → off → on (ms) | s5 upload/eval off → on (ms) | `[acc]` (on) | vs O1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.754 | 2.392 | 2.703 | +13.0 % | -13.1 % | 14.24 → 15.88 → 14.870 | 0.50 → 0.60 | 1.1338e-03 | = |
| 25 | 3.526 | 3.075 | 3.625 | +17.9 % | -12.8 % | 8.85 → 9.54 → 9.835 | 0.48 → 0.48 | 1.1244e-03 | = |
| 50 | 3.536 | 3.384 | 3.543 | +4.7 % | -4.3 % | 8.88 → 9.34 → 9.894 | 0.48 → 0.49 | 1.1144e-03 | = |
| 75 | 3.560 | 3.386 | 3.481 | +2.8 % | -4.9 % | 9.11 → 9.55 → 10.091 | 0.48 → 0.49 | 1.0797e-03 | = |
| 100 | 3.587 | 3.498 | 3.410 | -2.5 % | -2.5 % | 9.14 → 9.69 → 10.259 | 0.49 → 0.50 | 1.0380e-03 | = |
| 125 | 3.598 | 3.377 | 3.453 | +2.3 % | -6.1 % | 9.24 → 9.83 → 10.246 | 0.49 → 0.52 | 1.0660e-03 | = |
| 150 | 3.379 | 3.094 | 3.584 | +15.9 % | -8.4 % | 9.16 → 9.85 → 10.264 | 0.48 → 0.50 | 1.0114e-03 | = |
| 175 | 3.304 | 3.309 | 3.616 | +9.3 % | +0.2 % | 9.20 → 9.75 → 10.138 | 0.49 → 0.51 | 9.5737e-04 | = |
| 200 | 3.618 | 3.230 | 3.549 | +9.9 % | -10.7 % | 9.07 → 9.77 → 10.040 | 0.49 → 0.50 | 8.7885e-04 | = |
| 225 | 3.350 | 3.245 | 3.404 | +4.9 % | -3.1 % | 9.02 → 9.83 → 9.988 | 0.47 → 0.50 | 8.6536e-04 | = |
| 250 | 3.157 | 3.038 | 3.526 | +16.0 % | -3.8 % | 8.87 → 9.69 → 9.817 | 0.47 → 0.50 | 8.1017e-04 | = |
| 275 | 3.189 | 3.092 | 3.519 | +13.8 % | -3.0 % | 9.04 → 9.78 → 9.917 | 0.47 → 0.50 | 8.3881e-04 | = |
| 300 | 3.390 | 3.147 | 3.480 | +10.6 % | -7.1 % | 9.40 → 10.13 → 10.292 | 0.47 → 0.50 | 8.5650e-04 | = |
| 325 | 3.476 | 3.402 | 3.576 | +5.1 % | -2.1 % | 9.85 → 10.70 → 10.732 | 0.47 → 0.52 | 9.3266e-04 | = |
| 350 | 3.498 | 3.271 | 3.625 | +10.8 % | -6.5 % | 10.00 → 10.90 → 10.709 | 0.48 → 0.52 | 9.4444e-04 | = |
| 375 | 3.468 | 3.514 | 3.487 | -0.8 % | +1.3 % | 11.11 → 11.96 → 11.793 | 0.47 → 0.53 | 1.0166e-03 | = |
| 400 | 3.533 | 3.620 | 3.543 | -2.1 % | +2.5 % | 12.61 → 13.08 → 12.658 | 0.48 → 0.51 | 1.0679e-03 | = |
| 425 | 3.524 | 3.357 | 3.583 | +6.7 % | -4.8 % | 13.56 → 13.84 → 13.564 | 0.47 → 0.54 | 1.0547e-03 | = |
| 450 | 3.540 | 3.330 | 3.538 | +6.2 % | -5.9 % | 13.03 → 13.61 → 13.221 | 0.47 → 0.52 | 4.5554e-04 | = |
| 475 | 3.618 | 3.271 | 3.697 | +13.0 % | -9.6 % | 14.85 → 15.52 → 14.963 | 0.47 → 0.51 | 3.6193e-04 | = |
| 500 | 3.641 | 3.260 | 3.694 | +13.3 % | -10.5 % | 15.45 → 16.21 → 15.405 | 0.47 → 0.51 | 1.1160e-03 | = |

**Affects:**
- **O5** — next, and now the largest target by far. `ff_maintain` is 38–47 %
  of the HIP step after O8 (21–36 % before), and `comm_plan_build` alone is
  16–34 %. Its stated shares (T3, and the post-O1 table) are superseded by
  the post-O8 table above.
- **O9** — `ilist_s3_classify_pairs` rose to 28 % at L4 and L5 np1, and to
  9–19 % at np4, from 7–22 %. At np1 it is now level with `comm_plan_build`.
- **O6** — its trigger is a share of the step, and every adapter share rose
  by the step's 22–49 % fall. Recompute its trigger from O8's knob-on rows
  (these logs), not T3's.
- **O10** — the downward sweep outside the interaction list is unchanged in
  seconds and larger as a share. Recompute from these logs too.
- **O7** — SERIAL is unchanged at step level. The O8 gather is 3–5 % slower
  than the host loop in `ilist_s4_op_table_copy` at SERIAL np1 (about 0.45 %
  of step), and a column-wise host functor would recover it. Under 1 % of
  any SERIAL step, so O7's target (the distributors, 67–92 %) is unchanged.
- **V1** — not triggered by O8: `[acc]` is bit-identical to O1 at every SMS
  state. V1 stays deferred to the end of Phase O. `device_op_table_assembly`
  is on by default in `FmmParams`, so the milestone tier will exercise it.

## O5

**Provenance, pinned.**
- **Code.** Canopy `7b4c2e4` "CommunicationPlan: indexed build, and
  auto_maintain timers (O5)" plus `c9ff5dc` "CommunicationPlan: de-duplicate
  indexed-build sends/receives at emission (O5)" (v2, below). Every job ran
  HEAD `c9ff5dc` with **0 porcelain lines**. Beatnik `c22d346`
  "canopy_profiling O5: indexed_comm_plan from Beatnik, maintenance probe
  keys"; the SMS jobs logged HEAD `70ed7ad`, whose two commits after
  `c22d346` touch `BRSolverDirect` and rising-bubble scripts, not the FMM
  path or the probe (dirty 11 files, none compiled: `.claude/settings.json`
  and ten untracked notes, install logs and scripts).
- **Toolchain.** As O8: `canopy@develop +profiling profiling_level=2`,
  cce@20.0.0, dev env `~/spack_envs/tuolumne_beatnik`, `profile.local.sh`
  (spack mode). Canopy standalone: `build-profiling/` under
  `tuolumne_trilinos`; seven stems relinked from the v2 source in about 8 min
  on the login node. `TreePartitioner` was not rebuilt: it does not include
  `Canopy_CommunicationPlan.hpp`, the only file v2 changed, so its v1 binary
  is current.
- **Installs: two, a departure from the one-install rule** (below). The
  first, 15:20:26–15:31:38 (11 min 12 s, rc 0), built v1 and was
  superseded before any SMS job ran on it. The second,
  10:25:16–10:35:49 (**10 min 33 s**, rc 0; Beatnik 9 min 55 s, Canopy
  re-staged in 17 s), built v2. Every `.cpp` under `src tests examples` was
  touched first and `HIPCC_*_FLAGS_APPEND` unset (`systems/tuolumne/claude.md`
  §3). The installed `Canopy_CommunicationPlan.hpp` carries `_m2l_recv_mark`
  and the installed `Beatnik_Params.hpp` carries `indexed_comm_plan`. The two
  `pbatch` jobs running during the install (`rb_l6_no_amr`, `rb_l3_amr_D5`)
  were on the production env, so the dev reinstall could not touch them.
- **Configuration.** As O8: CartesianTaylor order 3, θ 0.3, `ncrit 8`,
  `m2l_op_count_cap 65536`, `canopy_report 0`. Both arms pass
  `quantize_root_half_width=1,device_op_table_assembly=1` and
  `indexed_comm_plan=0|1` explicitly. Binding is
  `canopy_profiling_baseline.flux`'s `launch()`, unmodified, with a
  `BEATNIK_CPS_SWEEP` override per job.

All jobs `pdebug`, rc 0, no `SKIPPED` or `FAIL`, every `[cpb] total wall`
present. The reducer's count check (`fmm_profile_reduce.py --format probe
--states`) passed every `[cost]` row with 0 excluded.

| job | name | node | rows (label level steps every) | launch walls | queue wait | job wall |
| --- | --- | --- | --- | --- | --- | --- |
| `f3eHuZoQbRcs` | `canopy-cprof-o5` | 1031 | Canopy stems + two mutants | — | 1 s | 6.8 min |
| `f3eJ14annaAT` | `beatnik_o5_hip_np1` | 1031 | `smsl5c0`, `smsl5c1` 5 300 25; `smsl4c1`, `smsl4c0` 4 1200 50 | 239 + 214 + 255 + 267 s | 0 s | 16.6 min |
| `f3eJ14ijrioh` | `beatnik_o5_hip_np4` | 1016 | same rows at np4 | 138 + 110 + 224 + 228 s | 0 s | 12.2 min |
| `f3eJ14rqpo91` | `beatnik_o5_serial_np1` | 1043 | `smsl4c1`, `smsl4c0` 4 500 25 | 797 + 863 s | 1 s | 28.2 min |
| `f3eJ14zvJtBy` | `beatnik_o5_serial_np4_c1` | 1025 | `smsl4c1` 4 500 25 | 1885 s | 0 s | 32.0 min |
| `f3eJ158h17ro` | `beatnik_o5_serial_np4_c0` | 1013 | `smsl4c0` 4 500 25 | 1846 s | 1 s | 31.3 min |

`c1` is the knob on (the indexed build), `c0` off (the hash-driven build).
In each HIP job each arm goes first once, at L5 `c0` and at L4 `c1`, against
O8's launch-order step-1 effect. O8 bases, all knob-on (`a1`): `f3dvNa7ovPnF`
(HIP np1, node 1016), `f3dvNaGqG2Fy` (HIP np4, 1042), `f3dvNaQDiShd` (SERIAL
np1, 1011), `f3dvNaYRcUAK` (SERIAL np4, 1015). The SMS jobs were submitted
together at 10:36:12, after the install; the Canopy job went out at 10:24,
during it. It uses the trilinos env and `build-profiling/`, so it could not
collide with the install. pdebug had room: no job waited more than 1 s.

**Decisions, made before this session and recorded here.**
- **The change is a cheaper Rebalance path, not a policy change.** Canopy's
  `CommunicationPlan::build` gains an **indexed build** that produces the
  identical plan:
  - the DTT, the vertical plans and the subtree relevance read children,
    parent and owner from per-cell index arrays instead of a hash lookup at
    every step;
  - the DTT appends emissions to flat buffers, grouped by target with a
    counting sort, instead of an `interaction_lists[t]` map lookup per
    emission;
  - sends, receives and ghosts enter their buffers once, through
    first-emission marks, and are then sorted (v2); the hash-driven build
    inserts every repeat into a `std::set`.

  Off is the hash-driven build, unchanged. The per-target list sort is
  factored into `sort_interaction_lists()`, shared by both builds.
- **No `MaintenanceAction` policy change**, though step 2 allowed one:
  - any key change invalidates the comm plan, which is keyed by cells, so no
    policy can skip the plan rebuild without keeping a stale tree;
  - keeping the old cell set while particles move (a lazy tree) changes the
    tree, and so `[acc]`. That risks the exact per-level accuracy guard and
    needs L6 rows;
  - the one thing a policy alone could skip is repartition, 1–5 % of the
    step, which is out of scope.

  The indexed build leaves the plan, and therefore `[acc]`, bit-identical. It
  does not change which action is chosen, so the milestone tier exercises the
  same maintenance paths as before.
- **The knob,** as O8's: Canopy `FmmConfig::indexed_comm_plan`, default
  **on**, reaching the plan through `set_indexed_build()` in the `Solver`
  constructor; Beatnik `FmmParams::indexed_comm_plan`, default on, mapped in
  `buildConfig`; probe key `indexed_comm_plan=<0|1>`, echoed in `[fmmcost]
  header`; README "FMM tunables" row and the Canopy README `FmmConfig` row.
- **Timers** (`Canopy_Profiling.hpp`, all level-1 `CANOPY_SCOPED_TIMER`): in
  `auto_maintain`, `maint_rebuild_check` (fence + `needs_rebuild`),
  `maint_key_snapshot`, `maint_compare_build`, `maint_key_diff`, and the
  existing `redistribute` key around the Migrate path's `redistribute` call;
  `maint_sweep_setup` around the upward, downward and P2P setups in both
  `_finish_topology_{change,stable}`. The probe's `kCanopyKeys` gained these
  and the five missing `commplan_*` sub-stage keys. `fmm_profile_reduce.py
  --states` subtracts them (and `redistribute`) from `ff_maintain` as timed;
  missing keys count as 0, so older logs reduce unchanged, and `--self-test`
  passes.
- **Expected `[acc]`: bit-identical to O8 at every state.** The M2L consumer
  re-sorts targets by (depth, target index); the P2P consumer iterates
  `neighbor_lists` in map order, but each target writes only its own leaf.
- **No level-6 rows.** The tree is unchanged.
- **The milestone tier is not run** (V1 deferred), and `kTauA` is untouched.

**The v1 → v2 finding, and the two-install departure.** Canopy job
`f3dwbTPkMc9u` (node 1012) ran the stems on v1 (`7b4c2e4`): all
PASS at SERIAL np 1–6 and HIP np 1–4, the new cases OK on every rank, and
both mutants as expected. But the v1 receive mutant, which left the M2L
receive buffer neither sorted nor de-duplicated, exposed how much v1
buffered: **452 276 receive emissions for 1 660 unique** on one rank (np 2,
the 4000-particle `ncrit 8` fixture). v1 appended every repeat and
sort-uniqued afterwards, so its finalizer sort was as large as the legacy
DTT's set inserts, which would have erased the multi-rank gain the task
targets. v2 (`c9ff5dc`) de-duplicates at emission with four marks:
`_m2l_recv_mark` and `_p2p_ghost_mark` per cell (a remote cell's rank is its
owner), and `_m2l_send_mark` and `_p2p_send_mark` per (cell, rank), held as
`cells × nprocs` bytes. The finalizers still sort, so the plan is unchanged.
Taking v2 needed a second install. The v1 install had run no SMS job, so
only its 11 minutes were spent; the alternative, measuring a build known to
carry a sort of 270× the unique receives, would have measured the wrong
thing. The mutant was renamed `no_recv_dedup` → `no_recv_sort` (now: buffer
left in first-emission order).

**Signatures.**
- Canopy: `FmmConfig::indexed_comm_plan` (`bool`, default `true`,
  `src/Canopy_Solver.hpp`); `CommunicationPlan::set_indexed_build(bool)` and
  `indexed_build()`; private `sort_interaction_lists()`, the
  `*_indexed` builders, the flat buffers `_m2l_emits`, `_m2l_recv_buf`,
  `_m2l_send_buf`, `_p2p_emits`, `_p2p_ghost_buf`, `_p2p_send_buf`, and the
  marks `_m2l_recv_mark`, `_m2l_send_mark`, `_p2p_ghost_mark`,
  `_p2p_send_mark`.
- Canopy timer keys: `maint_rebuild_check`, `maint_key_snapshot`,
  `maint_compare_build`, `maint_key_diff`, `maint_sweep_setup`
  (`TIMER_MAINT_*`), and `redistribute` (`TIMER_REDISTRIBUTE`, existing) now
  also on `auto_maintain`'s Migrate path.
- Beatnik: `FmmParams::indexed_comm_plan` (`bool`, default `true`) in
  `src/Beatnik_Params.hpp`, mapped in `buildConfig`.
- Probe: key `indexed_comm_plan=<0|1>` (default `FmmParams{}`'s), echoed in
  the header after `device_op_table_assembly`. `kCanopyKeys` gained the six
  maintenance keys above and `commplan_cell_map_fill`,
  `commplan_vertical_plans`, `commplan_subtree_relevance`,
  `commplan_finalize_m2l`, `commplan_finalize_p2p`. No existing `[cost]`
  field changed.

**Canopy unit cases.** `CommunicationPlan.testIndexedMatchesLegacy{Deep,Basic}`
(`tests/tstCommunicationPlan.hpp`) build one plan each way on the same tree
and compare every public plan field, then build a second indexed plan and
compare again.

**Canopy tests, job `f3eHuZoQbRcs`: all PASS.** `TreeBuilder`,
`TreePartitioner`, `CommunicationPlan` and `MultiSolve` at SERIAL np 1–6 and
HIP np 1–4, all 40 entries passed within budget, `### overall rc=0 ###`. The
two new cases are `[ OK ]` on every rank of every CommunicationPlan entry.

**Broken-build check, by hand, not committed.** Two SERIAL CommunicationPlan
binaries, built from deliberately broken v2 sources, run on the comparison
cases at np 1 and 2. **Both behave as predicted.**
- **`.drop_child7`** (the index tables never link an octant-7 child) fails
  at np 1 (`testIndexedMatchesLegacyDeep`, 5 failed lines) and at np 2 (10).
- **`.no_recv_sort`** (the M2L receive buffer left in first-emission order)
  passes at np 1, where no receive exists, and fails at np 2 (10 failed
  lines, receive keys out of order at `tstCommunicationPlan.hpp:641`). The
  finalizer sort is therefore still load-bearing after v2.

**Bugs only running revealed.**
- **The indexed finalizers cost more than the hash-driven ones,** so part of
  the DTT's saving moves rather than vanishes. Summed `commplan_finalize_m2l`
  rises +36 to +96 % (L5 HIP np1 15.2 → 29.8 s) and `commplan_finalize_p2p`
  +20 to +27 %. In the hash-driven build the per-target grouping happens
  during the DTT, as map inserts; in the indexed build it happens in the
  finalizer, as the counting sort over the flat emission buffers. At np4 the
  DTT's fall dwarfs it (net `comm_plan_build` −61 to −66 %); at np1 it eats
  more than half of it (net −23 to −25 %). After O5, `commplan_finalize_m2l`
  is the largest comm-plan sub-stage at np1 (7.2 / 15.0 % of the step at L4 /
  L5) and the DTT is second (4.9 / 7.5 %).
- **Step-1 untimed maintenance is the Setup path's `partition`.** Untimed
  maintenance is under 0.4 % of the step at every state after step 1, but
  0.8–4.4 % at step 1 on HIP. That window holds the one `Setup` action, and
  its `partition` timer (6.1 of 6.7 ms per evaluation at L4 np4) is not in
  the reducer's timed set.
- **Phases the knob does not touch moved 13–25 % between the L4 HIP np4
  arms.** In the `c1` run `builder_build`, `maint_compare_build`, `ff_solve`
  and `p2p_total` are 13–25 % above `c0`; `c0` and O8 agree on them (e.g.
  `builder_build` 15.72 against 15.78 s; `c1` 19.13 s). The other three HIP
  pairs show the same phases moving by −3 to +33 % with no consistent sign.
  This noise hides most of L4 np4's maintenance saving (`ff_maintain`
  −15.8 s) at step level (−2.8 s).

**Results.**
- **Gain (on against off, same job).** Summed SMS step wall:
  - L5 HIP np4 **−19.2 %** (124.8 → 100.9 s), L5 np1 **−9.3 %** (227.7 →
    206.5 s);
  - L4 HIP np4 **−1.3 %** (217.7 → 214.9 s), L4 np1 **−4.3 %** (260.3 →
    249.1 s).

  Per state after step 1: L5 np4 −10.7 to −21.4 %, L5 np1 −4.5 to −11.2 %,
  L4 np1 −2.4 to −6.1 %, L4 np4 −5.9 to +2.2 %. All four HIP runs clear
  T3's run-level spread (0.6 % L4, 1.7 % L5). Of the per-state thresholds
  (9 % L4, 14 % L5), 11 of 12 L5 np4 states clear 14 %; no L5 np1 and no L4
  state clears its threshold. SERIAL np1 −8.2 % (same job, per state −21.9 to +16.0 %) and
  np4 +2.2 % (two jobs, two nodes) are not claimed: the SERIAL comm-plan
  saving is 6–9 s of a 771–1849 s run, under 1 %.
- **The targeted phases.** Summed, `c0` → `c1`:

  | run | `ff_maintain` (s) | `comm_plan_build` (s) | `commplan_dtt_traversal` (s) |
  | --- | --- | --- | --- |
  | L4 HIP np1 | 99.4 → 85.8 (−13.8 %) | 53.5 → 41.1 (−23.1 %) | 33.0 → 12.3 (−62.8 %) |
  | L4 HIP np4 | 88.2 → 72.4 (−17.9 %) | 37.6 → 13.0 (−65.5 %) | 31.0 → 4.9 (−84.2 %) |
  | L5 HIP np1 | 98.0 → 82.6 (−15.8 %) | 74.5 → 55.6 (−25.3 %) | 50.5 → 14.9 (−70.5 %) |
  | L5 HIP np4 | 58.1 → 35.9 (−38.3 %) | 36.7 → 14.4 (−60.7 %) | 29.4 → 4.7 (−84.2 %) |
  | L4 SERIAL np1 | 42.0 → 34.2 (−18.6 %) | 22.0 → 15.9 (−27.6 %) | 14.2 → 5.0 (−64.7 %) |
  | L4 SERIAL np4 | 34.6 → 25.9 (−25.2 %) | 14.7 → 5.6 (−61.6 %) | 11.7 → 2.0 (−82.8 %) |

  `commplan_vertical_plans` falls 54–60 % and, at np4,
  `commplan_subtree_relevance` 72–78 % (it is about 0 at np1); both are under
  1 s per run. `commplan_cell_map_fill` rises 0.1–0.2 s: under the knob it
  builds the index tables in place of the hash map.
- **The new timers: every key prints a non-sentinel value in every
  `[cost]` row** (12 keys × 236 rows, 0 missing). Untimed maintenance,
  recomputed with them counted as timed, is a median **0.0–0.4 %** of the
  step (7.3–11.2 % at O8) and ≤ 0.4 % at every state after step 1. Step 1
  is 0.8–4.4 % on HIP, and that is the Setup path's `partition` (above). The
  remainder is therefore named. What it was:
  - `maint_compare_build` 2.4–9.1 % of the step (the comparison build that
    decides between Migrate and Rebalance, a second full tree build);
  - `maint_sweep_setup` 4.4–6.5 %;
  - `maint_key_snapshot` ≤ 0.2 %, `maint_rebuild_check` ≤ 0.1 %,
    `maint_key_diff` 0.0 %, `redistribute` 0.0 % (Migrate's redistribute
    moves nothing on these trajectories).
- **Accuracy: bit-identical.** `[acc]` is identical, as printed, to O8's
  knob-on value at **every** state of **every** run, in **both** arms: 25
  states × 2 HIP runs at L4, 13 × 2 at L5, 21 × 2 SERIAL. Per-level maxima are
  unchanged: L4 **1.4025e-3**, SERIAL's 500 steps 1.1338e-3, L5
  **1.2115e-3**. No state moved, so V1 is not triggered by O5.
- **Failure direction (off against O8's on).**
  - **`[acc]`:** bit-identical at every state.
  - **Targeted phases:** `c0` reproduces O8 within 3 % in every run
    (`comm_plan_build` 53.5 against 52.1 s at L4 np1, 37.6 against 37.6 at L4
    np4, 74.5 against 75.5 at L5 np1, 36.7 against 36.9 at L5 np4; DTT and
    `ff_maintain` likewise). The gain vanishes with the knob off.
  - **Step wall, run level:** L5 np1 +0.2 %, np4 −1.0 %, within T3's 1.7 %.
    L4 np1 +3.9 %, np4 −4.0 %, outside T3's 0.6 % in both directions, on
    different nodes from O8's (1031 against 1016, 1016 against 1042), as O1's
    and O8's own controls were.
  - **Step wall, per state after step 1:** L4 −0.0 to +6.2 % (np1) and −7.0
    to +0.4 % (np4); L5 −0.6 to +1.3 % and −2.8 to −0.0 %. All within T3's
    9 % and 14 %.
  - **Step 1:** `c0` against O8 +14.0 % (L4 np1), +19.2 % (L4 np4), −0.2 %
    (L5 np1), +5.5 % (L5 np4). At L5, where `c0` ran first, step 1 is 32 %
    (np1) and 39 % (np4) slower than `c1`, which is O8's launch-order effect
    with the arms swapped.
  - **SERIAL, cross-node:** np1 +8.3 % run level (1043 against 1011; per
    state −9.3 to +35.4 %), np4 +2.1 % (1013 against 1015).
- **Post-O5 shares** (medians of `3 × phase / step_wall` over each knob-on
  run's `[cost]` rows, HIP; off arm in brackets; the `commplan_*` and
  `maint_*` keys did not exist at O8):

  | target | L4 np1 | L4 np4 | L5 np1 | L5 np4 |
  | --- | --- | --- | --- | --- |
  | `ff_maintain` (O5) | 33.2 (36.6) | 33.1 (40.2) | 40.6 (43.9) | 36.0 (47.4) |
  | `comm_plan_build` | 16.5 (20.6) | 5.9 (17.4) | 28.1 (33.7) | 14.9 (30.4) |
  | `commplan_dtt_traversal` | 4.9 (12.7) | 2.3 (14.3) | 7.5 (22.9) | 4.8 (24.4) |
  | `commplan_finalize_m2l` | 7.2 (4.4) | 2.2 (1.6) | 15.0 (6.8) | 6.7 (3.3) |
  | `commplan_finalize_p2p` | 4.0 (3.1) | 1.2 (1.0) | 4.9 (3.6) | 2.6 (1.6) |
  | `maint_compare_build` | 5.4 (5.4) | 9.1 (7.4) | 2.4 (1.7) | 5.1 (4.1) |
  | `builder_build` | 5.6 (5.5) | 8.7 (7.1) | 2.1 (1.4) | 4.7 (3.6) |
  | `maint_sweep_setup` | 4.9 (4.8) | 4.4 (3.9) | 6.5 (5.3) | 5.0 (4.2) |
  | `repartition` | 0.8 (0.7) | 3.8 (3.5) | 1.5 (1.3) | 5.6 (4.6) |
  | untimed maintenance | 0.0 (0.0) | 0.1 (0.0) | 0.4 (0.3) | 0.1 (0.1) |
  | `ilist_s3_classify_pairs` (O9) | 31.4 (29.4) | 10.2 (9.7) | 30.4 (27.1) | 23.6 (18.2) |

  The off-arm `ff_maintain` and `comm_plan_build` shares reproduce O8's
  knob-on shares within 1.4 points (O8: 38.0 / 39.0 / 44.4 / 46.7 and
  20.8 / 16.4 / 34.3 / 30.0).

**Per-state numbers.** `c1 vs c0` is within one job (two jobs for SERIAL
np4); `c0 vs O8` is the failure direction. `[acc]` is the knob-on value.
`=` means `c0`, `c1` and O8 agree to every printed digit. Untimed is
`ff_maintain` less every timed maintenance key, as the reducer computes it.

**L4_HIP_np1** — summed step wall O8 250.5 s, c0 260.3 s, c1 249.1 s (c1 vs c0 -4.3 %; c0 vs O8 +3.9 %). Summed per run: c1 ff_maintain 85.76 s, comm_plan_build 41.11 s, dtt 12.25 s; c0 ff_maintain 99.43 s, comm_plan_build 53.46 s, dtt 32.95 s.

| step | O8 s/step | c0 s/step | c1 s/step | c1 vs c0 | c0 vs O8 | comm_plan_build/eval c0 → c1 (ms) | DTT/eval c0 → c1 (ms) | untimed/eval c1 (ms) | `[acc]` (c1) | vs O8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.331 | 0.378 | 0.366 | -3.2 % | +14.0 % | 8.72 → 6.76 | 5.31 → 2.08 | 0.913 | 1.1338e-03 | = |
| 50 | 0.154 | 0.154 | 0.145 | -5.6 % | -0.0 % | 12.24 → 9.52 | 7.33 → 2.81 | 0.029 | 1.1144e-03 | = |
| 100 | 0.167 | 0.169 | 0.163 | -3.6 % | +0.8 % | 14.13 → 11.03 | 8.61 → 3.28 | 0.029 | 1.0380e-03 | = |
| 150 | 0.176 | 0.177 | 0.168 | -4.6 % | +0.6 % | 14.53 → 11.10 | 8.98 → 3.37 | 0.030 | 1.0114e-03 | = |
| 200 | 0.171 | 0.177 | 0.166 | -6.1 % | +3.9 % | 14.95 → 11.42 | 9.22 → 3.47 | 0.030 | 8.7885e-04 | = |
| 250 | 0.156 | 0.159 | 0.153 | -3.5 % | +2.1 % | 12.46 → 9.72 | 7.58 → 2.98 | 0.028 | 8.1017e-04 | = |
| 300 | 0.151 | 0.155 | 0.149 | -4.3 % | +2.6 % | 12.57 → 9.84 | 7.59 → 2.96 | 0.026 | 8.5650e-04 | = |
| 350 | 0.160 | 0.167 | 0.159 | -4.8 % | +4.2 % | 11.99 → 9.37 | 7.26 → 2.86 | 0.028 | 9.4444e-04 | = |
| 400 | 0.163 | 0.164 | 0.159 | -3.1 % | +0.9 % | 12.39 → 9.71 | 7.46 → 2.95 | 0.027 | 1.0679e-03 | = |
| 450 | 0.163 | 0.170 | 0.160 | -6.0 % | +4.3 % | 12.35 → 9.44 | 7.45 → 2.84 | 0.028 | 4.5554e-04 | = |
| 500 | 0.174 | 0.179 | 0.169 | -5.1 % | +2.8 % | 12.27 → 9.35 | 7.46 → 2.80 | 0.027 | 1.1160e-03 | = |
| 550 | 0.194 | 0.204 | 0.195 | -4.5 % | +5.4 % | 14.18 → 10.86 | 8.61 → 3.22 | 0.030 | 1.1877e-03 | = |
| 600 | 0.218 | 0.228 | 0.217 | -4.9 % | +4.8 % | 16.02 → 12.27 | 9.86 → 3.59 | 0.034 | 8.1949e-04 | = |
| 650 | 0.238 | 0.252 | 0.238 | -5.5 % | +5.9 % | 17.27 → 13.21 | 10.72 → 3.87 | 0.036 | 6.6914e-04 | = |
| 700 | 0.232 | 0.243 | 0.232 | -4.7 % | +4.8 % | 15.61 → 11.90 | 9.77 → 3.52 | 0.039 | 6.2743e-04 | = |
| 750 | 0.237 | 0.249 | 0.236 | -5.1 % | +4.9 % | 15.43 → 11.77 | 9.62 → 3.49 | 0.036 | 7.5714e-04 | = |
| 800 | 0.227 | 0.241 | 0.229 | -4.6 % | +6.2 % | 14.39 → 11.05 | 9.01 → 3.33 | 0.033 | 1.4025e-03 | = |
| 850 | 0.245 | 0.255 | 0.246 | -3.8 % | +4.2 % | 14.67 → 11.14 | 9.19 → 3.31 | 0.035 | 7.7219e-04 | = |
| 900 | 0.237 | 0.248 | 0.238 | -4.1 % | +4.8 % | 12.44 → 9.38 | 7.79 → 2.78 | 0.034 | 8.9084e-04 | = |
| 950 | 0.255 | 0.265 | 0.251 | -5.2 % | +3.8 % | 18.01 → 13.57 | 11.16 → 4.02 | 0.036 | 9.3676e-04 | = |
| 1000 | 0.245 | 0.255 | 0.246 | -3.5 % | +3.9 % | 16.79 → 12.92 | 10.41 → 3.81 | 0.036 | 8.6207e-04 | = |
| 1050 | 0.255 | 0.267 | 0.256 | -4.2 % | +4.5 % | 18.16 → 13.91 | 11.28 → 4.11 | 0.037 | 7.4657e-04 | = |
| 1100 | 0.277 | 0.286 | 0.278 | -2.9 % | +3.3 % | 18.55 → 14.28 | 11.55 → 4.21 | 0.040 | 1.1242e-03 | = |
| 1150 | 0.259 | 0.271 | 0.263 | -3.1 % | +4.7 % | 17.54 → 13.59 | 10.92 → 4.03 | 0.037 | 1.0894e-03 | = |
| 1200 | 0.254 | 0.266 | 0.260 | -2.4 % | +4.6 % | 17.52 → 13.77 | 10.88 → 4.08 | 0.038 | 9.6332e-04 | = |

**L4_HIP_np4** — summed step wall O8 226.9 s, c0 217.7 s, c1 214.9 s (c1 vs c0 -1.3 %; c0 vs O8 -4.0 %). Summed per run: c1 ff_maintain 72.42 s, comm_plan_build 12.95 s, dtt 4.89 s; c0 ff_maintain 88.23 s, comm_plan_build 37.59 s, dtt 30.99 s.

| step | O8 s/step | c0 s/step | c1 s/step | c1 vs c0 | c0 vs O8 | comm_plan_build/eval c0 → c1 (ms) | DTT/eval c0 → c1 (ms) | untimed/eval c1 (ms) | `[acc]` (c1) | vs O8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.387 | 0.461 | 0.453 | -1.8 % | +19.2 % | 6.22 → 2.26 | 4.82 → 0.79 | 6.680 | 1.1338e-03 | = |
| 50 | 0.142 | 0.137 | 0.132 | -3.4 % | -3.8 % | 8.58 → 3.12 | 6.95 → 1.13 | 0.026 | 1.1144e-03 | = |
| 100 | 0.147 | 0.145 | 0.137 | -5.3 % | -1.4 % | 9.83 → 3.47 | 8.03 → 1.25 | 0.028 | 1.0380e-03 | = |
| 150 | 0.147 | 0.146 | 0.139 | -4.3 % | -1.2 % | 9.92 → 3.48 | 8.12 → 1.26 | 0.028 | 1.0114e-03 | = |
| 200 | 0.154 | 0.151 | 0.143 | -5.3 % | -2.2 % | 10.35 → 3.59 | 8.50 → 1.32 | 0.029 | 8.7885e-04 | = |
| 250 | 0.147 | 0.148 | 0.139 | -5.9 % | +0.4 % | 8.60 → 3.07 | 7.00 → 1.12 | 0.029 | 8.1017e-04 | = |
| 300 | 0.149 | 0.146 | 0.141 | -3.5 % | -1.9 % | 8.70 → 3.17 | 7.05 → 1.16 | 0.028 | 8.5650e-04 | = |
| 350 | 0.165 | 0.162 | 0.161 | -0.3 % | -2.3 % | 8.27 → 3.03 | 6.70 → 1.11 | 0.031 | 9.4444e-04 | = |
| 400 | 0.178 | 0.175 | 0.172 | -1.6 % | -1.4 % | 8.83 → 3.21 | 7.17 → 1.18 | 0.030 | 1.0679e-03 | = |
| 450 | 0.168 | 0.165 | 0.162 | -1.8 % | -2.0 % | 8.92 → 3.19 | 7.26 → 1.20 | 0.029 | 4.5554e-04 | = |
| 500 | 0.174 | 0.168 | 0.167 | -0.5 % | -3.4 % | 8.87 → 3.11 | 7.26 → 1.15 | 0.029 | 1.1160e-03 | = |
| 550 | 0.185 | 0.183 | 0.175 | -4.1 % | -1.3 % | 10.15 → 3.51 | 8.33 → 1.32 | 0.031 | 1.1877e-03 | = |
| 600 | 0.197 | 0.189 | 0.184 | -3.0 % | -4.1 % | 11.04 → 3.83 | 9.08 → 1.45 | 0.032 | 8.1949e-04 | = |
| 650 | 0.207 | 0.197 | 0.192 | -2.5 % | -4.9 % | 12.07 → 4.11 | 10.00 → 1.58 | 0.034 | 6.6914e-04 | = |
| 700 | 0.204 | 0.195 | 0.192 | -1.4 % | -4.6 % | 11.18 → 3.76 | 9.30 → 1.47 | 0.033 | 6.2743e-04 | = |
| 750 | 0.203 | 0.194 | 0.191 | -1.4 % | -4.4 % | 10.94 → 3.67 | 9.11 → 1.41 | 0.033 | 7.5714e-04 | = |
| 800 | 0.203 | 0.192 | 0.193 | +0.5 % | -5.5 % | 10.40 → 3.47 | 8.67 → 1.36 | 0.033 | 1.4025e-03 | = |
| 850 | 0.211 | 0.200 | 0.202 | +1.1 % | -5.3 % | 10.53 → 3.47 | 8.79 → 1.35 | 0.035 | 7.7219e-04 | = |
| 900 | 0.206 | 0.196 | 0.200 | +2.2 % | -5.0 % | 8.94 → 2.95 | 7.45 → 1.14 | 0.035 | 8.9084e-04 | = |
| 950 | 0.222 | 0.212 | 0.210 | -0.8 % | -4.7 % | 12.99 → 4.26 | 10.84 → 1.64 | 0.035 | 9.3676e-04 | = |
| 1000 | 0.214 | 0.201 | 0.203 | +1.0 % | -6.1 % | 11.59 → 3.96 | 9.58 → 1.50 | 0.035 | 8.6207e-04 | = |
| 1050 | 0.222 | 0.206 | 0.207 | +0.3 % | -7.0 % | 12.46 → 4.25 | 10.30 → 1.62 | 0.036 | 7.4657e-04 | = |
| 1100 | 0.233 | 0.219 | 0.220 | +0.3 % | -6.1 % | 12.76 → 4.29 | 10.58 → 1.64 | 0.037 | 1.1242e-03 | = |
| 1150 | 0.227 | 0.211 | 0.212 | +0.4 % | -6.8 % | 12.27 → 4.16 | 10.19 → 1.61 | 0.035 | 1.0894e-03 | = |
| 1200 | 0.228 | 0.213 | 0.218 | +2.1 % | -6.4 % | 12.46 → 4.24 | 10.37 → 1.66 | 0.036 | 9.6332e-04 | = |

**L5_HIP_np1** — summed step wall O8 227.3 s, c0 227.7 s, c1 206.5 s (c1 vs c0 -9.3 %; c0 vs O8 +0.2 %). Summed per run: c1 ff_maintain 82.58 s, comm_plan_build 55.62 s, dtt 14.89 s; c0 ff_maintain 98.04 s, comm_plan_build 74.45 s, dtt 50.45 s.

| step | O8 s/step | c0 s/step | c1 s/step | c1 vs c0 | c0 vs O8 | comm_plan_build/eval c0 → c1 (ms) | DTT/eval c0 → c1 (ms) | untimed/eval c1 (ms) | `[acc]` (c1) | vs O8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.509 | 1.507 | 1.029 | -31.7 % | -0.2 % | 56.35 → 44.53 | 37.08 → 14.51 | 4.958 | 9.9253e-04 | = |
| 25 | 0.580 | 0.579 | 0.553 | -4.5 % | -0.2 % | 35.45 → 26.25 | 23.78 → 7.05 | 0.463 | 1.1482e-03 | = |
| 50 | 0.720 | 0.716 | 0.672 | -6.1 % | -0.5 % | 75.65 → 57.21 | 50.74 → 15.41 | 0.817 | 1.0225e-03 | = |
| 75 | 0.770 | 0.769 | 0.700 | -8.9 % | -0.2 % | 85.00 → 63.72 | 57.47 → 17.03 | 0.901 | 1.2115e-03 | = |
| 100 | 0.798 | 0.795 | 0.711 | -10.6 % | -0.4 % | 89.31 → 65.38 | 60.36 → 17.53 | 0.858 | 1.2073e-03 | = |
| 125 | 0.785 | 0.795 | 0.710 | -10.8 % | +1.3 % | 90.83 → 67.40 | 61.64 → 18.08 | 0.844 | 1.0647e-03 | = |
| 150 | 0.818 | 0.816 | 0.725 | -11.2 % | -0.2 % | 94.46 → 69.46 | 64.30 → 18.60 | 0.811 | 1.1266e-03 | = |
| 175 | 0.812 | 0.808 | 0.721 | -10.7 % | -0.6 % | 92.20 → 68.70 | 62.41 → 18.35 | 0.798 | 1.1143e-03 | = |
| 200 | 0.794 | 0.799 | 0.710 | -11.1 % | +0.7 % | 90.10 → 66.43 | 61.01 → 18.01 | 0.913 | 1.0901e-03 | = |
| 225 | 0.793 | 0.801 | 0.718 | -10.3 % | +1.0 % | 89.24 → 66.39 | 60.72 → 17.85 | 0.932 | 9.8452e-04 | = |
| 250 | 0.759 | 0.769 | 0.691 | -10.1 % | +1.3 % | 86.44 → 64.80 | 58.74 → 17.21 | 0.888 | 9.9999e-04 | = |
| 275 | 0.726 | 0.728 | 0.675 | -7.2 % | +0.2 % | 83.56 → 63.89 | 56.85 → 16.99 | 0.796 | 9.9609e-04 | = |
| 300 | 0.698 | 0.694 | 0.653 | -6.0 % | -0.5 % | 79.56 → 61.21 | 54.11 → 16.13 | 0.688 | 9.0339e-04 | = |

**L5_HIP_np4** — summed step wall O8 126.1 s, c0 124.8 s, c1 100.9 s (c1 vs c0 -19.2 %; c0 vs O8 -1.0 %). Summed per run: c1 ff_maintain 35.87 s, comm_plan_build 14.44 s, dtt 4.65 s; c0 ff_maintain 58.09 s, comm_plan_build 36.71 s, dtt 29.40 s.

| step | O8 s/step | c0 s/step | c1 s/step | c1 vs c0 | c0 vs O8 | comm_plan_build/eval c0 → c1 (ms) | DTT/eval c0 → c1 (ms) | untimed/eval c1 (ms) | `[acc]` (c1) | vs O8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.272 | 1.343 | 0.817 | -39.1 % | +5.5 % | 28.29 → 11.31 | 22.27 → 3.76 | 8.996 | 9.9253e-04 | = |
| 25 | 0.292 | 0.291 | 0.260 | -10.7 % | -0.0 % | 16.58 → 6.57 | 13.19 → 2.14 | 0.114 | 1.1482e-03 | = |
| 50 | 0.367 | 0.366 | 0.304 | -17.0 % | -0.2 % | 35.73 → 14.36 | 28.45 → 4.60 | 0.150 | 1.0225e-03 | = |
| 75 | 0.392 | 0.389 | 0.321 | -17.7 % | -0.8 % | 39.75 → 16.08 | 31.62 → 5.09 | 0.154 | 1.2115e-03 | = |
| 100 | 0.413 | 0.413 | 0.335 | -18.9 % | -0.1 % | 42.01 → 16.75 | 33.49 → 5.30 | 0.158 | 1.2073e-03 | = |
| 125 | 0.428 | 0.427 | 0.343 | -19.6 % | -0.4 % | 43.90 → 17.22 | 35.15 → 5.51 | 0.156 | 1.0647e-03 | = |
| 150 | 0.442 | 0.437 | 0.353 | -19.4 % | -1.0 % | 45.36 → 17.79 | 36.36 → 5.65 | 0.165 | 1.1266e-03 | = |
| 175 | 0.446 | 0.440 | 0.353 | -19.7 % | -1.3 % | 45.15 → 17.84 | 36.07 → 5.65 | 0.165 | 1.1143e-03 | = |
| 200 | 0.446 | 0.438 | 0.355 | -19.0 % | -1.9 % | 44.65 → 17.57 | 35.74 → 5.63 | 0.168 | 1.0901e-03 | = |
| 225 | 0.449 | 0.442 | 0.354 | -19.9 % | -1.5 % | 44.51 → 17.56 | 35.65 → 5.63 | 0.179 | 9.8452e-04 | = |
| 250 | 0.451 | 0.438 | 0.351 | -20.0 % | -2.8 % | 44.44 → 17.39 | 35.72 → 5.65 | 0.166 | 9.9999e-04 | = |
| 275 | 0.443 | 0.437 | 0.346 | -20.8 % | -1.4 % | 44.27 → 17.06 | 35.81 → 5.64 | 0.152 | 9.9609e-04 | = |
| 300 | 0.436 | 0.431 | 0.339 | -21.4 % | -1.1 % | 42.65 → 16.17 | 34.44 → 5.37 | 0.150 | 9.0339e-04 | = |
| target | L4_HIP_np1 | L4_HIP_np4 | L4_SERIAL_np1 | L4_SERIAL_np4 | L5_HIP_np1 | L5_HIP_np4 |
| --- | --- | --- | --- | --- | --- | --- |
| `ff_maintain` | 33.2 (36.6) [38.0] | 33.1 (40.2) [39.0] | 4.6 (5.1) [5.4] | 1.4 (1.9) [2.0] | 40.6 (43.9) [44.4] | 36.0 (47.4) [46.7] |
| `comm_plan_build` | 16.5 (20.6) [20.8] | 5.9 (17.4) [16.4] | 2.1 (2.5) [2.8] | 0.3 (0.8) [0.8] | 28.1 (33.7) [34.3] | 14.9 (30.4) [30.0] |
| `commplan_dtt_traversal` | 4.9 (12.7) [12.8] | 2.3 (14.3) [13.6] | 0.7 (1.6) [1.8] | 0.1 (0.6) [0.6] | 7.5 (22.9) [23.3] | 4.8 (24.4) [24.1] |
| `commplan_cell_map_fill` | 0.2 (0.1) [—] | 0.2 (0.1) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.2 (0.2) [—] | 0.5 (0.3) [—] |
| `commplan_vertical_plans` | 0.0 (0.0) [—] | 0.0 (0.1) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.0 (0.1) [—] | 0.1 (0.1) [—] |
| `commplan_subtree_relevance` | 0.0 (0.0) [—] | 0.0 (0.2) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.2 (0.6) [—] |
| `commplan_finalize_m2l` | 7.2 (4.4) [—] | 2.2 (1.6) [—] | 0.9 (0.6) [—] | 0.1 (0.1) [—] | 15.0 (6.8) [—] | 6.7 (3.3) [—] |
| `commplan_finalize_p2p` | 4.0 (3.1) [—] | 1.2 (1.0) [—] | 0.4 (0.3) [—] | 0.1 (0.0) [—] | 4.9 (3.6) [—] | 2.6 (1.6) [—] |
| `builder_build` | 5.6 (5.5) [5.7] | 8.7 (7.1) [6.7] | 0.8 (0.7) [0.8] | 0.4 (0.4) [0.4] | 2.1 (1.4) [1.4] | 4.7 (3.6) [3.7] |
| `repartition` | 0.8 (0.7) [0.8] | 3.8 (3.5) [3.4] | 0.2 (0.2) [0.2] | 0.2 (0.2) [0.2] | 1.5 (1.3) [1.3] | 5.6 (4.6) [4.6] |
| `sort_by_leaf` | 0.5 (0.5) [0.5] | 0.6 (0.5) [0.5] | 0.0 (0.0) [0.0] | 0.0 (0.0) [0.0] | 0.2 (0.1) [0.1] | 0.3 (0.3) [0.3] |
| `maint_rebuild_check` | 0.0 (0.0) [—] | 0.1 (0.1) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.1 (0.0) [—] |
| `maint_key_snapshot` | 0.1 (0.1) [—] | 0.1 (0.1) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.2 (0.2) [—] | 0.2 (0.1) [—] |
| `maint_compare_build` | 5.4 (5.4) [—] | 9.1 (7.4) [—] | 0.8 (0.7) [—] | 0.4 (0.4) [—] | 2.4 (1.7) [—] | 5.1 (4.1) [—] |
| `maint_key_diff` | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] | 0.0 (0.0) [—] |
| `maint_sweep_setup` | 4.9 (4.8) [—] | 4.4 (3.9) [—] | 0.4 (0.5) [—] | 0.1 (0.1) [—] | 6.5 (5.3) [—] | 5.0 (4.2) [—] |
| `redistribute` | 0.0 (0.0) [0.0] | 0.0 (0.0) [0.0] | 0.0 (0.0) [0.0] | 0.0 (0.0) [0.0] | 0.0 (0.0) [0.0] | 0.0 (0.0) [0.0] |
| `untimed` | 0.0 (0.0) [10.8] | 0.1 (0.0) [11.2] | 0.0 (0.0) [1.4] | 0.0 (0.0) [0.5] | 0.4 (0.3) [7.3] | 0.1 (0.1) [8.4] |
| `ilist_s3_classify_pairs` | 31.4 (29.4) [28.0] | 10.2 (9.7) [9.1] | 3.6 (3.2) [3.6] | 0.7 (0.7) [0.7] | 30.4 (27.1) [27.4] | 23.6 (18.2) [18.5] |

**L4_SERIAL_np1** — summed step wall O8 775.3 s, c0 839.7 s, c1 770.9 s (c1 vs c0 -8.2 %; c0 vs O8 +8.3 %). Summed per run: c1 ff_maintain 34.16 s, comm_plan_build 15.90 s, dtt 5.03 s; c0 ff_maintain 41.96 s, comm_plan_build 21.95 s, dtt 14.24 s.

| step | O8 s/step | c0 s/step | c1 s/step | c1 vs c0 | c0 vs O8 | comm_plan_build/eval c0 → c1 (ms) | DTT/eval c0 → c1 (ms) | untimed/eval c1 (ms) | `[acc]` (c1) | vs O8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.517 | 1.686 | 1.355 | -19.6 % | +11.1 % | 8.66 → 6.77 | 5.41 → 2.07 | 0.691 | 1.1338e-03 | = |
| 25 | 1.826 | 1.697 | 1.424 | -16.1 % | -7.0 % | 13.94 → 10.35 | 9.08 → 3.32 | 0.035 | 1.1244e-03 | = |
| 50 | 1.876 | 1.758 | 1.435 | -18.4 % | -6.3 % | 13.89 → 10.35 | 9.02 → 3.33 | 0.038 | 1.1144e-03 | = |
| 75 | 1.542 | 1.836 | 1.445 | -21.3 % | +19.1 % | 14.25 → 10.70 | 9.22 → 3.38 | 0.044 | 1.0797e-03 | = |
| 100 | 1.689 | 1.652 | 1.613 | -2.3 % | -2.2 % | 17.68 → 12.61 | 11.55 → 3.93 | 0.048 | 1.0380e-03 | = |
| 125 | 1.719 | 1.924 | 1.760 | -8.5 % | +11.9 % | 17.98 → 12.67 | 11.89 → 4.04 | 0.050 | 1.0660e-03 | = |
| 150 | 1.437 | 1.785 | 1.598 | -10.5 % | +24.2 % | 14.51 → 10.49 | 9.52 → 3.32 | 0.050 | 1.0114e-03 | = |
| 175 | 1.467 | 1.986 | 1.582 | -20.3 % | +35.4 % | 17.62 → 12.43 | 11.63 → 3.89 | 0.047 | 9.5737e-04 | = |
| 200 | 1.525 | 1.613 | 1.603 | -0.6 % | +5.7 % | 16.02 → 11.41 | 10.52 → 3.69 | 0.048 | 8.7885e-04 | = |
| 225 | 1.352 | 1.624 | 1.689 | +4.0 % | +20.1 % | 16.69 → 11.98 | 10.94 → 3.87 | 0.047 | 8.6536e-04 | = |
| 250 | 1.539 | 1.663 | 1.461 | -12.2 % | +8.1 % | 11.65 → 8.77 | 7.51 → 2.76 | 0.052 | 8.1017e-04 | = |
| 275 | 1.416 | 1.800 | 1.405 | -21.9 % | +27.1 % | 13.65 → 10.01 | 8.77 → 3.14 | 0.044 | 8.3881e-04 | = |
| 300 | 1.588 | 1.501 | 1.440 | -4.1 % | -5.5 % | 14.83 → 10.75 | 9.54 → 3.37 | 0.043 | 8.5650e-04 | = |
| 325 | 1.385 | 1.746 | 1.451 | -16.9 % | +26.1 % | 13.76 → 10.04 | 8.86 → 3.20 | 0.040 | 9.3266e-04 | = |
| 350 | 1.395 | 1.638 | 1.626 | -0.8 % | +17.4 % | 13.12 → 9.52 | 8.50 → 3.03 | 0.042 | 9.4444e-04 | = |
| 375 | 1.426 | 1.710 | 1.646 | -3.7 % | +19.9 % | 14.01 → 10.11 | 9.01 → 3.20 | 0.038 | 1.0166e-03 | = |
| 400 | 1.436 | 1.440 | 1.670 | +16.0 % | +0.3 % | 14.21 → 10.21 | 9.20 → 3.25 | 0.036 | 1.0679e-03 | = |
| 425 | 1.509 | 1.477 | 1.455 | -1.5 % | -2.1 % | 13.76 → 10.00 | 8.79 → 3.16 | 0.034 | 1.0547e-03 | = |
| 450 | 1.429 | 1.521 | 1.542 | +1.4 % | +6.5 % | 14.00 → 10.08 | 8.92 → 3.11 | 0.036 | 4.5554e-04 | = |
| 475 | 1.740 | 1.649 | 1.491 | -9.6 % | -5.2 % | 13.10 → 9.43 | 8.42 → 2.99 | 0.035 | 3.6193e-04 | = |
| 500 | 1.728 | 1.566 | 1.500 | -4.2 % | -9.3 % | 14.27 → 10.28 | 9.14 → 3.18 | 0.036 | 1.1160e-03 | = |

**L4_SERIAL_np4** — summed step wall O8 1772.4 s, c0 1809.3 s, c1 1849.2 s (c1 vs c0 +2.2 %; c0 vs O8 +2.1 %). Summed per run: c1 ff_maintain 25.88 s, comm_plan_build 5.63 s, dtt 2.02 s; c0 ff_maintain 34.61 s, comm_plan_build 14.66 s, dtt 11.72 s.

| step | O8 s/step | c0 s/step | c1 s/step | c1 vs c0 | c0 vs O8 | comm_plan_build/eval c0 → c1 (ms) | DTT/eval c0 → c1 (ms) | untimed/eval c1 (ms) | `[acc]` (c1) | vs O8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.703 | 2.582 | 2.580 | -0.1 % | -4.5 % | 5.84 → 2.24 | 4.66 → 0.79 | 6.391 | 1.1338e-03 | = |
| 25 | 3.625 | 3.570 | 3.452 | -3.3 % | -1.5 % | 9.10 → 3.59 | 7.30 → 1.31 | 0.031 | 1.1244e-03 | = |
| 50 | 3.543 | 3.568 | 3.615 | +1.3 % | +0.7 % | 9.11 → 3.58 | 7.30 → 1.28 | 0.036 | 1.1144e-03 | = |
| 75 | 3.481 | 3.516 | 3.706 | +5.4 % | +1.0 % | 9.41 → 3.68 | 7.58 → 1.30 | 0.042 | 1.0797e-03 | = |
| 100 | 3.410 | 3.560 | 3.833 | +7.7 % | +4.4 % | 11.48 → 4.38 | 9.23 → 1.51 | 0.046 | 1.0380e-03 | = |
| 125 | 3.453 | 3.438 | 3.787 | +10.2 % | -0.5 % | 11.64 → 4.42 | 9.38 → 1.57 | 0.047 | 1.0660e-03 | = |
| 150 | 3.584 | 3.656 | 3.921 | +7.2 % | +2.0 % | 9.50 → 3.64 | 7.68 → 1.33 | 0.045 | 1.0114e-03 | = |
| 175 | 3.616 | 3.662 | 3.767 | +2.9 % | +1.3 % | 11.55 → 4.31 | 9.35 → 1.54 | 0.043 | 9.5737e-04 | = |
| 200 | 3.549 | 3.333 | 3.975 | +19.3 % | -6.1 % | 10.51 → 3.94 | 8.52 → 1.42 | 0.044 | 8.7885e-04 | = |
| 225 | 3.404 | 3.529 | 3.834 | +8.6 % | +3.7 % | 10.85 → 4.15 | 8.74 → 1.49 | 0.040 | 8.6536e-04 | = |
| 250 | 3.526 | 3.596 | 3.711 | +3.2 % | +2.0 % | 7.53 → 2.99 | 6.02 → 1.08 | 0.037 | 8.1017e-04 | = |
| 275 | 3.519 | 3.641 | 3.558 | -2.3 % | +3.5 % | 8.94 → 3.50 | 7.11 → 1.25 | 0.036 | 8.3881e-04 | = |
| 300 | 3.480 | 3.608 | 3.502 | -3.0 % | +3.7 % | 9.67 → 3.78 | 7.70 → 1.36 | 0.038 | 8.5650e-04 | = |
| 325 | 3.576 | 3.656 | 3.661 | +0.1 % | +2.3 % | 9.15 → 3.57 | 7.30 → 1.29 | 0.038 | 9.3266e-04 | = |
| 350 | 3.625 | 3.675 | 3.602 | -2.0 % | +1.4 % | 8.62 → 3.35 | 6.87 → 1.20 | 0.038 | 9.4444e-04 | = |
| 375 | 3.487 | 3.648 | 3.563 | -2.3 % | +4.6 % | 9.52 → 3.64 | 7.58 → 1.32 | 0.036 | 1.0166e-03 | = |
| 400 | 3.543 | 3.800 | 3.649 | -4.0 % | +7.3 % | 9.69 → 3.75 | 7.66 → 1.35 | 0.043 | 1.0679e-03 | = |
| 425 | 3.583 | 3.769 | 3.598 | -4.5 % | +5.2 % | 9.76 → 3.69 | 7.71 → 1.32 | 0.042 | 1.0547e-03 | = |
| 450 | 3.538 | 3.681 | 3.619 | -1.7 % | +4.1 % | 9.84 → 3.77 | 7.78 → 1.35 | 0.044 | 4.5554e-04 | = |
| 475 | 3.697 | 3.755 | 3.760 | +0.1 % | +1.6 % | 9.48 → 3.55 | 7.51 → 1.28 | 0.048 | 3.6193e-04 | = |
| 500 | 3.694 | 3.748 | 3.892 | +3.8 % | +1.5 % | 10.21 → 3.80 | 8.06 → 1.35 | 0.043 | 1.1160e-03 | = |

**Affects:**
- **O9** — next. `ilist_s3_classify_pairs` is now the largest single target
  at np1, 30–31 % of the HIP step at L4 and L5 (28 % at O8), and 10–24 % at
  np4, against `comm_plan_build`'s 6–28 %.
- **O10** — the downward sweep outside the interaction list is unchanged in
  seconds and larger as a share again. Recompute from these logs.
- **O6** — its trigger is a share of the step, and the step fell up to 19 %
  at L5 np4. Recompute from O5's knob-on rows.
- **O7** — SERIAL is unchanged at step level (the comm-plan saving is under
  1 % of a SERIAL step); the distributors remain its target.
- **Remaining maintenance after O5**, for whichever task takes it up:
  `commplan_finalize_m2l` (2.2–15.0 % of the step, now the largest comm-plan
  sub-stage at np1), `maint_compare_build` (2.4–9.1 %, a second full tree
  build per evaluation that only decides Migrate against Rebalance), and
  `maint_sweep_setup` (4.4–6.5 %). None is in an O task's scope today.
- **S0** — the v2 send marks are `cells × nprocs` bytes each, two of them,
  over the replicated global cell list on every rank. At one node that is
  negligible; at production rank counts it is not, and it scales with both
  the tree and the job. S0 should measure the indexed build's footprint and
  DTT at its rank counts, with `indexed_comm_plan=0` as the fallback.
- **V1** — not triggered by O5: `[acc]` is bit-identical to O8 at every SMS
  state. V1 stays deferred to the end of Phase O. `indexed_comm_plan` is on
  by default in `FmmParams`, so the milestone tier will exercise it; the
  maintenance actions it exercises are unchanged.

## O9

**Provenance, pinned.**
- **Code.** Canopy, on `profiling-canopy`:
  - `2eb2e72` "DownwardSweep: split stage 3's timer into classify, merge and
    remap (O9)": the three sub-timers and the split job;
  - `cfc13e4` "DownwardSweep: dense-key classify in stage 3 of the
    interaction list (O9)": the change, its unit cases and the test job;
  - `7e24cca` and `1cbbf4c`: test-fixture fixes in `tests/tstDownwardSweep.hpp`
    only (below). `git diff cfc13e4 1cbbf4c -- src` is empty.

  Every SMS job ran HEAD `cfc13e4` with **0 porcelain lines**; the passing
  Canopy test job ran HEAD `1cbbf4c` with 0 porcelain lines. Beatnik `3c7d4a8`
  "canopy_profiling O9: dense_key_classify from Beatnik, stage-3 probe keys",
  logged by every SMS job (dirty 11 files, none compiled: `.claude/settings.json`
  and ten untracked notes, install logs and scripts).
- **Toolchain.** As O5: `canopy@develop +profiling profiling_level=2`,
  cce@20.0.0, dev env `~/spack_envs/tuolumne_beatnik`, `profile.local.sh`
  (spack mode). Canopy standalone: `build-profiling/` under
  `tuolumne_trilinos`; the six stems `Canopy_Test_{DownwardSweep,MultiSolve,
  CartesianTaylorSolve}_MPI_{SERIAL,HIP}` built in 13 min 21 s on the login
  node.
- **Install: one.** 10:20:04–10:31:26, **11 min 22 s** wall, rc 0 (Beatnik
  10 min 50 s, Canopy re-staged in 31 s). Every `.cpp` under `src tests
  examples` was touched first and `HIPCC_*_FLAGS_APPEND` unset
  (`systems/tuolumne/claude.md` §3). `flux jobs` showed no job of this user
  queued or running. The installed `Canopy_Solver.hpp`,
  `Canopy_DownwardSweep.hpp`, `Beatnik_Params.hpp` and
  `Beatnik_FarFieldInterface.hpp` carry `dense_key_classify`, the installed
  `Canopy_Profiling.hpp` carries `ilist_s3_instrumentation`, and the installed
  probe binary carries the key string.
- **Configuration.** As O5: CartesianTaylor order 3, θ 0.3, `ncrit 8`,
  `m2l_op_count_cap 65536`, `canopy_report 0`. Every row passes
  `quantize_root_half_width=1,device_op_table_assembly=1,indexed_comm_plan=1`
  and `dense_key_classify=0|1` explicitly, through a `BEATNIK_CPS_SWEEP`
  override of `canopy_profiling_baseline.flux`, whose header and `launch()`
  binding are unmodified. `[fmmcost] header` echoes all four keys.

All SMS jobs `pdebug`, rc 0, no `SKIPPED` or `FAIL`, every `[cpb] LAUNCH` and
`[cpb] total wall ... rc=0` present. The reducer's count check
(`fmm_profile_reduce.py --format probe --states`) passed every `[cost]` row
with 0 excluded.

| job | name | node | rows (label level steps every) | launch walls | queue wait | job wall |
| --- | --- | --- | --- | --- | --- | --- |
| `f3f4ww3Lj8C7` | `canopy-cprof-o9-split` | 1047 | `CartesianTaylorSolve.matchesDirectSumThetaRef`, HIP np 1 and 4, 24 cores per rank | — | 0 s | 0.7 min |
| `f3f5F8QsVv9V` | `canopy-cprof-o9` | 1032 | Canopy stems + `.wrong_key` | — | 0 s | 10.9 min, **rc 1** (fixture, below) |
| `f3f5P5wFETHH` | `canopy-cprof-o9` | 1015 | same | — | 0 s | 11.0 min, **rc 1** (fixture, below) |
| `f3f5XBKwMwEw` | `canopy-cprof-o9` | 1028 | same | — | 0 s | 11.2 min, rc 0 |
| `f3f5F8ZgyeNT` | `beatnik_o9_hip_np1` | 1031 | `smsl5d0`, `smsl5d1` 5 300 25; `smsl4d1`, `smsl4d0` 4 1200 50 | 228 + 163 + 168 + 243 s | 0 s | 13.8 min |
| `f3f5F8i5FaoZ` | `beatnik_o9_hip_np4` | 1025 | same rows at np4 | 117 + 89 + 185 + 211 s | 1 s | 10.6 min |
| `f3f5F8riMQ47` | `beatnik_o9_serial_np1` | 1034 | `smsl4d1`, `smsl4d0` 4 500 25 | 798 + 862 s | 0 s | 28.1 min |
| `f3f5F8zS5fAF` | `beatnik_o9_serial_np4_d1` | 1020 | `smsl4d1` 4 500 25 | 1751 s | 0 s | 29.8 min |
| `f3f5F98vHYij` | `beatnik_o9_serial_np4_d0` | 1029 | `smsl4d0` 4 500 25 | 1773 s | 31 s | 30.0 min |

`d1` is the knob on (the dense table), `d0` off (the per-thread hash maps). In
each HIP job each arm goes first once, at L5 `d0` and at L4 `d1`, as O5's
did. O5 bases, all knob-on (`c1`): `f3eJ14annaAT` (HIP np1, node 1031),
`f3eJ14ijrioh` (HIP np4, 1016), `f3eJ14rqpo91` (SERIAL np1, 1043),
`f3eJ14zvJtBy` (SERIAL np4, 1025). The first Canopy test job and the five SMS
jobs were submitted together at 10:31:53, after the install; the two test-job
re-runs used the trilinos env and `build-profiling/` only. pdebug had room: no
job waited more than 31 s. The submit lines (the logs' `[cpb] submit =` line
does not show the override):

```
K=quantize_root_half_width=1,device_op_table_assembly=1,indexed_comm_plan=1
BEATNIK_CPB_SET=sms_hip_np1 BEATNIK_CPS_SWEEP="smsl5d0 5 1 300 25 HIP $K,dense_key_classify=0 400
smsl5d1 5 1 300 25 HIP $K,dense_key_classify=1 400
smsl4d1 4 1 1200 50 HIP $K,dense_key_classify=1 600
smsl4d0 4 1 1200 50 HIP $K,dense_key_classify=0 600" \
  flux batch --job-name=beatnik_o9_hip_np1 scripts/tuolumne/canopy_profiling_baseline.flux
# hip_np4: the same rows at np 4, estimates 300 300 500 500
# serial_np1: smsl4d1 / smsl4d0 4 1 500 25 SERIAL ..., estimate 1100 each
# serial_np4_d1 / _d0: one row each, 4 4 500 25 SERIAL ..., estimate 2300
```

**Decisions, made before this session and recorded here.**
- **Migrate-path reuse of the interaction list is out of scope.** Migrate is
  6.6 % of evaluations after O1, so it could save at most about 7 % of stage 3.
- **O5's comm-plan finalizer leftover (`commplan_finalize_m2l`) is out of
  scope.** It is not stage 3, and it is not in this install.
- **The profiling-only instrumentation is measured inside the stage-3 timer and
  not changed.** That is the demanded-key set (the merge) and the per-reason
  fallback counters (the remap). Both stay inside `ilist_s3_classify_pairs` on
  both paths. The off path keeps them verbatim; the dense path runs the same
  statements (below).
- **Raw `op_idx` order may change.** The unit cases compare operator columns
  matched by key, not by index.
- **Stage 3's time is split first** (sharded classify, serial merge, remap),
  with new level-2 timers and probe keys. The candidate is chosen from that
  split; the reasons are below.

**Decisions made in this task.**
- **The knob,** as O5's and O8's: Canopy `FmmConfig::dense_key_classify`,
  default **on**, beside `indexed_comm_plan`, reaching the sweep through
  `set_dense_key_classify()` in the `Solver` constructor; Beatnik
  `FmmParams::dense_key_classify`, default on, mapped in `buildConfig`; probe
  key `dense_key_classify=<0|1>`, echoed in `[fmmcost] header` after
  `indexed_comm_plan`; README "FMM tunables" row and the Canopy README
  `FmmConfig` row. Off is the hash-map classify, unchanged: the diff against
  `2eb2e72` adds lines and removes none, apart from an `if` around the old path.
- **Toggling neither dirties the interaction list nor empties the operator
  cache.** Both paths admit keys in the same order, so nothing built is stale.
  Switching off releases the dense table (12–14 MB); switching on reallocates
  it at the next build.
- **The dense table is shared, not per thread.** Its axes are those the basis
  keeps: `(max_depth + 1)` levels if `key_needs_level`, `2·m2l_key_dd_max + 1`
  dd values if `key_needs_dd`, and 65³ offsets. For CartesianTaylorBasis
  (level kept, dd dropped) at `max_depth` 10 that is 11 × 274 625 = **3.02 M
  four-byte slots, 12.1 MB per rank**; for LaplaceKernel 13 × 274 625 = 3.57 M,
  14.3 MB. The task text's figure of about 3.0 M × (2·`M2L_KEY_DD_MAX` + 1)
  assumed both axes. Per thread it would be 24 times that.
  - Each pair claims its key's slot with a compare-and-swap that stores
    `INT_MAX − p`, so the slot ends up holding the key's first pair index. The
    thread that replaces the 0 records the slot.
  - Pair indices rise through a slice and slices rise with the thread, so
    after a thread's first sighting of a key its later pairs do a plain
    relaxed load. A store happens only when a pair precedes the slot's holder.
  - The merge sorts the distinct slots by first pair index, admits them under
    the column cap in that order and writes each slot's global op index back.
    The remap reads it; then every claimed slot is reset to 0. A build
    interrupted between the classify and the reset leaves a dirty flag, which
    makes the next build re-zero the table.
  - A canonical key outside the table throws after the parallel region, which
    a basis whose `canonicalize_key` disagrees with its `key_needs_*` flags
    would cause.
- **The admission order is the hash path's own, so `op_idx` is identical, by
  construction.** The hash-map merge meets each key first in the lowest
  thread whose slice holds it, at its first position there. The slices are
  contiguous in pair order, so that is the key's first occurrence in pair
  order, independent of the thread count. The task text's "depends on the
  thread count" does not hold. The unit cases compare by key and do not assert
  raw `op_idx` equality.
- **A fourth level-2 key, `ilist_s3_instrumentation`, is a departure** from
  "the three sub-timer keys". It times the demanded-key set on the dense path
  only, nested in `ilist_s3_merge`. On the hash path the set is filled inside
  the merge loop and cannot be timed apart without changing it, so the key
  reads 0 there. It is the only direct measurement of the instrumentation's
  cost. It is reducer-safe in the same way as the other three.
- **No level-6 rows.** The tree is unchanged.
- **The milestone tier is not run** (V1 deferred), and `kTauA` is untouched.

**The stage-3 split, and why the dense table.**
- **Before choosing: a Canopy-only split job** (`f3f4ww3Lj8C7`,
  `scripts/tuolumne/run_o9_split.flux`, on `2eb2e72`). It ran
  CartesianTaylorSolve's θ = 0.3 arm on HIP, the Canopy fixture nearest the
  SMS (CartesianTaylorBasis p 3, `ncrit 8`, 8640 particles), with the SMS's
  host threading: 24 cores per rank, `OMP_NUM_THREADS=24`. It needed no
  Beatnik install. Per interaction-list build:

  | np | stage 3 | sharded classify | serial merge | remap |
  | --- | --- | --- | --- | --- |
  | 1 | 305–396 ms | 283–375 ms (93–95 %) | 11–12 ms (3–4 %) | 2 ms |
  | 4 | 290 ms | 282 ms (97 %) | 5 ms (2 %) | 1 ms |

- **O5's SMS rows had already said where in the classify the time goes.** At
  L4 HIP np1, stage 3 doubles along the trajectory (15 → 31 ms per
  evaluation) while the pair count stays near 170 k and the distinct-key
  count rises from 10.5 k to 27.7 k, from 91 to 182 ns per pair. The classify
  scales with the keys, not the pairs. That points at the per-key work:
  - a hash-map node allocated, and later freed, per (thread, distinct key)
    inside the 24-thread parallel region;
  - a merge whose work is the sum over threads of each thread's distinct keys.

  The dense table removes the per-pair hash and every per-key allocation in
  the parallel region, and turns the merge into a sort of the distinct keys.
  The other two candidates cover less:
  - classification on the device would need the same de-duplication with
    device atomics, while stages 4 and 5 consume the result on the host;
  - a sort-unique merge alone addresses the merge, 2–4 % of the split.
- **The SMS's own split (off arm) puts more in the merge than the fixture
  did.** The dense table covers both parts. Summed per run, in seconds; the
  fourth column is the merge's demanded-key set; "outside" is stage 3 less
  its three parts:

  | run | stage 3 off | shard | merge | remap | outside | stage 3 on | shard | merge (demanded) | remap | outside |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | L4 HIP np1 | 84.30 | 44.34 (53 %) | 25.00 (30 %) | 1.72 | 13.24 (16 %) | 23.99 | 12.96 | 9.79 (6.63) | 1.21 | 0.03 |
  | L4 HIP np4 | 21.90 | 9.37 (43 %) | 9.59 (44 %) | 0.95 | 1.99 (9 %) | 9.28 | 3.97 | 4.44 (2.95) | 0.85 | 0.02 |
  | L5 HIP np1 | 64.04 | 42.36 (66 %) | 12.36 (19 %) | 1.41 | 7.91 (12 %) | 24.48 | 19.82 | 3.72 (2.77) | 0.91 | 0.03 |
  | L5 HIP np4 | 24.68 | 15.03 (61 %) | 5.13 (21 %) | 0.48 | 4.04 (16 %) | 7.25 | 4.88 | 2.00 (1.31) | 0.36 | 0.01 |
  | L4 SERIAL np1 | 31.87 | 21.97 (69 %) | 6.55 (21 %) | 0.49 | 2.86 (9 %) | 8.83 | 5.96 | 2.38 (1.60) | 0.47 | 0.02 |
  | L4 SERIAL np4 | 13.19 | 7.42 (56 %) | 3.02 (23 %) | 0.45 | 2.30 (17 %) | 3.99 | 2.09 | 1.51 (0.96) | 0.36 | 0.03 |

  The off path's "outside" is the per-thread maps' construction and
  destruction (24 maps, about 4 k buckets reserved each, and every node
  freed). It vanishes on the dense path.

**Signatures.**
- Canopy: `FmmConfig::dense_key_classify` (`bool`, default `true`,
  `src/Canopy_Solver.hpp`); `DownwardSweep::set_dense_key_classify(bool)` and
  `dense_key_classify()`; the diagnostic surface
  `DownwardSweep::m2l_interaction_list()` returning `m2l_interaction_list_type`
  (the non-shared and shared CSRs, `sh_depth_offsets`, the fallback tables and
  their per-depth offsets); private `_dense_key_classify`, `_s3_key_slots`
  (`std::unique_ptr<std::atomic<int>[]>`), `_s3_key_slots_size`,
  `_s3_key_slots_dirty`, `_s3_thread_new_slots`. Kokkos labels
  `ilist_s3_classify_dense` and `ilist_s3_remap_dense` on the dense path.
- Canopy timer keys (`Canopy_Profiling.hpp`, level 2,
  `CANOPY_SCOPED_TIMER_DETAILED`, in the `build_interaction_list_device()`
  table): `ilist_s3_classify_shard`, `ilist_s3_merge`, `ilist_s3_remap` on
  both paths (`TIMER_ILIST_S3_{CLASSIFY_SHARD,MERGE,REMAP}`), and
  `ilist_s3_instrumentation` (`TIMER_ILIST_S3_INSTRUMENTATION`) on the dense
  path in a profiling build only.
- Canopy tests: `CachingFixture<MS, ES, KernelT = Kernel>` with
  `explicit CachingFixture( double softening = 0.0 )`, now pushing the root
  half-width; `DownwardSweepCaching.denseKeyClassify{Laplace,CartesianTaylor}`.
- Beatnik: `FmmParams::dense_key_classify` (`bool`, default `true`) after
  `indexed_comm_plan` in `src/Beatnik_Params.hpp`, mapped in `buildConfig`.
- Probe: key `dense_key_classify=<0|1>` (default `FmmParams{}`'s), echoed in
  the header. `kCanopyKeys` gained the four keys above as level-2 keys, after
  `ilist_s3_classify_pairs`. No existing `[cost]` field changed.
- Reducer: `ILIST_S3_SPLIT` names the four keys, in neither `TIMED_MAINT`
  tuple, since they nest in `ilist_s3_classify_pairs` under `ff_solve`.
  `--self-test` gains a case: a row with the keys has the same untimed
  maintenance as one without, and both reduce. `--self-test` passes, and O5's
  HIP np4 log reduces byte-identically to the pre-O9 reducer's output.

**Canopy unit cases.** `DownwardSweepCaching.denseKeyClassify{Laplace,
CartesianTaylor}` (`tests/tstDownwardSweep.hpp`) build one tree's interaction
list through two sweeps, knob off and on, and compare:
- the non-shared and shared CSRs element for element (the same (target,
  source) pairs in the same order);
- the canonical key each pair's `op_idx` names, or "none" for a fallback pair;
- the fallback targets, sources and per-depth slices;
- the operator table, column for column, matched by key
  (`countOpTableMismatches`);
- the fallback pair count, the demanded count and the two fallback-reason
  counts.

The steps are: the default cap; a rebuild on the same dense table (a slot left
unreset would hand it a stale op index); a count cap of half the key count,
where which keys get a column depends on admission order (at np 1, 306 of 612
keys and 505 fallback pairs under LaplaceKernel); then the knob off and back
on, on the dense sweep. LaplaceKernel keeps dd and drops the level;
CartesianTaylorBasis keeps the level and drops dd, so the two cover both axes.

**Canopy tests, job `f3f5XBKwMwEw`: all PASS.** `DownwardSweep`, `MultiSolve`
and `CartesianTaylorSolve` at SERIAL np 1–6 and HIP np 1–4: all 30 entries
`completed` within budget, `### overall rc=0 ###`. Both new cases are `[ OK ]`
31 times, on every rank of every DownwardSweep entry (21 SERIAL + 10 HIP
ranks). The largest budget margin is DownwardSweep HIP np 2, 8.64 s against
12.

**Broken-build check, by hand, not committed.** `Canopy_Test_DownwardSweep_MPI_SERIAL.wrong_key`
was built from a source whose dense merge hands the first admitted key a wrong
canonical key (`kk + 1`, one key of the classification). The source was then
restored and the real binary rebuilt. It ran on the two dense-key cases at
np 1 and 2. **It fails as required:** rc 1 at both, 5 and 10 `[  FAILED  ]`
lines. The failures are at the per-pair key comparison
(`tstDownwardSweep.hpp:1564`, "nonshared pair keys") and the operator-table
comparison (`:1569`), at every step from the default cap on.

**Bugs only running revealed.**
- **CachingFixture could not host a CartesianTaylorBasis sweep.** Two test
  jobs died on CartesianTaylorBasis preconditions in `build_m2l_operators`,
  each a different abort, both in the new CartesianTaylor case. The Laplace
  case and the other two stems passed in both.
  - `f3f5F8QsVv9V`: `M2LKernelParams::softening` must be positive. Fixed in
    `7e24cca`: the fixture hands both sweeps a softening (1e-3, the two-scale
    fixture's) before `setup()`.
  - `f3f5P5wFETHH`: `unit_w[max_d]` is zero until something calls
    `set_root_half_width`. Fixed in `1cbbf4c`: the fixture pushes the
    builder's width, as `Solver::_push_root_half_width` does. Both
    preconditions are what `TwoScaleFixture` already sets.

  Only `tests/` changed, so the SMS binary was unaffected and the install
  stands. Each re-run rebuilt `DownwardSweep` and its `.wrong_key` copy. The
  broken binary's two earlier runs also aborted in the CartesianTaylor case
  (rc 134), after its Laplace case had failed at the two comparisons; only the
  third run's rc 1 is clean.
- **The merge matters on the SMS, not on the fixture.** It is 19–44 % of the
  off path's stage 3 on the SMS (table above), against 2–4 % on the Canopy
  fixture. Up to 16 % more sits outside the three parts (the maps' setup and
  teardown). The fixture is a volume distribution, so every slice sees most
  keys and the per-pair classify dominates. The SMS is a sphere surface, with
  fewer pairs per key.
- **The demanded-key set is now a large part of the profiling build's stage
  3.** On the dense path it is a median 11.1 % (L5 np1), 17.6 % (L5 np4),
  29.3 % (L4 np1) and 32.6 % (L4 np4) of stage 3 per state, and 16.7 % / 23.2 %
  on SERIAL. Summed, it is 1.3–6.6 s per HIP run, 0.8–3.1 ms per evaluation at
  L4 np1. It is under `CANOPY_ENABLE_PROFILING`, so a production build does
  not pay it, and a profiling build's stage 3 overstates production's by about
  that much.
- **Some of the step-wall saving lies outside stage 3.** Same job, same node,
  so it is the knob's, but it is not in the stage-3 timer. Stage 3's own
  saving is 80 % (L4 np1), 65 % (L5 np1), 72 % (L5 np4) and 47 % (L4 np4) of
  the run's step-wall saving.
  - The rest is mainly `dn_build_ilist` outside its stage timers (19.45 →
    13.04 s at L4 np1, 16.56 → 8.15 at L5 np1).
  - Host phases that allocate also fall: `commplan_finalize_m2l` (35.78 →
    28.04 s at L5 np1, 18.15 → 16.79 at L4 np1), `ilist_s5_csr_build` (3.79 →
    1.96 s at L5 np1) and `ilist_s4_op_table_copy` (3.62 → 1.60 s at L5 np1).
  - This fits less heap churn: the off path allocates and frees one map node
    per (thread, distinct key) per evaluation, across 24 thread arenas.
    Nothing here measures the allocator, so the mechanism is not proven. The
    np4 runs show it less.
- **The step-1 launch-order effect again** (O8, O5). At L5 the off arm ran
  first, and its step 1 is 1.489 s at np1 and 1.414 s at np4, against O5's
  1.029 and 0.817.

**The instrumentation's cost.**
- **The demanded-key set**, measured directly on the dense path
  (`ilist_s3_instrumentation`): the shares above, 11–33 % of the dense stage 3
  (median per state) and 1.3–6.6 s per HIP run. On the hash path it runs
  inside the merge loop and is not separable. There it does one insert per
  (thread, distinct key), not per distinct key, so it costs at least as much,
  and it is bounded above by the whole off-path merge (5.1–25.0 s per HIP run).
- **The fallback-reason counters** run fused in the remap on both paths: a
  branch per pair, taken only by fallback pairs (0.2–2.8 % of the SMS's
  pairs). They are bounded by the remap's total, 0.36–1.21 s per run on the
  dense path and 0.45–1.72 s on the hash path, 4–9 % of the dense stage 3.
  Separating them would need a second pass over the pairs, which would change
  them.

**Results.**
- **Gain (on against off, same job).** Summed SMS step wall:
  - L4 HIP np1 **−31.7 %** (237.3 → 162.2 s), np4 **−13.2 %** (201.7 →
    175.1 s);
  - L5 HIP np1 **−28.0 %** (216.7 → 156.1 s), np4 **−23.2 %** (104.0 →
    79.9 s).

  Per state after step 1: L4 np1 −15.4 to −35.8 %, np4 −10.7 to −15.0 %; L5
  np1 −25.7 to −30.1 %, np4 −21.7 to −24.2 %. All four HIP runs clear T3's
  run-level threshold (0.6 % L4, 1.7 % L5), and **every HIP state after step 1
  clears the per-state threshold** (9 % L4, 14 % L5). Step 1 is not claimed:
  it is −4.3 / −4.2 % at L4 (where `d1` ran first) and −44.0 / −39.2 % at L5
  (where `d0` ran first), so it carries the launch-order effect.

  SERIAL is not claimed. np1 is −8.1 % in the same job, but its per state
  ranges from −25.6 to +26.9 %. np4 is −1.3 % over two jobs on two nodes.
  Stage 3 itself falls 72.3 % and 69.8 % there, but it is 3.7 % and 0.8 % of
  the SERIAL step.
- **The targeted phase.** `ilist_s3_classify_pairs` per evaluation, median
  over each run's states, off → on:
  - L4 HIP np1 24.20 → **6.95 ms**, np4 6.18 → **2.82 ms**;
  - L5 HIP np1 71.26 → **27.23 ms**, np4 27.80 → **8.12 ms**;
  - SERIAL np1 21.10 → 5.90 ms, np4 8.87 → 2.66 ms.

  Summed per run: −71.5 % (L4 np1), −57.6 % (L4 np4), −61.8 % (L5 np1),
  −70.6 % (L5 np4). Per state: −63 to −74 %, −37 to −60 %, −61 to −63 % and
  −55 to −72 %. The task's O5 baseline per evaluation was 22.8, 6.1, 70.9 and
  26.4 ms.
- **The new keys: the three sub-timer keys print a non-sentinel value in
  every `[cost]` row.** Both arms of all six runs: 3 keys × 236 rows, 0
  sentinels. `ilist_s3_instrumentation` reads 0 in every off-arm row and is
  positive in every on-arm row.
- **Accuracy: bit-identical.** `[acc]` is identical, as printed, to O5's
  knob-on value at **every** state of **every** run, in **both** arms: 25
  states × 2 HIP runs at L4, 13 × 2 at L5, 21 × 2 SERIAL. Per-level maxima are
  unchanged and not above the guard: L4 **1.4025e-3**, SERIAL's 500 steps
  **1.1338e-3**, L5 **1.2115e-3**. No state moved, so V1 is not triggered by
  O9.
- **Failure direction (off against O5's on).**
  - **`[acc]`:** bit-identical at every state.
  - **Targeted phase:** summed stage 3 off against O5 is +4.0 % (L4 np1),
    +1.3 % (L4 np4), +0.6 % (L5 np1) and +3.2 % (L5 np4) on HIP; +13.2 % and
    +5.9 % on SERIAL np1 and np4. The gain vanishes with the knob off.
  - **Step wall, per state after step 1:** within T3's 9 % / 14 % at every HIP
    state but one. L5 np1 +1.6 to +6.0 %, np4 +0.9 to +4.2 %; L4 np4 −7.7 to
    −4.3 %; L4 np1 −9.6 to −1.8 %, where step 400 (−9.6 %) is outside.
  - **Step wall, run level:** L5 np1 +4.9 % and np4 +3.1 %, outside T3's
    1.7 %; L4 np1 −4.7 % and np4 −6.1 %, outside 0.6 %, in both directions,
    as O1's, O8's and O5's controls were.
  - **Where the L4 difference sits.** Not in stage 3 (+4.0 %, +1.3 %) but in
    the tree builds: `builder_build` −28.5 % and `maint_compare_build` −27.8 %
    at L4 np1, which ran on O5's node (1031); −16.1 % and −16.2 % at np4
    (1025 against 1016). O9 touches neither. O5 recorded the same two phases
    moving 13–25 % between arms with no consistent sign.
  - **SERIAL, cross-job:** np1 d0 against O5 +8.7 % run level (per state
    −16.5 to +28.3 %), np4 −6.1 %.
- **Post-O9 shares** (medians of `3 × phase / step_wall` over each knob-on
  run's `[cost]` rows, HIP; off arm in brackets ( ), O5's knob-on in [ ]):

  | target | L4 np1 | L4 np4 | L5 np1 | L5 np4 |
  | --- | --- | --- | --- | --- |
  | `ilist_s3_classify_pairs` (O9) | 14.5 (34.8) [31.4] | 5.4 (11.1) [10.2] | 15.3 (29.3) [30.4] | 8.9 (23.7) [23.6] |
  | `dn_build_ilist` | 28.0 (49.4) [43.9] | 11.2 (18.0) [17.2] | 29.3 (44.9) [44.1] | 15.4 (30.2) [30.5] |
  | `dn_build_ilist` outside its stage timers | 8.3 (8.6) [8.2] | 4.1 (4.4) [4.8] | 5.1 (7.5) [4.9] | 3.5 (3.6) [3.6] |
  | `ilist_s4_op_table_copy` | 1.8 (1.7) [2.0] | 0.9 (0.9) [0.9] | 1.0 (1.6) [2.5] | 0.7 (0.8) [0.9] |
  | `ff_maintain` | 43.3 (30.9) [33.2] | 33.1 (31.7) [33.1] | 50.4 (40.4) [40.6] | 43.3 (35.4) [36.0] |
  | `comm_plan_build` | 23.8 (17.4) [16.5] | 7.0 (6.3) [5.9] | 34.8 (29.4) [28.1] | 17.8 (14.5) [14.9] |
  | `commplan_finalize_m2l` | 9.9 (7.5) [7.2] | 2.6 (2.3) [2.2] | 18.4 (17.0) [15.0] | 7.8 (6.7) [6.7] |
  | `maint_compare_build` | 6.1 (4.1) [5.4] | 8.4 (8.1) [9.1] | 2.8 (1.7) [2.4] | 6.4 (5.1) [5.1] |
  | `maint_sweep_setup` | 6.3 (4.5) [4.9] | 4.7 (4.3) [4.4] | 8.3 (6.1) [6.5] | 5.9 (5.0) [5.0] |
  | `m2l_kernel` | 10.8 (7.3) [7.0] | 6.1 (5.2) [5.0] | 8.6 (6.3) [6.6] | 7.9 (6.1) [6.2] |
  | downward outside the ilist, M2L and L2P (O10) | 3.7 (2.9) [3.1] | 9.8 (10.1) [10.4] | 1.5 (1.1) [1.1] | 5.9 (5.8) [6.0] |
  | adapter phases + `ff_diagnostics` (O6) | 4.0 (2.9) [3.5] | 14.0 (12.3) [11.8] | 6.1 (4.2) [4.4] | 10.3 (8.3) [8.1] |

  On SERIAL, stage 3 is 1.2 (3.7) [3.6] % of the step at np1 and 0.2 (0.8)
  [0.7] % at np4. The adapter phases are 67.8 % and 93.4 %.

**Per-state numbers.** `d1 vs d0` is within one job (two jobs for SERIAL
np4); `d0 vs O5` is the failure direction. s3 is `ilist_s3_classify_pairs` per
evaluation; shard/merge/remap are its three parts; "demanded" is
`ilist_s3_instrumentation`, inside the merge. `[acc]` is the knob-on value.
`=` means `d0`, `d1` and O5 agree to every printed digit.

**L4_HIP_np1** — summed step wall O5 249.1 s, d0 237.3 s, d1 162.2 s (d1 vs d0 -31.7 %; d0 vs O5 -4.7 %). Summed `ilist_s3_classify_pairs`: O5 81.07 s, d0 84.30 s, d1 23.99 s (-71.5 %); shard/merge/remap d0 44.34/25.00/1.72 s, d1 12.96/9.79/1.21 s, demanded set (d1) 6.632 s. Sentinel sub-timer values: 0.

| step | O5 s/step | d0 s/step | d1 s/step | d1 vs d0 | d0 vs O5 | s3/eval O5 → d0 → d1 (ms) | shard/merge/remap d0 (ms) | shard/merge/remap d1 (ms) | demanded d1 (ms) | `[acc]` (d1) | vs O5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.366 | 0.332 | 0.318 | -4.3 % | -9.2 % | 15.05 → 18.98 → 6.95 | 12.04/4.52/0.76 | 3.88/1.36/0.29 | 0.893 | 1.1338e-03 | = |
| 50 | 0.145 | 0.134 | 0.114 | -15.4 % | -7.3 % | 13.85 → 13.78 → 4.87 | 8.52/3.65/0.36 | 3.26/1.29/0.31 | 0.830 | 1.1144e-03 | = |
| 100 | 0.163 | 0.153 | 0.110 | -28.5 % | -5.6 % | 16.83 → 17.12 → 5.29 | 10.72/3.93/0.37 | 3.67/1.30/0.32 | 0.831 | 1.0380e-03 | = |
| 150 | 0.168 | 0.159 | 0.112 | -29.4 % | -5.8 % | 17.65 → 17.84 → 5.35 | 11.14/3.95/0.37 | 3.71/1.32/0.32 | 0.841 | 1.0114e-03 | = |
| 200 | 0.166 | 0.159 | 0.113 | -28.8 % | -4.7 % | 16.73 → 17.57 → 5.29 | 10.90/3.97/0.37 | 3.65/1.31/0.33 | 0.849 | 8.7885e-04 | = |
| 250 | 0.153 | 0.142 | 0.103 | -27.2 % | -7.5 % | 15.38 → 15.19 → 4.84 | 9.20/3.74/0.36 | 3.26/1.27/0.31 | 0.840 | 8.1017e-04 | = |
| 300 | 0.149 | 0.138 | 0.102 | -26.1 % | -7.4 % | 14.35 → 14.17 → 4.60 | 8.53/3.62/0.35 | 3.05/1.25/0.30 | 0.822 | 8.5650e-04 | = |
| 350 | 0.159 | 0.146 | 0.110 | -25.1 % | -8.1 % | 15.05 → 15.23 → 4.96 | 9.05/3.92/0.39 | 3.26/1.33/0.31 | 0.874 | 9.4444e-04 | = |
| 400 | 0.159 | 0.144 | 0.110 | -23.8 % | -9.6 % | 14.49 → 14.08 → 4.85 | 7.94/4.10/0.35 | 2.98/1.56/0.30 | 1.028 | 1.0679e-03 | = |
| 450 | 0.160 | 0.151 | 0.113 | -25.1 % | -5.8 % | 13.77 → 15.09 → 4.97 | 8.26/4.37/0.36 | 2.89/1.77/0.30 | 1.159 | 4.5554e-04 | = |
| 500 | 0.169 | 0.157 | 0.116 | -26.3 % | -7.4 % | 15.78 → 15.98 → 5.36 | 8.43/5.05/0.38 | 2.95/2.09/0.32 | 1.379 | 1.1160e-03 | = |
| 550 | 0.195 | 0.186 | 0.132 | -28.9 % | -4.5 % | 18.75 → 20.05 → 6.19 | 10.29/6.31/0.47 | 3.17/2.70/0.32 | 1.845 | 1.1877e-03 | = |
| 600 | 0.217 | 0.209 | 0.144 | -31.3 % | -3.9 % | 22.78 → 24.20 → 6.91 | 12.69/7.20/0.51 | 3.61/2.95/0.34 | 2.026 | 8.1949e-04 | = |
| 650 | 0.238 | 0.230 | 0.151 | -34.1 % | -3.3 % | 26.66 → 28.26 → 7.42 | 14.73/8.28/0.57 | 3.91/3.14/0.36 | 2.139 | 6.6914e-04 | = |
| 700 | 0.232 | 0.224 | 0.147 | -34.5 % | -3.3 % | 26.10 → 27.78 → 7.44 | 14.16/8.44/0.59 | 3.77/3.32/0.35 | 2.286 | 6.2743e-04 | = |
| 750 | 0.236 | 0.228 | 0.149 | -34.6 % | -3.4 % | 27.34 → 28.63 → 7.78 | 14.49/8.86/0.58 | 3.87/3.55/0.35 | 2.435 | 7.5714e-04 | = |
| 800 | 0.229 | 0.221 | 0.144 | -35.1 % | -3.5 % | 26.48 → 27.94 → 7.54 | 13.93/8.78/0.58 | 3.74/3.45/0.35 | 2.350 | 1.4025e-03 | = |
| 850 | 0.246 | 0.236 | 0.153 | -35.1 % | -3.7 % | 29.01 → 30.13 → 8.19 | 14.81/9.69/0.56 | 3.92/3.91/0.36 | 2.664 | 7.7219e-04 | = |
| 900 | 0.238 | 0.228 | 0.147 | -35.8 % | -3.9 % | 28.65 → 29.60 → 8.06 | 14.80/9.33/0.52 | 3.92/3.77/0.37 | 2.551 | 8.9084e-04 | = |
| 950 | 0.251 | 0.246 | 0.160 | -34.9 % | -1.8 % | 28.54 → 30.98 → 8.24 | 15.17/9.78/0.56 | 4.03/3.83/0.37 | 2.611 | 9.3676e-04 | = |
| 1000 | 0.246 | 0.237 | 0.153 | -35.3 % | -3.7 % | 28.61 → 29.99 → 7.86 | 14.77/9.40/0.56 | 3.79/3.71/0.35 | 2.546 | 8.6207e-04 | = |
| 1050 | 0.256 | 0.246 | 0.159 | -35.6 % | -3.7 % | 29.77 → 31.25 → 8.07 | 15.41/9.75/0.58 | 3.89/3.81/0.36 | 2.590 | 7.4657e-04 | = |
| 1100 | 0.278 | 0.264 | 0.173 | -34.4 % | -4.9 % | 32.80 → 33.46 → 9.17 | 16.37/10.62/0.58 | 4.34/4.45/0.38 | 3.079 | 1.1242e-03 | = |
| 1150 | 0.263 | 0.253 | 0.165 | -35.0 % | -3.7 % | 30.54 → 31.99 → 8.50 | 15.72/10.10/0.55 | 3.96/4.17/0.37 | 2.861 | 1.0894e-03 | = |
| 1200 | 0.260 | 0.249 | 0.160 | -35.6 % | -4.0 % | 30.56 → 31.58 → 8.17 | 15.51/9.87/0.58 | 3.80/4.01/0.35 | 2.779 | 9.6332e-04 | = |

**L4_HIP_np4** — summed step wall O5 214.9 s, d0 201.7 s, d1 175.1 s (d1 vs d0 -13.2 %; d0 vs O5 -6.1 %). Summed `ilist_s3_classify_pairs`: O5 21.61 s, d0 21.90 s, d1 9.28 s (-57.6 %); shard/merge/remap d0 9.37/9.59/0.95 s, d1 3.97/4.44/0.85 s, demanded set (d1) 2.948 s. Sentinel sub-timer values: 0.

| step | O5 s/step | d0 s/step | d1 s/step | d1 vs d0 | d0 vs O5 | s3/eval O5 → d0 → d1 (ms) | shard/merge/remap d0 (ms) | shard/merge/remap d1 (ms) | demanded d1 (ms) | `[acc]` (d1) | vs O5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.453 | 0.529 | 0.507 | -4.2 % | +16.7 % | 6.15 → 6.06 → 3.85 | 3.17/1.97/0.32 | 1.40/0.86/0.22 | 0.555 | 1.1338e-03 | = |
| 50 | 0.132 | 0.125 | 0.108 | -13.0 % | -5.9 % | 4.43 → 4.48 → 2.05 | 2.27/1.63/0.24 | 1.05/0.77/0.23 | 0.490 | 1.1144e-03 | = |
| 100 | 0.137 | 0.129 | 0.112 | -13.5 % | -5.5 % | 4.85 → 4.91 → 2.17 | 2.56/1.72/0.24 | 1.15/0.78/0.23 | 0.497 | 1.0380e-03 | = |
| 150 | 0.139 | 0.131 | 0.114 | -13.0 % | -6.2 % | 4.91 → 5.04 → 2.18 | 2.64/1.72/0.26 | 1.17/0.78/0.23 | 0.491 | 1.0114e-03 | = |
| 200 | 0.143 | 0.133 | 0.118 | -11.2 % | -6.5 % | 4.82 → 4.96 → 2.14 | 2.59/1.69/0.25 | 1.14/0.76/0.23 | 0.482 | 8.7885e-04 | = |
| 250 | 0.139 | 0.131 | 0.115 | -12.3 % | -5.6 % | 4.53 → 4.61 → 1.97 | 2.33/1.62/0.26 | 1.04/0.70/0.23 | 0.447 | 8.1017e-04 | = |
| 300 | 0.141 | 0.132 | 0.115 | -12.6 % | -6.3 % | 4.40 → 4.44 → 1.92 | 2.18/1.62/0.25 | 0.98/0.71/0.22 | 0.451 | 8.5650e-04 | = |
| 350 | 0.161 | 0.150 | 0.134 | -10.9 % | -6.8 % | 4.64 → 4.69 → 2.07 | 2.33/1.71/0.24 | 1.05/0.73/0.23 | 0.467 | 9.4444e-04 | = |
| 400 | 0.172 | 0.163 | 0.145 | -10.7 % | -5.4 % | 4.47 → 4.55 → 2.01 | 2.12/1.76/0.25 | 0.98/0.80/0.23 | 0.517 | 1.0679e-03 | = |
| 450 | 0.162 | 0.150 | 0.133 | -11.5 % | -7.0 % | 4.45 → 4.47 → 2.03 | 2.00/1.82/0.25 | 0.93/0.86/0.23 | 0.561 | 4.5554e-04 | = |
| 500 | 0.167 | 0.155 | 0.136 | -12.2 % | -6.9 % | 4.80 → 4.85 → 2.16 | 2.08/2.09/0.26 | 0.94/0.99/0.23 | 0.654 | 1.1160e-03 | = |
| 550 | 0.175 | 0.163 | 0.143 | -12.4 % | -7.2 % | 5.35 → 5.48 → 2.37 | 2.28/2.45/0.27 | 0.99/1.15/0.23 | 0.772 | 1.1877e-03 | = |
| 600 | 0.184 | 0.173 | 0.149 | -14.0 % | -5.7 % | 6.03 → 6.18 → 2.58 | 2.59/2.76/0.29 | 1.10/1.24/0.24 | 0.838 | 8.1949e-04 | = |
| 650 | 0.192 | 0.181 | 0.156 | -13.6 % | -5.7 % | 6.73 → 6.88 → 2.82 | 2.85/3.10/0.29 | 1.17/1.40/0.24 | 0.940 | 6.6914e-04 | = |
| 700 | 0.192 | 0.180 | 0.156 | -13.0 % | -6.4 % | 6.67 → 6.83 → 2.82 | 2.76/3.17/0.27 | 1.13/1.44/0.24 | 0.968 | 6.2743e-04 | = |
| 750 | 0.191 | 0.179 | 0.153 | -14.5 % | -6.5 % | 6.89 → 6.95 → 2.89 | 2.78/3.27/0.28 | 1.15/1.49/0.24 | 1.002 | 7.5714e-04 | = |
| 800 | 0.193 | 0.178 | 0.152 | -14.6 % | -7.5 % | 6.85 → 6.89 → 2.87 | 2.72/3.28/0.27 | 1.12/1.50/0.24 | 1.011 | 1.4025e-03 | = |
| 850 | 0.202 | 0.187 | 0.159 | -14.9 % | -7.7 % | 7.37 → 7.36 → 3.09 | 2.83/3.60/0.27 | 1.15/1.69/0.24 | 1.129 | 7.7219e-04 | = |
| 900 | 0.200 | 0.185 | 0.159 | -14.0 % | -7.5 % | 7.41 → 7.37 → 3.16 | 2.86/3.59/0.26 | 1.18/1.73/0.24 | 1.164 | 8.9084e-04 | = |
| 950 | 0.210 | 0.195 | 0.167 | -14.5 % | -6.9 % | 7.55 → 7.57 → 3.19 | 2.98/3.58/0.28 | 1.19/1.75/0.25 | 1.171 | 9.3676e-04 | = |
| 1000 | 0.203 | 0.190 | 0.165 | -13.3 % | -6.5 % | 7.08 → 7.06 → 2.95 | 2.77/3.37/0.28 | 1.14/1.56/0.24 | 1.053 | 8.6207e-04 | = |
| 1050 | 0.207 | 0.197 | 0.172 | -12.3 % | -4.8 % | 7.25 → 7.33 → 3.03 | 2.88/3.48/0.27 | 1.16/1.63/0.24 | 1.097 | 7.4657e-04 | = |
| 1100 | 0.220 | 0.210 | 0.178 | -15.0 % | -4.5 % | 7.90 → 8.04 → 3.25 | 3.20/3.76/0.28 | 1.22/1.78/0.25 | 1.195 | 1.1242e-03 | = |
| 1150 | 0.212 | 0.203 | 0.175 | -13.7 % | -4.3 % | 7.22 → 7.43 → 3.04 | 2.91/3.54/0.26 | 1.14/1.65/0.24 | 1.118 | 1.0894e-03 | = |
| 1200 | 0.218 | 0.206 | 0.177 | -14.1 % | -5.5 % | 7.41 → 7.55 → 3.07 | 2.96/3.56/0.28 | 1.15/1.67/0.25 | 1.137 | 9.6332e-04 | = |

**L5_HIP_np1** — summed step wall O5 206.5 s, d0 216.7 s, d1 156.1 s (d1 vs d0 -28.0 %; d0 vs O5 +4.9 %). Summed `ilist_s3_classify_pairs`: O5 63.64 s, d0 64.04 s, d1 24.48 s (-61.8 %); shard/merge/remap d0 42.36/12.36/1.41 s, d1 19.82/3.72/0.91 s, demanded set (d1) 2.769 s. Sentinel sub-timer values: 0.

| step | O5 s/step | d0 s/step | d1 s/step | d1 vs d0 | d0 vs O5 | s3/eval O5 → d0 → d1 (ms) | shard/merge/remap d0 (ms) | shard/merge/remap d1 (ms) | demanded d1 (ms) | `[acc]` (d1) | vs O5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.029 | 1.489 | 0.833 | -44.0 % | +44.8 % | 71.45 → 70.63 → 27.08 | 49.94/11.11/1.65 | 21.50/3.10/0.95 | 2.071 | 9.9253e-04 | = |
| 25 | 0.553 | 0.561 | 0.401 | -28.5 % | +1.6 % | 70.25 → 70.96 → 27.01 | 46.70/13.27/1.59 | 22.47/3.43/1.08 | 2.454 | 1.1482e-03 | = |
| 50 | 0.672 | 0.699 | 0.496 | -29.0 % | +3.9 % | 70.16 → 71.01 → 27.62 | 47.65/12.76/1.73 | 22.95/3.58/1.07 | 2.594 | 1.0225e-03 | = |
| 75 | 0.700 | 0.729 | 0.523 | -28.3 % | +4.1 % | 71.06 → 71.32 → 27.63 | 48.03/13.05/1.66 | 22.84/3.70/1.07 | 2.684 | 1.2115e-03 | = |
| 100 | 0.711 | 0.745 | 0.542 | -27.2 % | +4.7 % | 71.14 → 71.74 → 27.70 | 47.99/13.21/1.67 | 22.67/3.95/1.06 | 2.910 | 1.2073e-03 | = |
| 125 | 0.710 | 0.747 | 0.538 | -28.0 % | +5.2 % | 69.65 → 70.23 → 27.13 | 46.96/13.28/1.60 | 22.14/3.98/0.99 | 3.001 | 1.0647e-03 | = |
| 150 | 0.725 | 0.762 | 0.565 | -25.9 % | +5.1 % | 70.90 → 71.26 → 27.49 | 47.58/13.63/1.40 | 22.48/3.98/1.01 | 3.017 | 1.1266e-03 | = |
| 175 | 0.721 | 0.755 | 0.561 | -25.7 % | +4.7 % | 71.49 → 71.53 → 27.44 | 47.46/14.11/1.39 | 22.13/4.28/1.02 | 3.254 | 1.1143e-03 | = |
| 200 | 0.710 | 0.751 | 0.539 | -28.2 % | +5.7 % | 70.42 → 71.33 → 27.23 | 47.22/13.71/1.62 | 21.80/4.41/1.00 | 3.301 | 1.0901e-03 | = |
| 225 | 0.718 | 0.751 | 0.537 | -28.5 % | +4.5 % | 73.70 → 74.23 → 27.84 | 48.26/14.84/1.68 | 22.16/4.64/1.02 | 3.484 | 9.8452e-04 | = |
| 250 | 0.691 | 0.727 | 0.532 | -26.8 % | +5.2 % | 71.67 → 72.31 → 27.06 | 46.60/15.04/1.62 | 21.58/4.44/1.02 | 3.323 | 9.9999e-04 | = |
| 275 | 0.675 | 0.712 | 0.509 | -28.5 % | +5.5 % | 69.83 → 69.63 → 26.71 | 45.95/13.60/1.49 | 21.25/4.47/0.97 | 3.348 | 9.9609e-04 | = |
| 300 | 0.653 | 0.692 | 0.484 | -30.1 % | +6.0 % | 68.19 → 68.28 → 25.55 | 44.24/14.46/1.31 | 19.87/4.78/0.87 | 3.562 | 9.0339e-04 | = |

**L5_HIP_np4** — summed step wall O5 100.9 s, d0 104.0 s, d1 79.9 s (d1 vs d0 -23.2 %; d0 vs O5 +3.1 %). Summed `ilist_s3_classify_pairs`: O5 23.92 s, d0 24.68 s, d1 7.25 s (-70.6 %); shard/merge/remap d0 15.03/5.13/0.48 s, d1 4.88/2.00/0.36 s, demanded set (d1) 1.313 s. Sentinel sub-timer values: 0.

| step | O5 s/step | d0 s/step | d1 s/step | d1 vs d0 | d0 vs O5 | s3/eval O5 → d0 → d1 (ms) | shard/merge/remap d0 (ms) | shard/merge/remap d1 (ms) | demanded d1 (ms) | `[acc]` (d1) | vs O5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.817 | 1.414 | 0.860 | -39.2 % | +73.1 % | 21.05 → 21.42 → 9.69 | 14.37/4.94/0.55 | 5.80/1.95/0.39 | 1.262 | 9.9253e-04 | = |
| 25 | 0.260 | 0.263 | 0.203 | -23.0 % | +1.1 % | 22.44 → 22.98 → 7.48 | 14.50/4.96/0.45 | 5.18/1.89/0.41 | 1.218 | 1.1482e-03 | = |
| 50 | 0.304 | 0.307 | 0.236 | -23.1 % | +0.9 % | 25.25 → 25.92 → 7.83 | 16.10/5.37/0.49 | 5.42/2.02/0.39 | 1.310 | 1.0225e-03 | = |
| 75 | 0.321 | 0.324 | 0.250 | -22.9 % | +1.2 % | 25.88 → 26.47 → 7.99 | 16.42/5.50/0.49 | 5.51/2.07/0.40 | 1.338 | 1.2115e-03 | = |
| 100 | 0.335 | 0.341 | 0.265 | -22.2 % | +2.0 % | 26.30 → 27.14 → 8.08 | 16.79/5.53/0.51 | 5.55/2.13/0.40 | 1.382 | 1.2073e-03 | = |
| 125 | 0.343 | 0.351 | 0.271 | -22.7 % | +2.2 % | 26.36 → 27.50 → 8.03 | 16.82/5.54/0.54 | 5.45/2.18/0.40 | 1.413 | 1.0647e-03 | = |
| 150 | 0.353 | 0.359 | 0.277 | -22.8 % | +1.9 % | 27.21 → 27.93 → 8.13 | 17.08/5.64/0.61 | 5.53/2.19/0.41 | 1.432 | 1.1266e-03 | = |
| 175 | 0.353 | 0.359 | 0.281 | -21.7 % | +1.7 % | 27.23 → 27.80 → 8.22 | 16.96/5.64/0.56 | 5.54/2.27/0.41 | 1.496 | 1.1143e-03 | = |
| 200 | 0.355 | 0.363 | 0.283 | -22.0 % | +2.3 % | 27.62 → 28.34 → 8.20 | 17.18/5.85/0.55 | 5.45/2.33/0.40 | 1.548 | 1.0901e-03 | = |
| 225 | 0.354 | 0.369 | 0.282 | -23.5 % | +4.2 % | 28.73 → 29.68 → 8.35 | 17.80/6.17/0.57 | 5.57/2.37/0.40 | 1.573 | 9.8452e-04 | = |
| 250 | 0.351 | 0.365 | 0.276 | -24.2 % | +4.0 % | 28.39 → 29.19 → 8.31 | 17.46/6.17/0.55 | 5.50/2.41/0.39 | 1.602 | 9.9999e-04 | = |
| 275 | 0.346 | 0.359 | 0.273 | -24.0 % | +3.8 % | 27.32 → 28.36 → 8.12 | 16.92/6.06/0.52 | 5.32/2.40/0.39 | 1.604 | 9.9609e-04 | = |
| 300 | 0.339 | 0.353 | 0.271 | -23.3 % | +4.1 % | 26.29 → 27.80 → 7.84 | 16.42/5.96/0.52 | 5.06/2.38/0.39 | 1.592 | 9.0339e-04 | = |

**L4_SERIAL_np1** — summed step wall O5 770.9 s, d0 837.7 s, d1 770.1 s (d1 vs d0 -8.1 %; d0 vs O5 +8.7 %). Summed `ilist_s3_classify_pairs`: O5 28.16 s, d0 31.87 s, d1 8.83 s (-72.3 %); shard/merge/remap d0 21.97/6.55/0.49 s, d1 5.96/2.38/0.47 s, demanded set (d1) 1.595 s. Sentinel sub-timer values: 0.

| step | O5 s/step | d0 s/step | d1 s/step | d1 vs d0 | d0 vs O5 | s3/eval O5 → d0 → d1 (ms) | shard/merge/remap d0 (ms) | shard/merge/remap d1 (ms) | demanded d1 (ms) | `[acc]` (d1) | vs O5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.355 | 1.825 | 1.512 | -17.2 % | +34.6 % | 14.25 → 15.60 → 6.49 | 10.38/4.06/0.30 | 3.55/1.34/0.31 | 0.866 | 1.1338e-03 | = |
| 25 | 1.424 | 1.755 | 1.392 | -20.6 % | +23.2 % | 17.30 → 19.96 → 5.46 | 14.24/4.07/0.31 | 3.79/1.36/0.31 | 0.869 | 1.1244e-03 | = |
| 50 | 1.435 | 1.787 | 1.417 | -20.7 % | +24.6 % | 17.60 → 20.36 → 5.52 | 14.47/4.09/0.31 | 3.85/1.35/0.32 | 0.869 | 1.1144e-03 | = |
| 75 | 1.445 | 1.854 | 1.402 | -24.4 % | +28.3 % | 18.84 → 21.44 → 5.76 | 15.31/4.18/0.32 | 4.06/1.37/0.32 | 0.886 | 1.0797e-03 | = |
| 100 | 1.613 | 1.885 | 1.403 | -25.6 % | +16.9 % | 19.36 → 22.40 → 5.99 | 16.06/4.05/0.34 | 4.32/1.34/0.33 | 0.857 | 1.0380e-03 | = |
| 125 | 1.760 | 1.470 | 1.424 | -3.1 % | -16.5 % | 19.32 → 22.22 → 6.04 | 15.94/4.15/0.33 | 4.32/1.39/0.33 | 0.902 | 1.0660e-03 | = |
| 150 | 1.598 | 1.815 | 1.408 | -22.4 % | +13.6 % | 19.22 → 22.24 → 5.90 | 15.81/4.24/0.33 | 4.17/1.40/0.32 | 0.922 | 1.0114e-03 | = |
| 175 | 1.582 | 1.528 | 1.312 | -14.1 % | -3.5 % | 19.56 → 22.20 → 5.91 | 15.64/4.18/0.32 | 4.21/1.37/0.32 | 0.899 | 9.5737e-04 | = |
| 200 | 1.603 | 1.786 | 1.409 | -21.1 % | +11.4 % | 19.26 → 21.97 → 5.88 | 15.62/4.03/0.32 | 4.16/1.39/0.32 | 0.933 | 8.7885e-04 | = |
| 225 | 1.689 | 1.734 | 1.505 | -13.2 % | +2.7 % | 18.72 → 21.62 → 5.63 | 15.20/4.06/0.31 | 3.99/1.32/0.31 | 0.883 | 8.6536e-04 | = |
| 250 | 1.461 | 1.434 | 1.717 | +19.7 % | -1.8 % | 20.34 → 20.83 → 5.44 | 14.70/3.95/0.31 | 3.71/1.42/0.30 | 0.975 | 8.1017e-04 | = |
| 275 | 1.405 | 1.417 | 1.797 | +26.9 % | +0.8 % | 18.24 → 19.76 → 5.26 | 14.02/3.75/0.30 | 3.61/1.35/0.30 | 0.896 | 8.3881e-04 | = |
| 300 | 1.440 | 1.410 | 1.588 | +12.7 % | -2.1 % | 18.15 → 20.17 → 5.35 | 14.22/3.87/0.30 | 3.69/1.35/0.30 | 0.901 | 8.5650e-04 | = |
| 325 | 1.451 | 1.500 | 1.416 | -5.6 % | +3.4 % | 18.67 → 21.14 → 5.84 | 14.63/4.21/0.35 | 3.91/1.53/0.32 | 1.037 | 9.3266e-04 | = |
| 350 | 1.626 | 1.478 | 1.453 | -1.7 % | -9.1 % | 19.05 → 20.88 → 5.77 | 14.52/4.22/0.31 | 3.99/1.45/0.32 | 0.965 | 9.4444e-04 | = |
| 375 | 1.646 | 1.477 | 1.506 | +1.9 % | -10.2 % | 17.98 → 20.36 → 5.95 | 13.84/4.39/0.31 | 3.82/1.81/0.32 | 1.285 | 1.0166e-03 | = |
| 400 | 1.670 | 1.870 | 1.412 | -24.5 % | +12.0 % | 18.53 → 21.10 → 6.18 | 13.80/4.80/0.32 | 4.05/1.82/0.31 | 1.235 | 1.0679e-03 | = |
| 425 | 1.455 | 1.864 | 1.633 | -12.4 % | +28.1 % | 18.07 → 20.72 → 6.21 | 13.48/4.84/0.33 | 3.92/1.97/0.31 | 1.347 | 1.0547e-03 | = |
| 450 | 1.542 | 1.866 | 1.821 | -2.4 % | +21.0 % | 18.34 → 20.80 → 6.28 | 13.42/4.89/0.32 | 3.89/2.07/0.32 | 1.393 | 4.5554e-04 | = |
| 475 | 1.491 | 1.912 | 1.877 | -1.8 % | +28.2 % | 19.14 → 21.93 → 6.46 | 13.91/5.44/0.37 | 3.96/2.18/0.32 | 1.482 | 3.6193e-04 | = |
| 500 | 1.500 | 1.664 | 1.906 | +14.5 % | +10.9 % | 19.88 → 22.96 → 6.83 | 14.28/5.94/0.36 | 4.02/2.48/0.32 | 1.731 | 1.1160e-03 | = |

**L4_SERIAL_np4** — summed step wall O5 1849.2 s, d0 1736.9 s, d1 1715.1 s (d1 vs d0 -1.3 %; d0 vs O5 -6.1 %). Summed `ilist_s3_classify_pairs`: O5 12.45 s, d0 13.19 s, d1 3.99 s (-69.8 %); shard/merge/remap d0 7.42/3.02/0.45 s, d1 2.09/1.51/0.36 s, demanded set (d1) 0.959 s. Sentinel sub-timer values: 0.

| step | O5 s/step | d0 s/step | d1 s/step | d1 vs d0 | d0 vs O5 | s3/eval O5 → d0 → d1 (ms) | shard/merge/remap d0 (ms) | shard/merge/remap d1 (ms) | demanded d1 (ms) | `[acc]` (d1) | vs O5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.580 | 2.622 | 2.638 | +0.6 % | +1.6 % | 5.27 → 5.77 → 3.69 | 3.10/1.83/0.28 | 1.29/0.79/0.23 | 0.474 | 1.1338e-03 | = |
| 25 | 3.452 | 3.234 | 3.213 | -0.7 % | -6.3 % | 6.94 → 7.36 → 2.38 | 4.17/1.85/0.28 | 1.29/0.85/0.24 | 0.492 | 1.1244e-03 | = |
| 50 | 3.615 | 3.434 | 3.299 | -3.9 % | -5.0 % | 7.59 → 7.94 → 2.45 | 4.51/1.85/0.29 | 1.32/0.88/0.24 | 0.512 | 1.1144e-03 | = |
| 75 | 3.706 | 3.703 | 3.616 | -2.4 % | -0.1 % | 8.08 → 8.53 → 2.58 | 4.89/1.91/0.30 | 1.43/0.90/0.25 | 0.537 | 1.0797e-03 | = |
| 100 | 3.833 | 3.582 | 3.431 | -4.2 % | -6.6 % | 8.63 → 9.12 → 2.71 | 5.34/1.95/0.31 | 1.53/0.92/0.25 | 0.563 | 1.0380e-03 | = |
| 125 | 3.787 | 3.577 | 3.181 | -11.1 % | -5.6 % | 8.82 → 9.35 → 2.67 | 5.49/1.94/0.31 | 1.51/0.91/0.25 | 0.574 | 1.0660e-03 | = |
| 150 | 3.921 | 3.465 | 3.369 | -2.8 % | -11.6 % | 8.81 → 9.02 → 2.66 | 5.20/1.97/0.31 | 1.46/0.96/0.25 | 0.599 | 1.0114e-03 | = |
| 175 | 3.767 | 3.422 | 3.524 | +3.0 % | -9.2 % | 8.66 → 9.23 → 2.67 | 5.35/1.99/0.31 | 1.46/0.96/0.25 | 0.605 | 9.5737e-04 | = |
| 200 | 3.975 | 3.350 | 3.369 | +0.6 % | -15.7 % | 8.76 → 9.18 → 2.61 | 5.34/1.93/0.30 | 1.42/0.94/0.25 | 0.604 | 8.7885e-04 | = |
| 225 | 3.834 | 3.606 | 3.566 | -1.1 % | -5.9 % | 8.25 → 8.81 → 2.49 | 5.11/1.85/0.29 | 1.36/0.88/0.24 | 0.569 | 8.6536e-04 | = |
| 250 | 3.711 | 3.373 | 3.511 | +4.1 % | -9.1 % | 8.02 → 8.17 → 2.38 | 4.63/1.83/0.29 | 1.26/0.88/0.24 | 0.569 | 8.1017e-04 | = |
| 275 | 3.558 | 3.367 | 3.510 | +4.3 % | -5.4 % | 7.67 → 8.14 → 2.36 | 4.62/1.77/0.29 | 1.23/0.88/0.24 | 0.574 | 8.3881e-04 | = |
| 300 | 3.502 | 3.398 | 3.490 | +2.7 % | -3.0 % | 8.02 → 8.41 → 2.39 | 4.80/1.81/0.29 | 1.25/0.89/0.24 | 0.572 | 8.5650e-04 | = |
| 325 | 3.661 | 3.410 | 3.291 | -3.5 % | -6.8 % | 8.27 → 8.87 → 2.66 | 5.06/1.91/0.29 | 1.38/0.94/0.24 | 0.597 | 9.3266e-04 | = |
| 350 | 3.602 | 3.278 | 3.314 | +1.1 % | -9.0 % | 8.14 → 8.87 → 2.52 | 5.07/1.90/0.31 | 1.36/0.92/0.24 | 0.597 | 9.4444e-04 | = |
| 375 | 3.563 | 3.410 | 3.416 | +0.1 % | -4.3 % | 7.80 → 8.53 → 2.61 | 4.72/1.98/0.29 | 1.34/1.03/0.24 | 0.643 | 1.0166e-03 | = |
| 400 | 3.649 | 3.406 | 3.364 | -1.2 % | -6.7 % | 8.55 → 9.22 → 2.85 | 5.05/2.16/0.29 | 1.45/1.16/0.24 | 0.745 | 1.0679e-03 | = |
| 425 | 3.598 | 3.562 | 3.682 | +3.4 % | -1.0 % | 8.35 → 9.01 → 2.88 | 4.84/2.22/0.28 | 1.40/1.23/0.24 | 0.794 | 1.0547e-03 | = |
| 450 | 3.619 | 3.491 | 3.516 | +0.7 % | -3.6 % | 8.31 → 8.90 → 2.89 | 4.77/2.26/0.29 | 1.42/1.23/0.24 | 0.790 | 4.5554e-04 | = |
| 475 | 3.760 | 3.614 | 3.394 | -6.1 % | -3.9 % | 9.15 → 9.48 → 3.15 | 4.95/2.57/0.30 | 1.50/1.40/0.24 | 0.911 | 3.6193e-04 | = |
| 500 | 3.892 | 3.817 | 3.569 | -6.5 % | -1.9 % | 9.19 → 9.82 → 3.18 | 5.10/2.67/0.30 | 1.49/1.45/0.24 | 0.942 | 1.1160e-03 | = |

**Affects:**
- **O10** — next. Its target, `downward_total` minus `dn_build_ilist`,
  `m2l_kernel` and `l2p`, is unchanged in seconds and now 9.8 % (L4) and
  5.9 % (L5) of the HIP np4 step, 3.7 % and 1.5 % at np1. Its probe keys
  (`m2l_comm`, `m2l_allreduce`, `l2l_*`, `dn_*`) are still not in
  `kCanopyKeys`.
- **O6** — **its trigger is now met.** The adapter phases plus
  `ff_diagnostics` are 14.0 % (L4) and 10.3 % (L5) of the HIP np4 step and
  6.1 % at L5 np1 (4.0 % at L4 np1), against the 5 % trigger. They were
  already 11.8 % and 8.1 % at np4 after O5.
- **O7** — SERIAL is unchanged at step level. Stage 3 is 0.2–1.2 % of a SERIAL
  step after O9, and the adapter phases are 68–93 %.
- **Out of scope, for whichever task takes it up:**
  - maintenance is now the largest single target at np1: `ff_maintain` 43–50 %
    of the HIP step, `comm_plan_build` 24–35 %, `commplan_finalize_m2l`
    9.9–18.4 %;
  - `dn_build_ilist` outside its stage timers is 3.5–8.3 %;
  - the profiling build's demanded-key set is 11–33 % of the dense stage 3.
    The dense merge already holds the distinct keys, so the set could be read
    off its count rather than built. That would change the instrumentation,
    which this task left alone.
- **S0** — the dense table is 12.1 MB per rank under CartesianTaylorBasis at
  `max_depth` 10, independent of the rank count, so it does not grow with the
  job. The classify's compare-and-swap contention grows with host threads per
  rank, not with ranks. S0 should still take stage 3's split at its rank
  counts, with `dense_key_classify=0` as the fallback.
- **V1** — not triggered by O9: `[acc]` is bit-identical to O5 at every SMS
  state. `dense_key_classify` is on by default in `FmmParams`, so the
  milestone tier will exercise it. The tier's FMM walls should fall with the
  step (−13 to −32 % on HIP here), so V1's step 1 should tighten the per-job
  `-t` values from the measured walls.

## O6

**Provenance, pinned.**
- **Code.** Beatnik `d318940` "canopy_profiling O6: forward route from the
  reverse migrate, parallel P2P pair count, O10 probe keys", logged by every
  job (dirty 3 files, none compiled: `.claude/settings.json`,
  `docs/dataflow.html`, `scripts/tuolumne/t8b_fallback_reasons.flux`). Canopy
  `9cb0682`, **0 porcelain lines** in every job. **No Canopy file changed.**
- **Toolchain.** As O9: `canopy@develop +profiling profiling_level=2`,
  cce@20.0.0, dev env `~/spack_envs/tuolumne_beatnik`, `profile.local.sh`
  (spack mode).
- **Install: one.** 09:20:05–09:31:29, **11 min 24 s** wall, rc 0 (Beatnik
  10 min 41 s). Every `.cpp` under `src tests examples` was touched first and
  `HIPCC_*_FLAGS_APPEND` unset (`systems/tuolumne/claude.md` §3). `flux jobs`
  showed no job of this user queued or running. The installed
  `Beatnik_Params.hpp` and `Beatnik_FarFieldInterface.hpp` carry
  `forward_route_from_reverse`, and both installed probe binaries carry
  `parallel_p2p_pair_count` and `dn_post_m2l`. The single install built every
  `FarFieldDiagnostics` reader (FmmVsDirect, Milestone0Fmm, FmmScan,
  FmmKeyDemand, FmmCost), so all of them compile.
- **Configuration.** As O9: CartesianTaylor order 3, θ 0.3, `ncrit 8`,
  `m2l_op_count_cap 65536`, `canopy_report 0`. Every row passes
  `quantize_root_half_width=1,device_op_table_assembly=1,indexed_comm_plan=1,dense_key_classify=1`
  and both O6 knobs `=0` or `=1` together, through a `BEATNIK_CPS_SWEEP`
  override of `canopy_profiling_baseline.flux`, whose header and `launch()`
  binding are unmodified. `[fmmcost] header` echoes all six keys.

All jobs `pdebug`, rc 0, no `SKIPPED` or `FAIL`, every `[cpb] LAUNCH` and
`[cpb] total wall ... rc=0` present. The reducer's count check
(`fmm_profile_reduce.py --format probe --states`) passed every `[cost]` row
with 0 excluded (236 rows).

| job | name | node | rows (label level steps every) | launch walls | queue wait | job wall |
| --- | --- | --- | --- | --- | --- | --- |
| `f3gpoLPnedyh` | `beatnik_o6_hip_np1` | 1021 | `smsl5o0`, `smsl5o1` 5 300 25; `smsl4o1`, `smsl4o0` 4 1200 50 | 168 + 169 + 168 + 185 s | 95 s | 11.9 min |
| `f3gpoLrAdroZ` | `beatnik_o6_hip_np4` | 1020 | same rows at np4 | 89 + 84 + 175 + 193 s | 95 s | 9.4 min |
| `f3gpoMCibuNo` | `beatnik_o6_serial_np1` | 1047 | `smsl4o1`, `smsl4o0` 4 500 25 | 847 + 845 s | 104 s | 28.6 min |
| `f3gpoMgdYP7M` | `beatnik_o6_serial_np4_o1` | 1046 | `smsl4o1` 4 500 25 | 1277 s | 104 s | 21.7 min |
| `f3gpoN32cVzX` | `beatnik_o6_serial_np4_o0` | 1045 | `smsl4o0` 4 500 25 | 1737 s | 103 s | 29.4 min |
| `f3gpoNWWMBwD` | `beatnik_t4_fmm_vs_direct` | 1041, 1043 | `t4_fmm_vs_direct.flux` | — | 102 s | 1.3 min |

`o1` is both knobs on, `o0` both off. In each HIP job each arm goes first once,
at L5 `o0` and at L4 `o1`, as O9's did. O9 bases, all knob-on (`d1`):
`f3f5F8ZgyeNT` (HIP np1, node 1031), `f3f5F8i5FaoZ` (HIP np4, 1025),
`f3f5F8riMQ47` (SERIAL np1, 1034), `f3f5F8zS5fAF` (SERIAL np4, 1020).

**Queue.** By the user's choice the six jobs were first submitted to `pbatch`
(`flux batch -q pbatch ...`, 09:31:46–50, jobs `f3gpeFpfhjvP` … `f3gpeHiJLdbM`).
They were still SCHED at 09:41:33 with about 1000 `pbatch` jobs pending, so,
again by the user's choice, they were cancelled (all CANCELED, none ran) and
resubmitted to `pdebug` from the scripts' own header at 09:51:40. They started
at 09:53:16–28. The submit lines (the logs' `[cpb] submit =` line does not show
the override):

```
K=quantize_root_half_width=1,device_op_table_assembly=1,indexed_comm_plan=1,dense_key_classify=1
OFF=forward_route_from_reverse=0,parallel_p2p_pair_count=0
ON=forward_route_from_reverse=1,parallel_p2p_pair_count=1
BEATNIK_CPB_SET=sms_hip_np1 BEATNIK_CPS_SWEEP="smsl5o0 5 1 300 25 HIP $K,$OFF 400
smsl5o1 5 1 300 25 HIP $K,$ON 400
smsl4o1 4 1 1200 50 HIP $K,$ON 600
smsl4o0 4 1 1200 50 HIP $K,$OFF 600" \
  flux batch --job-name=beatnik_o6_hip_np1 scripts/tuolumne/canopy_profiling_baseline.flux
# hip_np4: the same rows at np 4, estimates 300 300 500 500
# serial_np1: smsl4o1 / smsl4o0 4 1 500 25 SERIAL $K,$ON|$OFF, estimate 1100 each
# serial_np4_o1 / _o0: one row each, 4 4 500 25 SERIAL $K,$ON|$OFF, estimate 2300
flux batch scripts/tuolumne/t4_fmm_vs_direct.flux
```

**Decisions, made before this session and recorded here.**
- **The sequence is O6 → O11 → O10 → O7 → V1.** After O9, O6's target is
  larger than O10's at every HIP SMS run.
- **O10's step-1 instrumentation rides this install:** Canopy's eight existing
  downward-sweep keys added to `kCanopyKeys` and named in the reducer. O10's
  optimization is not part of O6.
- **Scope: every adapter phase on HIP**, the forward and reverse distributors
  and migrates included; at np4 those are 9–14 % of the step, at np1
  `ff_diagnostics` dominates at 2–5.5 %. The change is chosen from the O6
  baseline table.
- **SERIAL SMS rows are run and reported**; O7 re-baselines from them, so
  nothing SERIAL-only is optimized.
- **FmmVsDirect runs on HIP only**; the binary instantiates only
  `Kokkos::DefaultExecutionSpace`.

**Decisions made in this task.**
- **Two knobs, toggled together in one on/off pair.** Each change targets a
  different `ff_*` timer, so the phase timers attribute them; a third arm per
  knob does not fit SERIAL's one-pair-per-job budget.
  - `forward_route_from_reverse` targets `ff_fwd_distribute` (its record step
    is timed in `ff_scatter`);
  - `parallel_p2p_pair_count` targets `ff_diagnostics`.
- **The forward route comes from the reverse migrate.** `Cabana::migrate`
  places imports in contiguous per-neighbour blocks (`numImport(n)` from
  `neighborRank(n)`, Cabana `impl/Cabana_Migrate_Mpi.hpp`), so after the
  reverse migrate each mesh rank knows the Canopy rank holding each row.
  Nothing touches `_canopy_particles` between evaluations (only `evaluate`
  writes it), so that is the rank the claims handshake names. The record
  replaces the claims distributor, the claims migrate and their three kernels;
  the forward `Distributor` is still built by `createWithoutTopology` from an
  identical view, so its neighbour order and the migrated order are unchanged.
- **Validity is the claims path's.** The record is used when the previous
  evaluation completed, returned `ns` tuples, filled every row once
  (`filled == ns`, the claims path's own check) and `ns` is unchanged. A rank
  with an invalid record still builds a distributor (exporting nothing) and
  reports 0 for the `MPI_LAND`, because construction is collective. The record
  is consumed at the forward step and kept only by an evaluation that
  completes, so an evaluation that throws leaves the next one on `setup()`
  rather than on the claims path; that is the one behavioural difference.
- **No topology-known forward distributor.** The previous reverse
  distributor's neighbours are exactly the forward one's, which would avoid
  `MPI_Reduce_scatter` and the barrier, but `createWithTopology` orders imports
  by the given list, which could change the migrated order and with it Canopy's
  floating-point summation order. `[acc]` must stay bit-identical, so this was
  not taken.
- **The pair count is not gated.** Every reader keeps a real value at every
  evaluation. Search (`global_p2p_pair_count`, `p2p_pair_fraction`,
  `p2pPairCountLocal`) finds the readers the design names and no others:
  `Beatnik_Test_FmmVsDirect.cpp` (`:726`, `:953`, `:1110`),
  `Beatnik_Test_Milestone0Fmm.cpp` (`:1486`, `:1979`), `Beatnik_Test_FmmScan.cpp`
  (`:846-866`), `Beatnik_Probe_FmmKeyDemand.cpp` (`:604`) and
  `Beatnik_Probe_FmmCost.cpp` (`:910`).
- **The parallel count runs on `Kokkos::DefaultHostExecutionSpace`** (OpenMP,
  24 threads per rank under `launch()`'s binding), over a vector of pointers to
  the neighbour-map entries; integer sums make it exact.
- **No new Beatnik timer key.** `ff_diagnostics` was not split (see "Bugs only
  running revealed").

**Signatures.**
- `FmmParams::forward_route_from_reverse` and
  `FmmParams::parallel_p2p_pair_count` (`bool`, default `true`), after
  `dense_key_classify` in `src/Beatnik_Params.hpp`. Adapter-only: not mapped
  in `buildConfig`, no Canopy counterpart.
- `FarFieldSolver` (private): `routedForwardDistributor( int ns, int&
  valid_local )`, `recordForwardRoute( const Cabana::Distributor&, const
  aosoa_type&, int ns )` returning `bool`; members `_route_dests`
  (`Kokkos::View<int*, MemorySpace>`) and `_route_valid`.
  `p2pPairCountLocal()` keeps its signature. No `FarFieldDiagnostics` field
  changed.
- Probe: keys `forward_route_from_reverse=<0|1>` and
  `parallel_p2p_pair_count=<0|1>`, echoed in the header after
  `dense_key_classify`; `kCanopyKeys` gains `m2l_comm`, `m2l_allreduce`,
  `l2l_kernel`, `l2l_comm` (level 1) and `dn_zero_locals`, `dn_pre_m2l`,
  `dn_m2l_call`, `dn_post_m2l` (level 2) after `l2p`. No existing `[cost]`
  field changed.
- Reducer: `DOWNWARD_SPLIT` names the eight keys, in neither maintenance tuple.
  `--self-test` gains a case: a row with them has the same untimed maintenance
  as one without. `--self-test` passes, and O9's HIP np4 log reduces
  byte-identically to the pre-O6 reducer's output.
- README "FMM tunables": a row for each knob.

**Bugs only running revealed.**
- **`ff_diagnostics` is not the pair count's lookup loop.** The design premise
  was that the np1 cost (2–9 ms per evaluation) is `p2pPairCountLocal`'s
  serial hash lookups, estimated at about 450 k per evaluation at L5 from the
  probe's `p2p_frac`. Splitting that loop over 24 host threads made
  `ff_diagnostics` **slower in every run**, summed per run off → on: L4 HIP
  np1 3.41 → 4.45 s (+30 %), L4 np4 0.97 → 1.95 s (+101 %), L5 np1 8.46 →
  9.35 s (+10.5 %), L5 np4 1.18 → 1.52 s (+29 %), SERIAL np1 3.03 → 3.45 s
  (+14 %), np4 0.82 → 1.13 s (+38 %); about +0.3 ms per evaluation at L4 and
  +1 ms at L5 np1. A loop that was most of 9 ms could not get slower on 24
  threads, so the loop is not where the time goes. The extra is consistent with
  the OpenMP region's start-up and the pointer vector. What does dominate is
  not measured: the candidates left are the occupancy map's construction and
  destruction, `readDiagnostics`, and the allreduce (np4 only). Splitting
  `ff_diagnostics` with Beatnik sub-timers needs a further install. **The knob
  stays default-on as this task's constraint requires; its default needs the
  user's ruling** (see "Affects").
- **Recording the route costs 0.1–0.3 ms per evaluation** in `ff_scatter`
  (summed off → on: L4 np1 0.13 → 0.46 s, L4 np4 0.12 → 1.24 s, L5 np1 0.04 →
  0.18 s, L5 np4 0.03 → 0.22 s): two small host-to-device copies, a fill, a
  count and a fence. It is far below what it saves.
- **The off arm at L4 HIP np1 is uniformly slow.** `o0` there sits 8–13 %
  above O9 at almost every state while `o1` matches O9 to within 1 %; every
  adapter phase of `o0` is 25–40 % above O9's and `maint_compare_build` is
  +32 %. The adapter difference between the arms is 0.3 ms per evaluation,
  about 2 % of the step, so the rest of the 8.9 % run-level difference is the
  launch, not O6. `o0` ran last on node 1021 (O9 ran on 1031). O9 recorded
  the same kind of whole-launch offset.

**Results.**
- **The targeted phase, `ff_fwd_distribute`, summed per run, off → on:**
  - L4 HIP np1 2.30 → **0.46 s (−80 %)**, np4 9.98 → **2.04 s (−80 %)**;
  - L5 HIP np1 0.62 → **0.16 s (−74 %)**, np4 2.58 → **0.53 s (−79 %)**;
  - SERIAL np1 154.1 → 112.2 s (−27 %), np4 984.3 → **523.7 s (−47 %)**.

  Per evaluation at L4 np4 it is 2.3–2.9 ms (O9) and 0.4–0.6 ms (`o1`) at
  every state after step 1 (table below). Net of the record in `ff_scatter`
  (`ff_fwd_distribute + ff_scatter`): 2.43 → 0.92 s (L4 np1), 10.10 → 3.28 s
  (L4 np4), 0.66 → 0.34 s (L5 np1), 2.61 → 0.75 s (L5 np4).
- **All adapter phases + `ff_diagnostics`, summed, off → on:** L4 HIP np1
  7.51 → 6.62 s (−11.9 %), np4 25.20 → 19.29 s (−23.5 %); L5 np1 9.66 →
  10.23 s (+5.9 %, the diagnostics rise), np4 8.27 → 6.81 s (−17.7 %);
  SERIAL np1 567.4 → 572.1 s (+0.8 %; its `ff_rev_distribute` moved 409 →
  455 s between arms, O9 recorded ±25 % per state there), np4 1587.9 →
  1140.2 s (−28.2 %).
- **Step wall, on against off, same job (summed over the run):**
  - L4 HIP np1 178.4 → 162.5 s (−8.9 %), np4 183.5 → 166.1 s (−9.5 %);
  - L5 HIP np1 156.9 → 162.4 s (**+3.5 %**), np4 77.6 → 75.7 s (−2.5 %);
  - SERIAL np1 822.2 → 817.6 s (−0.6 %, same job), np4 1696.7 → 1247.9 s
    (**−26.5 %**, two jobs on two nodes).

  **What is claimed.** A run-level gain is attributed to O6 only as far as the
  adapter phases account for it:
  - **L4 HIP np4: 5.9 s of the 17.4 s, 3.2 % of the off arm's step wall,
    above the 0.6 % threshold.** Claimed.
  - **L5 HIP np4: 1.46 s of 1.9 s, 1.9 %, above 1.7 %.** Claimed, at the
    margin.
  - **L4 HIP np1: 0.89 s, 0.5 %, under 0.6 %.** Not claimed. The −8.9 % is
    the off arm's launch (above).
  - **L5 HIP np1: a loss of 0.57 s in the adapter phases**, from
    `ff_diagnostics`; the step-wall +3.5 % is above the 1.7 % threshold in the
    wrong direction, and only 0.57 s of its 5.5 s is the adapter.
  - **SERIAL np4: −26.5 %, essentially all `ff_fwd_distribute`** (460.6 s of
    the 448.8 s step difference), at every state (−19 to −34 %, above
    the 9 % per-state threshold everywhere). Cross-job, as every SERIAL np4
    comparison is; the phase timer carries the attribution. SERIAL is O7's
    target, so this is reported, not pursued.
  - **Per state, no HIP state clears its threshold on adapter time alone.**
    At L4 np4 the adapter saves 1.2–2.3 ms per evaluation (3.6–7 ms per
    step) against a 108–180 ms step, 2–5 %. The step-wall per-state
    differences there (−5 to −14 %, ≥ 9 % from step 600 on) are mostly
    outside the adapter.
- **Accuracy: bit-identical.** `[acc]` is identical, as printed, to O9's
  knob-on value at **every** state of **every** run, in **both** arms: 25
  states × 2 HIP runs at L4, 13 × 2 at L5, 21 × 2 SERIAL. Per-level maxima are
  unchanged and not above the guard: L4 **1.4025e-3**, SERIAL's 500 steps
  **1.1338e-3**, L5 **1.2115e-3**. No state moved, so V1 is not triggered by
  O6.
- **Failure direction (off against O9's on).**
  - **`[acc]`:** bit-identical at every state.
  - **Targeted phase:** `ff_fwd_distribute` off against O9 is +39 % (L4 np1,
    the slow launch above), +2.1 % (L4 np4), +5 % (L5 np1), −2.3 % (L5 np4);
    `ff_diagnostics` −2.3 %, −1.0 %, −0.4 %, −17 %. The gain vanishes with the
    knobs off.
  - **Step wall, run level:** L4 np1 +10.0 %, np4 +4.8 %; L5 np1 +0.5 %, np4
    −2.9 %. Only L5 np1 is within T3's spread (1.7 %); the others are outside
    it in both directions, as O1's, O8's, O5's and O9's controls were.
  - **Step wall, per state after step 1:** L4 np4 +3.0 to +6.9 % and L5 both
    −3.8 to +2.4 %, within 9 % / 14 %; L4 np1 +1.2 to +13.8 %, above 9 % at
    most states (the slow launch).
  - **SERIAL, cross-job:** np1 `o0` against O9 +6.8 % run level, np4 −1.1 %.
- **FmmVsDirect: PASS at ranks 1–6** (`f3gpoNWWMBwD`, `[t4] SUMMARY: PASS (6/6
  rank counts)`; 39/39 checks at np1, 41/41 per rank above), with both knobs on
  by default.
- **The O10 keys print a non-sentinel value in every `[cost]` row**: 8 keys ×
  236 rows, both arms, all six runs, 0 sentinels.
- **Post-O6 shares** (medians of `3 × phase / step_wall` over each run's
  `[cost]` rows after step 1, HIP; off arm in brackets ( ), O9's knob-on in
  [ ]). The O11 rows are O11's baseline:

  | target | L4 np1 | L4 np4 | L5 np1 | L5 np4 |
  | --- | --- | --- | --- | --- |
  | `ff_fwd_distribute` (O6) | 0.26 (1.22) [0.96] | 1.18 (5.52) [5.68] | 0.10 (0.39) [0.37] | 0.70 (3.24) [3.21] |
  | `ff_fwd_migrate` | 0.16 (0.20) [0.15] | 3.17 (2.93) [2.95] | 0.06 (0.06) [0.06] | 1.62 (1.58) [1.54] |
  | `ff_rev_distribute` | 0.36 (0.43) [0.35] | 1.89 (1.88) [1.81] | 0.18 (0.18) [0.16] | 1.97 (1.91) [1.90] |
  | `ff_rev_migrate` | 0.15 (0.18) [0.15] | 3.22 (2.86) [3.12] | 0.06 (0.06) [0.06] | 1.69 (1.63) [1.56] |
  | `ff_scatter` | 0.27 (0.07) [0.07] | 0.72 (0.07) [0.07] | 0.11 (0.02) [0.02] | 0.26 (0.04) [0.04] |
  | `ff_diagnostics` (O6) | 2.66 (1.82) [2.10] | 1.15 (0.53) [0.57] | 5.69 (5.42) [5.46] | 2.01 (1.54) [1.79] |
  | adapter phases + `ff_diagnostics` | 4.03 (4.28) [4.00] | 11.43 (13.76) [14.24] | 6.24 (6.15) [6.14] | 8.96 (10.98) [10.87] |
  | `ff_maintain` (O11) | 43.19 (45.75) [43.51] | 38.52 (35.43) [33.94] | 49.61 (51.80) [50.45] | 45.05 (43.05) [43.35] |
  | `comm_plan_build` (O11) | 23.42 (21.52) [23.87] | 7.63 (6.79) [7.02] | 33.85 (35.85) [34.83] | 18.27 (18.05) [17.82] |
  | `commplan_finalize_m2l` (O11) | 9.84 (9.10) [10.10] | 2.73 (2.50) [2.61] | 18.17 (19.03) [18.44] | 7.96 (7.92) [7.85] |
  | `maint_compare_build` (O11) | 6.20 (8.08) [6.13] | 10.15 (9.38) [8.50] | 2.80 (2.97) [2.84] | 6.67 (6.12) [6.42] |
  | `maint_sweep_setup` (O11) | 6.26 (6.60) [6.29] | 5.17 (4.71) [4.66] | 8.05 (8.37) [8.30] | 6.40 (5.96) [5.96] |
  | `m2l_kernel` | 10.98 (10.27) [10.85] | 6.41 (5.78) [6.06] | 8.18 (8.50) [8.55] | 8.19 (8.00) [7.86] |
  | downward outside the ilist, M2L and L2P (O10) | 3.90 (3.82) [3.75] | 9.41 (9.77) [9.87] | 1.68 (1.45) [1.47] | 6.01 (6.05) [6.18] |

  On SERIAL the adapter phases are 70.8 % (68.8) [68.2] of the step at np1 and
  91.5 % (93.8) [93.4] at np4; at np4 `ff_fwd_distribute` is 42.1 % (57.9) and
  `ff_rev_distribute` 49.3 % (35.3), so the reverse distributor is now SERIAL
  np4's largest phase (O7).
- **O10's split** at every HIP SMS run, summed per run in seconds (share of
  "downward outside the ilist, M2L and L2P", which is `downward_total −
  dn_build_ilist − m2l_kernel − l2p`), knob-on arm, off arm in brackets.
  `m2l_allreduce`, `l2l_kernel` and `l2l_comm` sit inside `dn_post_m2l`;
  `dn_m2l_call` is the per-depth part of `m2l_kernel` and so is not in the
  outside total. The four top-level parts close it to 0–4 %:

  | run | outside total | `m2l_comm` | `dn_pre_m2l` | `dn_post_m2l` | of which `m2l_allreduce` | `l2l_kernel` | `l2l_comm` | rest of post | `dn_zero_locals` | residual | `dn_m2l_call` |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | L4 HIP np1 | 6.42 (6.92) | 0.01 (0 %) | 1.74 (27 %) | 4.57 (71 %) | 0.02 (0 %) | 2.37 (37 %) | 0.52 (8 %) | 1.66 (26 %) | 0.04 (1 %) | 0.06 (1 %) | 6.34 |
  | L4 HIP np4 | 15.42 (17.46) | 6.44 (42 %) | 1.67 (11 %) | 7.17 (47 %) | 2.06 (13 %) | 2.37 (15 %) | 1.05 (7 %) | 1.69 (11 %) | 0.06 (0 %) | 0.08 (1 %) | 2.57 |
  | L5 HIP np1 | 2.70 (2.31) | 0.01 (0 %) | 0.88 (32 %) | 1.70 (63 %) | 0.02 (1 %) | 0.66 (24 %) | 0.30 (11 %) | 0.73 (27 %) | 0.02 (1 %) | 0.10 (4 %) | 1.53 |
  | L5 HIP np4 | 4.65 (4.80) | 1.71 (37 %) | 0.60 (13 %) | 2.23 (48 %) | 0.55 (12 %) | 0.63 (14 %) | 0.53 (11 %) | 0.52 (11 %) | 0.02 (0 %) | 0.10 (2 %) | 0.66 |

  Median shares of the HIP step (knob on): `m2l_comm` 3.80 % at L4 np4 and
  1.96 % at L5 np4 (≤ 0.01 % at np1); `dn_post_m2l` 2.80 / 4.35 / 1.01 /
  2.93 % (L4 np1, L4 np4, L5 np1, L5 np4); `dn_pre_m2l` 1.05 / 0.98 / 0.54 /
  0.77 %. At np4, then, the pre-sweep multipole exchange and the per-depth
  allreduce + L2L + exchange are the two halves of O10's target, in about equal
  parts; at np1 the per-depth loop (snapshot, L2L, and the rest of
  `dn_post_m2l`) is all of it.

**Per-state numbers.** `o1 vs o0` is within one job (two jobs for SERIAL np4);
`o0 vs O9` is the failure direction. `fwd_dist` and `diag` are
`ff_fwd_distribute` and `ff_diagnostics` per evaluation; "adapter" is the
eight adapter phases including `ff_diagnostics`, per evaluation. `[acc]` is the
knob-on value; `=` means O9, `o0` and `o1` agree to every printed digit.

**L4_HIP_np1**

| step | O9 s/step | o0 s/step | o1 s/step | o1 vs o0 | o0 vs O9 | fwd_dist/eval O9 → o0 → o1 (ms) | diag/eval O9 → o0 → o1 (ms) | adapter/eval o0 → o1 (ms) | `[acc]` (o1) | vs O9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.318 | 0.380 | 0.358 | -5.8 % | +19.5 % | 0.44 → 0.49 → 0.11 | 0.80 → 0.77 → 1.42 | 1.88 → 2.22 | 1.1338e-03 | = |
| 50 | 0.114 | 0.115 | 0.102 | -11.3 % | +1.2 % | 0.63 → 0.63 → 0.12 | 0.45 → 0.47 → 0.69 | 1.57 → 1.25 | 1.1144e-03 | = |
| 100 | 0.110 | 0.124 | 0.110 | -10.7 % | +12.7 % | 0.44 → 0.63 → 0.12 | 0.60 → 0.64 → 0.89 | 1.76 → 1.45 | 1.0380e-03 | = |
| 150 | 0.112 | 0.127 | 0.114 | -10.4 % | +13.1 % | 0.44 → 0.64 → 0.12 | 0.69 → 0.71 → 0.98 | 1.83 → 1.55 | 1.0114e-03 | = |
| 200 | 0.113 | 0.127 | 0.114 | -10.0 % | +12.1 % | 0.44 → 0.63 → 0.13 | 0.73 → 0.74 → 1.01 | 1.85 → 1.59 | 8.7885e-04 | = |
| 250 | 0.103 | 0.117 | 0.104 | -10.8 % | +13.1 % | 0.44 → 0.63 → 0.13 | 0.60 → 0.62 → 0.88 | 1.72 → 1.45 | 8.1017e-04 | = |
| 300 | 0.102 | 0.115 | 0.103 | -11.0 % | +13.3 % | 0.44 → 0.63 → 0.12 | 0.53 → 0.56 → 0.81 | 1.66 → 1.38 | 8.5650e-04 | = |
| 350 | 0.110 | 0.124 | 0.111 | -10.6 % | +13.2 % | 0.45 → 0.63 → 0.12 | 0.56 → 0.58 → 0.88 | 1.69 → 1.45 | 9.4444e-04 | = |
| 400 | 0.110 | 0.125 | 0.111 | -11.3 % | +13.8 % | 0.44 → 0.63 → 0.12 | 0.54 → 0.58 → 0.85 | 1.70 → 1.41 | 1.0679e-03 | = |
| 450 | 0.113 | 0.128 | 0.114 | -10.6 % | +13.3 % | 0.45 → 0.63 → 0.12 | 0.55 → 0.59 → 0.86 | 1.70 → 1.43 | 4.5554e-04 | = |
| 500 | 0.116 | 0.130 | 0.117 | -9.7 % | +12.2 % | 0.45 → 0.63 → 0.13 | 0.60 → 0.62 → 0.91 | 1.73 → 1.48 | 1.1160e-03 | = |
| 550 | 0.132 | 0.146 | 0.133 | -9.1 % | +10.4 % | 0.45 → 0.64 → 0.13 | 0.82 → 0.79 → 1.05 | 1.92 → 1.64 | 1.1877e-03 | = |
| 600 | 0.144 | 0.156 | 0.143 | -8.4 % | +9.0 % | 0.46 → 0.64 → 0.13 | 0.99 → 0.93 → 1.21 | 2.08 → 1.83 | 8.1949e-04 | = |
| 650 | 0.151 | 0.166 | 0.152 | -7.9 % | +9.3 % | 0.46 → 0.64 → 0.13 | 1.15 → 1.11 → 1.42 | 2.26 → 2.05 | 6.6914e-04 | = |
| 700 | 0.147 | 0.161 | 0.147 | -8.5 % | +9.9 % | 0.46 → 0.64 → 0.13 | 1.03 → 1.00 → 1.31 | 2.15 → 1.92 | 6.2743e-04 | = |
| 750 | 0.149 | 0.163 | 0.150 | -8.0 % | +9.1 % | 0.46 → 0.64 → 0.13 | 1.14 → 1.09 → 1.39 | 2.24 → 2.02 | 7.5714e-04 | = |
| 800 | 0.144 | 0.157 | 0.144 | -8.7 % | +9.7 % | 0.46 → 0.64 → 0.13 | 1.08 → 1.02 → 1.31 | 2.16 → 1.93 | 1.4025e-03 | = |
| 850 | 0.153 | 0.167 | 0.154 | -8.0 % | +9.1 % | 0.46 → 0.65 → 0.13 | 1.34 → 1.27 → 1.56 | 2.43 → 2.19 | 7.7219e-04 | = |
| 900 | 0.147 | 0.159 | 0.147 | -7.6 % | +8.7 % | 0.46 → 0.64 → 0.13 | 1.34 → 1.22 → 1.56 | 2.36 → 2.18 | 8.9084e-04 | = |
| 950 | 0.160 | 0.173 | 0.161 | -6.9 % | +7.7 % | 0.46 → 0.64 → 0.13 | 1.45 → 1.33 → 1.71 | 2.49 → 2.35 | 9.3676e-04 | = |
| 1000 | 0.153 | 0.167 | 0.155 | -7.5 % | +9.0 % | 0.46 → 0.63 → 0.13 | 1.31 → 1.28 → 1.56 | 2.44 → 2.19 | 8.6207e-04 | = |
| 1050 | 0.159 | 0.172 | 0.160 | -6.7 % | +8.4 % | 0.46 → 0.65 → 0.13 | 1.39 → 1.29 → 1.66 | 2.46 → 2.29 | 7.4657e-04 | = |
| 1100 | 0.173 | 0.187 | 0.173 | -7.4 % | +7.8 % | 0.48 → 0.65 → 0.13 | 1.58 → 1.53 → 1.90 | 2.71 → 2.54 | 1.1242e-03 | = |
| 1150 | 0.165 | 0.179 | 0.164 | -8.6 % | +9.0 % | 0.48 → 0.68 → 0.13 | 1.43 → 1.40 → 1.65 | 2.61 → 2.28 | 1.0894e-03 | = |
| 1200 | 0.160 | 0.176 | 0.161 | -8.6 % | +9.9 % | 0.46 → 0.66 → 0.13 | 1.36 → 1.36 → 1.62 | 2.55 → 2.26 | 9.6332e-04 | = |

**L4_HIP_np4**

| step | O9 s/step | o0 s/step | o1 s/step | o1 vs o0 | o0 vs O9 | fwd_dist/eval O9 → o0 → o1 (ms) | diag/eval O9 → o0 → o1 (ms) | adapter/eval o0 → o1 (ms) | `[acc]` (o1) | vs O9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.507 | 0.332 | 0.331 | -0.5 % | -34.4 % | 1.26 → 1.41 → 0.37 | 0.33 → 0.33 → 0.71 | 4.19 → 3.77 | 1.1338e-03 | = |
| 50 | 0.108 | 0.115 | 0.108 | -5.9 % | +6.4 % | 2.33 → 2.39 → 0.55 | 0.17 → 0.17 → 0.44 | 6.16 → 4.98 | 1.1144e-03 | = |
| 100 | 0.112 | 0.118 | 0.112 | -5.1 % | +5.2 % | 2.31 → 2.39 → 0.56 | 0.22 → 0.21 → 0.48 | 6.13 → 4.94 | 1.0380e-03 | = |
| 150 | 0.114 | 0.119 | 0.113 | -5.2 % | +4.9 % | 2.32 → 2.39 → 0.56 | 0.24 → 0.22 → 0.51 | 5.86 → 4.72 | 1.0114e-03 | = |
| 200 | 0.118 | 0.123 | 0.116 | -6.0 % | +4.2 % | 2.40 → 2.46 → 0.56 | 0.26 → 0.24 → 0.51 | 6.15 → 4.96 | 8.7885e-04 | = |
| 250 | 0.115 | 0.123 | 0.114 | -7.4 % | +6.9 % | 2.71 → 2.76 → 0.56 | 0.23 → 0.24 → 0.50 | 7.16 → 5.51 | 8.1017e-04 | = |
| 300 | 0.115 | 0.122 | 0.113 | -7.1 % | +6.1 % | 2.65 → 2.73 → 0.56 | 0.20 → 0.22 → 0.48 | 6.99 → 5.33 | 8.5650e-04 | = |
| 350 | 0.134 | 0.142 | 0.131 | -7.4 % | +5.8 % | 2.75 → 2.79 → 0.58 | 0.22 → 0.23 → 0.49 | 7.07 → 5.36 | 9.4444e-04 | = |
| 400 | 0.145 | 0.153 | 0.141 | -7.9 % | +5.5 % | 2.85 → 2.87 → 0.56 | 0.20 → 0.23 → 0.50 | 7.25 → 5.46 | 1.0679e-03 | = |
| 450 | 0.133 | 0.141 | 0.129 | -8.7 % | +6.0 % | 2.85 → 2.90 → 0.57 | 0.20 → 0.22 → 0.49 | 7.11 → 5.37 | 4.5554e-04 | = |
| 500 | 0.136 | 0.143 | 0.133 | -7.1 % | +4.9 % | 2.86 → 2.90 → 0.57 | 0.22 → 0.23 → 0.50 | 7.21 → 5.49 | 1.1160e-03 | = |
| 550 | 0.143 | 0.150 | 0.138 | -8.0 % | +5.1 % | 2.74 → 2.76 → 0.56 | 0.25 → 0.25 → 0.53 | 7.09 → 5.45 | 1.1877e-03 | = |
| 600 | 0.149 | 0.158 | 0.144 | -9.1 % | +6.1 % | 2.82 → 2.83 → 0.57 | 0.29 → 0.27 → 0.54 | 7.24 → 5.51 | 8.1949e-04 | = |
| 650 | 0.156 | 0.162 | 0.146 | -9.9 % | +3.9 % | 2.88 → 2.93 → 0.58 | 0.29 → 0.30 → 0.55 | 7.20 → 5.39 | 6.6914e-04 | = |
| 700 | 0.156 | 0.161 | 0.145 | -10.1 % | +3.2 % | 2.96 → 2.98 → 0.56 | 0.30 → 0.26 → 0.53 | 7.24 → 5.34 | 6.2743e-04 | = |
| 750 | 0.153 | 0.159 | 0.143 | -10.1 % | +3.8 % | 2.85 → 2.92 → 0.56 | 0.29 → 0.27 → 0.54 | 7.23 → 5.41 | 7.5714e-04 | = |
| 800 | 0.152 | 0.159 | 0.145 | -8.7 % | +4.3 % | 2.73 → 2.81 → 0.56 | 0.27 → 0.26 → 0.56 | 7.10 → 5.42 | 1.4025e-03 | = |
| 850 | 0.159 | 0.168 | 0.151 | -10.2 % | +5.6 % | 2.66 → 2.71 → 0.56 | 0.32 → 0.33 → 0.58 | 7.07 → 5.46 | 7.7219e-04 | = |
| 900 | 0.159 | 0.169 | 0.149 | -12.1 % | +6.1 % | 2.64 → 3.03 → 0.56 | 0.33 → 0.33 → 0.59 | 7.76 → 5.47 | 8.9084e-04 | = |
| 950 | 0.167 | 0.177 | 0.158 | -10.9 % | +5.9 % | 2.65 → 2.75 → 0.57 | 0.34 → 0.33 → 0.60 | 7.07 → 5.50 | 9.3676e-04 | = |
| 1000 | 0.165 | 0.172 | 0.153 | -11.2 % | +4.6 % | 2.82 → 2.88 → 0.58 | 0.30 → 0.30 → 0.58 | 7.17 → 5.44 | 8.6207e-04 | = |
| 1050 | 0.172 | 0.178 | 0.157 | -12.1 % | +3.4 % | 2.89 → 2.86 → 0.57 | 0.35 → 0.33 → 0.63 | 7.19 → 5.41 | 7.4657e-04 | = |
| 1100 | 0.178 | 0.185 | 0.161 | -12.7 % | +3.5 % | 2.87 → 2.84 → 0.57 | 0.39 → 0.39 → 0.66 | 7.27 → 5.63 | 1.1242e-03 | = |
| 1150 | 0.175 | 0.180 | 0.159 | -11.6 % | +3.0 % | 2.79 → 2.81 → 0.57 | 0.33 → 0.33 → 0.62 | 7.13 → 5.56 | 1.0894e-03 | = |
| 1200 | 0.177 | 0.186 | 0.160 | -14.2 % | +5.4 % | 2.84 → 2.91 → 0.57 | 0.33 → 0.33 → 0.60 | 7.22 → 5.51 | 9.6332e-04 | = |

**L5_HIP_np1**

| step | O9 s/step | o0 s/step | o1 s/step | o1 vs o0 | o0 vs O9 | fwd_dist/eval O9 → o0 → o1 (ms) | diag/eval O9 → o0 → o1 (ms) | adapter/eval o0 → o1 (ms) | `[acc]` (o1) | vs O9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.833 | 1.415 | 0.930 | -34.3 % | +69.8 % | 0.46 → 0.54 → 0.13 | 9.24 → 9.81 → 10.62 | 11.23 → 12.36 | 9.9253e-04 | = |
| 25 | 0.401 | 0.401 | 0.398 | -0.8 % | -0.1 % | 0.65 → 0.71 → 0.18 | 8.70 → 8.51 → 9.62 | 9.86 → 10.62 | 1.1482e-03 | = |
| 50 | 0.496 | 0.508 | 0.525 | +3.5 % | +2.4 % | 0.64 → 0.68 → 0.18 | 9.14 → 9.15 → 10.15 | 10.49 → 11.15 | 1.0225e-03 | = |
| 75 | 0.523 | 0.532 | 0.540 | +1.5 % | +1.8 % | 0.66 → 0.68 → 0.18 | 9.31 → 9.30 → 10.22 | 10.63 → 11.21 | 1.2115e-03 | = |
| 100 | 0.542 | 0.543 | 0.573 | +5.4 % | +0.2 % | 0.65 → 0.70 → 0.18 | 9.83 → 9.84 → 10.86 | 11.17 → 11.83 | 1.2073e-03 | = |
| 125 | 0.538 | 0.549 | 0.574 | +4.5 % | +2.1 % | 0.65 → 0.68 → 0.19 | 10.03 → 9.92 → 11.03 | 11.23 → 12.01 | 1.0647e-03 | = |
| 150 | 0.565 | 0.560 | 0.590 | +5.3 % | -0.7 % | 0.66 → 0.72 → 0.18 | 10.50 → 10.37 → 11.46 | 11.72 → 12.45 | 1.1266e-03 | = |
| 175 | 0.561 | 0.554 | 0.591 | +6.6 % | -1.2 % | 0.66 → 0.72 → 0.19 | 10.39 → 10.38 → 11.36 | 11.73 → 12.34 | 1.1143e-03 | = |
| 200 | 0.539 | 0.543 | 0.571 | +5.3 % | +0.7 % | 0.65 → 0.70 → 0.18 | 9.84 → 9.83 → 10.84 | 11.17 → 11.82 | 1.0901e-03 | = |
| 225 | 0.537 | 0.536 | 0.569 | +6.3 % | -0.2 % | 0.67 → 0.69 → 0.19 | 9.18 → 9.35 → 10.31 | 10.68 → 11.29 | 9.8452e-04 | = |
| 250 | 0.532 | 0.518 | 0.535 | +3.3 % | -2.7 % | 0.66 → 0.69 → 0.18 | 9.01 → 8.89 → 9.79 | 10.22 → 10.77 | 9.9999e-04 | = |
| 275 | 0.509 | 0.507 | 0.519 | +2.4 % | -0.4 % | 0.66 → 0.69 → 0.18 | 8.73 → 8.76 → 9.64 | 10.08 → 10.61 | 9.9609e-04 | = |
| 300 | 0.484 | 0.486 | 0.490 | +0.9 % | +0.5 % | 0.66 → 0.69 → 0.19 | 8.46 → 8.47 → 9.30 | 9.82 → 10.30 | 9.0339e-04 | = |

**L5_HIP_np4**

| step | O9 s/step | o0 s/step | o1 s/step | o1 vs o0 | o0 vs O9 | fwd_dist/eval O9 → o0 → o1 (ms) | diag/eval O9 → o0 → o1 (ms) | adapter/eval o0 → o1 (ms) | `[acc]` (o1) | vs O9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.860 | 1.063 | 0.659 | -38.0 % | +23.6 % | 1.55 → 1.38 → 0.48 | 1.80 → 1.20 → 1.74 | 7.35 → 8.67 | 9.9253e-04 | = |
| 25 | 0.203 | 0.197 | 0.194 | -1.1 % | -3.1 % | 2.88 → 2.80 → 0.57 | 1.15 → 1.05 → 1.43 | 7.53 → 6.11 | 1.1482e-03 | = |
| 50 | 0.236 | 0.228 | 0.226 | -0.7 % | -3.2 % | 2.90 → 2.82 → 0.57 | 1.26 → 1.17 → 1.55 | 7.58 → 6.00 | 1.0225e-03 | = |
| 75 | 0.250 | 0.243 | 0.240 | -1.3 % | -2.7 % | 2.92 → 2.91 → 0.56 | 1.34 → 1.25 → 1.60 | 8.50 → 6.80 | 1.2115e-03 | = |
| 100 | 0.265 | 0.258 | 0.253 | -2.0 % | -2.7 % | 2.91 → 2.92 → 0.60 | 1.51 → 1.31 → 1.68 | 10.30 → 8.63 | 1.2073e-03 | = |
| 125 | 0.271 | 0.263 | 0.257 | -2.3 % | -3.1 % | 2.90 → 2.83 → 0.59 | 1.56 → 1.32 → 1.72 | 10.69 → 9.08 | 1.0647e-03 | = |
| 150 | 0.277 | 0.269 | 0.263 | -2.1 % | -3.0 % | 2.95 → 2.91 → 0.59 | 1.70 → 1.43 → 1.85 | 10.96 → 9.27 | 1.1266e-03 | = |
| 175 | 0.281 | 0.270 | 0.264 | -2.3 % | -3.8 % | 2.99 → 2.91 → 0.64 | 1.74 → 1.44 → 1.85 | 10.86 → 9.25 | 1.1143e-03 | = |
| 200 | 0.283 | 0.273 | 0.268 | -1.8 % | -3.5 % | 2.93 → 2.86 → 0.61 | 1.84 → 1.41 → 1.77 | 10.53 → 8.93 | 1.0901e-03 | = |
| 225 | 0.282 | 0.274 | 0.270 | -1.2 % | -3.1 % | 3.01 → 2.90 → 0.63 | 1.78 → 1.41 → 1.81 | 9.11 → 7.53 | 9.8452e-04 | = |
| 250 | 0.276 | 0.269 | 0.262 | -2.7 % | -2.6 % | 2.95 → 2.89 → 0.59 | 1.74 → 1.43 → 1.76 | 8.08 → 6.39 | 9.9999e-04 | = |
| 275 | 0.273 | 0.264 | 0.258 | -2.5 % | -3.1 % | 2.92 → 2.80 → 0.60 | 1.68 → 1.34 → 1.68 | 8.00 → 6.34 | 9.9609e-04 | = |
| 300 | 0.271 | 0.261 | 0.251 | -3.7 % | -3.6 % | 2.98 → 2.93 → 0.58 | 1.58 → 1.23 → 1.53 | 8.11 → 6.36 | 9.0339e-04 | = |

**L4_SERIAL_np1**

| step | O9 s/step | o0 s/step | o1 s/step | o1 vs o0 | o0 vs O9 | fwd_dist/eval O9 → o0 → o1 (ms) | diag/eval O9 → o0 → o1 (ms) | adapter/eval o0 → o1 (ms) | `[acc]` (o1) | vs O9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.512 | 1.924 | 1.627 | -15.4 % | +27.3 % | 208.35 → 63.31 → 17.98 | 1.47 → 1.53 → 1.80 | 451.01 → 349.74 | 1.1338e-03 | = |
| 25 | 1.392 | 1.539 | 1.563 | +1.5 % | +10.6 % | 103.36 → 101.63 → 101.72 | 1.58 → 1.57 → 1.87 | 360.53 → 361.51 | 1.1244e-03 | = |
| 50 | 1.417 | 1.481 | 1.688 | +14.0 % | +4.5 % | 100.65 → 96.31 → 87.09 | 1.70 → 1.68 → 1.98 | 337.04 → 408.31 | 1.1144e-03 | = |
| 75 | 1.402 | 1.468 | 1.730 | +17.9 % | +4.7 % | 104.60 → 90.31 → 71.10 | 1.90 → 1.87 → 2.13 | 324.54 → 412.58 | 1.0797e-03 | = |
| 100 | 1.403 | 1.743 | 1.751 | +0.4 % | +24.2 % | 99.04 → 132.08 → 95.55 | 2.17 → 2.18 → 2.46 | 411.32 → 410.58 | 1.0380e-03 | = |
| 125 | 1.424 | 1.889 | 1.800 | -4.7 % | +32.6 % | 76.05 → 129.27 → 95.71 | 2.27 → 2.24 → 2.50 | 458.88 → 427.36 | 1.0660e-03 | = |
| 150 | 1.408 | 1.834 | 1.675 | -8.6 % | +30.3 % | 97.44 → 111.13 → 79.52 | 2.20 → 2.16 → 2.39 | 447.03 → 390.76 | 1.0114e-03 | = |
| 175 | 1.312 | 1.825 | 1.396 | -23.5 % | +39.1 % | 92.20 → 112.07 → 59.63 | 2.19 → 2.29 → 2.51 | 442.76 → 292.93 | 9.5737e-04 | = |
| 200 | 1.409 | 1.750 | 1.777 | +1.5 % | +24.2 % | 106.74 → 96.41 → 72.27 | 2.32 → 2.27 → 2.55 | 420.74 → 422.01 | 8.7885e-04 | = |
| 225 | 1.505 | 1.744 | 1.772 | +1.6 % | +15.8 % | 124.27 → 105.91 → 85.90 | 2.23 → 2.14 → 2.41 | 422.99 → 430.59 | 8.6536e-04 | = |
| 250 | 1.717 | 1.465 | 1.680 | +14.6 % | -14.6 % | 114.80 → 131.38 → 70.80 | 2.09 → 2.04 → 2.32 | 334.49 → 408.83 | 8.1017e-04 | = |
| 275 | 1.797 | 1.577 | 1.401 | -11.2 % | -12.3 % | 119.27 → 92.73 → 59.45 | 2.01 → 1.97 → 2.22 | 370.50 → 317.30 | 8.3881e-04 | = |
| 300 | 1.588 | 1.443 | 1.601 | +10.9 % | -9.1 % | 104.55 → 100.15 → 68.49 | 2.00 → 1.97 → 2.26 | 332.43 → 378.21 | 8.5650e-04 | = |
| 325 | 1.416 | 1.621 | 1.705 | +5.2 % | +14.5 % | 101.48 → 72.30 → 85.28 | 1.61 → 2.03 → 2.30 | 369.74 → 408.65 | 9.3266e-04 | = |
| 350 | 1.453 | 1.518 | 1.486 | -2.2 % | +4.5 % | 92.83 → 86.09 → 48.02 | 1.92 → 2.00 → 2.29 | 331.18 → 327.02 | 9.4444e-04 | = |
| 375 | 1.506 | 1.558 | 1.651 | +6.0 % | +3.5 % | 112.29 → 101.95 → 55.94 | 1.43 → 1.95 → 2.24 | 345.30 → 389.62 | 1.0166e-03 | = |
| 400 | 1.412 | 1.502 | 1.586 | +5.6 % | +6.4 % | 109.35 → 86.12 → 77.06 | 1.46 → 2.02 → 2.33 | 316.39 → 368.05 | 1.0679e-03 | = |
| 425 | 1.633 | 1.595 | 1.674 | +4.9 % | -2.3 % | 101.52 → 103.39 → 80.49 | 1.45 → 1.95 → 2.23 | 346.10 → 396.32 | 1.0547e-03 | = |
| 450 | 1.821 | 1.667 | 1.738 | +4.3 % | -8.5 % | 108.84 → 79.86 → 85.43 | 1.47 → 1.99 → 2.30 | 370.21 → 412.17 | 4.5554e-04 | = |
| 475 | 1.877 | 1.895 | 1.614 | -14.8 % | +0.9 % | 122.68 → 121.35 → 59.67 | 1.82 → 2.00 → 2.30 | 437.07 → 369.33 | 3.6193e-04 | = |
| 500 | 1.906 | 1.758 | 1.414 | -19.5 % | -7.7 % | 130.10 → 105.75 → 59.64 | 2.04 → 2.05 → 2.39 | 382.52 → 296.51 | 1.1160e-03 | = |

**L4_SERIAL_np4**

| step | O9 s/step | o0 s/step | o1 s/step | o1 vs o0 | o0 vs O9 | fwd_dist/eval O9 → o0 → o1 (ms) | diag/eval O9 → o0 → o1 (ms) | adapter/eval o0 → o1 (ms) | `[acc]` (o1) | vs O9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.638 | 2.540 | 2.050 | -19.3 % | -3.7 % | 397.03 → 386.49 → 253.74 | 0.51 → 0.48 → 0.71 | 738.31 → 571.11 | 1.1338e-03 | = |
| 25 | 3.213 | 3.260 | 2.302 | -29.4 % | +1.5 % | 609.25 → 647.12 → 331.18 | 0.35 → 0.35 → 0.58 | 1021.11 → 702.39 | 1.1244e-03 | = |
| 50 | 3.299 | 3.390 | 2.306 | -32.0 % | +2.8 % | 629.52 → 660.70 → 306.72 | 0.43 → 0.41 → 0.66 | 1063.85 → 703.11 | 1.1144e-03 | = |
| 75 | 3.616 | 3.432 | 2.432 | -29.1 % | -5.1 % | 706.62 → 678.34 → 341.08 | 0.48 → 0.43 → 0.66 | 1076.04 → 742.63 | 1.0797e-03 | = |
| 100 | 3.431 | 3.593 | 2.361 | -34.3 % | +4.7 % | 671.11 → 708.28 → 324.08 | 0.60 → 0.53 → 0.74 | 1125.69 → 715.10 | 1.0380e-03 | = |
| 125 | 3.181 | 3.681 | 2.559 | -30.5 % | +15.7 % | 597.18 → 727.41 → 359.89 | 0.60 → 0.60 → 0.82 | 1154.30 → 780.82 | 1.0660e-03 | = |
| 150 | 3.369 | 3.480 | 2.664 | -23.4 % | +3.3 % | 639.74 → 677.28 → 372.13 | 0.62 → 0.59 → 0.80 | 1088.70 → 817.37 | 1.0114e-03 | = |
| 175 | 3.524 | 3.515 | 2.600 | -26.0 % | -0.3 % | 688.58 → 666.43 → 371.03 | 0.63 → 0.64 → 0.85 | 1098.52 → 794.44 | 9.5737e-04 | = |
| 200 | 3.369 | 3.503 | 2.531 | -27.7 % | +4.0 % | 639.34 → 688.54 → 364.82 | 0.65 → 0.61 → 0.82 | 1095.36 → 772.36 | 8.7885e-04 | = |
| 225 | 3.566 | 3.623 | 2.399 | -33.8 % | +1.6 % | 711.48 → 713.90 → 329.11 | 0.56 → 0.59 → 0.79 | 1138.34 → 731.08 | 8.6536e-04 | = |
| 250 | 3.511 | 3.504 | 2.352 | -32.9 % | -0.2 % | 700.40 → 682.86 → 324.28 | 0.52 → 0.53 → 0.72 | 1103.37 → 719.97 | 8.1017e-04 | = |
| 275 | 3.510 | 3.248 | 2.384 | -26.6 % | -7.5 % | 691.39 → 629.07 → 337.04 | 0.47 → 0.50 → 0.68 | 1017.25 → 730.11 | 8.3881e-04 | = |
| 300 | 3.490 | 3.225 | 2.507 | -22.3 % | -7.6 % | 681.90 → 619.09 → 351.95 | 0.49 → 0.52 → 0.72 | 1007.47 → 769.28 | 8.5650e-04 | = |
| 325 | 3.291 | 3.280 | 2.551 | -22.2 % | -0.3 % | 640.36 → 626.44 → 348.93 | 0.55 → 0.54 → 0.76 | 1021.10 → 778.92 | 9.3266e-04 | = |
| 350 | 3.314 | 3.188 | 2.542 | -20.3 % | -3.8 % | 627.97 → 595.61 → 369.61 | 0.58 → 0.52 → 0.72 | 991.85 → 776.79 | 9.4444e-04 | = |
| 375 | 3.416 | 3.312 | 2.532 | -23.6 % | -3.0 % | 658.69 → 636.94 → 349.48 | 0.60 → 0.57 → 0.79 | 1022.88 → 763.97 | 1.0166e-03 | = |
| 400 | 3.364 | 3.313 | 2.643 | -20.2 % | -1.5 % | 639.02 → 637.12 → 383.36 | 0.61 → 0.59 → 0.79 | 1026.09 → 805.14 | 1.0679e-03 | = |
| 425 | 3.682 | 3.227 | 2.413 | -25.2 % | -12.4 % | 720.06 → 600.84 → 322.29 | 0.57 → 0.56 → 0.80 | 998.46 → 726.92 | 1.0547e-03 | = |
| 450 | 3.516 | 3.307 | 2.640 | -20.2 % | -5.9 % | 688.38 → 635.05 → 374.22 | 0.63 → 0.59 → 0.79 | 1025.63 → 803.29 | 4.5554e-04 | = |
| 475 | 3.394 | 3.322 | 2.638 | -20.6 % | -2.1 % | 646.72 → 630.68 → 374.83 | 0.66 → 0.62 → 0.84 | 1028.40 → 800.63 | 3.6193e-04 | = |
| 500 | 3.569 | 3.494 | 2.566 | -26.6 % | -2.1 % | 685.65 → 672.08 → 349.31 | 0.67 → 0.70 → 0.81 | 1078.89 → 773.17 | 1.1160e-03 | = |

**Out of scope, noticed and not changed.**
- **Maintenance (O11).** `ff_maintain` is 38.5–49.6 % of the HIP step after
  O6, `comm_plan_build` 7.6–33.9 %, `commplan_finalize_m2l` 2.7–18.2 %.
- **`m2l_kernel` is above O3's 5 % reopen line** at every HIP run (6.4–11.0 %
  median), as after O9. O3's reopen is not this task's.
- **The forward and reverse migrates** (`ff_fwd_migrate`, `ff_rev_migrate`,
  3.2 % each at L4 np4) and the reverse distributor (1.9 %) are unchanged.
  Cabana allocates fresh send and receive buffers on every migrate, so each
  GPU-aware send starts from a new allocation; the time is latency, not volume
  (2562 tuples of 80 bytes at L4). Reducing it needs a Cabana-side buffer
  reuse or a host-staged route. Not attempted.

**Affects:**
- **The user** — `FmmParams::parallel_p2p_pair_count` defaults on, as this
  task required, but it slows its own target in every run (+10–101 % in
  `ff_diagnostics`). **It needs a ruling:** default it off (the serial loop),
  or remove it. Either is a one-line change that can ride O11's install;
  reinstalling now for it alone would break the one-install rule.
- **O11** — next. Its baseline is O6's knob-on SMS (the shares above):
  `ff_maintain` 43.2 / 38.5 / 49.6 / 45.1 % (L4 np1, L4 np4, L5 np1, L5 np4),
  `comm_plan_build` 23.4 / 7.6 / 33.9 / 18.3 %, `commplan_finalize_m2l`
  9.8 / 2.7 / 18.2 / 8.0 %, `maint_compare_build` 6.2 / 10.2 / 2.8 / 6.7 %,
  `maint_sweep_setup` 6.3 / 5.2 / 8.1 / 6.4 %. Its rows must pass
  `forward_route_from_reverse=1` and an explicit `parallel_p2p_pair_count`
  per the ruling above. `ff_diagnostics` (1.2–5.7 % on HIP) still has no
  split; if O11's install has room, two Beatnik sub-timers inside it (the map
  build and the lookup loop) would settle where its np1 cost lies.
- **O10** — its split is in hand at every HIP SMS run (table above). At np4 it
  is two halves: `m2l_comm`, the pre-sweep multipole exchange (37–42 % of the
  target), and the per-depth loop's `dn_post_m2l` (47–48 %: allreduce 12–13 %,
  `l2l_kernel` 14–15 %, `l2l_comm` 7–11 %, the rest 11 %), with `dn_pre_m2l`
  11–13 %. "Skip depths with no shared cells" and "coalesce the per-depth
  collectives" both address `dn_pre_m2l` + `dn_post_m2l` (about 60 % at np4);
  neither touches `m2l_comm`. O11's knob-on SMS remains O10's baseline.
- **O7** — SERIAL's forward distribute fell 47 % at np4 (984 → 524 s summed)
  and 27 % at np1, so the reverse distributor is now SERIAL np4's largest
  phase (49 % of the step) and SERIAL np4 is 26.5 % faster. O7's baseline is
  this task's SERIAL `o1` rows (`f3gpoMCibuNo` np1, `f3gpoMgdYP7M` np4). The
  reverse distributor's `createWithoutTopology` (a `MPI_Reduce_scatter`, the
  count exchange and a barrier) is the next SERIAL target; its topology is not
  known locally after maintenance.
- **V1** — not triggered by O6: `[acc]` is bit-identical to O9 at every SMS
  state. `forward_route_from_reverse` is on by default, so the milestone tier
  exercises it; FmmVsDirect already passed with it at ranks 1–6. Its
  invalid-record path (a changed row count) runs `setup()`, as the claims path
  did. No run in this task took that path (the SMS mesh is frozen), so it is
  verified by construction only; V1 should note whether any FMM-driven run in
  its gate or tier changes the row count.
- **S0** — `recordForwardRoute` searches the neighbour blocks per tuple, which
  is `log2(neighbours)` steps; at 16–64 ranks that is at most 6. The claims
  handshake it replaces did a full distributor construction and migrate per
  evaluation, so the saving should grow with the rank count.

## Decision: `parallel_p2p_pair_count` off by default

**Ruled by the user after O6:** `FmmParams::parallel_p2p_pair_count`
defaults to `false`, and finding the cost of `ff_diagnostics` is recorded in
README "Future Optimizations".
- **Why.** On made `ff_diagnostics` slower in all six O6 runs (+10 to
  +101 %, log `## O6`, "Bugs only running revealed"), and the count is
  identical either way.
- **What changed.** One line, the default in `src/Beatnik_Params.hpp`, plus its
  doc comment and the README "FMM tunables" row. The knob and both code paths
  stay, so the investigation can toggle it.
- **Not installed yet.** The change rides O11's single install, so the binary
  installed now still defaults to `true`. Every SMS row passes the knob
  explicitly, so no measurement depends on the installed default. O11's rows
  pass `forward_route_from_reverse=1,parallel_p2p_pair_count=0`.
- **The default-on rule for O knobs is set aside for this knob only**, by this
  ruling.

**Affects:** O11 (installs the new default; its rows pass the knob as `0`);
V1 (the milestone tier runs with it off, the serial loop that every
milestone run before O6 used).

## Housekeeping: raw job logs deleted (2026-11-02)

The repo-root job logs of every DONE task in this topic were deleted: the four
T9b `beatnik_milestone_Milestone0{Fmm,FmmL4}_*` logs (T0's inputs), and the
`beatnik_cprof_*`, `beatnik_cpb_*`, `beatnik_o1_*`, `beatnik_o8_*`,
`beatnik_o5_*`, `beatnik_o9_*` and both `beatnik_t4_fmm_vs_direct` logs. The
job IDs and tables in this log are now the only record of those runs; a
filename cited above names a file that no longer exists.

**Kept:** O6's five SMS logs, `beatnik_o6_*.f3gpo*.log`. They are O11's
by-state baseline (and their SERIAL rows O7's), and `## O6` records only
selected columns per state. Delete them once O11 is DONE and O7 is DONE or
NOT TAKEN.

## O7 — NOT TAKEN, resolved in ff-adapter-comm

O7 is closed without a task here. `tasks/ff-adapter-comm.md` carried it and is
COMPLETE (its `## Sweep` passed). Its T1 found the cause: the Cabana
distributors' host kernels run on `Kokkos::OpenMP` at `OMP_NUM_THREADS=24`
inside a Serial program; at one thread SERIAL L4 np4 is 2.6x faster than np1.
Its T2/T3 added `FmmParams::persistent_comm_plan` (default `true`), whose
kernels run on Beatnik's `ExecutionSpace`, and its V1 measured np4 / np1
summed step wall at 0.354 with the plan and 0.361 with Cabana at one thread.
`Optimizations.md` replaces the old SERIAL entry with "SERIAL FMM runs run
host kernels on 24 OpenMP threads", which keeps the 24-thread plan route open.

O6's SERIAL SMS rows (`beatnik_o6_*.f3gpo*.log`) are no longer needed as O7's
baseline; the housekeeping note above still keeps them for O11.

**Affects:** none — O7 leaves the Phase O sequence (O11 → O10 → V1).
