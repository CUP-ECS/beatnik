# Far-field adapter communication — progress log

Session record for ff-adapter-comm. Companion to `ff-adapter-comm.md`, which
holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `ff-adapter-comm.md` can cite
it by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run. A reviewer whose
`git diff <last commit on the Commits line>..HEAD -- src tests examples CMakeLists.txt cmake scripts/tuolumne`
is empty reuses those binaries and outputs and does not recompile.

Reviews of a task are recorded here too, as `## <ID> review` sections written
by `review-task`, and a feature-wide sweep as `## Sweep`. They follow the same
rules, end with the same `**Affects:**` line, and are how a later session
learns what a review required.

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

## T1

**Commits:** `a98f7bd` (code, readers, `launch_env` column).
**Jobs:**
- `f3qx4UzjR9WF` — `scripts/tuolumne/canopy_profiling_baseline.flux` with a
  six-row `BEATNIK_CPS_SWEEP` and `--job-name=beatnik_cpb_ffac_t1`, output
  `beatnik_cpb_ffac_t1.f3qx4UzjR9WF.log` in the checkout root. Waits and work
  split on SERIAL (24 and 1 OpenMP threads) and HIP, L4, np 1 and np 4. rc 0.
  Submit: `BEATNIK_CPS_SWEEP="$(cat t1sweep)" flux batch --job-name=beatnik_cpb_ffac_t1 scripts/tuolumne/canopy_profiling_baseline.flux`;
  rows `<label> 4 <np> <steps> 25 <space> <knob string> <estimate> <launch_env>`,
  knob string the Conventions one, `launch_env` `-` or `OMP_NUM_THREADS=1`.

**Shared install.** One `spack install` of the dev env served this task and
ff-evaluate-overheads T1 and T2 (`tasks/ff-evaluate-overheads-progress-log.md`,
`## T1`): HEAD `a98f7bd`, carrying `1babc0e` and `769467d` (ff-evaluate-overheads
T1, T2) and this task's `a98f7bd`; canopy `c5b448f`. Every `.cpp` under
`src tests examples` touched, `HIPCC_*_FLAGS_APPEND` unset, `flux jobs` showed
no job of this user reading the dev env. The job's binary mtime is 13:08:09.
No new warnings in changed files (all 85 are in Kokkos' HIP launch header).

**Decisions** (not reopened):
- The waits join `kFfPhases` (they sit inside `ff_evaluate_total`, so the
  twelve phases tile it); the reducer prints them as a separate `WAIT` column
  (`wait/ffe`), outside `ADAPTER`. A log without them prints `n/a` there.
- The `ff_diag_*` sub-phases stay out of `kFfPhases` and out of `WAIT`.
- One shared install with ff-evaluate-overheads T1 and T2.
- No `regression` gate and no `milestone` run.

**Implementation notes.** `BEATNIK_PROFILING_WAIT( key, comm )` is a
`do { ScopedTimer; MPI_Barrier; } while ( 0 )` at level ≥ 2 and
`do { (void)( comm ); } while ( 0 )` below. The forward wait sits after the
`ff_pack` scope; the reverse wait immediately before the reverse-distributor
lambda; every rank reaches both. `canopy_profiling_baseline.flux`'s ninth
column is validated as `NAME=VALUE[,…]` (a malformed one fails the row) and
echoed in both the `===` and `command:` lines.

**Only running revealed.** `flux run --env=OMP_NUM_THREADS=1` reaches mpibind,
which then binds one thread per task (`mpibind: task 0 nths  1`), so the arm
is real; the 24-thread rows print `nths 24`.

**Measured** — summed over each run, mean (max over ranks); per evaluation;
share of summed step wall:

| Run | step ms | fwd_wait | fwd_distribute | fwd_migrate | rev_wait | rev_distribute | rev_migrate | ff_solve | ff_maintain |
|---|---|---|---|---|---|---|---|---|---|
| ser24 np 1 | 1507.9 | 0.001 ms, 0.00 % | 69.814 ms, 13.89 % | 0.414 ms, 0.08 % | 0.003 ms, 0.00 % | 268.393 ms, 53.40 % | 0.526 ms, 0.10 % | 140.216 ms | 19.235 ms |
| ser1 np 1 | 450.3 | 0.001 ms | 0.075 ms, 0.05 % | 0.052 ms, 0.03 % | 0.001 ms | 0.194 ms, 0.13 % | 0.090 ms, 0.06 % | 132.084 ms | 14.350 ms |
| ser24 np 4 | 2398.3 | 0.087 (0.136) ms, 0.01 % | 333.724 ms, 41.75 % | 0.476 ms, 0.06 % | 0.313 (0.469) ms, 0.04 % | 398.154 ms, 49.80 % | 0.491 ms, 0.06 % | 49.856 (50.166) ms | 11.670 ms |
| ser1 np 4 | 172.7 | 0.046 (0.082) ms, 0.08 % | 0.286 ms, 0.50 % | 0.101 ms, 0.18 % | 0.329 (0.489) ms, 0.57 % | 0.430 ms, 0.75 % | 0.117 ms, 0.20 % | 47.472 (47.800) ms | 7.052 ms |
| hip np 1 | 99.6 | 0.001 ms | 0.167 ms, 0.50 % | 0.099 ms, 0.30 % | 0.001 ms | 0.237 ms, 0.71 % | 0.094 ms, 0.28 % | 11.997 ms | 18.492 ms |
| hip np 4 | 100.1 | 0.080 (0.139) ms, 0.24 % | 0.474 ms, 1.42 % | 1.283 ms, 3.84 % | 0.504 (0.790) ms, 1.51 % | 0.498 ms, 1.49 % | 1.320 ms, 3.95 % | 13.293 (13.736) ms | 12.978 ms |

Summed walls: ser24 np 1 150.79 s, ser1 np 1 45.03 s, ser24 np 4 239.83 s,
ser1 np 4 17.27 s (100 steps each); HIP 19.93 s and 20.03 s (200 steps).

**(a) OpenMP: confirmed, and it is almost the whole SERIAL cost.** With one
OpenMP thread the four distribute/migrate phases fall from 339.1 to 0.41 ms per
evaluation at np 1 (824x) and from 732.8 to 0.93 ms at np 4 (785x); the step
falls 3.35x at np 1 (1507.9 → 450.3 ms) and 13.9x at np 4 (2398.3 → 172.7 ms).
`ff_solve` moves little but not zero: −5.8 % at np 1 (140.2 → 132.1 ms) and
−4.8 % at np 4 (49.9 → 47.5 ms); `ff_maintain` falls 25 % and 40 %. Those are
Kokkos::Serial code in Beatnik and Canopy, so the residual is probably OpenMP
work elsewhere in the step (Cabana or Kokkos host-space kernels touched from
them) or 24 spinning `OMP_WAIT_POLICY` threads stealing the core; not
separated here.

**(b) Imbalance: negligible.** At np 4 on SERIAL the waits are
`ff_fwd_wait` 0.087 ms mean / 0.136 ms max and `ff_rev_wait` 0.313 / 0.469 ms
per evaluation against 333.7 and 398.2 ms of distribute: under 0.2 % of the
distribute time is waiting on another rank. R1 does not fire. On HIP np 4 the
reverse wait is 0.50 / 0.79 ms, the same order as the reverse distribute
(0.50 ms).

**(c) Nothing of SERIAL np 4's excess over np 1 remains outside the adapter.**
At one thread np 4 is 2.6x *faster* than np 1 (172.7 vs 450.3 ms/step); the
O7 slowdown ("SERIAL np 4 slower than np 1") is the 24-thread OpenMP kernels
inside Cabana's distributor (Approach table: `memory_space::execution_space`
is `Kokkos::OpenMP` on `HostSpace`). The remaining adapter cost at ser1 np 4
is 0.93 ms/eval, 1.6 % of the step.

**HIP.** The migrates remain the largest adapter phases at np 4 (1.28 and
1.32 ms per evaluation, 3.84 % and 3.95 % of the step), as the
"latency-bound" entry says; T2's plan targets those.

**Affects:**
- T2 — its SERIAL motivation is largely gone: `OMP_NUM_THREADS=1` alone removes
  >99.8 % of the SERIAL distribute time, so the plan's "kernels on
  Beatnik's `ExecutionSpace`" clause is the part that matters on SERIAL, and the
  SERIAL leg of T2's exit criterion (plan arm faster than Cabana arm in every
  run) will compare against a Cabana arm running 24-thread OpenMP unless the
  runs pin `OMP_NUM_THREADS`. Whether T2's SERIAL jobs run with
  `launch_env OMP_NUM_THREADS=1` (a fair Cabana baseline) is a design decision
  for the user before T2 starts. The HIP case (migrates 3.8–4.0 % at np 4) is
  unchanged.
- T3 — its SERIAL gate (`ff_fwd_distribute` ≥ 2 % of the SERIAL L4 np 4 step)
  has a denominator that moves 13.9x with the thread count, so it needs the
  same `launch_env` decision as T2.
- V1 — the "SERIAL FMM runs are slower at 4 ranks than at 1" entry is answered
  by T1's measurement (OpenMP thread count); V1's rule for it should be
  revisited with T2.

## T1 review

**Verdict:** Rework
**Reviewed:** `a98f7bd^..a98f7bd` (code); `b822ccf` (doc and log) read for the
claims. `git diff a98f7bd..HEAD -- src tests examples CMakeLists.txt cmake scripts/tuolumne`
is not empty: it is `37a5ce2` (ff-evaluate-overheads T1 review nits), five
files, every changed line a `//`, `///` or `#` comment or README prose, so no
compiled statement changed and the installed binaries from `a98f7bd` stand. No
install and no job.
**Evidence:** implementing session's job `f3qx4UzjR9WF`, output
`beatnik_cpb_ffac_t1.f3qx4UzjR9WF.log` read in full —
`scripts/tuolumne/canopy_profiling_baseline.flux`, `COMPLETED`, rc 0, queue
wait 2 min 47 s, run 9.4 min; it echoes `beatnik commit = a98f7bd…` and canopy
`c5b448f`. All six launches print `[cpb] LAUNCH … wall=` and the job ends
`total wall 543s rc=0`. `fmm_profile_reduce.py --self-test` passes;
`--format probe --states` on the log passes the count check on 9/9/5/5/5/5
`[cost]` rows with 0 excluded, and `ff_fwd_wait`, `ff_rev_wait` (and `.max`)
have 0 sentinels in every run. `[acc]` rows of `t1ser24` and `t1ser1` are
identical in every printed field (`acc_rel`, `acc_max_abs`, `acc_scale`, …) at
steps 1, 25, 50, 75, 100, at np 1 and at np 4. mpibind prints `nths  1` for
both `t1ser1` launches (np 4: one cpu per task) and `nths 24` for the others;
the `--env=OMP_NUM_THREADS=1` reaches the `command:` line only on those rows,
and the eight-column-equivalent `-` rows (empty `_launch_env`, `set -u`, bash
4.4.20) launch with no `--env`. The table of `## T1` was recomputed from the
`[cost]` rows (per-window per-evaluation values weighted by `evals`, shares
over the sum of `step_wall × steps`) and every cell matches. Statements (a)–(c)
follow from those numbers; the probe's header shows `m2l_op_count_cap=65536`
(its own default) and `overflow_clears=0` in every row, so the step is not
cap-driven. Both waits are reached by every rank: the forward wait sits after
the `ff_pack` scope and before `int reuse`, the reverse wait before the
reverse-distributor lambda, with no rank-dependent return or throw between
either wait and the collective after it; below level 2 the macro is
`do { (void)( comm ); } while ( 0 )`.

1. [blocking] `scripts/tuolumne/steve_profiling/phases_beatnik.json:3,9` —
   the two new phases make the `beatnik` phase set fail on every results
   directory recorded before `a98f7bd`. `plot_profile.py` raises on an absent
   phase key unless `--absent-as-zero` is given (`plot_profile.py:146-149`),
   and neither `make_figures.sh:57` nor `compare_profile.py:76` passes it for
   this set. Reproduced on the steve-profiling2 baseline results
   (`/p/lustre5/stewartj/beatnik/sp2/results/baseline`, from which
   `reports/steve_profiling2/` is built): `plot_profile.py --phases
   phases_beatnik.json --total ff_evaluate_total …` exits with `error: timer
   key ff_fwd_wait absent at np=1 state=first sample=1`, where the
   `a98f7bd^` JSON writes both figures. This breaks the Conventions row "the
   readers accept a log without them" and the **Fill in** purpose "so
   steve-profiling's checks still tile". Fix: let the two wait keys count as
   0 when absent in this set only (not `--absent-as-zero` for the whole set,
   which would also zero an absent `ff_evaluate_total` or `ff_*` phase from a
   level-1 run), in `plot_profile.py` and `compare_profile.py` alike, and
   check it by running the `beatnik` set on one pre-`a98f7bd` results
   directory and on one that carries the keys.
2. [nit] `tasks/ff-adapter-comm-progress-log.md`, `## T1` (a) — "825x" at
   np 1 is 824x from the unrounded sums (339.147 / 0.4116 ms per evaluation);
   the np 4 785x is right.
3. [nit] `## T1` **Affects:** omits T3, whose SERIAL gate
   (`ff_fwd_distribute` ≥ 2 % of the SERIAL L4 np 4 step) has a denominator
   that moves 13.9x with the thread count (2398.3 vs 172.7 ms/step); T3's
   SERIAL rows need the same `launch_env` decision as T2's.
4. [follow-up] T1's dependency on ff-evaluate-overheads T1 (the raised
   `FmmParams::m2l_op_count_cap` default) does not reach this probe, which
   pins `m2l_op_count_cap=65536` (`Beatnik_Probe_FmmCost.cpp:184`); at L4 no
   row overflows, so T1's numbers are unaffected, but the design's stated
   reason for the ordering does not apply to the probe's rows.

The **Affects:** claims of `## T1` are justified by the job: `OMP_NUM_THREADS=1`
removes 99.92 % (np 1) and 99.90 % (np 4) of the two distribute phases, so a
SERIAL T2 comparison against a 24-thread Cabana arm would credit the plan
with a thread-count effect; and at one thread SERIAL np 4 is already 2.6x
faster than np 1, so V1's deletion rule for the O7 entry would be met for a
reason the design does not name.

**Affects:** T2 — depends on `T1r` (resolve finding 1) instead of T1; T3 —
its SERIAL gate needs the `launch_env` decision of `## T1`'s T2 clause.

## T1 fix

**Commits:** `e7932a2`.
Resolves the T1 review's blocking finding. `plot_profile.py` gains
`OPTIONAL_KEYS = ("ff_fwd_wait", "ff_rev_wait")`, which `phase_stats` counts as
0 when absent in every phase set; every other absent key still fails unless
`--absent-as-zero` (so a level-1 run missing `ff_evaluate_total` still fails).
`compare_profile.py` calls the same `phase_stats`; its docstring and
`make_figures.sh`'s header say so. No install and no job: pure Python on the
login node.

Verified on `/p/lustre5/stewartj/beatnik/sp2/results/baseline` (no wait keys),
`--basis cartesian_taylor_quantized --phases phases_beatnik.json --total ff_evaluate_total`:
before the fix `error: timer key ff_fwd_wait absent at np=1 state=first sample=1`
(rc 1); after it rc 0, both figures written, the two wait bars 0. On a copy of
those CSVs with `ff_fwd_wait`/`ff_rev_wait` rows added (values copied from
`ff_pack`), rc 0 and the wait bars carry the copied values (0.0586 ms/eval at
np 1, 0.0352 at np 4). The review's two nits (824x; T3 in **Affects:**) are
corrected in `## T1` above.

**Affects:** T2, T3 — the `launch_env` / `OMP_NUM_THREADS` decision for their
SERIAL legs is open and is the user's.

## T1 re-review

**Verdict:** Passed
**Reviewed:** `e7932a2` (the fix: `plot_profile.py`, `compare_profile.py`,
`make_figures.sh`) and the `## T1` corrections in `e7932a2`/`42fd74e`, against
the T1 review's findings; `a98f7bd` as reviewed in `## T1 review`.
`git diff a98f7bd..HEAD -- src tests examples CMakeLists.txt cmake` is still
only `37a5ce2` (comments), so the job evidence of `## T1 review` stands. No
install and no job.
**Evidence:** pure Python on the login node, on the steve-profiling2 results
in `/p/lustre5/stewartj/beatnik/sp2/results/{baseline,exact,admissible}`
(none carries `ff_fwd_wait`):
- `plot_profile.py --basis cartesian_taylor_quantized --phases
  phases_beatnik.json --total ff_evaluate_total` on `baseline`: rc 0, both
  figures written, the four wait rows (np 1 and 4, both waits) 0; every
  non-wait row of `fmm_strong_steady.csv` is identical to the output of the
  `a98f7bd^` `phases_beatnik.json` on the same data.
- Failure direction: the same call on a copy of `baseline` with the
  `ff_evaluate_total` rows removed exits 1 with `error: timer key
  ff_evaluate_total absent at np=1 state=first sample=1`; with the `ff_pack`
  rows removed, `error: timer key ff_pack absent …`. Only the two waits are
  optional.
- `compare_profile.py --run baseline=… --run exact=… --run admissible=…`:
  rc 0, all eight figure sets written, `beatnik_first`/`beatnik_steady`
  included.
- In `phase_stats`, an absent optional key reaches only `timers.get(k, 0s)`
  (single-key path) or `ranks.get(k, {})` (multi-key path), so no lookup can
  raise on it.
The `## T1` nits (824x; T3 in **Affects:**) are corrected as the review asked.

1. [nit] `scripts/tuolumne/steve_profiling/plot_profile.py:43-47` — the module
   docstring still says an absent phase key is an error unless
   `--absent-as-zero` is given, and that every set but `maintain` runs without
   it; it does not name `OPTIONAL_KEYS`, which `phase_stats`, the
   `compare_profile.py` docstring and the `make_figures.sh` header now do.
   CLAUDE.md, "Describe the code as it is now". One sentence fixes it; fold
   into the next edit of the file.

**Affects:** T2 — ready for `write-prompt` (T1 Passed; no `T1r` task is
needed, the fix landed as `e7932a2`); T2, T3 — the `launch_env` /
`OMP_NUM_THREADS` decision for their SERIAL legs stays open for the user.

## T2

**Commits:** `f5c950b` (plan header, adapter route, `FmmParams` member, probe
knob, README row, unit test, sweep script), `1f90cba` (unit-test compile fix);
the design-doc and log commit that records them follows.
**Jobs:** all three submitted together from the checkout root, binaries from
`1f90cba` (exe mtime 14:08:49; commit 14:02:21), canopy `c5b448f`:
- `f3r9rnpLDXRh` — `scripts/tuolumne/ff_adapter_comm_check.flux`, output
  `beatnik_ffac_check.f3r9rnpLDXRh.log`. Both binaries at ranks 1–6:
  `Beatnik_Test_FarFieldCommPlan SUMMARY: PASS (6/6)`,
  `Beatnik_Test_FmmVsDirect SUMMARY: PASS (6/6)`, rc 0. Passing direction,
  and the failure direction through unit cases 4 and 5.
- `f3r9rnxtsNqD` — `scripts/tuolumne/canopy_profiling_baseline.flux`, output
  `beatnik_cpb_ffac_t2hip.f3r9rnxtsNqD.log`; HIP L4 np 1 and np 4, 200 steps,
  `sample_every 25`, `=1` then `=0` at np 1, `=0` then `=1` at np 4. rc 0.
  `[acc]` identical; the four phases lower with `=1` in both runs, by 7.86 %
  of the `=0` step wall at np 4.
- `f3r9ro7TXEEj` — the same script, output
  `beatnik_cpb_ffac_t2ser.f3r9ro7TXEEj.log`; SERIAL L4 np 1 and np 4, 100
  steps, `sample_every 25`, same arm order, every row `launch_env
  OMP_NUM_THREADS=1`. rc 0. `[acc]` identical; the four phases lower with `=1`
  in both runs.

Submit lines (`$S` holds the two four-row sweep files, rows `<t2on|t2off> 4
<np> <steps> 25 <HIP|SERIAL> <knob string>,persistent_comm_plan=<1|0>
<estimate> <-|OMP_NUM_THREADS=1>`):
`flux batch scripts/tuolumne/ff_adapter_comm_check.flux`;
`BEATNIK_CPS_BUDGET=800 BEATNIK_CPS_SWEEP="$(cat $S/t2hip_sweep)" flux batch -t 15m --job-name=beatnik_cpb_ffac_t2hip scripts/tuolumne/canopy_profiling_baseline.flux`;
the same with `t2ser_sweep` and `--job-name=beatnik_cpb_ffac_t2ser`.

**Install.** Every `.cpp` under `src tests examples` touched after `f5c950b`,
`HIPCC_*_FLAGS_APPEND` unset, and `flux jobs` showed one job of this user,
`f3r8wSBXsgZM` (pending, `canopy-scale-profile`), which activates
`~/spack_envs/tuolumne_trilinos` and runs staged binaries, so nothing read the
dev env. The first `spack install` stopped on a compile error in the new unit
test (below); after `1f90cba` the second, run the same way without a second
touch (the headers had not changed since it), rebuilt incrementally and
succeeded: beatnik `ckhvawf` at HEAD `1f90cba`, canopy `c5b448f`. Warnings:
110 across both build logs, every one an `amdgpu-waves-per-eu` occupancy note
on Canopy's `UpwardSweep`/`DownwardSweep` kernels in Kokkos'
`Kokkos_HIP_KernelLaunch.hpp`; none names a Beatnik file or the plan.

**Decisions** (not reopened):
- Every probe row passes the Conventions knob string
  `quantize_root_half_width=1,device_op_table_assembly=1,indexed_comm_plan=1,dense_key_classify=1,forward_route_from_reverse=1,p2p_pair_count=1`
  plus `persistent_comm_plan=<0|1>`. `p2p_pair_count=1` reproduces T1's and
  O6's conditions (the old `parallel_p2p_pair_count` key no longer exists) and
  touches none of the four distribute/migrate phases.
- Every SERIAL row, in both arms, carries `launch_env OMP_NUM_THREADS=1`;
  mpibind printed `nths  1` for all 10 SERIAL tasks.
- No regression-gate run and no milestone run (Build budget).

**Destination storage.** Under the plan the forward migrate writes straight
into `_canopy_particles`, reusing its storage. Canopy keeps no copy of it:
`Solver::setup`/`auto_maintain` take the AoSoA by reference and hold no AoSoA
or slice member; `TreePartitioner::sort_particles_by_leaf` permutes it in
place through a scratch View; `migrate_particles` builds a new AoSoA and
rebinds the caller's handle (`particles = migrated`), after which the next
forward migrate reuses that allocation. So no separate persistent destination
is needed. The reverse migrate writes into the new member
`_returned_particles`, and the reverse plan's destination View is the
grow-only member `_origin_ranks`, passed as a `subview` of `num_local`
entries. The `=0` arm is the code as it was.

**Signatures changed.**
- `buildForwardDistributor( int, int& )` → `Kokkos::View<int*, MemorySpace>
  claimedForwardDestinations( int, int& )`; `routedForwardDistributor` →
  `routedForwardDestinations`, same return type, returning `_route_dests`
  itself when valid and a fresh View of `ns` `-1` entries otherwise. Their one
  caller builds the plan or a `Cabana::Distributor` from the View, held in a
  `std::optional`, inside `ff_fwd_distribute` before the `MPI_LAND`.
- `recordForwardRoute` → `template <class Plan> bool recordForwardRoute(
  const Plan&, const aosoa_type&, int )`, body unchanged.
- `FarFieldSolver` gains `_forward_plan`, `_reverse_plan` (constructed from the
  constructor's `comm` under `BEATNIK_ENABLE_CANOPY`), `_returned_particles`
  and `_origin_ranks`.
- New `FarFieldCommPlan<ExecutionSpace, MemorySpace>`: `build( View<const
  int*, MemorySpace> )`, `template <class AoSoA> migrate( const AoSoA&,
  AoSoA& )`, the six Cabana-named accessors. Steering is stable by counting
  exports per (slot, block of 32 elements), an exclusive `parallel_scan` over
  that table in slot-major order, and a per-block walk in ascending index;
  every kernel is on `RangePolicy<ExecutionSpace>`, and the count View is
  zeroed with `deep_copy( ExecutionSpace(), … )` so nothing runs on
  `MemorySpace::execution_space`. Buffers are grow-only `char` Views
  reinterpreted as the AoSoA's `tuple_type`; messages are `MPI_BYTE` in
  `INT_MAX`-byte pieces, as `cabanaIsend` chunks them. The destructor skips
  `MPI_Comm_free` if MPI is already finalized.

**Only building or running revealed.** One compile error, no runtime bug:
Cabana's default AoSoA vector length is 64 on `HIPSpace` and 16 on
`HostSpace`, so a host mirror of a device AoSoA is not
`AoSoA<…, HostSpace>`; the test now names a host type at the device vector
length (`1f90cba`). The plan's forward order (self first, ascending rank,
ascending index) changed no printed `[acc]` digit at np 4 on either backend,
so R2 did not fire.

**Measured** — per run, per evaluation in ms; then the sum over the run in ms;
waits at np 4 as mean (max over ranks); the four-phase column adds its share
of summed step wall. 600 evaluations per HIP run, 300 per SERIAL run.

| Run | arm | step ms (sum s) | fwd_wait | fwd_distribute | fwd_migrate | rev_wait | rev_distribute | rev_migrate | four phases |
|---|---|---|---|---|---|---|---|---|---|
| HIP np1 | =1 | 91.91 (18.38) | 0.001; 0.5 | 0.181; 108.6 | 0.035; 21.3 | 0.001; 0.5 | 0.168; 100.7 | 0.036; 21.5 | 0.420; 252.0; 1.37 % |
| HIP np1 | =0 | 91.08 (18.22) | 0.001; 0.5 | 0.165; 99.2 | 0.094; 56.7 | 0.001; 0.5 | 0.190; 114.2 | 0.083; 50.0 | 0.533; 320.1; 1.76 % |
| HIP np4 | =1 | 87.75 (17.55) | 0.053 (0.103); 31.8 | 0.197; 118.0 | 0.196; 117.3 | 0.503 (0.800); 301.7 | 0.188; 112.8 | 0.202; 121.3 | 0.782; 469.4; 2.67 % |
| HIP np4 | =0 | 107.80 (21.56) | 0.139 (0.219); 83.2 | 0.516; 309.4 | 1.339; 803.5 | 0.527 (0.837); 316.2 | 0.542; 325.0 | 1.209; 725.6 | 3.606; 2163.6; 10.04 % |
| SERIAL np1 | =1 | 487.85 (48.79) | 0.001; 0.3 | 0.034; 10.2 | 0.061; 18.4 | 0.002; 0.7 | 0.092; 27.7 | 0.094; 28.1 | 0.281; 84.4; 0.17 % |
| SERIAL np1 | =0 | 483.68 (48.37) | 0.001; 0.3 | 0.085; 25.6 | 0.068; 20.5 | 0.002; 0.7 | 0.227; 68.0 | 0.100; 30.0 | 0.480; 144.1; 0.30 % |
| SERIAL np4 | =1 | 170.39 (17.04) | 0.050 (0.090); 15.1 | 0.028; 8.4 | 0.072; 21.7 | 0.334 (0.502); 100.1 | 0.039; 11.6 | 0.090; 27.0 | 0.229; 68.7; 0.40 % |
| SERIAL np4 | =0 | 173.09 (17.31) | 0.039 (0.067); 11.8 | 0.285; 85.4 | 0.100; 30.1 | 0.333 (0.503); 99.8 | 0.410; 123.1 | 0.114; 34.3 | 0.910; 273.0; 1.58 % |

The criterion, per run — four-phase sum `=0` minus `=1`, summed, as a share
of the `=0` arm's summed step wall: HIP np 1 68.1 ms, 0.37 %; **HIP np 4
1694.1 ms, 7.86 % (threshold 0.6 %)**; SERIAL np 1 59.7 ms, 0.12 %; SERIAL
np 4 204.3 ms, 1.18 %. Lower in all four, so the phases fall on both
backends.

- **HIP np 4** — the migrates fall 85 % (forward) and 83 % (reverse), the
  distributes 62 % and 65 %, and the step wall 18.6 % (107.80 → 87.75 ms);
  `ff_solve` (−1.27 ms) and `ff_maintain` (−1.60 ms) per evaluation also
  fall, as does the forward wait's mean (0.139 → 0.053 ms).
- **np 1** — on HIP the forward distribute is 9 % *higher* with the plan
  (0.181 vs 0.165 ms; see `Optimizations.md`), while the migrates fall 57–63 %
  and the reverse distribute 12 %. The step wall is +0.91 % (HIP) and +0.86 %
  (SERIAL) with `=1`, all of it outside the four phases (HIP: `ff_solve`
  +0.35, `ff_maintain` +0.07 ms/eval; SERIAL: +1.05 and +0.48 ms/eval); in
  both jobs the `=1` row was the job's first launch. Run order and the
  forward order Canopy receives are confounded in these pairs, so the step
  difference at np 1 is not separated here; it is above T3's HIP L4 spread
  (0.6 %) and is V1's to settle.

`[acc]` per state, identical between the arms in every printed non-timing
field (`time`, `acc_rel`, `acc_relative`, `acc_max_abs`, `acc_scale`,
`acc_nonfinite`) in all four runs; the values also coincide across HIP/SERIAL
and np 1/np 4 at every printed digit:

| step | 1 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| `acc_rel` | 1.13375935e-3 | 1.12437286e-3 | 1.11437921e-3 | 1.07969892e-3 | 1.0379613e-3 | 1.06597611e-3 | 1.01137407e-3 | 9.57372017e-4 | 8.78848605e-4 |
| `acc_max_abs` | 1.168658e-6 | 2.89649646e-5 | 5.76100577e-5 | 8.43311686e-5 | 1.09296885e-4 | 1.42427696e-4 | 1.65275054e-4 | 1.86814025e-4 | 2.01469521e-4 |

(SERIAL runs stop at step 100.)

**T3's gate numbers** — the `=1` arm's `ff_fwd_distribute` as a share of step
wall, per `[cost]` row (`ff_fwd_distribute × evals / (step_wall × steps)`),
median over the states after step 1: **HIP L4 np 4 0.685 %** (threshold
0.5 %: met) and **SERIAL L4 np 4 0.050 %** at `OMP_NUM_THREADS=1` (threshold
2 %: not met). T3 is therefore taken, by its HIP clause. Summed over the run
the HIP np 4 value is 0.672 % (118.0 ms of 17.55 s), 0.197 ms per evaluation.

**Optimizations noticed** (recorded in `Optimizations.md`):
`FarFieldCommPlan::build()` is fixed launch-and-sync overhead on HIP (about
0.19 ms per build at 2562 tuples), and `recordForwardRoute` allocates four
Views per evaluation.

**Design-doc corrections made here.** Line citations into
`Beatnik_FarFieldInterface.hpp`, `Beatnik_Params.hpp`, `Profiling.hpp`, the
probe, the README and the unit-test `CMakeLists.txt` re-cited against
`1f90cba`; "Current state" rewritten for the plan route.

**Affects:**
- T3 — taken: its HIP gate is met (0.685 % ≥ 0.5 %), its SERIAL gate is not
  (0.050 %). Its exit criterion compares against this section's `=1`
  `ff_fwd_distribute` at HIP L4 np 4: 0.197 ms per evaluation, 118.0 ms over
  the run, 0.672 % of the summed step wall (job `f3r9rnxtsNqD`). Removing the
  `MPI_Alltoall` alone may not clear 0.6 % of the step: the build's kernels and
  syncs are most of the 0.197 ms (`Optimizations.md`).
- V1j / V1 — the HIP L4 np 4 adapter phases fall from 10.0 % to 2.7 % of the
  step and the step 18.6 %, so the "latency-bound" entry's deletion criterion
  looks reachable; the np 1 step-wall moves (+0.9 %, outside the four phases,
  `=1` launched first) are what V1's longer SMS pairs should settle.

## T2 review

**Verdict:** Passed
**Reviewed:** `f5c950b^..1f90cba` (code); `0e52782` (doc, log, `Optimizations.md`)
read for the claims. `git diff 1f90cba..HEAD -- src tests examples CMakeLists.txt cmake scripts/tuolumne`
is empty, so by the Conventions' last row the installed binaries and the
implementing session's job outputs stand. No install and no job.
**Evidence:** implementing session's jobs, outputs read in full; each echoes
`commit = 1f90cba…` (canopy `c5b448f`), exe mtime 14:08:49:
- `f3r9rnpLDXRh` — `scripts/tuolumne/ff_adapter_comm_check.flux`,
  `beatnik_ffac_check.f3r9rnpLDXRh.log`; `COMPLETED`, rc 0, queue wait 7 s, run
  1.8 min. `Beatnik_Test_FarFieldCommPlan` and `Beatnik_Test_FmmVsDirect` each
  `PASS` at ranks 1–6 (ranks 5 and 6 on two nodes, so the plan's messages
  crossed nodes), `SUMMARY: PASS (6/6)` for both, `exit rc=0`; 21 rank-lines of
  `[PASS] Beatnik_Test_FarFieldCommPlan (96/96 checks)`, every launch under a
  `flux run -t 3m`. The failure direction is cases 4 and 5 of the test, read in
  the source: case 4 asserts on every rank that `build()` throws
  `std::invalid_argument` naming the last rank, that `migrate()` then throws
  `std::logic_error`, and that the plan rebuilds; case 5 asserts
  `std::logic_error` for a too-long source and for a never-built plan.
- `f3r9rnxtsNqD` — `canopy_profiling_baseline.flux`,
  `beatnik_cpb_ffac_t2hip.f3r9rnxtsNqD.log`; `COMPLETED`, rc 0, queue wait 7 s,
  run 2.3 min. `f3r9ro7TXEEj` — same script,
  `beatnik_cpb_ffac_t2ser.f3r9ro7TXEEj.log`; `COMPLETED`, rc 0, queue wait 7 s,
  run 3.2 min; every SERIAL `command:` line carries `--env=OMP_NUM_THREADS=1`
  and mpibind prints `nths  1` for all 10 tasks. All eight launches print
  `[cpb] LAUNCH … wall=`; every `[fmmcost] header` carries the Conventions knob
  string and the arm's `persistent_comm_plan`. `fmm_profile_reduce.py --format
  probe --states` passes the count check on 9/9/9/9 and 5/5/5/5 `[cost]` rows,
  0 excluded, 0 sentinels.
- Recomputed independently from the `[cost]` and `[acc]` rows: `[acc]`
  (`time`, `acc_rel`, `acc_relative`, `acc_max_abs`, `acc_scale`,
  `acc_nonfinite`) is identical between the arms at all 18 HIP and 10 SERIAL
  (run, state) pairs. The four-phase sum, `=1` vs `=0`, per evaluation: HIP np 1
  0.420 vs 0.533 ms, HIP np 4 0.782 vs 3.606 ms, SERIAL np 1 0.281 vs 0.480 ms,
  SERIAL np 4 0.229 vs 0.910 ms — lower in all four; at HIP L4 np 4 the summed
  difference is 7.86 % of the `=0` step wall (threshold 0.6 %). Every number in
  `## T2`'s table and criterion paragraph matches.

Read against the Conventions: the plan header names no Canopy type; all six
kernels are on `RangePolicy<ExecutionSpace>` and capture only locals (no
member access in a lambda body); every View is labelled
`beatnik_ff_comm_plan_*` and allocated only in the constructor or by
`growView` in `build()`/`migrate()`; the gather is fenced before the buffers
reach MPI, and host reads of counts follow blocking `deep_copy`s; the only
collective in `build()` is the `MPI_Alltoall`, which every rank reaches before
any throw; `migrate()` throws only before posting, and every request is
completed by one `MPI_Waitall`; the self block is neighbour 0 and steering
slot 0, so the gather's self-bound tuples land in the receive buffer's first
block. The adapter builds the plan or the distributor inside
`ff_fwd_distribute` before the `MPI_LAND`, the two forward builders return
Views under their new names (no old name remains outside `tasks/`),
`recordForwardRoute` has one templated definition, and the new members and
their initializers are both under `BEATNIK_ENABLE_CANOPY`.
`persistent_comm_plan` is in `Beatnik_Params.hpp`, the probe's comment,
parser, `p.fmm` and header, and README "FMM tunables". The new files carry the
SPDX header; the diff adds no history wording, TODO or `#if 0`; the prompt
file `tasks/ff-adapter-comm_T2.md` is gone.

**Affects:** none — T3 is ready for `write-prompt`; `## T2`'s **Affects:**
(T3 taken by its HIP clause, its comparison values) stands.

## T3

**Commits:** `265b6cb` (`buildTransposed`, the adapter call site, unit cases
6 and 7), `2ba2eca` (`FmmParams::persistent_comm_plan` comment and README
"FMM tunables" row: the forward plan on the route path has no
`MPI_Alltoall`); the design-doc and log commit that records them follows.
**Jobs:** all three submitted together from the checkout root at 14:50:56,
binaries from `2ba2eca` (exe mtime 14:50:30; commits 14:26:54 and 14:34:25),
canopy `c5b448f`; queued about 7 min behind a full `pdebug`:
- `f3rABeaSN4bh` — `scripts/tuolumne/ff_adapter_comm_check.flux`, output
  `beatnik_ffac_check.f3rABeaSN4bh.log`. `COMPLETED`, rc 0, 1.9 min. Both
  binaries at ranks 1–6, every launch under `flux run -t 3m`:
  `Beatnik_Test_FarFieldCommPlan SUMMARY: PASS (6/6)`,
  `Beatnik_Test_FmmVsDirect SUMMARY: PASS (6/6)`. `[PASS] … (106/106 checks)`
  on every rank except each launch's last, `(114/114 checks)`: the last rank
  alone runs case 7's four checks per space. Passing direction (case 6) and
  failure direction (case 7, and cases 4 and 5).
- `f3rABeipe12o` — `scripts/tuolumne/canopy_profiling_baseline.flux`, output
  `beatnik_cpb_ffac_t3hip.f3rABeipe12o.log`; HIP L4 np 1 and np 4, 200 steps,
  `sample_every 25`, `=1` then `=0` at np 1, `=0` then `=1` at np 4.
  `COMPLETED`, rc 0, 2.2 min. `[acc]` identical; the four phases lower with
  `=1` in both runs, by 8.40 % of the `=0` step wall at np 4.
- `f3rABerya3vo` — the same script, output
  `beatnik_cpb_ffac_t3ser.f3rABerya3vo.log`; SERIAL L4 np 1 and np 4, 100
  steps, `sample_every 25`, same arm order, every row `launch_env
  OMP_NUM_THREADS=1`. `COMPLETED`, rc 0, 3.3 min. `[acc]` identical; the four
  phases lower with `=1` in both runs.

Submit lines, as T2's with `t3` for `t2` (the sweep files hold T2's rows
verbatim with the labels `t3on`/`t3off`; the logs echo them at lines 29–32):
`flux batch scripts/tuolumne/ff_adapter_comm_check.flux`;
`BEATNIK_CPS_BUDGET=800 BEATNIK_CPS_SWEEP="$(cat $S/t3hip_sweep)" flux batch -t 15m --job-name=beatnik_cpb_ffac_t3hip scripts/tuolumne/canopy_profiling_baseline.flux`;
the same with `t3ser_sweep` and `--job-name=beatnik_cpb_ffac_t3ser`.
Every log echoes `beatnik commit = 2ba2eca…` and canopy `c5b448f`; the
"dirty" count is the checkout's 10 untracked files, no tracked change.

**Install.** Every `.cpp` under `src tests examples` touched after
`265b6cb`; `HIPCC_LINK_FLAGS_APPEND` and `HIPCC_COMPILE_FLAGS_APPEND` unset
(none left in the environment); `flux jobs` showed one job of this user,
`f3r8wSBXsgZM` (pending, `canopy-scale-profile`, which activates
`~/spack_envs/tuolumne_trilinos`, as in `## T2`), so nothing read the dev env.
One `spack install`, rc 0, 23 min (a full rebuild after the touch): beatnik
`ckhvawf`, canopy `c5b448f`. `2ba2eca` changed only a comment in
`Beatnik_Params.hpp` and the README, committed while that install compiled;
no rebuild for it, since no compiled code changed. Warnings: 110, every one
an `amdgpu-waves-per-eu` occupancy note on Canopy's
`UpwardSweep`/`DownwardSweep` kernels in Kokkos' `Kokkos_HIP_KernelLaunch.hpp`,
as in T2; none names `Beatnik_FarFieldCommPlan.hpp`,
`Beatnik_FarFieldInterface.hpp` or the unit test. clang-tidy skipped: the
spack build leaves no `compile_commands.json`.

**Decisions** (not reopened):
- T3 is taken unconditionally. Its value is that the forward route's cost no
  longer grows with rank count; at np 4 the expected gain, about 0.016 ms per
  evaluation, is in the noise, so the exit criterion has no
  `ff_fwd_distribute` threshold and the number below is a cross-job
  comparison with T2's.
- `buildTransposed` keeps `build()`'s kernels. Cutting the build's
  launch-and-sync overhead (`Optimizations.md`, "`FarFieldCommPlan::build()`
  is launch- and sync-bound on HIP") stays out of scope.
- SERIAL rows in both arms carry `launch_env OMP_NUM_THREADS=1`, with the
  Conventions knob string plus `persistent_comm_plan=<0|1>`, exactly as in
  T2; mpibind printed `nths  1` for all 10 SERIAL tasks.
- No regression-gate run and no milestone run (Build budget).

**Signatures added.**
- `bool FarFieldCommPlan::buildTransposed( const FarFieldCommPlan& reverse,
  Kokkos::View<const int*, MemorySpace> export_ranks )`. It marks the plan
  unbuilt on entry; returns `false` (no throw, no MPI call) if `reverse` is
  `*this`, unbuilt, or on another communicator size or rank, if any
  destination is outside `[-1, comm_size)`, or if any per-rank export count
  differs from `reverse`'s import count from that rank (which covers a
  destination outside `reverse`'s neighbours). Otherwise it sets the send
  counts to `reverse`'s imports and the receive counts to its exports and
  finishes as `build()` does. A local match on every rank implies the global
  one: rank A's forward import from B is A's reverse export to B, which is
  B's reverse import from A, which B checked against its forward export to A.
- Private `int countExports( View )` (`build()`'s step 1: validate and count
  into `_rank_counts` and its host copy, returning the invalid count) and
  `void finishBuild( View )` (steps 3 and 4: neighbours self first then
  ascending, slots, stable steering, `_built = true`). `build()` is these two
  around its `MPI_Alltoall`, its kernels unchanged. Kernels in a private
  member follow `recordForwardRoute`'s precedent in `FarFieldSolver`.
- Call site (`src/Beatnik_FarFieldInterface.hpp:1649-1663`): `routed =
  forward_route_from_reverse`; `use_plan && routed` calls
  `_forward_plan.buildTransposed( _reverse_plan, dests )` and zeroes
  `valid_local` on `false`, before the existing `MPI_LAND` in
  `ff_fwd_distribute`; `use_plan` alone (the claims path) keeps `build()`;
  the `=0` arm is unchanged. The `_reverse_plan` it transposes is the last
  evaluation's, which is the one `recordForwardRoute` read.
- Unit test: `roundTripRoute` (forward `build()` and migrate, reverse
  `build()` from each tuple's source rank and migrate, then on the host, per
  returned tuple, the rank of the reverse neighbour block it came back in, at
  its source index), case 6 (route equals the destinations;
  `buildTransposed` true; neighbour order, per-neighbour counts and totals
  equal `build( route )`'s; both migrate the same elements to the same
  positions, after an `MPI_LAND` of the results so a failure is reported, not
  hung) and case 7 (on the last rank only: the first exported element moved
  to the next rank, or to `-1` at one rank, then a destination of
  `comm_size`; each returns `false` without throwing and a `migrate()` after
  it throws `std::logic_error`). The test includes no Canopy header and
  needs no kernel of its own.

**Only building or running revealed.** Nothing: one install, no compile
error, no runtime bug.

**Measured** — per run, per evaluation in ms; then the sum over the run in
ms; waits at np 4 as mean (max over ranks); the four-phase column adds its
share of summed step wall. 600 evaluations per HIP run, 300 per SERIAL run.

| Run | arm | step ms (sum s) | fwd_wait | fwd_distribute | fwd_migrate | rev_wait | rev_distribute | rev_migrate | four phases |
|---|---|---|---|---|---|---|---|---|---|
| HIP np1 | =1 | 84.74 (16.95) | 0.001; 0.4 | 0.130; 77.8 | 0.024; 14.2 | 0.001; 0.4 | 0.141; 84.5 | 0.024; 14.6 | 0.319; 191.1; 1.13 % |
| HIP np1 | =0 | 91.27 (18.25) | 0.001; 0.5 | 0.161; 96.7 | 0.093; 55.8 | 0.001; 0.5 | 0.191; 114.6 | 0.082; 49.0 | 0.527; 316.0; 1.73 % |
| HIP np4 | =1 | 82.91 (16.58) | 0.098 (0.156); 58.8 | 0.149; 89.6 | 0.181; 108.8 | 0.500 (0.797); 299.8 | 0.175; 104.9 | 0.188; 112.6 | 0.693; 415.9; 2.51 % |
| HIP np4 | =0 | 102.43 (20.49) | 0.043 (0.068); 25.5 | 0.492; 295.4 | 1.297; 778.4 | 0.507 (0.805); 304.0 | 0.521; 312.6 | 1.251; 750.7 | 3.562; 2137.1; 10.43 % |
| SERIAL np1 | =1 | 489.82 (48.98) | 0.001; 0.3 | 0.031; 9.3 | 0.061; 18.4 | 0.002; 0.6 | 0.088; 26.3 | 0.093; 28.0 | 0.273; 82.0; 0.17 % |
| SERIAL np1 | =0 | 489.35 (48.93) | 0.001; 0.3 | 0.076; 22.8 | 0.055; 16.6 | 0.002; 0.6 | 0.226; 67.9 | 0.096; 28.7 | 0.453; 136.0; 0.28 % |
| SERIAL np4 | =1 | 170.04 (17.00) | 0.046 (0.078); 13.7 | 0.019; 5.8 | 0.075; 22.6 | 0.328 (0.489); 98.4 | 0.039; 11.7 | 0.089; 26.6 | 0.222; 66.7; 0.39 % |
| SERIAL np4 | =0 | 170.69 (17.07) | 0.043 (0.078); 12.9 | 0.294; 88.2 | 0.099; 29.6 | 0.333 (0.499); 99.8 | 0.397; 119.1 | 0.114; 34.3 | 0.904; 271.2; 1.59 % |

(Reduced from the `[cost]` rows by weighting each interval's per-evaluation
values by its `evals` and its `step_wall` by its `steps`; the same
reduction reproduces every number of `## T2`'s table from T2's logs.)

The criterion, per run — four-phase sum `=0` minus `=1`, summed, as a share
of the `=0` arm's summed step wall: HIP np 1 124.9 ms, 0.68 %; **HIP np 4
1721.2 ms, 8.40 % (threshold 0.6 %)**; SERIAL np 1 54.0 ms, 0.11 %; SERIAL
np 4 204.4 ms, 1.20 %. Lower in all four.

`[acc]` per state (`time`, `acc_rel`, `acc_relative`, `acc_max_abs`,
`acc_scale`, `acc_nonfinite`) is identical between the arms at all 9 HIP and
5 SERIAL states of every run, and identical to T2's at every printed digit
in all eight runs, so `## T2`'s `[acc]` table stands for T3. R2 did not
fire.

**Cross-job `ff_fwd_distribute`, `=1` arm, HIP L4 np 4:** 0.149 ms per
evaluation, 89.6 ms over the run, 0.540 % of the summed step wall (job
`f3rABeipe12o`), against T2's 0.197 ms, 118.0 ms, 0.672 % (job
`f3r9rnxtsNqD`): −0.048 ms per evaluation. No threshold. That is three times
the 0.016 ms the task's **Why** attributed to the collective, and the np 1
value fell too (0.181 → 0.130 ms) although its `MPI_Alltoall` exchanged only
with itself, while the `=0` arm's np 1 value barely moved (0.165 → 0.161 ms);
so part of the drop is cross-job variation in the build's kernels and syncs,
and these two jobs do not separate the collective's share. Within T3's job
the plan's forward distribute is lower than its reverse one at both rank
counts (0.130 vs 0.141, 0.149 vs 0.175 ms), which T2's was not.

Other observations, cross-job and not part of the criterion:
- HIP np 1: the `=1` step wall is 7.2 % *below* `=0` (84.74 vs 91.27 ms),
  where T2's was 0.9 % above, with the `=1` row again the job's first launch.
  T2's np 1 step-wall question is therefore not a stable effect of the plan;
  V1's longer pairs settle it.
- HIP np 4: the forward wait's mean is 0.098 ms with `=1` and 0.043 ms with
  `=0` in this job, the reverse of T2's (0.053 vs 0.139 ms). Waits time the
  imbalance left by earlier phases, not the distribute; this one flips
  between jobs.

**Optimizations noticed.** None new; the `Optimizations.md` entry
"`FarFieldCommPlan::build()` is launch- and sync-bound on HIP" now notes that
`buildTransposed` shares those kernels and that its forward distribute is
still 0.130 / 0.149 ms at HIP L4 np 1 / np 4.

**Design-doc corrections made here.** T3 marked **DONE** with its **Met.**
paragraph; "Current state" rewritten for the transposed forward build, with
every citation into `Beatnik_FarFieldInterface.hpp`, `Beatnik_Params.hpp` and
the plan header re-cited against `2ba2eca`, and the four-phase numbers
updated to T3's pairs.

**Affects:**
- V1j / V1 — the plan route they compare against Cabana now builds the
  forward plan by transposition, no collective, from this install
  (beatnik `2ba2eca`, canopy `c5b448f`). HIP L4 np 4 adapter phases are 2.5 %
  of the step with the plan against 10.4 % with Cabana in this job. The HIP
  np 1 step-wall direction flipped between T2 and T3 (+0.9 % → −7.2 %), and
  the np 4 forward wait's arm order flipped too; both are for V1's SMS pairs
  to settle, not to read from these single pairs.

## T3 review

**Verdict:** Passed
**Reviewed:** `265b6cb^..2ba2eca` (code and comments); `5f7005b` (doc, log,
`Optimizations.md`) read for the claims.
`git diff 2ba2eca..HEAD -- src tests examples CMakeLists.txt cmake scripts/tuolumne`
is empty, so by the Conventions' last row the installed binaries and the
implementing session's job outputs stand. No install and no job.
**Evidence:** implementing session's jobs, outputs read in full; each echoes
`commit = 2ba2eca…` (canopy `c5b448f`), exe mtime 14:50:30; all three queued
7 min 23 s behind a full `pdebug`:
- `f3rABeaSN4bh` — `scripts/tuolumne/ff_adapter_comm_check.flux`,
  `beatnik_ffac_check.f3rABeaSN4bh.log`; `COMPLETED`, rc 0, run 1.9 min.
  `Beatnik_Test_FarFieldCommPlan` and `Beatnik_Test_FmmVsDirect` `PASS` at
  ranks 1–6 (5 and 6 on two nodes), `SUMMARY: PASS (6/6)` for both,
  `exit rc=0`; 21 plan-test rank lines, 15 at `106/106` and 6 at `114/114`
  (each launch's last rank, which alone runs case 7), every launch under
  `flux run -t 3m` with `nths 1`. Passing direction is case 6 (route equals the
  destinations; `buildTransposed` gives `build()`'s neighbour order, counts and
  migrated positions). Failure direction is case 7, read in the source: on the
  last rank only, a moved destination and then a destination of `comm_size`
  each make `buildTransposed` return `false` without throwing, and `migrate()`
  then throws `std::logic_error`; the other ranks never call it, so at ranks
  2–6 a collective inside it would have hung past the timeout. Every rank holds
  at least 20 elements, so case 7's fallback index is in bounds.
- `f3rABeipe12o` — `canopy_profiling_baseline.flux`,
  `beatnik_cpb_ffac_t3hip.f3rABeipe12o.log`; `COMPLETED`, rc 0, run 2.2 min.
  `f3rABerya3vo` — same script, `beatnik_cpb_ffac_t3ser.f3rABerya3vo.log`;
  `COMPLETED`, rc 0, run 3.3 min; every SERIAL `command:` line carries
  `--env=OMP_NUM_THREADS=1` and mpibind prints `nths  1` for all 10 tasks. All
  eight launches print `[cpb] LAUNCH … wall=`; every `[fmmcost] header`
  carries the Conventions knob string and the arm's `persistent_comm_plan`.
  `fmm_profile_reduce.py --format probe --states` passes the count check on
  9/9/9/9 and 5/5/5/5 `[cost]` rows, 0 excluded, 0 sentinels.
- Recomputed independently from the `[cost]` and `[acc]` rows: `[acc]`
  (`time`, `acc_rel`, `acc_relative`, `acc_max_abs`, `acc_scale`,
  `acc_nonfinite`) is identical between the arms at all 9 HIP and 5 SERIAL
  states of each rank count, and identical to T2's logs at all 36 and 20
  (run, state) pairs. Four-phase sum per evaluation, `=1` vs `=0`: HIP np 1
  0.319 vs 0.527 ms, HIP np 4 0.693 vs 3.562 ms, SERIAL np 1 0.273 vs 0.453 ms,
  SERIAL np 4 0.222 vs 0.904 ms, lower in all four; at HIP L4 np 4 the summed
  difference is 1721.2 ms, 8.40 % of the `=0` step wall (threshold 0.6 %). The
  `=1` HIP np 4 `ff_fwd_distribute` is 0.149 ms per evaluation, 89.6 ms over
  the run. Every number in `## T3`'s table, criterion paragraph and cross-job
  paragraph matches.
- `grep -n "_forward_plan.build(" src/Beatnik_FarFieldInterface.hpp` hits only
  `:1660`, the `else if ( use_plan )` branch of the claims path.

Read against the task and the Conventions: the call site zeroes
`valid_local` on a `false` before the unchanged `MPI_LAND`, so a mismatch on
any rank sends every rank to `setup()` and no rank calls
`_forward_plan.migrate` on an unbuilt plan. `buildTransposed` marks the plan
unbuilt on entry, makes no MPI call, and returns `false` on a self, unbuilt or
differently sized `reverse`, an invalid destination, or any per-rank count
mismatch. The global consistency argument in `## T3` holds because every
rank's `_reverse_plan` comes from the same collective reverse build. `build()`
is `countExports` + `MPI_Alltoall` + `finishBuild` with its kernels moved
verbatim. Every kernel is on `RangePolicy<ExecutionSpace>` and captures only
locals. `MPI_` in the header is still the `Alltoall`, `Isend`/`Irecv` and one
`Waitall`, with no barrier or `MPI_ANY_SOURCE`. No Canopy name appears. Every
touched file is in **Fill in** or follows from it: the `Beatnik_Params.hpp`
comment and README row are the Conventions' "Keep README.md in sync". The
diff adds no history wording, TODO or `#if 0`. `countExports` and
`finishBuild` each have two callers, so nothing is left dead. The prompt file
`tasks/ff-adapter-comm_T3.md` is gone. The four candidates from
`review_checks.py` are K4 host-device copies: the plan's per-build count and
slot copies, which T2 already had, and test-side mirrors. All are dismissed.

1. [nit] `tasks/ff-adapter-comm.md`, T3 **Fill in** — it declares `void
   buildTransposed(…)` while the same paragraph and the code return `bool`.
   `## T3` **Signatures added** and the design's "Current state" both give
   `bool`, so no session is misled. Accepted with no change.

**Affects:** none — V1j is ready for `write-prompt`; `## T3`'s **Affects:**
(V1j / V1 compare against the transposed forward build from beatnik
`2ba2eca`, canopy `c5b448f`) stands.

## V1j

**Commits:** `4878b75` (`canopy_profiling_baseline.flux`: `BEATNIK_CPS_EXE_DIR`);
the design-doc and log commit that records it follows.
**Jobs:** all three submitted together from the checkout root at 15:10:58,
staged directory `build-V1j/` (gitignored by `build-*`), script
`scripts/tuolumne/canopy_profiling_baseline.flux`, `pdebug`, `-t 58m`:
- `f3rALnPXwu4s` — `beatnik_ffac_v1j_hip_np1`, output
  `beatnik_ffac_v1j_hip_np1.f3rALnPXwu4s.log`. Pending: read by `V1`.
- `f3rALnYcFW7H` — `beatnik_ffac_v1j_hip_np4`, output
  `beatnik_ffac_v1j_hip_np4.f3rALnYcFW7H.log`. Pending: read by `V1`.
- `f3rALnhadA2K` — `beatnik_ffac_v1j_serial`, output
  `beatnik_ffac_v1j_serial.f3rALnhadA2K.log`. Pending: read by `V1`.

**Staging.** `git diff 2ba2eca..HEAD -- src tests examples CMakeLists.txt cmake`
was empty after `4878b75`, so the installed binaries are HEAD's code.
`build-V1j/` holds `Beatnik_Probe_FmmCost_MPI_HIP` and `_SERIAL`, copied with
`cp -p` from `.spack-env/view/share/Beatnik/tests/` (mtime 14:50:30, T3's
install; the HIP copy `cmp`-identical), `COMMIT` =
`4878b758b7490e0983a9dcc0007b608a176f9bd7` and `CANOPY_COMMIT` =
`c5b448f74e68217218239f7791b879c7a615092f` (canopy clean, 0 porcelain lines).
The probe links no Beatnik or Canopy shared library (only Kokkos, Kokkos
Kernels and Trilinos from the spack store), so a later Beatnik install
cannot change what these jobs run; a Kokkos rebuild still could, so nothing
is installed into the dev env while they are live.

**Submit lines** (the `[cpb] submit =` line does not show the override):

```
K=quantize_root_half_width=1,device_op_table_assembly=1,indexed_comm_plan=1,dense_key_classify=1,forward_route_from_reverse=1,p2p_pair_count=1
P0=persistent_comm_plan=0; P1=persistent_comm_plan=1; E="$PWD/build-V1j"
BEATNIK_CPS_EXE_DIR="$E" BEATNIK_CPS_SWEEP="smsl5p0 5 1 300 25 HIP $K,$P0 400 -
smsl5p1 5 1 300 25 HIP $K,$P1 400 -
smsl4p1 4 1 1200 50 HIP $K,$P1 600 -
smsl4p0 4 1 1200 50 HIP $K,$P0 600 -" flux batch --job-name=beatnik_ffac_v1j_hip_np1 scripts/tuolumne/canopy_profiling_baseline.flux
# hip_np4: the same rows at np 4, estimates 300 300 500 500
BEATNIK_CPS_EXE_DIR="$E" BEATNIK_CPS_SWEEP="smsl4p1 4 1 500 25 SERIAL $K,$P1 400 OMP_NUM_THREADS=1
smsl4p0 4 1 500 25 SERIAL $K,$P0 400 OMP_NUM_THREADS=1
smsl4p0 4 4 500 25 SERIAL $K,$P0 200 OMP_NUM_THREADS=1
smsl4p1 4 4 500 25 SERIAL $K,$P1 200 OMP_NUM_THREADS=1" flux batch --job-name=beatnik_ffac_v1j_serial scripts/tuolumne/canopy_profiling_baseline.flux
```

`BEATNIK_CPB_SET` unset, `BEATNIK_CPS_BUDGET` at its default of 3300 s.

**Decisions** (not reopened):
- The runner gains `BEATNIK_CPS_EXE_DIR`. When set, each row runs the staged
  `Beatnik_Probe_FmmCost_MPI_<space>` (a non-executable one fails the row),
  and the provenance block lists the directory, echoes `COMMIT` and
  `CANOPY_COMMIT`, and sets `BEATNIK_CANOPY_HASH` (printed in the probe's
  header) from the latter, with no `git rev-parse`; a missing file fails the
  job. Unset, the script is unchanged.
- `COMMIT` is HEAD at staging (`4878b75`, after the script commit), not the
  install's HEAD (`2ba2eca`); the empty code diff between them makes the two
  equivalent for the binaries.
- Arm order alternates as in O6: L5 `=0` first and L4 `=1` first in each HIP
  job; SERIAL np 1 `=1` first, np 4 `=0` first. Every SERIAL row carries
  `launch_env OMP_NUM_THREADS=1`; every row the Conventions knob string.
- SERIAL runs as one job (four launches, about 12 min at T1's one-thread
  rates), not O6's three.
- No install, no regression-gate run, no milestone run (Build budget).

**Estimate.** Recent `pdebug` waits were 0–8 min, but just after submission
Flux gave all three an `eta` of 48 min (start about 16:00). Run time is about
12 min for HIP np 1 (O6 11.9 min), 9.5 min for HIP np 4 and about 12 min for
SERIAL, so the last job should finish around 16:15.

**Affects:** V1 — reduce the three `beatnik_ffac_v1j_*.<jobid>.log` files
above; each must echo `beatnik commit = 4878b75… (staged)` and canopy
`c5b448f… (staged)`; nothing may be installed into the dev env until they
finish.

## V1j review

**Verdict:** Passed
**Reviewed:** `4878b75^..4878b75` (the script); `c933653` and `1caaae2` (doc
and log) read for the claims. The same session that implemented V1j wrote
this review, so it is not an independent reading of the script; V1's first
step (each log echoing the staged commits) is the independent check.
**Evidence:** a submit task, so no verification job. At review time all three
jobs were `SCHED` in `pdebug` (submitted 15:10:57–58, no output yet):
`f3rALnPXwu4s` `beatnik_ffac_v1j_hip_np1`, `f3rALnYcFW7H`
`beatnik_ffac_v1j_hip_np4`, `f3rALnhadA2K` `beatnik_ffac_v1j_serial`.
- Staged directory: `build-V1j/` holds `Beatnik_Probe_FmmCost_MPI_HIP` and
  `_SERIAL` (mtime 14:50:30.86, T3's install), `COMMIT` =
  `4878b758b7490e0983a9dcc0007b608a176f9bd7`, which is the task's last code
  commit (the two later commits touch only `tasks/`), and `CANOPY_COMMIT` =
  `c5b448f74e68217218239f7791b879c7a615092f`.
  `git diff 2ba2eca..4878b75 -- src tests examples CMakeLists.txt cmake` is
  empty, so the binaries are that code. No build: V1j compiled nothing.
- Each job's submitted environment (`flux job info --original <id> jobspec`)
  carries `BEATNIK_CPS_EXE_DIR=<checkout>/build-V1j`, no `BEATNIK_CPB_SET` and
  no `BEATNIK_CPS_BUDGET` (default 3300 s), and a `BEATNIK_CPS_SWEEP` equal to
  the rows `## V1j` records: the Conventions knob string plus
  `persistent_comm_plan=<0|1>` on every row, arms alternating as in O6, and
  `OMP_NUM_THREADS=1` on all four SERIAL rows.
- Script, read: with `BEATNIK_CPS_EXE_DIR` set, the job exits 1 before any
  launch if `COMMIT` or `CANOPY_COMMIT` is missing. It lists the directory,
  echoes both files as `beatnik commit = … (staged)` and
  `canopy commit = … (staged)`, and exports `BEATNIK_CANOPY_HASH` from
  `CANOPY_COMMIT`, with no `git rev-parse` for them. Every row takes
  `${BEATNIK_CPS_EXE_DIR}/Beatnik_Probe_FmmCost_MPI_${_space}` and fails the
  row (`_rc=1`) if that file is not executable. So the job reads no binary
  outside the staged directory. With the variable unset, both branches are the
  old lines verbatim. `launch()`'s binding is untouched, the BSD/SPDX header
  stays, and `bash -n` passes. The failure branches are not exercised (a
  submit task runs nothing), and by reading they fail before any launch.
- `review_checks.py --range 4878b75^..4878b75`: no candidates. The diff
  touches only the one script, which the task's **Submits:** field anticipates.
  It carries no history wording. The prompt file `tasks/ff-adapter-comm_V1j.md`
  is gone.

**Affects:** none. V1 is ready for `write-prompt` once the three jobs finish.
`## V1j`'s **Affects:** stands: check that each log echoes the staged
`4878b75…` and `c5b448f…`.
