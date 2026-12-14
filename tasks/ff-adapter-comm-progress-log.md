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
