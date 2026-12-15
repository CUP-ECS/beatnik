# Far-field evaluation overheads — progress log

Session record for ff-evaluate-overheads. Companion to `ff-evaluate-overheads.md`,
which holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `ff-evaluate-overheads.md` can
cite it by ID. No dates: the order of the sections is the chronology. If a
session covers more than one task, name them all; if it belongs to no task,
name the topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run. A reviewing session does
not rebuild when
`git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake`
is empty; these two lines are what it reviews from instead.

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

**Commits:** `1babc0e` (code, docs, `ffo_cap_default.flux`).
**Jobs:**
- `f3qx61PDhiEB` — `scripts/tuolumne/ffo_cap_default.flux`, output
  `/p/lustre5/stewartj/beatnik/ffo/T1/ffo_cap_default.f3qx61PDhiEB.log`, per-launch
  logs in `/p/lustre5/stewartj/beatnik/ffo/T1/f3qx61PDhiEB/{A,B}.launch.log`.
  A: default clean; B: explicit 32768 still overflows. SUMMARY: PASS.
- `f3qx4UidQwy1` — `scripts/tuolumne/t4_fmm_vs_direct.flux 1`, output
  `beatnik_t4_fmm_vs_direct.f3qx4UidQwy1.log` in the checkout root. FMM vs direct
  at np 1 on HIP: PASS, 39/39 checks.
- `f3qx4UaGczpF` — the first submission of `ffo_cap_default.flux`; it failed in
  11 s before any launch (see "Only running revealed"). Kept for the record.

**Shared install.** One `spack install` of the dev env
(`~/spack_envs/tuolumne_beatnik`) served ff-evaluate-overheads T1 and T2 and
ff-adapter-comm T1: HEAD `a98f7bd`, carrying `1babc0e` (T1), `769467d` (T2) and
`a98f7bd` (ff-adapter-comm T1); canopy `c5b448f`. Every `.cpp` under
`src tests examples` was touched first, `HIPCC_*_FLAGS_APPEND` were unset, and
`flux jobs` showed no job of this user reading the dev env (one queued job on
the profiling env, three on `tuolumne_trilinos`). Install 12:50–13:08, beatnik
17 min; the binaries' mtime is 13:08:09. The build log's 85 warnings are all in
Kokkos' `Kokkos_HIP_KernelLaunch.hpp`, none in a changed file.

**Decisions** (from the task prompt, not reopened):
- The default is the fixed value 262,144, not a formula in N (Item 1).
- Beatnik's default differs from Canopy's `M2L_OP_COUNT_CAP` (32768,
  `../canopy/src/Canopy_DownwardSweep.hpp:714`), which is unchanged.
- `scripts/tuolumne/steve_profiling/profile.args` keeps its explicit
  `--br-fmm-m2l-op-count-cap 262144`.
- The milestone members' `kM2LOpCountCap` values (32768 at level 3, 65536 at
  level 4) are unchanged; only their comments changed.
- No `regression` gate run and no `milestone` run.

**Beyond the Fill-in list.** `Beatnik_Probe_FmmKeyDemand.cpp`'s comment said an
argument-less run measures "the member's configuration exactly"; with the
member pinning 32768/65536 and the default now 262144 that was false, and it
now says the probe runs above both pins. `t7_cap_knob.flux`'s header said the
default "IS Canopy's own constant", so a dropped knob was indistinguishable;
it now says a dropped default shows as `op_cap=32768` in launch A.

**Measured** (np 4, 483,074 vertices, 3-step restart from step 2001):

| Launch | step | s/step (max) | `op_cache_size_max` | `op_cap_min` | `demanded_max` | `overflow_clears_max` | `fb_count_cap` |
|---|---|---|---|---|---|---|---|
| A (default) | 2002 | 4.004 | 47,140 | 262,144 | 46,967 | 0 | 0 |
| A | 2003 | 1.990 | 47,216 | 262,144 | 46,962 | 0 | 0 |
| A | 2004 | 1.969 | 47,360 | 262,144 | 47,086 | 0 | 0 |
| B (32768) | 2002 | 4.529 | 32,768 | 32,768 | 46,967 | 2 | 1,834,924 |
| B | 2003 | 3.893 | 32,768 | 32,768 | 46,962 | 3 | 1,836,200 |
| B | 2004 | 3.881 | 32,768 | 32,768 | 47,086 | 3 | 1,841,005 |

Steady steps: 1.98 s/step at the default against 3.89 s/step at 32768
(1.96x), consistent with steve-profiling T3's 2.157 vs 3.981. B printed 36
`exceeded cap 32768` lines (12 per step) and A none. `fb_range_guard` is about
90,250 in both launches — the range-guard fallback, independent of the cap.

**Only running revealed.** The dev env's view had never linked
`bin/profile_bubble` or `bin/refine_checkpoint`: the view was generated on
Oct 12, the develop spec's hash has not changed since, and both binaries were
added to `examples/02_adaptive_mesh_bubble/CMakeLists.txt` afterwards, so
`spack install` and `spack env view regenerate` leave the view as it was and
`beatnik_exe profile_bubble` fails in the dev env. The two missing symlinks were
added by hand into `.spack-env/view/bin/`, pointing at the same install
prefix, and the job resubmitted. Recorded in `Known_issues.md`.

**Affects:** ff-adapter-comm T1 — its baseline step now runs at the 262,144
default (a probe run pins its own cap of 65536 and is unaffected).

## T2

**Commits:** `769467d`.
**Jobs:**
- `f3qx4UrCFHP5` — `scripts/tuolumne/ffo_diag_probe.flux t2`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3qx4UrCFHP5.log`. Four
  runs (L4/L5 × np 1/4, 120 steps, every 40) plus the `bogus=1` failure
  direction (rc 1, `unknown key 'bogus'`). Job rc 0, wall 122 s.

Shared install with T1 (see `## T1`): binary from `a98f7bd`, which carries
`769467d`.

**Self-test.** `fmm_profile_reduce.py --self-test` prints `self-test: OK`; the
new case shows a row with the three `ff_diag_*` keys reduces to the same
`adp/ffe` as one without (`DIAG_SPLIT` is outside `ADAPTER`).

**Implementation note.** `readDiagnostics` and `p2pPairCountLocal` are timed in
immediately-invoked lambdas so their results stay `const`; the reduction is
timed in a block scope. Behaviour is unchanged.

**Measured** — medians over the `[cost]` rows after step 1 (steps 40, 80, 120),
ms per evaluation, share of the step as `3 × phase / step_wall`:

| Run | step_wall ms | `ff_diagnostics` | `ff_diag_read` | `ff_diag_pair_count` | `ff_diag_reduce` | remainder |
|---|---|---|---|---|---|---|
| L4 np 1 | 87.73 | 0.500 (1.71 %) | 0.001 | 0.496 (1.70 %) | 0.001 | 0.001 |
| L5 np 1 | 374.78 | 6.000 (4.80 %) | 0.003 | 5.992 (4.80 %) | 0.002 | 0.003 |
| L4 np 4 | 93.82 | 0.232 (0.74 %) | 0.001 | 0.162 (0.52 %) | 0.063 (0.20 %) | 0.001 |
| L5 np 4 | 195.78 | 1.152 (1.77 %) | 0.002 | 1.000 (1.53 %) | 0.148 (0.23 %) | 0.002 |

The remainder `ff_diagnostics − Σ ff_diag_*` is at most 3 µs, far under R5's
10 % alarm. At np 4 `ff_diag_reduce`'s max over ranks (0.08–0.10 ms at L4,
0.19–0.23 ms at L5) is synchronization on earlier phases, not diagnostics work.

`p2p_pairs` series (global, identical at np 1 and np 4 at every step, as R3
expects):

| Level | step 1 | step 40 | step 80 | step 120 |
|---|---|---|---|---|
| 4 | 1,126,850 | 1,169,736 | 1,282,850 | 1,264,222 |
| 5 | 5,001,782 | 4,970,308 | 5,210,104 | 5,778,618 |

**Decision-rule verdict: T3 runs.** At level 5 np 1 `ff_diag_pair_count` is
5.992 of 6.000 ms (99.9 %) of `ff_diagnostics`, above the one-half threshold;
`readDiagnostics` is ~3 µs and the reduction ~2 µs at np 1.

**Affects:** T3 — runs; its exact `p2p_pairs` comparison is against the series
above (same script, `ffo_diag_probe.flux t3`).

## T1 review

**Verdict:** Passed
**Reviewed:** `1babc0e^..1babc0e` (code, scripts, README, `Optimizations.md`); the
docs commit `9f22344` was read for the **Met.** paragraph and the view
workaround.
**Evidence:** implementing session's jobs, output read; no rebuild and no job.
`git diff 1babc0e..HEAD -- src tests examples CMakeLists.txt cmake` is non-empty
only through `769467d` (T2) and `a98f7bd` (ff-adapter-comm T1), both inside the
shared install; `git diff a98f7bd..HEAD -- src tests examples CMakeLists.txt cmake scripts`
was empty at review time.
- `f3qx61PDhiEB` (`ffo_cap_default.flux`): COMPLETED rc 0; commit `a98f7bd`,
  dirty 0, `exe mtime` 13:08:09; the view symlink resolves to the hash `spack
  find` printed. A: config `m2l_op_count_cap=262144`, all three `end` lines
  `op_cap_min=262144 fb_count_cap=0 overflow_clears_max=0`, no `exceeded cap`.
  B: config `32768`, 36 `exceeded cap 32768` lines, `fb_count_cap`
  1,834,924/1,836,200/1,841,005. A's `op_cap_min=262144` also settles R2's
  routing question. All twelve clauses PASS.
- `f3qx4UidQwy1` (`t4_fmm_vs_direct.flux 1`): rc 0, 39/39 checks on HIP; Canopy
  reports `count_cap=262144 effective_cap=262144`.
- The grep clause finds only Canopy-default statements. The new comments'
  numbers match Item 1. The view symlink workaround is recorded adequately.

Findings:
1. [nit] `scripts/tuolumne/t8_cap_raise.flux:126-128` called 32768 the installed
   default (outside T1's list; the grep does not cover `scripts/`).
2. [nit] `scripts/tuolumne/t8b_fallback_reasons.flux:156-158`, same.
3. [nit] `README.md:581-582` presented Canopy's 32768 as the cap in force for
   FmmVsDirect, which runs at the `FmmParams` default (traces to the Fill in's
   "leave it" wording).
4. [nit] `Beatnik_Probe_FmmKeyDemand.cpp:321-322` (new comment) said the cap
   clips demand; it clips the admitted keys and the fallback, never demand
   (`demanded_max=46967` at cap 32768 in launch B).
5. [nit] `Beatnik_Test_Milestone0Fmm.cpp:586-589` "the raise" lost its
   antecedent after the heading rewrite.
6. [follow-up, predates T1] `src/Beatnik_FarFieldInterface.hpp:975-976` named
   only the byte budget as what the effective cap moves with.

All six were fixed by the implementing session after the review, in `37a5ce2`
(comments only; no binary rebuilt, since no compiled statement changed).

**Affects:** none

## T2 review

**Verdict:** Passed
**Reviewed:** `769467d^..769467d` (code); `9f22344` read as docs; `a98f7bd`
(ff-adapter-comm T1) read only to separate its hunks — it alters no T2 line
except comment wording.
**Evidence:** implementing session's job `f3qx4UrCFHP5`
(`/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3qx4UrCFHP5.log`), all
177 lines; COMPLETED rc 0, commit `a98f7bd`, dirty 0, `exe mtime` 13:08:09.
The measured binary has ff-adapter-comm T1's barriers compiled in, so at np 4
`ff_diag_reduce` absorbs only the imbalance accumulated after `ff_rev_wait`; at
np 1 the barriers are no-ops.
- All 16 `[cost]` rows carry the three `ff_diag_*` keys and their `.max`,
  non-negative, summing to at most `ff_diagnostics` (remainder ≤ 3.0 µs), and
  `p2p_pairs`; the reducer's count check passes 4/4 per run. Medians, shares,
  the np 4 `ff_diag_reduce.max` range and the `p2p_pairs` series were recomputed
  and match `## T2` exactly.
- Decision rule: 5.992 / 6.000 = 0.9987 ≥ ½ → T3 runs.
- Failure direction: `bogus=1` exited rc 1 with `unknown key 'bogus'`; the check
  needs both rc ≠ 0 and that literal, which only the probe's parser emits, so
  it cannot pass falsely.
- `--self-test` re-run: OK; the new case would fail if `DIAG_SPLIT` joined
  `ADAPTER`.
- Code: Fill in complete; `[cost]` push order and `mean[i]`/`max[i]` read order
  agree; `[cost-total]` never reads the sub-phases; below level 2 the lambdas
  reduce to the direct calls; the hoisted `p2pPairCountLocal()` is a `const`
  read; the 9-element `MPI_Allreduce` is unconditional. No history words, no
  whitespace-only hunks.

Follow-ups, not charged to T2:
1. `Optimizations.md:140-155` still calls the sub-timers the first step and says
   the lookups are not where the time goes; T3, which edits that entry, should
   restate the measured split.
2. The Conventions row on reviews not recompiling (`tasks/ff-evaluate-overheads.md:232`)
   and the "Reviews do not recompile" paragraph name `<impl-commits>..HEAD`;
   under a shared install the meaningful base is the install's commit.

**Affects:** T3 — the gate is clear; its `p2p_pairs` comparison is against the
`## T2` series, and its `ff_diag_pair_count` baseline (5.992 ms at L5 np 1) was
measured with ff-adapter-comm T1's barriers compiled in, as any build from
HEAD carries.

## T3 (stopped: exit criterion unmet on time)

**Commits:** `a2b7068` (code: index cache, threaded path and knob deleted).
**Jobs:**
- `f3qxntupAjuy` — `scripts/tuolumne/ffo_diag_probe.flux t3`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3qxntupAjuy.log`. rc 0,
  wall 127 s; commit `a2b7068`, dirty 0, canopy `c5b448f`, `exe mtime`
  14:41:03 (after `a2b7068`). `bogus=1` exited 1 naming `bogus`. Shows the
  count direction (equal to T2 on every row) and the **failing** time
  direction (`ff_diag_pair_count` above T2's median).
- `f3qxnu3Xu127` — `scripts/tuolumne/t4_fmm_vs_direct.flux` (ranks 1–6),
  output `beatnik_t4_fmm_vs_direct.f3qxnu3Xu127.log` in the checkout root.
  PASS at np 1–6 on HIP (39/39 at np 1, 41/41 per rank otherwise).

**Install.** One `spack install` of the dev env after `a2b7068`, with
`HIPCC_*_FLAGS_APPEND` unset and the probe, FmmVsDirect and `profile_bubble`
`.cpp` touched; beatnik 17 min, binaries 14:41:03. The build log has 85
warnings, all in Kokkos' `Kokkos_HIP_KernelLaunch.hpp`, as in T1/T2.

**Canopy reading (Do step 1).** A `Migrate` keeps the cell-key set and does
not rebuild the communication plan, under both policies; every other path
rebuilds both. So the invalidation rule stands as designed:
- `p2p_plan().neighbor_lists` is written only by `CommunicationPlan::build`
  (`../canopy/src/Canopy_CommunicationPlan.hpp:720`, `:768`, `:1394`), which
  the Solver calls only from `_full_setup` (`Canopy_Solver.hpp:1020`;
  Setup, Rebuild) and `_finish_topology_change` (`:1068`; every Rebalance).
- ExactTopology: `auto_maintain` (`:637-760`) and `migrate()` (`:503-554`)
  rebuild `cells()` with `build()` and take the Migrate branch only when
  `_count_key_changes` is 0; `cells()` is in ascending key order, so equal key
  sets give equal positions.
- AdmissibleTopology: `_auto_maintain_admissible` (`:880-946`) does no
  `build()` on Migrate; `TreeBuilder::rebin`
  (`../canopy/src/Canopy_TreeBuilder.hpp:1235-1330`) rewrites only
  `global_count`. Its Rebalance is `build()` + `_finish_topology_change`.
- The one way a Migrate can change keys without a plan rebuild is
  `_rekey_migrated`'s stray fallback `build()` (`Canopy_Solver.hpp:1110-1137`),
  which its comment states cannot fire because `build()` pads the root box. If
  it ever does, the size check rebuilds the index or the key check throws.
- `TreeBuilder::update`/`refine_leaf` append cells out of key order, but the
  Solver never calls them (grep of `../canopy/src`).

**Decisions** (from the task prompt): T3 keeps its designed shape; the
`p2p_pairs` comparison is against T2's job `f3qx4UrCFHP5`.

**Measured** — `ffo_diag_probe.flux t3` against T2, ms per evaluation:

| Run | step | maint setup/migrate/rebalance | `p2p_pairs` (T2 = T3) | pair_count T2 | pair_count T3 |
|---|---|---|---|---|---|
| L4 np 1 | 40 | 0/2/115 | 1,169,736 | 0.427 | 1.583 |
| L4 np 1 | 80 | 0/8/112 | 1,282,850 | 0.496 | 1.738 |
| L4 np 1 | 120 | 0/0/120 | 1,264,222 | 0.636 | 2.149 |
| L5 np 1 | 40 | 0/53/64 | 4,970,308 | 5.568 | 10.009 |
| L5 np 1 | 80 | 0/5/115 | 5,210,104 | 6.346 | 16.630 |
| L5 np 1 | 120 | 0/0/120 | 5,778,618 | 5.992 | 18.464 |

Medians over the steps after 1 (T2 → T3): `ff_diag_pair_count` L4 np 1
0.496 → 1.738, L5 np 1 5.992 → 16.630, L4 np 4 0.162 → 0.454, L5 np 4
1.000 → 2.645; `ff_diagnostics` at L5 np 1 6.000 → 16.637 ms, 12.21 % of the
step (`3 × phase / step_wall`, step 408.70 ms) against T2's 4.80 %.
`p2p_pairs` equals T2's exactly in all 16 rows (step 1 included), and
`particles`/`m2l_pairs` match too; 12 windows mix Migrate with non-Migrate
evaluations, so both reuse and rebuild ran without a mismatch or a throw.
`fmm_profile_reduce.py --format probe` passes its count check, 4/4 per run.

**Why it fails.** The rebuild, not the count pass, is the cost: the
all-Rebalance window (L5 np 1 step 120) costs 18.46 ms per evaluation against
the hash map's 5.99 ms, about 3x; solving the step-40 window (53 Migrate, 64
Rebalance, mean 10.01 ms) with that rebuild cost leaves a reused evaluation
near 1 ms or less. A `std::lower_bound` per key over `std::vector<CellInfo>`
(a struct of key, center, half width, counts and flags) touches one cache line
per probe, about 17 probes per key at L5; the hash map builds in one
sequential pass and looks up in one or two. Item 2's premise that the
binary-search rebuild is cheaper than the per-evaluation map is false on this
hardware, and the probe rebuilds on most evaluations.

**Exit criterion:** count clauses met (equal everywhere; rebuild and reuse
both exercised; FmmVsDirect PASS at ranks 1–6; the `parallel_p2p_pair_count`
grep prints nothing in `src tests examples README.md`). **Unmet:**
`ff_diag_pair_count` at L5 np 1 is above T2's median (16.630 vs 5.992 ms).
T3 is not DONE. The design needs a decision on the rebuild before T3 can
finish; `Optimizations.md`'s diagnostics entry is unchanged.

**Affects:** T3 — needs a design decision on the index rebuild (for example a
flat key array, or a key-to-index hash map built only on rebuild, which Item 2
currently rules out); T4 — its 1 % gate cannot be judged until T3 finishes;
ff-adapter-comm T2 — still waits on T3/T4.

## T3a

**Commits:** `b70cfa6` (code: `FarFieldPairIndexBuild`,
`FmmParams::pair_index_build`, both arms in `buildPairIndex`, the probe's
`pair_index_build` key, `ffo_pair_index_arms.flux`); the design-doc and log
commit that follows it.
**Jobs:**
- `f3qy9fRTPWZV` — `scripts/tuolumne/ffo_pair_index_arms.flux`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_pair_index_arms.f3qy9fRTPWZV.log`.
  rc 0, wall 246 s; commit `b70cfa6`, dirty 0, canopy `c5b448f`, `exe mtime`
  15:26:32 (commit 15:08:28). Shows both failure directions
  (`pair_index_build=sorted` rc 1 naming `pair_index_build`; `bogus=1` rc 1
  naming `bogus`), the count direction (32/32 rows equal to T2) and the
  timing comparison of the two arms.

**Install.** One `spack install` of the dev env after `b70cfa6`, with
`HIPCC_*_FLAGS_APPEND` unset and `Beatnik_Probe_FmmCost.cpp` touched;
`flux jobs` showed two of this user's jobs, both running from canopy-dev
checkouts, neither reading the dev env. Canopy (develop spec, checkout clean
at `c5b448f`) was reinstalled in 18 s; beatnik 17 min 33 s, binaries
15:26:32. The build log has 85 warnings, all in Kokkos'
`Kokkos_HIP_KernelLaunch.hpp`, none in a changed file.

**Decisions** (from the task prompt, not reopened):
- The `p2p_pairs` comparison is against T2's job `f3qx4UrCFHP5`; the job's
  `canopy commit` line is `c5b448f`, so it holds.
- Decision rule: the lower `ff_diag_pair_count` median at level 5 np 1 wins,
  even under R6; if the winner is not below 5.992 ms, stop for a design
  change and do not start T3.
- `std::hash<Canopy::MortonKey>` needs no custom hasher (`MortonKey` is
  `uint64_t`, `../canopy/src/Canopy_TreeBuilder.hpp:51`).
- `HashMap` is the `FmmParams` default only to keep the build sensible until
  T3; it is not the verdict.

**Implementation.** Both arms share one `find` lambda. `HashMap` fills a
local `std::unordered_map<Canopy::MortonKey, int>` (`reserve(cells.size())`,
one `emplace` per cell); `FlatKeys` fills the member `_pair_flat_keys`,
cleared and refilled on every rebuild, which is empty under `HashMap`. The
strict-ascending check and its throw run before either arm. The
`CellInfo` `std::lower_bound` and the doc comment describing it are gone.
`grep -n unordered_map src/Beatnik_FarFieldInterface.hpp` hits the include
and `buildPairIndex` (its doc comment and the local) only.
`p2pPairCountLocal` is unchanged.

**Doc corrections.** Item 2's phase table, the round-trip citation, Current
state's sub-timer, `p2pPairCountLocal`, probe and maintenance line numbers,
and R5's `ff_scatter` fence citation are re-read against the tree after
`b70cfa6`; the `p2pPairCountLocal` cell and Current-state bullet describe the
index and the selectable rebuild.

**Measured** — medians over the `[cost]` rows after step 1 (steps 40, 80,
120), ms per evaluation, `ff_diagnostics` share as `3 × phase / step_wall`:

| Run | arm | step_wall | `ff_diag_pair_count` | `ff_diagnostics` (share) |
|---|---|---|---|---|
| L4 np 1 | hash | 81.98 | 1.024 | 1.028 (3.76 %) |
| L4 np 1 | flat | 92.44 | 1.650 | 1.656 (5.37 %) |
| L5 np 1 | hash | 390.20 | **11.216** | 11.225 (8.63 %) |
| L5 np 1 | flat | 419.68 | **18.561** | 18.569 (13.27 %) |
| L4 np 4 | hash | 92.81 | 0.295 | 0.381 (1.23 %) |
| L4 np 4 | flat | 95.94 | 0.449 | 0.520 (1.62 %) |
| L5 np 4 | hash | 199.22 | 1.606 | 1.767 (2.66 %) |
| L5 np 4 | flat | 204.22 | 2.474 | 2.679 (3.94 %) |

Level 5 np 1 windows, `ff_diag_pair_count` ms per evaluation:

| step | maint setup/migrate/rebalance | hash | flat | T2 (per-evaluation map) | T3 (`CellInfo` search) |
|---|---|---|---|---|---|
| 40 | 0/53/64 | 7.478 | 11.490 | 5.568 | 10.009 |
| 120 | 0/0/120 (every evaluation rebuilds) | 12.379 | 20.598 | 5.992 | 18.464 |

Against the medians: T2 5.992 ms, T3 16.630 ms. `p2p_pairs` equals T2's in
all 32 rows of the eight runs, step 1 included, with the same
`maint_*` mix per window as T2/T3; `fmm_profile_reduce.py --format probe`
passes its count check, 4/4 rows per run.

**R6.** Window-to-window spread of `ff_diag_pair_count` at level 5 np 1
(steps 40–120): hash 7.478–12.379 ms (4.90 ms), flat 11.490–20.598 ms
(9.11 ms); the medians differ by 7.35 ms, more than hash's spread and less
than flat's. Compared window by window the order never changes: flat is
1.54x, 1.65x and 1.66x hash at steps 40, 80, 120, and slower at every one of
the 16 rows across all four configurations. The contiguous key copy did not
make binary search competitive; at step 120 it is no faster than T3's
`CellInfo` search (20.598 against 18.464 ms, across jobs).

**Verdict: `hash` wins** (11.216 against 18.561 ms at level 5 np 1). **It is
not below T2's 5.992 ms, so T3 cannot meet its criterion as designed:
stopped for a design change, T3 not started.** Even the all-`Rebalance`
window costs 12.38 ms per evaluation with the hash rebuild against T2's
5.99 ms with the per-evaluation map, about 2x, although both build one
hash map over `cells()` per evaluation there. The difference is the CSR
itself: `buildPairIndex` appends five vectors (positions and keys of every
target and neighbour entry) and `p2pPairCountLocal` then makes a second
pass with a key check per read, where T2 summed counts during the lookup.
On this probe most evaluations are `Rebalance`, so an index that costs more
to build than one direct count cannot pay back through `Migrate` reuse.
Optimization observation for the design change (not recorded in
`Optimizations.md`, which is T3's to edit): on a rebuilding evaluation,
count directly from the hash map as T2 did, and build or keep an index only
where `Migrate` reuse is expected to amortize it.

**Affects:** T3 — blocked on a design change: neither arm beats T2's
5.992 ms at level 5 np 1, so "keep the winner and delete the other" no
longer meets T3's time clause. If the design keeps an index, the arm is
`hash` and `<unordered_map>` stays; `flat` is the arm to delete. T4 — its
1 % gate expectation moves: the best index measured here leaves
`ff_diagnostics` at 8.63 % of the step at level 5 np 1 (T2's map: 4.80 %),
so T4 (count only on request) is likely needed whatever T3 becomes;
ff-adapter-comm T2 — still waits on T3/T4.

## Design revision: T3 and T4 after T3a

**Commits:** the design-doc and log commit that carries this section (no
code).

T3a's verdict left no index under T2's 5.992 ms, so the design drops the
index. T3 restores T2's per-evaluation `std::unordered_map` pair count
(`769467d`'s serial loop) and deletes `buildPairIndex`, the `_pair_*`
members, `FarFieldPairIndexBuild`, `FmmParams::pair_index_build`, the probe
key and `ffo_pair_index_arms.flux`; `a2b7068`'s deletion of
`parallel_p2p_pair_count` stands. Its time clause becomes "within 10 % of
T2's median" (at most 6.591 ms at level 5 np 1), since it runs T2's code.
T4 is unconditional: computing the count only on request is the only change
that removes the phase from production evaluations, and its criterion now
requires `ff_diagnostics` under `Off` below 1 % of the step at level 5 np 1.
A hybrid (direct count on rebuild, index on `Migrate`) was considered and not
designed: it can beat the map only on `Migrate`-dominated runs, which T4
already relieves. Item 2, Conventions, Deliberate deviations, Build budget,
the ordering, R3 and the T3a **Met.** paragraph were rewritten to match; R4
(neighbour lists changing on a `Migrate`) and R6 (T3a noise) were deleted
with the index, and the Canopy invalidation-rule reading stays in
`## T3 (stopped …)` only.

**Affects:** T3 — rewritten as above, NOT STARTED, depends on T3a; T4 —
depends on T3 alone, no longer gated on a 1 % reading; ff-adapter-comm T2 —
waits on T3 and T4 being DONE.

## T3a review

**Verdict:** Passed
**Reviewed:** `b70cfa6^..b70cfa6` (code, probe, `ffo_pair_index_arms.flux`);
`3303afa` read as the docs commit.
**Evidence:** implementing session's job `f3qy9fRTPWZV`, output read; no
install and no job.
`git diff b70cfa6..HEAD -- src tests examples CMakeLists.txt cmake scripts`
is empty (the two later commits touch only `tasks/`). The job,
`scripts/tuolumne/ffo_pair_index_arms.flux`, output
`/p/lustre5/stewartj/beatnik/ffo/diag/ffo_pair_index_arms.f3qy9fRTPWZV.log`
(all 326 lines), shows COMPLETED rc 0, a 46 s queue wait and a 4.43 min run;
commit `b70cfa6`, dirty 0, canopy `c5b448f`, `exe mtime` 15:26:32 after the
commit.
- Failure directions: `pair_index_build=sorted` exited 1 with
  "pair_index_build must be hash or flat, got 'sorted'"; `bogus=1` exited 1
  with "unknown key 'bogus'". Each `[fmmcost] header` echoes the arm it ran
  (`pair_index_build=hash|flat`), so both arms were exercised.
- Count direction: an independent parse of the `[cost]` rows finds
  `p2p_pairs` equal to T2's job `f3qx4UrCFHP5` for the same run and step in
  32 of 32 rows, step 1 included.
- Medians and per-window values of `ff_diag_pair_count` and `ff_diagnostics`
  over steps 40/80/120, recomputed for all eight runs, match `## T3a`
  exactly (L5 np 1: `hash` 11.216 ms, `flat` 18.561 ms; windows 7.478 /
  11.216 / 12.379 against 11.490 / 18.561 / 20.598). `flat` is slower in
  every row, so the verdict does not rest on noise. Winner `hash`, not below
  T2's 5.992 ms: the stop for a design change was the Do step 4 outcome.
- Build: the install's `spack-build-out.txt` has 85 warnings, all in
  Kokkos' `Kokkos_HIP_KernelLaunch.hpp`.
- Code: the diff touches exactly the **Fill in** files; the `CellInfo`
  `std::lower_bound` (**Removes**) is gone; both arms keep the
  strict-ascending check and the absent-key skip; `_pair_flat_keys` is
  documented (host, rank-local, empty under `HashMap`); the batch script
  carries the header, sources the resolver first, resolves with
  `beatnik_exe`, refuses `BEATNIK_USE_PROD=1` and echoes provenance. The
  mechanical pass found no candidates; no history words and no
  whitespace-only hunks.

Findings:
1. [nit] `src/Beatnik_FarFieldInterface.hpp:1561-1565` and the doc comment at
   `:1549-1552` justify the strict-ascending check by binary search, which
   only the `FlatKeys` arm does; under `HashMap` the check guards nothing.
   Accepted: T3 deletes `buildPairIndex` with the check.
2. [nit] `FmmParams::pair_index_build` has no README row, while the adapter-only
   `forward_route_from_reverse` has one (`README.md:517`). Accepted: the
   **Fill in** specified no row and T3 deletes the knob.

**Affects:** T3 — the gate is clear; T3 deletes everything T3a added
(`FarFieldPairIndexBuild`, `FmmParams::pair_index_build`, `_pair_flat_keys`
with the other `_pair_*` members, the probe key, `ffo_pair_index_arms.flux`),
so both nits close with it.

## T3

**Commits:** `6cd29e2` (code, `Optimizations.md`, `Optimizations_rejected.md`,
`ffo_pair_index_arms.flux` deleted); the design-doc and log commit that
follows it.
**Jobs:**
- `f3r94tAANQvB` — `scripts/tuolumne/ffo_diag_probe.flux t3`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3r94tAANQvB.log`.
  rc 0, wall 119 s. Shows the count direction (16/16 rows equal to T2), the
  time direction (`ff_diag_pair_count` within T2 + 10 %) and the failure
  direction (`bogus=1` rc 1 naming `bogus`).
- `f3r94tHw4eb1` — `scripts/tuolumne/t4_fmm_vs_direct.flux` (no arguments,
  ranks 1–6), output `beatnik_t4_fmm_vs_direct.f3r94tHw4eb1.log` in the
  checkout root. rc 0; `[t4] PASS np=1` … `np=6`, `SUMMARY: PASS (6/6 rank
  counts)`, 39/39 checks at np 1 and 41/41 per rank otherwise, HIP.

**Decisions** (from the task prompt, not reopened):
- No index of any kind and no hybrid of an index plus a direct count: every
  index measured slower than T2's map (T3 16.630 ms; T3a hash 11.216 ms,
  flat 18.561 ms; T2's map 5.992 ms; medians at level 5 np 1).
- `FmmParams::parallel_p2p_pair_count`, its probe key and its README row are
  not restored (`a2b7068` deleted them; the threaded lookup measured slower,
  canopy_profiling O6).
- The `p2p_pairs` comparison is against T2's job `f3qx4UrCFHP5`; it holds
  because the install's canopy commit is `c5b448f` (see below).
- The doc comment's last paragraph ("It is computed on every evaluation
  rather than on request …") is left for T4.

**Implementation.** `p2pPairCountLocal` is `769467d`'s serial loop, `const`
again: a local `std::unordered_map<Canopy::MortonKey, long long>`,
`reserve( cells.size() * 2 )`, filled over `cells()` on every call, then one
`find` per target and per neighbour, an absent key contributing zero. Its
doc comment keeps the opening paragraphs, gains a cost paragraph (one map
build over the replicated list, one lookup per target and neighbour, serial,
per evaluation) and says nothing of threads or an index. `git diff 769467d`
of the function shows only the doc comment and the deleted
`parallel_p2p_pair_count` block. Deleted: `buildPairIndex`, the `_pair_*`
members (`_pair_target_cell`, `_pair_source_offsets`, `_pair_source_cell`,
`_pair_target_key`, `_pair_source_key`, `_pair_flat_keys`,
`_pair_cells_size`, `_pair_neighbor_lists_size`, `_pair_index_valid`) with
the stale-index, non-ascending and int-offset throws,
`FarFieldPairIndexBuild`, `FmmParams::pair_index_build`, the probe's
`pair_index_build` key (the probe file is byte-identical to `b70cfa6^`, as
are `Beatnik_Types.hpp` and `Beatnik_Params.hpp`), and
`ffo_pair_index_arms.flux`. Includes: `<algorithm>` is dropped (no
`<algorithm>` name remains), and so is `<limits>`, whose only name,
`std::numeric_limits`, was in `buildPairIndex`; `<unordered_map>` and
`<cstddef>` stay. `grep -n unordered_map src/Beatnik_FarFieldInterface.hpp`
hits `:188` (the include) and `:1492` (`p2pPairCountLocal`) only. The
9-element `MPI_Allreduce` and the `ff_diag_*` scopes are unchanged.

`Optimizations.md`'s diagnostics entry no longer names the threaded knob or
the "drop the per-evaluation map" sub-option; it states T2's split and that
threading (O6) and indexing (T3, T3a) measured slower, and keeps the
on-request option for T4. Per CLAUDE.md, the index (T3, T3a, with the three
medians) and the threaded lookup (O6) are recorded in
`Optimizations_rejected.md`.

**Doc corrections.** Item 2's phase table (`ff_diagnostics` `:1798`,
`readDiagnostics` `:964-1027` called at `:1807`, `p2pPairCountLocal` `:1489`
called at `:1831`, `MPI_Allreduce` `:1847`), the round-trip citation
(`:1850-1856`), Current state's sub-timers (`:1806`/`:1830`/`:1846`),
`p2pPairCountLocal` bullet (now the map), probe `p2p_pairs` (`:959`) and
maintenance (`:1644`/`:1623`) lines, T4's declarations (`:289-298`),
sentinel comment (`:1809`) and probe `makeParams` (`:520-528`) citations,
R2's `buildConfig` (`:1150`) and R5's `ff_scatter` fence (`:1788`) are
re-read after `6cd29e2`. Current state's `parallel_p2p_pair_count` bullet
drops its `Optimizations.md` clause. Item 2's comparison table gains the
restored map's row.

**Install.** One `spack install` of the dev env after `6cd29e2`, with
`HIPCC_*_FLAGS_APPEND` unset and `Beatnik_Probe_FmmCost.cpp` and
`Beatnik_Test_FmmVsDirect.cpp` touched; `flux jobs` showed none of this
user's jobs running. Canopy (clean at `c5b448f`) reinstalled in 24 s;
beatnik 16 min 31 s, binaries 12:28:37 (commit 12:11:32). The build log
(`spack-build-out.txt.gz`) has 85 warnings, all in Kokkos'
`Kokkos_HIP_KernelLaunch.hpp`, none in a changed file.

**Provenance.** Probe log: `commit = 6cd29e2…`, `dirty = 0 file(s) modified
under src tests examples`, `canopy commit = c5b448f…`, `exe mtime =
2026-12-15 12:28:37`. FmmVsDirect log: `commit = 6cd29e2…`, `exe mtime =
2026-12-15 12:28:37`, `dirty = 11 file(s) modified` — that script counts
every `git status --porcelain` line, untracked files included; the 11 were
the ten untracked files already in the checkout and the uncommitted
`tasks/ff-evaluate-overheads.md` edit, nothing under `src tests examples`.

**Measured** — medians over the `[cost]` rows after step 1 (steps 40, 80,
120), ms per evaluation, share as `3 × phase / step_wall`:

| Run | step_wall T2 / T3 | `ff_diagnostics` T2 | `ff_diagnostics` T3 | `ff_diag_pair_count` T2 | `ff_diag_pair_count` T3 |
|---|---|---|---|---|---|
| L4 np 1 | 87.73 / 87.79 | 0.500 (1.71 %) | 0.493 (1.68 %) | 0.496 | 0.489 |
| L5 np 1 | 374.78 / 360.65 | 6.000 (4.80 %) | **4.913 (4.09 %)** | 5.992 | **4.906** |
| L4 np 4 | 93.82 / 85.76 | 0.232 (0.74 %) | 0.211 (0.74 %) | 0.162 | 0.160 |
| L5 np 4 | 195.78 / 194.92 | 1.152 (1.77 %) | 1.087 (1.67 %) | 1.000 | 0.972 |

Level 5 np 1 windows, `ff_diag_pair_count` T2 → T3: step 40 (0/53/64)
5.568 → 5.172, step 80 (0/5/115) 6.346 → 4.906, step 120 (0/0/120) 5.992 →
4.857. `ff_diag_read` and `ff_diag_reduce` are 1–3 µs at np 1; the
remainder `ff_diagnostics − Σ ff_diag_*` is at most a few µs, well under R5's
10 %.

`p2p_pairs` equals T2's in all 16 rows (four runs × steps 1/40/80/120),
the same series as `## T2` (L4 1,126,850 / 1,169,736 / 1,282,850 /
1,264,222; L5 5,001,782 / 4,970,308 / 5,210,104 / 5,778,618, identical at
np 1 and np 4), with `particles`, `m2l_pairs` and the `maint_*` mix equal
row for row. `fmm_profile_reduce.py --format probe` passes its count check,
4/4 rows per run.

**What only running showed.** The restored map is about 18 % faster than
T2's measurement of the same code at level 5 np 1 (4.906 against 5.992 ms),
and the gap holds in every window; level 4 and np 4 agree with T2 within
4 %. The code is identical to T2's serial path, so this is run-to-run
variation of a host hash-map build on the node (T2 and T3 ran on different
nodes), not an algorithmic change; it means T2's 5.992 ms is not a tight
floor, and a single job's median carries roughly that spread. No further
optimization observation.

**Affects:** T4 — starts from this function; `<limits>` is no longer
included by `Beatnik_FarFieldInterface.hpp`, so T4's
`std::numeric_limits<double>::quiet_NaN()` adds `#include <limits>`; its
`ffo_diag_probe.flux t4` `p2p_pairs` comparison is against the series
above (job `f3r94tAANQvB`). ff-adapter-comm T2 — still waits on T4.

## T3 review

**Verdict:** Passed
**Reviewed:** `6cd29e2^..6cd29e2` (code, `Optimizations.md`,
`Optimizations_rejected.md`, `ffo_pair_index_arms.flux` deleted); `b6b0271`
read as the docs commit.
**Evidence:** implementing session's jobs, output read; no install and no job.
`git diff 6cd29e2..HEAD -- src tests examples CMakeLists.txt cmake scripts` is
empty (`b6b0271` touches only `tasks/`).
- `f3r94tAANQvB` (`scripts/tuolumne/ffo_diag_probe.flux t3`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3r94tAANQvB.log`, all
  177 lines): COMPLETED rc 0, queue wait 2 s, run 2.4 min; commit `6cd29e2`,
  dirty 0, canopy `c5b448f`, `exe mtime` 12:28:37 after the commit. An
  independent parse of the `[cost]` rows against T2's job `f3qx4UrCFHP5`
  finds `p2p_pairs`, `particles` and `m2l_pairs` equal in 16 of 16 rows,
  step 1 included. Recomputed medians over steps 40/80/120 match `## T3`
  exactly: `ff_diag_pair_count` at level 5 np 1 4.906 ms (windows 5.172 /
  4.906 / 4.857) against the 6.591 ms bound, `ff_diagnostics` 4.913 ms
  (4.09 %); the remainder `ff_diagnostics − Σ ff_diag_*` is at most 2.6 µs in
  every row. Failure direction: `bogus=1` exited rc 1 with "unknown key
  'bogus'", its accepted list without `pair_index_build`.
- `f3r94tHw4eb1` (`scripts/tuolumne/t4_fmm_vs_direct.flux`, ranks 1–6, output
  `beatnik_t4_fmm_vs_direct.f3r94tHw4eb1.log` in the checkout root, 3,237
  lines): COMPLETED rc 0, queue wait 15 s, run 1.3 min; commit `6cd29e2`,
  `exe mtime` 12:28:37. `[t4] PASS np=1` … `np=6`, `SUMMARY: PASS (6/6 rank
  counts)`, 39/39 at np 1 and 41/41 per rank otherwise, on HIP; its negative
  cases fail as designed.
- Removal grep (`parallel_p2p_pair_count|pair_index_build|FarFieldPairIndexBuild|buildPairIndex|_pair_index_valid`
  over `src tests examples scripts README.md Optimizations.md`) prints
  nothing. The one mechanical-pass hit, `Optimizations_rejected.md:22`
  naming `parallel_p2p_pair_count`, is the rejected-optimization record
  CLAUDE.md requires.
- Code: `p2pPairCountLocal` differs from `769467d`'s only by the doc comment
  and the deleted threaded block, and is `const`; `Beatnik_Types.hpp`,
  `Beatnik_Params.hpp` and `Beatnik_Probe_FmmCost.cpp` are byte-identical to
  `b70cfa6^`; no `_pair_*` member, `<algorithm>` or `<limits>` name remains;
  `grep -n unordered_map` hits only the include and `p2pPairCountLocal`; no
  Kokkos View, kernel or `parallel_` in the function; the 9-element
  `MPI_Allreduce` stays unconditional. The design doc's re-read line
  citations match the tree. No history words in code or docs outside
  `tasks/`, and no whitespace-only hunks.

**Affects:** T4 — the gate is clear; it starts from the restored
`p2pPairCountLocal`, adds `#include <limits>` for its NaN, and compares
`p2p_pairs` against `## T3`'s series (job `f3r94tAANQvB`).

## T4 (stopped: the bitwise velocity clause fails)

**Commits:** `8a5c39c` (code, README, `Optimizations.md`,
`ffo_diag_probe.flux`); the design-doc and log commit that carries this
section.
**Jobs:**
- `f3r9LRrW1QuD` — `scripts/tuolumne/ffo_diag_probe.flux t4`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3r9LRrW1QuD.log`.
  rc 0, wall 169 s; commit `8a5c39c`, dirty 0, canopy `c5b448f`, `exe mtime`
  13:02:30 (commit 12:45:18). Shows the count direction (16/16 requested rows
  equal to T3), the sentinel direction (`t4_L5_np1_off`: `p2p_pairs=-1`,
  `p2p_frac=nan` in all 4 rows), the time direction (`Off` 0.005 % of the
  step) and the failure direction (`bogus=1` rc 1 naming `bogus`, the
  accepted list naming `p2p_pair_count`).
- `f3r9LRzaVVxB` — `scripts/tuolumne/t4_fmm_vs_direct.flux 1`, output
  `beatnik_t4_fmm_vs_direct.f3r9LRzaVVxB.log` in the checkout root. **rc 1**:
  42/43 checks; group 9's sentinels pass (`global_p2p_pair_count -1`, fraction
  `nan`, particles 2562) and its bitwise velocity check fails: **2674 of 7686
  components** differ between the `Off` solver and the production arm. Same
  commit and `exe mtime`.

**Decisions** (from the task prompt, not reopened):
- `p2pPairCountLocal`'s last doc paragraph rewritten: the count runs only
  under `FarFieldPairCount::EveryEvaluation`, every accuracy claim requests it
  (an all-P2P solve matches `BRSolverDirect` to round-off), and `Off` reports
  `-1` / quiet NaN.
- The `ff_diag_pair_count` scope stays; the branch on `_params.p2p_pair_count`
  is inside it, returning 0 under `Off` without calling `p2pPairCountLocal()`.
  The branch is on `FmmParams`, so every rank takes it and the 9-element
  `MPI_Allreduce` runs unchanged on all of them. The `global[4]` round-trip
  throw and the fallback-breakdown publication are untouched.
- Under `Off` the sentinels are published after the reduction in place of
  `global[1]`; under `EveryEvaluation`, `global[1]` and the fraction as before.
- `profile_bubble` sets the request on `cl.solver.fmm` in `main` after
  `parseCommandLine` (`:520`); no CLI option; README CLI column "none
  (Beatnik adapter only)".
- Requests only where diagnostics are read: FmmScan's arm `FmmParams`
  (`:819`), not its softening probe; Milestone0Fmm's `makeFmmParams`
  (claim A's solver and claim B's final-state probe; `Milestone0FmmL4.cpp`
  includes the file), its doc comment rewritten, `makeParams` unchanged.
- The FmmVsDirect check is group 9, np 1 only, exact `==` per component on
  host mirrors against the production arm's `u_fmm`.

**Per-reader NaN check** (by reading):
- FmmVsDirect: every bound is a plain `<` on `p2p_fraction`
  (`:771`, `:857`, `:858`, `:900`, `:964`): fails on NaN. The skew note
  (`:1121`) prints only.
- Milestone0Fmm (and L4): claim A `p.p2p_fraction < kP2PFractionBound`
  (`:1525`), claim B `claim_b_p2p_fraction < kP2PFractionBound` (`:2007`):
  fail on NaN. `p2p_lo`/`p2p_hi` (`:1746-1749`) feed a note only.
- FmmScan: no bound on the fraction (printed, `:614`). Its one check,
  `CHECK_EQ` of the gradient and potential evaluations' `global_p2p_pair_count`
  (`:868`), would pass at `-1 == -1` under `Off`; it is a same-tree
  consistency check, not a bound, and the arm requests the count.
- FmmKeyDemand, FmmCost, `profile_bubble`: print only. The reducer counts
  `p2p_pairs=-1` as sentinels and takes `p2p_frac=nan` as a value (median
  `nan`); the count check passes 4/4 on the `Off` run. No reducer change.

**Install.** One `spack install` of the dev env after `8a5c39c`, with
`HIPCC_*_FLAGS_APPEND` unset and the probe, FmmVsDirect and `profile_bubble`
`.cpp` touched; `flux jobs` showed one pending job of this user
(`f3r8wSBXsgZM`, canopy-dev, env `tuolumne_trilinos`), not reading the dev
env. beatnik 17 min 04 s, binaries 13:02:30. The build log has 85 warnings,
all in Kokkos' `Kokkos_HIP_KernelLaunch.hpp`, none in a changed file.

**Measured** — medians over steps 40/80/120, ms per evaluation, share as
`3 × phase / step_wall`:

| Run | step_wall T3 / T4 | `ff_diagnostics` T3 | `ff_diagnostics` T4 | `ff_diag_pair_count` T3 | `ff_diag_pair_count` T4 |
|---|---|---|---|---|---|
| L4 np 1 | 87.79 / 79.38 | 0.493 | 0.486 (1.84 %) | 0.489 | 0.482 |
| L5 np 1 | 360.65 / 367.02 | 4.913 | 5.124 (4.19 %) | 4.906 | 5.117 |
| L4 np 4 | 85.76 / 92.70 | 0.211 | 0.240 (0.78 %) | 0.160 | 0.165 |
| L5 np 4 | 194.92 / 196.24 | 1.087 | 1.153 (1.76 %) | 0.972 | 0.999 |
| L5 np 1 `Off` | — / 354.97 | — | **0.00602 (0.005 %)** | — | 0.00056 |

`p2p_pairs` in the four requested runs equals `## T3`'s series in all 16
rows (step 1 included), with `particles` and `m2l_pairs` equal too. The
`Off` clause of the criterion is met: 0.005 % against the 1 % bound.

**Why it stops.** Group 9's exact comparison fails: 2674 of 7686 components
differ (the magnitude is not printed). Under `Off` the only code that
changes is a `const` host read after the solve, so the request is not a
plausible cause; the likelier one is that two separate FMM solves on the same
state are not bit-reproducible, which this file's own header already records
(two runs differ by 1.15e-15 of field RMS at np 1, "localized to the solve").
Telling the two apart needs a control (two `EveryEvaluation` solvers compared
the same way) and so a second install, outside the one-install budget; a
tolerance in place of `==` would change what **DONE** means. T4 is not DONE;
the decision is the user's.

**Affects:** T4 — needs a decision on group 9's velocity clause;
ff-adapter-comm T2 — still waits on T4.

### T4 control (after the stop, at the user's request)

**Commits:** `2aa6f1b` (FmmVsDirect group 9: a request-on control solver,
compared bitwise with the production arm and reported, not asserted, with
max |du| for both comparisons).
**Install:** a second `spack install` of the dev env after `2aa6f1b`, by the
user's decision (over the one-install budget); probe, FmmVsDirect and
`profile_bubble` `.cpp` touched, `HIPCC_*_FLAGS_APPEND` unset, `flux jobs`
showing only `f3r8wSBXsgZM` (env `tuolumne_trilinos`). Incremental, 6 min
17 s, binaries 13:19:13 (commit 13:12:54); 15 warnings, all in Kokkos'
`Kokkos_HIP_KernelLaunch.hpp`.
**Jobs:**
- `f3r9U3eCQU8w` — `scripts/tuolumne/t4_fmm_vs_direct.flux 1`, output
  `beatnik_t4_fmm_vs_direct.f3r9U3eCQU8w.log` in the checkout root. rc 1,
  42/43, the same check 43 failing; commit `2aa6f1b`, `exe mtime` 13:19:13.

| Compared with the production arm | components differing (of 7686) | max \|du\| | relative to field scale |
|---|---|---|---|
| `Off` solver | 2744 | 1.73472e-18 | 3.36685e-16 |
| control, request on | 2903 | 1.73472e-18 | 3.36685e-16 |

**Finding.** Two separate solves at identical parameters on the same state
differ at round-off (3.4e-16 relative) on HIP whether or not the count is
requested, so the request moves no velocity and an exact `==` between two
solves cannot pass. The spun-up state also differs across jobs (production
arm `m2l pairs` 168500 here, 168454 in `f3r9LRzaVVxB`), consistent with the
file header's run-to-run note. Group 9's velocity clause needs a new
criterion; that is the user's decision.

**Affects:** T4 — still not DONE, pending the group 9 velocity criterion.

## T4

**Commits:** `8a5c39c` (code, README, `Optimizations.md`,
`ffo_diag_probe.flux`), `2aa6f1b` (FmmVsDirect request-on control),
`501c1c3` (group 9's velocity clause: round-off tolerance); docs `7bf77a1`,
`2c730e6` and the commit that carries this section.
**Jobs:**
- `f3r9LRrW1QuD` — `scripts/tuolumne/ffo_diag_probe.flux t4`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3r9LRrW1QuD.log`.
  rc 0. Count direction (16/16 requested rows equal to T3), sentinel
  direction (`Off` run `p2p_pairs=-1`, `p2p_frac=nan`), time direction (`Off`
  0.005 % of the step) and failure direction (`bogus=1`). Binary from
  `8a5c39c`; the two later code commits touch only FmmVsDirect, so the probe
  source and binary behaviour are those measured.
- `f3r9LRzaVVxB` — `t4_fmm_vs_direct.flux 1`, output
  `beatnik_t4_fmm_vs_direct.f3r9LRzaVVxB.log`. rc 1: the exact `==` clause
  failed (2674 of 7686 components). Sentinels passed.
- `f3r9U3eCQU8w` — `t4_fmm_vs_direct.flux 1`, output
  `beatnik_t4_fmm_vs_direct.f3r9U3eCQU8w.log`. rc 1 with the control: `Off`
  and request-on solvers both differ from the production arm by 3.4e-16
  relative. Shows the request moves no velocity.
- `f3r9XzG2gyiF` — `t4_fmm_vs_direct.flux 1`, output
  `beatnik_t4_fmm_vs_direct.f3r9XzG2gyiF.log` in the checkout root. rc 0,
  `[PASS] 44/44`, `SUMMARY: PASS (1/1)` on HIP; commit `501c1c3`, `exe mtime`
  13:28:03. `Off` vs production: 1861 components differ, max 3.4e-16
  relative (bound `kPairCountRequestTolerance` = 1e-12); control: 2101
  differ, max 3.4e-16. The exit criterion's FmmVsDirect clause.

**Decisions** — as listed in `## T4 (stopped …)`, plus the user's, after the
stop: add the request-on control and reinstall; then replace group 9's exact
`==` with a round-off tolerance of 1e-12 of the field scale (about four
decades above the measured 3.4e-16, nine below the 2e-3 budget), keeping the
control as a reported note. The FmmVsDirect header's "nothing here is
asserted bitwise" paragraph now cites the control's 3.4e-16.

**Per-reader NaN check:** as recorded in `## T4 (stopped …)`; every bound on
the fraction is a plain `<`, and FmmScan's count `CHECK_EQ` is a same-tree
consistency check whose arm requests the count.

**Install.** Three `spack install`s of the dev env, over the one-install
budget by the user's decision: after `8a5c39c` (17 min 04 s, binaries
13:02:30, 85 warnings), `2aa6f1b` (6 min 17 s, 13:19:13, 15 warnings) and
`501c1c3` (6 min 20 s, 13:28:03, 15 warnings); every warning in Kokkos'
`Kokkos_HIP_KernelLaunch.hpp`, none in a changed file. Canopy `c5b448f`
throughout. `HIPCC_*_FLAGS_APPEND` unset and the three run `.cpp` touched
before each; only `f3r8wSBXsgZM` (env `tuolumne_trilinos`) was queued.
FmmVsDirect's `dirty = 10` counts the checkout's untracked files only.

**Medians** — the table in `## T4 (stopped …)`: `ff_diag_pair_count` /
`ff_diagnostics` (ms per evaluation) L4 np 1 0.482 / 0.486 (T3 0.489 /
0.493), L5 np 1 5.117 / 5.124 (T3 4.906 / 4.913), L4 np 4 0.165 / 0.240
(T3 0.160 / 0.211), L5 np 4 0.999 / 1.153 (T3 0.972 / 1.087); `Off` at L5
np 1: `ff_diagnostics` 0.00602 ms (`ff_diag_pair_count` 0.00056 ms), 0.005 %
of the 354.97 ms step, against T3's 4.09 %.

**Checks.** `grep -n 'm2l_op_count_cap\|diagnostics phase' Optimizations.md`
prints nothing; `git diff -U0 8a5c39c^..501c1c3 | grep -nE 'used to|previously|no longer|is gone|the old'`
prints nothing; `grep -n unordered_map src/Beatnik_FarFieldInterface.hpp`
hits only the include and `p2pPairCountLocal`.

**Affects:** ff-adapter-comm T2 — unblocked; production evaluations skip the
pair count (`FmmParams::p2p_pair_count` defaults to `Off`), so the
diagnostics phase is about 6 µs at level 5 np 1, and any reader it adds of
`global_p2p_pair_count` / `p2p_pair_fraction` must request
`EveryEvaluation`. Two separate FMM solves of one state differ at 3.4e-16 on
HIP, so no test should compare two solves bitwise.

## T4 review

**Verdict:** Passed
**Reviewed:** `8a5c39c^..501c1c3` (code: `8a5c39c`, `2aa6f1b`, `501c1c3`);
`7bf77a1`, `2c730e6` and `f83419b` read as the docs commits.
**Evidence:** implementing session's jobs, output read; no install and no job.
`git diff 501c1c3..HEAD -- src tests examples CMakeLists.txt cmake scripts` is
empty, and `2aa6f1b` and `501c1c3` each touch only
`tests/unit_tests/Beatnik_Test_FmmVsDirect.cpp`, so the probe binary from
`8a5c39c` is the probe as reviewed.
- `f3r9LRrW1QuD` (`scripts/tuolumne/ffo_diag_probe.flux t4`, output
  `/p/lustre5/stewartj/beatnik/ffo/diag/ffo_diag_probe.f3r9LRrW1QuD.log`, all
  206 lines): COMPLETED rc 0, queue wait 0 s, run 3.2 min; commit `8a5c39c`,
  dirty 0, canopy `c5b448f`, `exe mtime` 13:02:30. Each `[fmmcost] header`
  echoes `p2p_pair_count=1` for the four requested runs and `=0` for
  `t4_L5_np1_off`. Count direction: `p2p_pairs` equals `## T3`'s series in
  16 of 16 requested rows, step 1 included, and every row carries
  `ff_diag_pair_count`. Sentinel direction: the `Off` run's 4 rows read
  `p2p_pairs=-1` and `p2p_frac=nan`. Time: the `Off` run's `ff_diagnostics`
  over steps 40/80/120 is 5.19 / 6.02 / 6.24 µs, median 6.02 µs against a
  median step of 354.97 ms, `3 × phase / step_wall` = 0.005 % (bound 1 %).
  Failure direction: `bogus=1` exited rc 1 with "unknown key 'bogus'", the
  accepted list naming `p2p_pair_count`.
- `f3r9XzG2gyiF` (`scripts/tuolumne/t4_fmm_vs_direct.flux 1`, output
  `beatnik_t4_fmm_vs_direct.f3r9XzG2gyiF.log` in the checkout root, 672
  lines): COMPLETED rc 0, queue wait 0 s, run 34 s; commit `501c1c3`, `exe
  mtime` 13:28:03. `[PASS] Beatnik_Test_FmmVsDirect (44/44 checks)`, `SUMMARY:
  PASS (1/1 rank counts)` on HIP; group 9's note reports `-1`, `nan`, the
  `Off` solver at 3.37e-16 of the field scale (bound 1e-12) and the
  request-on control at the same 3.37e-16. The two earlier rc 1 jobs
  (`f3r9LRzaVVxB`, `f3r9U3eCQU8w`) are the bitwise clause the user replaced,
  as recorded in `## T4 (stopped …)` and `### T4 control`.
- Code: the diff touches exactly the **Fill in** files. The branch on
  `_params.p2p_pair_count` sits inside the `ff_diag_pair_count` scope and
  only returns 0; the 9-element `MPI_Allreduce` and the `global[4]`
  round-trip throw are unconditional. The sentinels are published only after
  the reduction, `global[1]` only under `EveryEvaluation`. `<limits>` is back
  in the alphabetical block. Both declarations, the enum and the `FmmParams`
  member state the sentinels and their global scope. Every reader the grep
  finds requests the count: `profile_bubble` (`main`, after
  `parseCommandLine`), the FmmCost probe (key, default 1), FmmKeyDemand,
  FmmScan's arm (its gradient and potential evaluations share that
  `FmmParams`, so the `CHECK_EQ` compares two real counts), Milestone0Fmm's
  `makeFmmParams`, and FmmVsDirect's `makeFmmParams`, which also builds the
  perturbed-ε and skew solvers whose fractions are bounded or printed. No
  other code enumerates `FmmParams` fields (no CLI, deck or Python
  counterpart). `Optimizations.md` has no diagnostics entry; README has the
  `p2p_pair_count` row. The mechanical pass's candidates (three host mirrors
  and one comment flagged as code, all in FmmVsDirect's one-off group 9) are
  not defects. The only whitespace difference is the fraction assignment
  moved into the new `if` block. No history words; no prompt file remains.

Findings:
1. [nit] `README.md:518` ("The velocities are identical either way") and
   `src/Beatnik_Params.hpp:588-589` ("the velocities are identical either
   way") say more than is true: two solves of one state differ at 3.4e-16 on
   HIP whatever the request (`### T4 control`), which is the trap group 9 first
   fell into. Saying "the request changes no velocity; two separate solves
   differ only at round-off" would match the measurement. Accepted as a nit:
   the request itself moves no velocity, which is what the sentence means.

**Affects:** none — ff-adapter-comm T2's gate on T4 is clear.
