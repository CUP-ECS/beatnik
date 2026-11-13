# Rising bubble — Beatnik against the Python reference — progress log

Session record for rising_bubble_python_beatnik. Companion to
`rising_bubble_python_beatnik.md`, which holds the design, the task sequence
and the risks; this file holds what actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `rising_bubble_python_beatnik.md`
can cite it by ID. No dates: the order of the sections is the chronology. If a
session covers more than one task, name them all; if it belongs to no task,
name the topic.

**Begin each implementing section with `**Commits:**`** — the SHAs or the
range the task produced. A reviewer finds the task's diff from this line;
without it, the diff has to be guessed from file history, and a guess that
includes a neighbor's commit reviews the wrong code. **Follow it with
`**Jobs:**`** when jobs verified the exit criterion — each job's ID, script,
output path, and the direction it showed — so a review can verify the task
from that output instead of queueing another run.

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

## Design measurements

**Commits:** none (design only).

Python reference kernel cost, one tuolumne login-node core,
`/usr/tce/bin/python3` (numpy 2.1.2), random points, blob `1.6e-3`:

| N | direct velocity (`_source_velocity_direct_unsigned`) | direct Riesz scalar | treecode velocity (θ 0.3, order 2, ncrit 64, points on the r = 0.25 sphere) |
| --- | --- | --- | --- |
| 2,000 | 0.40 s | 0.17 s | — |
| 6,500 | 5.86 s | 2.46 s | 1.09 s |
| 13,000 | — | — | 2.60 s |

The Riesz scalar is not evaluated under `--bernoulli-scalar-mode
normal-speed` (the default), so a TVD-RK3 step costs three velocity
evaluations: about 18 s/step direct at 6,500 vertices before remeshing
overhead. The reference's whole-step cost at 600 vertices, direct, is about
1.1 s/step (`tasks/large_rollup.md`, Out of scope), mostly remeshing overhead
at that size. These give the 10–25 h estimate for a direct run to `t = 3.45`
and the 2–5 h estimate for the treecode run.

Flux queue limits read with `flux queue list`: pdebug 1 h maximum (16 nodes),
pbatch 24 h.

No production job was live (`flux jobs -a --since=-3d`: all
`large_rollup_segment` jobs `CD`). The production checkout is at `4b33843` on
`large-rollup`; `git diff --stat 4b33843..de299e2 -- src examples` is empty.

**Affects:** T1 — the production install already carries current `src/`;
T3j — the Python walltimes (300m direct, 240m treecode) come from these numbers.

## Production env reinstall

**Commits:** none (the `systems/tuolumne/spack-production.yaml` snapshot update
is in the working tree, uncommitted).

The live production `spack.yaml` carried `beatnik … profiling_level=2`, the
dev setting; systems doc §1 makes production `profiling_level=1`. It was
changed to 1 (canopy was already `~profiling`). The committed snapshot
`spack-production.yaml` was stale (kokkos@4, the pre-17.1 trilinos spec, no
tessera, no `gsl` guard) and now equals the live file; it differs from
`spack.yaml` only in the beatnik and canopy profiling settings.

`flux jobs` showed no active job immediately before the install. The
production beatnik checkout was fast-forwarded `4b33843 → de299e2` from the
local dev checkout (the 18 commits are not on origin). `spack concretize -f &&
spack install` with `HIPCC_*_FLAGS_APPEND` unset exited 0, rebuilding only
beatnik (`inrvs7n`, 12m27s); the view's `adaptive_mesh_bubble` links to it.

**Affects:** T1 — Do 1 finds the install current; stage `inrvs7n`.

## T1 — partial (Beatnik smoke blocked; T0 added)

**Commits:** the commit carrying this section (scripts, arguments files,
design-doc T0). T1 is not DONE.

**Jobs:** all from `rb_stage/jobs/*.pdebug-15m.flux` (each differs from its
committed script only in `-q pdebug`/`-t 15m`), job logs
`/p/lustre5/stewartj/beatnik/rb_logs/rb_compare_{beatnik,python}.<id>.log`,
launch logs `/p/lustre5/stewartj/beatnik/rb_smoke/<tag>/<tag>.launch.log`:
- `f3jhsVNmoejy` `b4` noflip → `rb_smoke/b4`: `rc=1 wall=10.2 end=failure`,
  `adaptive_mesh_bubble: error: SurfaceMesh::generateLatLonSphere not implemented`.
- `f3jhsVdbgUBy` `b1` flip → `rb_smoke/b1`: `rc=1 wall=7.4 end=failure`, same error.
- `f3jhsVt6HSyV` `pd` noflip → `rb_smoke/pd`: `rc=0 wall=13.1 end=t_end`;
  step-0 and step-7 (`t = 0.01`) checkpoints; first progress line epoch-stamped,
  `V=1514 F=3024`; no `interrupted at step=`.
- `f3jhsW8atRm1` `pt` flip → `rb_smoke/pt`: `rc=0 wall=11.4 end=t_end`; same
  checkpoints and first-line checks.
- The `b1 flip` refusal resubmission is not yet run: `rb_smoke/b1` holds no `.h5`.

Do 1: production checkout `de299e2`, dev HEAD `3922b01`;
`git diff --stat de299e2..HEAD -- src examples` empty; `flux jobs` empty. No
`spack install`. Production `spack find -lv beatnik`:
`inrvs7n beatnik@develop+canopy~cuda+examples~ipo~openmp+profiling+rocm+testing amdgpu_target:=gfx942 build_system=cmake build_type=RelWithDebInfo dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik_production/beatnik generator=make profiling_level=1`.
Staged `rb_stage/` (binary md5 equals the view's; reference trees `diff -r`
identical, `__pycache__` removed; `COMMIT` records both Beatnik HEADs, the
`spack find` line, reference `ec7d7bf`, its one-line `--source-quadrature`
diff and porcelain `M examples/run_adaptive_mesh_bubble.py`).

Decisions:
- The reference's tight remesh set stays off in both variants
  (`--remesh-tight-after` defaults to `-1.0`), so the arguments files omit it;
  `noflip` sets only `--remesh-flip-min-gain`.
- `--output <out>/unused.mp4` is passed to both codes, though inert under
  `--no-video`, so their appended sets match for T2's parity check.
- The arguments files carry the license header as `#` lines; the scripts drop
  lines starting with `#` before joining.
- Python `end=solver_stop` is read from the driver's `nonfinite` stop line
  under rc 0 (the driver exits 0 after a nonfinite stop); `end=cap` only from
  `timeout`'s 124, with `interrupted at step=` echoed as confirmation.
- **User ruling:** Beatnik's lat/lon base mesh is an unimplemented stub
  (`src/Beatnik_MeshInterface.hpp:915-923`). Add prerequisite task T0 wiring it
  to `Tessera::buildLatLonSphere`, then reinstall dev and production, restage
  `rb_stage/bin/` and `COMMIT`, and rerun the `b4`/`b1` smoke and the refusal.
  T0 needs `src/` writes and Spack installs, outside this loop's policy.

Remaining for T1 after T0: re-run Do 1 against the new production hash,
restage the binary and `COMMIT`, clear `rb_smoke/b1` and `rb_smoke/b4` (failed
runs, no checkpoints), rerun those two smoke jobs and the refusal, then mark
DONE. The `pd`/`pt` smoke directories stay as they are.

**Affects:** T0 — new, before T1's remaining smoke; T1 — Beatnik smoke and
refusal wait on T0; T2 — the launch-log first line is
`<epoch> [rb_compare] <tag> start=<epoch> {np=<n>|cores=1} nodes=1 args: <args>`;
T3j — job copies are named `rb_compare_<code>.<queue>-<t>.flux` in
`rb_stage/jobs/`, and the stage must be rebuilt from the post-T0 install.

## T0

**Commits:** `bfb802e` (code: `src/Beatnik_MeshInterface.hpp`,
`src/Beatnik_InitialCondition.hpp`, `scripts/tuolumne/rb_compare-latlon-dev.flux`);
the docs commit carrying T0's DONE (log interim commits `4284671`, `4afcbf5`).

**Jobs:**
- `f3jiUkW8hZR1`, `scripts/tuolumne/rb_compare-latlon-dev.flux`, job log
  `/p/lustre5/stewartj/beatnik/rb_logs/rb_compare-latlon-dev.f3jiUkW8hZR1.log`,
  outputs `/p/lustre5/stewartj/beatnik/rb_smoke/t0_b1`, `.../rb_smoke/t0_b4`:
  both launches rc 0 with step 1 `V=1514 F=3024`; `t0_b1`'s step-0 `.h5` is the
  comparator input.
- `f3jich5qGamD`, `scripts/tuolumne/run_regression_minset.flux`, log
  `beatnik_regression_minset.f3jich5qGamD.log` (repo root): the regression gate.

The session first ran with the loop guard blocking the `touch`, Spack and the
production checkout; the items below record that, then the resumed run.

- **User ruling:** write access to `src/Beatnik_MeshInterface.hpp` and
  `src/Beatnik_InitialCondition.hpp` granted for T0.
- `generateLatLonSphere` calls `Tessera::buildLatLonSphere( _mesh, n_theta + 1,
  n_phi )`, then `scaleAndTranslate`, `distributeReplicated`,
  `requireOutwardWinding( "generateLatLonSphere" )`; doc comment and the
  `InitialCondition` case comment rewritten in the present tense. The libm `@note`
  stays. `src/Beatnik_InitialCondition.hpp:80` still says
  `applyShapeDeformation`/`applyPolarMode`/`seedInitialVorticity` are "pending
  T5a"; those are other stubs, outside T0's Fill in, left as is.
- Decisions (from the prompt): the dev check is
  `scripts/tuolumne/rb_compare-latlon-dev.flux` (hyphenated, outside the
  `rb_compare_*.flux` staged-only check, never staged); mapping `nLat = n_theta + 1`,
  `nLon = n_phi` (`28 × 56` → `V = 1514`, `F = 3024`). The script's launch cap is
  `flux job timeleft − 120 s` rather than `− 600 s`: in a 15-minute job a 600 s
  margin leaves under 5 minutes per launch for two serial launches.
- Blocked by the guard: `touch examples/02_adaptive_mesh_bubble/adaptive_mesh_bubble.cpp`
  (header-only rebuild caveat) — "examples/02_adaptive_mesh_bubble/adaptive_mesh_bubble.cpp
  is not in a writable directory"; and `spack env activate` — "`spack env` changes
  the environment and is blocked; raise it as a question." Remaining: dev
  `spack install` from `bfb802e` (with the touch), the dev check job and the gate,
  then the production fast-forward to `bfb802e` and production `spack install`.

Resumed after the user widened the policy (the `touch` under `examples/`, Spack
installs, writes to the production checkout):

- Dev `spack install` from HEAD `4284671` (`src/` = `bfb802e`), after the touch,
  with `HIPCC_*_FLAGS_APPEND` unset: exit 0, rebuilt canopy, tessera and beatnik
  (beatnik 13m52s). Dev `spack find -lv beatnik`:
  `ckhvawf beatnik@develop+canopy~cuda+examples~ipo~openmp+profiling+rocm+testing amdgpu_target:=gfx942 build_system=cmake build_type=RelWithDebInfo dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik generator=make profiling_level=2`.
  The build log has 80 `warning:` lines, none in `Beatnik_MeshInterface.hpp`.
- Dev check job `f3jiUkW8hZR1` (`scripts/tuolumne/rb_compare-latlon-dev.flux`,
  job log `/p/lustre5/stewartj/beatnik/rb_logs/rb_compare-latlon-dev.f3jiUkW8hZR1.log`,
  outputs `rb_smoke/t0_b1`, `rb_smoke/t0_b4`; job HEAD `4284671`, exe the dev
  view): `b1 rc=0`, `b4 rc=0`; step 1 at both rank counts:
  `step=    1 t=0.0015 dt=1.50e-03 V=1514 F=3024 centroid_z=+2.50000e-01 zmax=+5.00000e-01 volRel=+1.39e-13 max|S|=5.99030e-04 minQ=0.19 minEdge=0.00314`.
  Each wrote step-0 and step-7 (`t = 0.01`) checkpoints.
- `compare_output.py --atol 1e-12 rb_smoke/t0_b1/checkpoint_t00000p000000_step0000000.h5
  rb_smoke/pd/checkpoint_t00000p000000_step0000000.npz`: `RESULT: match`;
  structure `(1514, 3)`/`(3024, 3)` on both sides; 1514/1514 unambiguous
  matches; `vertices max|e| = 0.000000e+00` (bit-equal on this node's libm, not
  merely within `1e-12`); `potential` and `remesh_material_position` 0; faces
  3024/3024 identical after remap; `initial_volume |e| = 1.39e-17`,
  `initial_min_edge` 0.
- Regression gate: `run_regression_minset.flux` declares `--nodes=2`; the wrapper
  answered `NEEDS APPROVAL (script sha256 63b24661ff6e): 2 nodes exceeds max_nodes 1.`
  Pending the user's approval.
- Production install gate, `flux jobs -a --since=-1d` immediately before it
  (no job pending or running):
  ```
         JOBID QUEUE    USER     NAME       ST NTASKS NNODES     TIME INFO
  f3jiUkW8hZR1 pdebug   stewartj rb_compar+ CD      1      1   38.93s tuolumne1013
  f3jhsW8atRm1 pdebug   stewartj rb_compar+ CD      1      1   32.96s tuolumne1015
  f3jhsVt6HSyV pdebug   stewartj rb_compar+ CD      1      1   34.96s tuolumne1015
  f3jhsVdbgUBy pdebug   stewartj rb_compar+  F      1      1   30.14s tuolumne1015
  f3jhsVNmoejy pdebug   stewartj rb_compar+  F      1      1   31.71s tuolumne1015
  f3jVf89kr2Hd pbatch   stewartj large_rol+ CD      1      1   48.21s tuolumne1122
  f3jVeXfVm1jV pbatch   stewartj large_rol+ CD      1      1   3.607h tuolumne1144
  f3jVeGSiafEX pbatch   stewartj large_rol+ CD      1      1   3.834h tuolumne1953
  f3jVdzNzL25D pbatch   stewartj large_rol+ CD      1      1   3.833h tuolumne1827
  f3jVdhyQ8zwy pbatch   stewartj large_rol+ CD      1      1   3.834h tuolumne1774
  ```
  The production checkout was fast-forwarded `de299e2 → 4284671` from the local
  dev checkout (its `src/` is `bfb802e`'s); the example was touched; then
  `spack concretize -f && spack install` ran with the HIPCC flags unset (log
  `/p/lustre5/stewartj/beatnik/rb_logs/t0_prod_install.log`). The production
  install was run before the gate so that the approval round-trip covers the gate
  only; the gate exercises no `latlon` path.
- Production install: exit 0, rebuilt only beatnik (14m27s); production HEAD
  `4284671`. `spack find -lv beatnik` (production):
  `inrvs7n beatnik@develop+canopy~cuda+examples~ipo~openmp+profiling+rocm+testing amdgpu_target:=gfx942 build_system=cmake build_type=RelWithDebInfo dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik_production/beatnik generator=make profiling_level=1`.
  **The hash is unchanged (`inrvs7n`)**: a `spack develop` spec's hash does not
  depend on its source, so the criterion's "a new hash built from the T0 commit"
  cannot be shown by the hash. The binary itself is new: mtime
  `2026-11-12 13:02:24`, md5 `92cced2b6b146d2827b3a296ae14e96a` against the staged
  copy's `cce91f40721c9d179199de54c55f4968`, and it carries the Tessera
  lat/lon symbols (`Tessera::generateLatLonSphere: nLat (latitude rings INCLUDING
  both poles) …`) that the staged binary lacks. The view links to it. No
  `Beatnik_MeshInterface.hpp` warning in its build log. Put to the user with the
  gate approval.
- **User ruling (gate):** submitting `run_regression_minset.flux` (2 nodes, over
  the loop's `max_nodes 1`) approved, unchanged, once. Job `f3jich5qGamD`, exit
  0: `[gate] label=regression backends='SERIAL HIP' ranks='1 2 3 4 5 6'`, ending
  `[gate] PASS (label=regression)`. Each of the five members
  (`InitialConditions`, `BirkhoffRott`, `DirectSolve10Steps`,
  `RefineSplitEdges`, `DynamicRemeshSplit`) prints 42 per-rank `[PASS]` lines
  (1+…+6 ranks × 2 backends), so all 60 launches pass. The log's `FAIL: vertex
  count: cpp=162 gold=12` lines are `InitialConditions`' deliberate comparator
  check against `fixtures/synthetic_gold.npz`, which must report a mismatch.
- **User ruling (production hash):** the binary evidence above stands in for the
  criterion's "a new hash built from the T0 commit"; the design's Met. paragraph
  and Current state say so.
- Cosmetic, mine: the Current state's line reference for `generateLatLonSphere`
  becomes `:913-920`.

**Affects:** T1 — Do 1 finds the production checkout at `4284671` (`src/` and
`examples/` equal to the dev HEAD) with the install `inrvs7n` rebuilt from it
(binary md5 `92cced2b6b146d2827b3a296ae14e96a`); restage `rb_stage/bin/` (its
copy, md5 `cce91f40…`, lacks T0) and `COMMIT`, recording the md5 since the hash
alone does not identify the build; clear `rb_smoke/b1` and `rb_smoke/b4` before
rerunning them and the refusal. Leave `rb_smoke/t0_b1`, `t0_b4` for T0's review.

## T0 review

**Verdict:** Passed
**Reviewed:** `bfb802e^..bfb802e` (code); `4284671`, `4afcbf5`, `5792a1a` touch only `tasks/`.
**Evidence:** implementing session's jobs, output read.
- Dev check `f3jiUkW8hZR1` (`scripts/tuolumne/rb_compare-latlon-dev.flux`, log
  `/p/lustre5/stewartj/beatnik/rb_logs/rb_compare-latlon-dev.f3jiUkW8hZR1.log`):
  COMPLETED rc 0, queue wait 0 s, run 38.9 s; echoed HEAD `4284671` (only `tasks/`
  after `bfb802e`), exe the dev view (`ckhvawf`, installed from that HEAD). `b1 rc=0`
  and `b4 rc=0`, both with step 1 `V=1514 F=3024`; step-0 and step-7 checkpoints
  in `rb_smoke/t0_b1` and `t0_b4`.
- Comparator re-run by the reviewer on the login node (read-only analysis):
  `compare_output.py --atol 1e-12` on `rb_smoke/t0_b1` step-0 `.h5` against
  `rb_smoke/pd` step-0 `.npz` → `RESULT: match`, 1514/1514 unambiguous,
  vertices `max|e| = 0`, faces 3024/3024 identical after remap.
- Gate `f3jich5qGamD` (`run_regression_minset.flux`, log
  `beatnik_regression_minset.f3jich5qGamD.log`): COMPLETED rc 0, queue wait 0 s,
  run 7.8 min, on the same dev view; 210 `[PASS]` lines (5 members × 42) and
  `[gate] PASS (label=regression)`.
- Failure direction: the pre-T0 behaviour (the stub's `not implemented` error)
  is shown by T1's `b1`/`b4` smoke failures (`## T1 — partial`); the new
  behaviour replaces it.
- Production clause: met by the binary (md5 `92cced2b…`, Tessera lat/lon
  symbols), per the user ruling recorded in `## T0`.

Code: `generateLatLonSphere` mirrors `generateIcosphere` with
`Tessera::buildLatLonSphere( _mesh, n_theta + 1, n_phi )`; all ranks call the
same collective sequence. The stub (Removes) is gone; the
`BEATNIK_NOT_IMPLEMENTED` macro stays, used by other stubs. Doc comment and the
`InitialCondition` case comment are in the present tense. The dev check script
is the one the task's Do calls for, carries the SPDX header, and its departures
(`beatnik_exe`, `− 120 s` cap) are logged decisions. No prompt file remains.

Follow-up (not T0's): `src/Beatnik_InitialCondition.hpp:80` and
`tests/regression_tests/Beatnik_Test_DirectSolve10Steps.cpp:320` still cite
"T5a" for the other initial-condition stubs; pre-existing, outside this design.

**Affects:** none — T1 may resume its remaining smoke as `## T0` describes.

## T1

**Commits:** `2bd43f8` (scripts, arguments files, `## T1 — partial`); the docs
commit carrying T1's DONE.

**Jobs:** all submitted through the loop's wrapper from
`/p/lustre5/stewartj/beatnik/rb_stage/jobs/rb_compare_{beatnik,python}.pdebug-15m.flux`.
Job logs are `/p/lustre5/stewartj/beatnik/rb_logs/rb_compare_{beatnik,python}.<id>.log`
and launch logs `/p/lustre5/stewartj/beatnik/rb_smoke/<tag>/<tag>.launch.log`.
All outputs are kept.
- `f3jij2ccE3sD` `b4` noflip → `rb_smoke/b4`: `[rb_compare] b4 rc=0 wall=10.7
  end=t_end`. Step-0 and step-7 (`t = 0.01`) `.h5`.
- `f3jij2sY2pSb` `b1` flip → `rb_smoke/b1`: `[rb_compare] b1 rc=0 wall=7.7
  end=t_end`. Step-0 and step-7 `.h5`.
- `f3jhsVt6HSyV` `pd` noflip and `f3jhsW8atRm1` `pt` flip (`## T1 — partial`):
  `pd rc=0 wall=13.1 end=t_end` and `pt rc=0 wall=11.4 end=t_end`. Both have
  step-0 and step-7 checkpoints, and neither contains `interrupted at step=`.
- `f3jik27G6dtj` refusal (`b1` flip into the populated `rb_smoke/b1`, no
  restart path). The job exited 1 after 12.8 s; the launch never started:
  `[rb_compare] FAIL: /p/lustre5/stewartj/beatnik/rb_smoke/b1 already holds
  checkpoints (*.h5) and no restart path was given; refusing to mix runs.`, then
  `[rb_compare] b1 rc=1 wall=0.0 end=failure`. `b1.launch.log` has md5
  `046a8b65c01b7e0978ad7cd5924c9177` before and after. The `.h5` files are the
  same two, step 0 and step 7, all at mtime `13:19:42`, before and after.

Each launch log's first line is epoch-stamped
(`1794518375.146270945 [rb_compare] b4 start=… np=4 nodes=1 args: …`). Step 1,
identical at both rank counts:
- `b4`: `1794518385.733631116 step=    1 t=0.0015 dt=1.50e-03 V=1514 F=3024 centroid_z=+2.50000e-01 zmax=+5.00000e-01 volRel=+1.39e-13 max|S|=5.99030e-04 minQ=0.19 minEdge=0.00314 …`
- `b1`: `1794518382.596298042 step=    1 t=0.0015 dt=1.50e-03 V=1514 F=3024 centroid_z=+2.50000e-01 zmax=+5.00000e-01 volRel=+1.39e-13 max|S|=5.99030e-04 minQ=0.19 minEdge=0.00314 …`

Do 1:
- Production checkout HEAD `4284671`, dev HEAD `fc33e8c`.
  `git diff --stat 4284671..HEAD -- src examples` is empty, and `flux jobs`
  printed only its header. No `spack install`.
- Production `spack find -lv beatnik`:
  `inrvs7n beatnik@develop+canopy~cuda+examples~ipo~openmp+profiling+rocm+testing amdgpu_target:=gfx942 build_system=cmake build_type=RelWithDebInfo dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik_production/beatnik generator=make profiling_level=1`.
  The view links to the install path's binary, which has md5 `92cced2b6b146d2827b3a296ae14e96a`.

Restage:
- `rb_stage/bin/adaptive_mesh_bubble` was copied from
  `/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt/bin/adaptive_mesh_bubble`.
  Its md5 went from `cce91f40721c9d179199de54c55f4968` to
  `92cced2b6b146d2827b3a296ae14e96a`, the same as the source.
- `COMMIT` diff (the reference lines are unchanged):
  ```
  -staged_at 2026-11-12T19:28:58Z
  -beatnik_dev_head 3922b01… docs(tasks): rising_bubble_python_beatnik submits staged job copies through the loop wrapper
  -beatnik_production_head de299e2… review(tasks): V1c in large_rollup.md — Passed
  +staged_at 2026-11-12T21:17:32Z
  +beatnik_dev_head fc33e8ce657767ea5e16986300330738c4f0028c docs(tasks): T1 heading parses as a task; T0 dependency met
  +beatnik_production_head 42846719673360b1f59be5a80b4a90e2568a0281 docs(tasks): T0 partial — code committed, installs blocked by the loop guard
  +bin/adaptive_mesh_bubble md5 92cced2b6b146d2827b3a296ae14e96a
  ```
  The diffstat block stays empty, and the `spack find` block holds the same two
  `inrvs7n` lines. Both Beatnik jobs echo the new `staged_at`, both HEADs and the
  md5 line.
- After restaging, `diff` against the committed scripts shows only the `-t` line
  for the Beatnik job file, and `-q`/`-t` for the Python one. `noflip.args` and
  `flip.args` are identical to the committed files. No script changed.

Decisions (from the prompt):
- The `pd`/`pt` runs from `## T1 — partial` stand as the Python half of the
  exit criterion; they were not rerun.
- `COMMIT` is in its existing format. The md5 is computed from the staged copy
  after copying.
- `rb_smoke/b1` and `rb_smoke/b4` (failed launch logs and `rss.log`, no `.h5`)
  were deleted before the rerun. `pd`, `pt`, `t0_b1` and `t0_b4` are untouched.

Mine:
- The design doc was corrected. T1 **Depends on:** is `T0.` alone. Do 1 now
  records the binary md5 into `COMMIT` in both branches. Current state is in the
  present tense with the restaged md5 and the smoke results.
- `flux jobs` showed the Beatnik job `f3jij2ccE3sD` as `C` for a moment. That
  is CLEANUP (epilog), not cancelled; its eventlog `finish` status is 0, and it
  ended `CD`.

**Affects:** T3j checks the production binary by confirming
`rb_stage/COMMIT`'s `bin/adaptive_mesh_bubble md5` line against it, not by its
`inrvs7n` hash. If production is reinstalled, restage `bin/` and rewrite that
line. T2 can use `rb_smoke/{b1,b4,pd,pt}` as small inputs for the parser and
the pairing.

## T1 review

**Verdict:** Passed
**Reviewed:** `2bd43f8^..2bd43f8` (code: the two job scripts and two arguments
files); `bfb802e` is T0's, and every later commit touches only `tasks/`.
**Evidence:** implementing session's jobs, output read. All five ran from
`rb_stage/jobs/rb_compare_{beatnik,python}.pdebug-15m.flux`, whose mtime
(`11:29:04`) precedes every submission and which `diff` against the committed
scripts at `2bd43f8` to the `-q`/`-t` lines only; the staged `.args` are
identical to the committed ones, and the staged binary's md5 is
`92cced2b6b146d2827b3a296ae14e96a`, the production install's.
- `f3jij2ccE3sD` `b4` noflip: COMPLETED rc 0, queue wait 85 s, run 31.2 s; job
  log echoes the restaged `COMMIT` (md5 line); `b4 rc=0 wall=10.7 end=t_end`.
- `f3jij2sY2pSb` `b1` flip: COMPLETED rc 0, queue wait 84 s, run 28.2 s; same
  `COMMIT`; `b1 rc=0 wall=7.7 end=t_end`.
- `f3jhsVt6HSyV` `pd` noflip: COMPLETED rc 0, queue wait 19.1 min, run 35.0 s;
  `pd rc=0 wall=13.1 end=t_end`; Python 3.13.2, numpy 2.1.2, scipy 1.15.3,
  `nproc` 1. It echoes the pre-T0 `COMMIT`; only `bin/` and `COMMIT` changed in
  the restage, and the Python run reads neither the binary nor the env.
- `f3jhsW8atRm1` `pt` flip: COMPLETED rc 0, queue wait 20.8 min, run 33.0 s;
  `pt rc=0 wall=11.4 end=t_end`.
- Each of `rb_smoke/{b1,b4,pd,pt}` holds step-0 and step-7 (`t = 0.01`)
  checkpoints; each launch log's first line is epoch-stamped with the full
  argument list, and its first progress line shows `V=1514 F=3024`; no launch
  log contains `interrupted at step=`.
- Failure direction, `f3jik27G6dtj` (`b1` flip into the populated
  `rb_smoke/b1`, no restart path): FAILED rc 1, queue wait 16.2 min, run 20.6 s;
  `[rb_compare] FAIL: /p/lustre5/stewartj/beatnik/rb_smoke/b1 already holds
  checkpoints (*.h5) …` then `b1 rc=1 wall=0.0 end=failure`, before any launch.
  `b1.launch.log` md5 is still `046a8b65c01b7e0978ad7cd5924c9177` and every
  file in `rb_smoke/b1` keeps its `13:19:42` mtime.

Code: both scripts source the resolver after only `beatnik_find_repo` and the
two exports; `grep -nE 'beatnik_exe|research-bridges|rev-parse'` over
`rb_compare_*.flux` prints nothing; `grep -L SPDX-License-Identifier` over the
four files prints nothing; the appended set is exactly the BR flags,
`--checkpoint-dir`, `--output`, `--t-end` and `--restart-from`; `flip.args`
differs from `noflip.args` only by `--remesh-flip-min-gain 1e9` (and its
comment). `review_checks.py` found no candidates. No prompt file remains.

Follow-ups (not findings against T1):
1. [follow-up] `scripts/tuolumne/rb_compare_beatnik.flux:202-213` and
   `scripts/tuolumne/rb_compare_python.flux:223-233` — the `end=cap` paths are
   not exercised by the smoke (no exit criterion asks for them). T3 Do 2 relies
   on them; if a run ends on its cap, T3 should confirm the summary line against
   the launch log before restarting.
2. [follow-up] `scripts/tuolumne/rb_compare_python.flux:207-209` wraps the
   launch in `/usr/bin/time -f rss_kb=%M` ahead of `timeout`, which the task's
   Fill in does not list for the Python script. It is documented in the
   script's header, keeps `timeout`'s 124 as the exit status, and gives T3 Do 1
   its peak `rss_kb`; recorded here so the design's description is read with it.

**Affects:** none — T2 and T3j may start.

## T2

**Commits:** the commit carrying this section (`scripts/tuolumne/rb_compare.py`,
the design doc's T2 DONE and "The comparison" corrections, this log).

**Jobs:** all submitted through the loop's wrapper from the repository root,
from the unedited staged copies; all COMPLETED rc 0 with no queue wait
(submitted 13:48:39–41, started 13:48:40–41). Job logs
`/p/lustre5/stewartj/beatnik/rb_logs/rb_compare_{beatnik,python}.<id>.log`;
each echoes `staged_at 2026-11-12T21:17:32Z` and md5 `92cced2b…`; the Python
ones `nproc … = 1`. All outputs are kept.
- `f3jiy5b75fe7`, `rb_stage/jobs/rb_compare_beatnik.pdebug-15m.flux`,
  `noflip.args 1` → `rb_smoke/b1_noflip`: `[rb_compare] b1 rc=0 wall=7.6 end=t_end` (run 28.8 s).
- `f3jiy5sLVob5`, `rb_compare_beatnik.pdebug-15m.flux`, `flip.args 4` →
  `rb_smoke/b4_flip`: `[rb_compare] b4 rc=0 wall=11.1 end=t_end` (run 31.5 s).
- `f3jiy68vrFVR`, `rb_compare_python.pdebug-15m.flux`, `flip.args direct` →
  `rb_smoke/pd_flip`: `[rb_compare] pd rc=0 wall=12.7 end=t_end` (run 34.5 s).
- `f3jiy6R5pRbM`, `rb_compare_python.pdebug-15m.flux`, `noflip.args treecode`
  → `rb_smoke/pt_noflip`: `[rb_compare] pt rc=0 wall=11.4 end=t_end` (run 35.8 s).
Each new directory holds step-0 and step-7 (`t = 0.01`) checkpoints, one
progress line (step 1, `V=1514 F=3024`) and no `interrupted at step=`.

Script runs (all `/usr/tce/bin/python3 -I scripts/tuolumne/rb_compare.py
--stage /p/lustre5/stewartj/beatnik/rb_stage …` on the login node; scratch
under `/p/lustre5/stewartj/beatnik/rb_smoke/t2_scratch/`, all kept):
- Exit criterion: the eight directories → `--out t2_scratch/report`: rc 0,
  12 s wall; `16 pairs compared, 0 skipped; 0 non-finite numbers`.
- Parity failure: `t2_scratch/pd_eps005/` holds a copy of `rb_smoke/pd`'s
  launch log (first line `--eps 0.04` → `--eps 0.05`) and its two `.npz`;
  given as `pd:noflip` with the other seven → `--out t2_scratch/report_parity`:
  rc 1, `rb_compare: FAIL: argument parity: run pd:noflip
  (/p/lustre5/stewartj/beatnik/rb_smoke/t2_scratch/pd_eps005/pd.launch.log)
  differs from run b1:noflip (/p/lustre5/stewartj/beatnik/rb_smoke/b1_noflip/b1.launch.log)
  in --eps: 0.05 vs 0.04`; `report_parity` was not created.
- Other loud failures, each rc 1 and naming the run: `b1:noflip=rb_smoke/b4`
  (`no b1.launch.log`); `pd:flip=rb_smoke/pd` (`differs from …/flip.args in
  --remesh-flip-min-gain: 1e9 vs absent`); `t2_scratch/b1_badline` (`b1.launch.log:26:
  progress line max|S|='garbled' is not a number`); `t2_scratch/b1_nockpt`
  (`no checkpoint_t*_step*.h5 checkpoints`); `--out t2_scratch/report` once
  it held the report (`refusing to write into non-empty --out`). A two-run
  invocation (`b1`, `pd` noflip) compared one pair and listed the other 15 as
  skipped with their absent members; that scratch output was deleted.
- `rb_report/` was never created.

Decisions (from the prompt):
- T1's four smoke runs hold one variant each, so T2 submitted `b1 noflip`,
  `b4 flip`, `pd flip`, `pt noflip` into `rb_smoke/<tag>_<variant>`; the eight
  inputs are `rb_smoke/{b4,pd,b1_noflip,pt_noflip}` (noflip) and
  `rb_smoke/{b1,pt,b4_flip,pd_flip}` (flip).
- Roll-up observables are computed for both codes the same way: each
  checkpoint's `vertices`, `faces` and `potential` (through `load_any`, which
  maps Beatnik's `.h5` to the `.npz` keys) build a
  `zmodel3d.mesh_solver.MeshPotentialZModelState`, and the staged
  `rollup_observables(state)` reconstructs the sheet vector with the
  reference's `potential_sheet_vector`. Beatnik's stored `sheet_vector` is
  not read.
- Design doc corrections: "The comparison" says the progress lines are parsed
  by `key=value` (the Python line's extra `min(area)=…`), names
  `rollup_observables`' returned keys, and says the series is interpolated
  onto the union of both runs' progress times.

Mine (implementation choices inside Fill in):
- **Parity.** The first line's argument list is split into options (a token
  starting `--` opens one; the following tokens are its values). The appended
  set — `--br-approximation`, `--br-treecode-{theta,order,ncrit}`,
  `--checkpoint-dir`, `--output`, `--t-end`, `--restart-from` — is removed by
  flag together with its one value. The rest, as a flag→values map (a repeated
  flag fails), must equal the first run of the same variant (order `b1 b4 pd
  pt`) and `<stage>/<variant>.args` (`#` lines dropped). `noflip` must carry
  `--remesh-flip-min-gain 1e9`, `flip` must not, and nothing else may differ.
  The first line must also carry the run's tag, `np=1`/`np=4`/`cores=1` by
  tag, and `--br-approximation direct` (`treecode` for `pt`).
- **`dr`.** For each paired checkpoint, rays on m1d3_drift's 36×24 grid are
  cast from the first member's area-weighted centroid against both meshes
  (m1d3_drift's Möller–Trumbore casting, copied and batched over rays to bound
  memory: 2e6 ray×face entries per batch); `dr = r_B − r_A`, max |dr| and rms
  over rays that hit both, with the number of rays missing either reported.
  Copied rather than imported because `scripts/tuolumne` may not go on
  `sys.path` (Conventions). The first member's casts are cached.
- **Shape pairing.** Each checkpoint of the first member within half a
  `--checkpoint-every-time` of the second member's span is paired with the
  second member's nearest-in-time checkpoint (`checkpoint_latest*` excluded
  by the `checkpoint_t*_step*` glob). Rows report `|Δt|`, both `V`, area and
  volume relative differences, centroid rise, `|Δcenter|`, and `B − A` of
  every scalar roll-up observable (`total_circ` relative). The markdown shows
  the rows nearest each multiple of 0.3 and the last; the JSON has every row.
- **R2 window.** A run is cut at the first progress line whose compared values
  are not finite, whose `max|S|` exceeds 10× the value three lines earlier
  while that value is ≥ 0.1 (below it `max|S|` is still in its start-up
  growth from ~6e-4), or whose `dt` is at `--min-dt` (a final line at
  `t_end` excepted); and at a `nonfinite` stop line's `t`. A pair compares
  only times strictly before the earlier cut; the runs table states each cut
  and its reason.
- **Progress lines.** A line whose body starts `step=` must parse; every line
  after the first must carry an epoch prefix. Time must not decrease; a
  repeated `t` keeps the later line.
- **Wall.** Seconds since the first line's `start=` stamp, linearly
  interpolated in `t` between progress lines, at `t = 0.3, 0.6, …, 3.3`,
  3.45 and `t_pd` (the `pd` run's last progress time in that variant), where
  the run reached them; s/step overall is last wall / last step, per interval
  Δwall/Δstep (step interpolated the same way). Speedup rows (`pd/b1 pd/b4
  pt/b1 pt/b4`) at each grid time both reached and at the largest common
  progress time.

Smoke report numbers (`t2_scratch/report/rb_compare.md`): every scalar
difference at the one common progress time (step 1, `t = 0.0015`) is 0
across all 16 pairs — the two codes' step-1 lines agree to the printed digits.
At `t = 0`, every shape difference is ≤ 1.4e-15. At `t = 0.01` (step 7,
`|Δt| = 0`): Beatnik has `V = 1510`, Python `pd` 1420 and `pt` 1420–1421 —
the remeshers already part at the first collapse passes (R4/R5 reading for
T3). `b1–pd` noflip: area_rel 7.0e-7, rise −1.7e-7, roll_up_radius 6.0e-5,
total_circ_rel 6.5e-4, dr max 4.3e-4 / rms 8.6e-5; `pd–pt` noflip: area_rel
−5.8e-7, dr max 2.2e-4; `b1–b4` ≤ 2.2e-16 in every column (bitwise up to
summation order). Wall at step 1 (start-up dominated): b1 7.5 s, b4 10.6–11.0
s, pd 4.6–4.8 s, pt 4.1–4.2 s.

Cost at scale: one raycast against 26,000 faces (13,000 vertices) takes 1.25 s
on the login node; with about 115 checkpoints per run, a full eight-run
comparison casts on the order of 2,500 times, so T3's invocation should be
expected to run tens of minutes, not seconds.

**Affects:** T3 — Do 3's invocation is as T2's Fill in, with `--run
<tag>:<variant>=<dir>` for the eight directories; expect it to take tens of
minutes on the login node, so run it in the background with its output to a
log and wait in short steps. The script reads one `<tag>.launch.log` per
directory, and the job scripts rewrite that file on a restart (`>`), so a
restarted run's wall and progress series start at the restart: T3 Do 2's
summed wall must come from the job logs' summary lines, and the report's
runs table names the restart path. `t_pd` in the report is the `pd` run's
last progress time, up to 0.03 before its last checkpoint.

## T2 review

**Verdict:** Passed
**Reviewed:** `aea2010^..aea2010` (code: `scripts/tuolumne/rb_compare.py`; the
commit's other two files are the design doc and this log). No later commit
touches code.
**Evidence:** implementing session's jobs, output read, and the script re-run
by the reviewer on the login node (read-only analysis of existing output) at
`aea2010`.
- Smoke jobs, all from `rb_stage/jobs/rb_compare_{beatnik,python}.pdebug-15m.flux`,
  job logs `/p/lustre5/stewartj/beatnik/rb_logs/rb_compare_{beatnik,python}.<id>.log`,
  each echoing `staged_at 2026-11-12T21:17:32Z` and md5 `92cced2b…`; queue
  wait about 1 s each: `f3jiy5b75fe7` (`b1` noflip) COMPLETED rc 0, run 28.8 s,
  `b1 rc=0 wall=7.6 end=t_end`; `f3jiy5sLVob5` (`b4` flip) COMPLETED rc 0, run
  31.5 s, `b4 rc=0 wall=11.1 end=t_end`; `f3jiy68vrFVR` (`pd` flip) COMPLETED
  rc 0, run 34.5 s, `pd rc=0 wall=12.7 end=t_end`, `nproc` 1; `f3jiy6R5pRbM`
  (`pt` noflip) COMPLETED rc 0, run 35.8 s, `pt rc=0 wall=11.4 end=t_end`,
  `nproc` 1. Each of `rb_smoke/{b1_noflip,b4_flip,pd_flip,pt_noflip}` holds
  step-0 and step-7 checkpoints, and no launch log contains `interrupted at step=`.
- Passing direction, reviewer's run on the eight smoke directories into
  `/p/lustre5/stewartj/beatnik/rb_smoke/t2_review/report/` (kept): rc 0,
  `16 pairs compared, 0 skipped; 0 non-finite numbers`. `rb_compare.md` has
  every accuracy/floor pair (`b1–pd b4–pd b1–pt b4–pt pd–pt b1–b4`) in both
  variants, eight table rows each (two scalar tables, two shape rows, per
  variant), and 16 `noflip–flip` rows; no `nan` or `inf` anywhere in it; both
  wall-time sections present.
- Failure direction, reviewer's run with `pd:noflip` pointed at
  `rb_smoke/t2_scratch/pd_eps005/` (its launch log differs from
  `rb_smoke/pd`'s only by `--eps 0.05` on the first line): rc 1,
  `rb_compare: FAIL: argument parity: run pd:noflip (…/t2_scratch/pd_eps005/pd.launch.log)
  differs from run b1:noflip (…/b1_noflip/b1.launch.log) in --eps: 0.05 vs 0.04`;
  `t2_review/report_parity` was not created.

Code: the script adds only `tests/regression_tests` and `rb_stage/reference` to
`sys.path` and is run with `-I`; it carries the SPDX header. Parity strips
exactly the appended set the job scripts add, compares each variant's runs with
each other and with `<stage>/<variant>.args`, and allows only
`--remesh-flip-min-gain 1e9` between variants. Progress lines are parsed by key.
The `nonfinite` stop detection matches both codes' stop line
(`stopping at step=… t=…: nonfinite …`, `src/Beatnik_Solver.hpp:889` and the
reference driver's three stop prints), which do not start with `step=` and so
are not taken as progress lines. The `checkpoint_t*_step*` glob excludes
`checkpoint_latest`. The logged implementation choices (parity, `dr`, shape
pairing, R2 window, wall) are inside Fill in. `review_checks.py` found no
candidates. Removes is nothing; no prompt file remains.

**Affects:** none — T3 may start once T3j is done; its Do 3 notes are in `## T2`'s
**Affects:**.

## T3j

**Commits:** the docs commit carrying this section (design doc and log only;
nothing in the tree changed).

**Jobs:** all submitted 2026-11-12 14:03–14:04 through the loop's wrapper from
the repository root, with stage `S=/p/lustre5/stewartj/beatnik/rb_stage`, copies
in `S/jobs/`, job logs
`/p/lustre5/stewartj/beatnik/rb_logs/rb_compare_{beatnik,python}.<id>.log`,
launch logs `<out>/<tag>.launch.log`. All are pending: read by `T3`.
- `f3jj5zTNiVDZ` `pd` noflip — `rb_compare_python.pbatch-300m.flux -- S/noflip.args direct /p/lustre5/stewartj/beatnik/rb_python/noflip/direct 3.45 pd`; job log `rb_logs/rb_compare_python.f3jj5zTNiVDZ.log`; pending: read by `T3`.
- `f3jj5zi3hNyV` `pd` flip — `rb_compare_python.pbatch-300m.flux -- S/flip.args direct /p/lustre5/stewartj/beatnik/rb_python/flip/direct 3.45 pd`; job log `rb_logs/rb_compare_python.f3jj5zi3hNyV.log`; pending: read by `T3`.
- `f3jj62JXYaZ5` `pt` noflip — `rb_compare_python.pbatch-240m.flux -- S/noflip.args treecode /p/lustre5/stewartj/beatnik/rb_python/noflip/treecode 3.45 pt`; job log `rb_logs/rb_compare_python.f3jj62JXYaZ5.log`; pending: read by `T3`.
- `f3jj62YjqhEo` `pt` flip — `rb_compare_python.pbatch-240m.flux -- S/flip.args treecode /p/lustre5/stewartj/beatnik/rb_python/flip/treecode 3.45 pt`; job log `rb_logs/rb_compare_python.f3jj62YjqhEo.log`; pending: read by `T3`.
- `f3jj64Cyd5F5` `b1` noflip — `rb_compare_beatnik.pdebug-60m.flux -- S/noflip.args 1 /p/lustre5/stewartj/beatnik/rb1/noflip 3.45 b1`; job log `rb_logs/rb_compare_beatnik.f3jj64Cyd5F5.log`; pending: read by `T3`.
- `f3jj64TLp7cs` `b1` flip — `rb_compare_beatnik.pdebug-60m.flux -- S/flip.args 1 /p/lustre5/stewartj/beatnik/rb1/flip 3.45 b1`; job log `rb_logs/rb_compare_beatnik.f3jj64TLp7cs.log`; pending: read by `T3`.
- `f3jj64iVxmjM` `b4` noflip — `rb_compare_beatnik.pdebug-60m.flux -- S/noflip.args 4 /p/lustre5/stewartj/beatnik/rb4/noflip 3.45 b4`; job log `rb_logs/rb_compare_beatnik.f3jj64iVxmjM.log`; pending: read by `T3`.
- `f3jj64zQ751q` `b4` flip — `rb_compare_beatnik.pdebug-60m.flux -- S/flip.args 4 /p/lustre5/stewartj/beatnik/rb4/flip 3.45 b4`; job log `rb_logs/rb_compare_beatnik.f3jj64zQ751q.log`; pending: read by `T3`.

Precheck (before any submission):
```
$ md5sum rb_stage/bin/adaptive_mesh_bubble <prod install>/bin/adaptive_mesh_bubble
92cced2b6b146d2827b3a296ae14e96a  /p/lustre5/stewartj/beatnik/rb_stage/bin/adaptive_mesh_bubble
92cced2b6b146d2827b3a296ae14e96a  /usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt/bin/adaptive_mesh_bubble
$ grep md5 rb_stage/COMMIT
bin/adaptive_mesh_bubble md5 92cced2b6b146d2827b3a296ae14e96a
$ git -C ~/spack_envs/tuolumne_beatnik_production/beatnik log -1 --oneline
4284671 docs(tasks): T0 partial — code committed, installs blocked by the loop guard
$ git rev-parse --short HEAD          # dev checkout
83229e3
$ git diff --stat 4284671..HEAD -- src examples
(empty)
$ flux jobs
       JOBID USER     NAME       ST NTASKS NNODES     TIME INFO
```
Both md5s equal `COMMIT`'s line, the production checkout is at `4284671`, no
production install is pending, and no job of mine was active. No `spack install`.

Job copies (`rb_stage/jobs/`), each `diff`ed against the committed script:
```
$ diff scripts/tuolumne/rb_compare_beatnik.flux rb_stage/jobs/rb_compare_beatnik.pdebug-60m.flux
(no output, rc=0)
$ diff scripts/tuolumne/rb_compare_python.flux rb_stage/jobs/rb_compare_python.pbatch-300m.flux
(no output, rc=0)
$ diff scripts/tuolumne/rb_compare_python.flux rb_stage/jobs/rb_compare_python.pbatch-240m.flux
5c5
< # flux: -t 300m
---
> # flux: -t 240m
```
The `pdebug-15m` copies are untouched.

Confirmation, `flux jobs --no-header -o "{id} {queue} {status_abbrev} {duration!F} {name}"`
right after submission:
```
f3jj5zTNiVDZ pbatch S 5h rb_compare_python
f3jj5zi3hNyV pbatch S 5h rb_compare_python
f3jj62JXYaZ5 pbatch S 4h rb_compare_python
f3jj62YjqhEo pbatch S 4h rb_compare_python
f3jj64Cyd5F5 pdebug S 1h rb_compare_beatnik
f3jj64TLp7cs pdebug S 1h rb_compare_beatnik
f3jj64iVxmjM pdebug S 1h rb_compare_beatnik
f3jj64zQ751q pdebug S 1h rb_compare_beatnik
```
Every submission returned rc 0 from the wrapper on the first try; none was
cancelled or resubmitted.

Decisions (from the prompt):
- The three copies above were created for this task; the committed scripts and
  `.args` files, `rb_stage/bin/`, `rb_stage/reference/` and `COMMIT` are unchanged.
- Arguments file `rb_stage/<variant>.args`; the four pbatch Python jobs were
  submitted first, then the four Beatnik jobs.
- `rb_compare_python.flux:140` runs `mkdir -p "${OUT}"` as
  `rb_compare_beatnik.flux:122` does, so no output directory was pre-created;
  `rb1/`, `rb4/` and `rb_python/` did not exist at submission.

Wait estimate: 310 min. Run time is set by `pd` (to its cap, about 290 min, in
a 300 min limit). Queue wait: from `flux jobs -a -q pbatch --since=-3d`, my
pbatch jobs that were not dependency-held (checked in each eventlog for
`dependency-add`) started 9 min (`f3jVdhyQ8zwy`, 4 h), 23 s (`f3jBPQzmiXhq`) and
1 s (`f3jGfa2qqqNX`) after submission, and the dependency-held ones started
within about 1 min of release. Taking 10 min of queue wait gives 10 + 300 = 310.

**Affects:** `T3` — audits the eight IDs and output directories in **Jobs:**
above (`rb1/{noflip,flip}`, `rb4/{noflip,flip}`,
`rb_python/{noflip,flip}/{direct,treecode}`). The four pbatch jobs request one
exclusive node each, so they may start at different times; wall comparisons use
each launch log's own epoch stamps, which this does not affect. Nothing found
that changes T3's plan.

## T3j review

**Verdict:** Passed
**Reviewed:** `85c3c35^..85c3c35` (design doc and this log only; T3j changes
nothing in the tree). The job scripts the eight jobs run were last changed by
`2bd43f8`, and nothing after it touches `scripts/tuolumne/rb_compare_*.flux`
or `scripts/tuolumne/rb_compare/`.
**Evidence:** submit task, verified without a verification job (review-task
§4). `flux jobs` knows all eight IDs on `## T3j`'s **Jobs:** line, each pending
(`SCHED`) at review, runtime 0 s, with the queues and limits the task names:
`f3jj5zTNiVDZ`, `f3jj5zi3hNyV` (`pd`) pbatch 5h; `f3jj62JXYaZ5`,
`f3jj62YjqhEo` (`pt`) pbatch 4h; `f3jj64Cyd5F5`, `f3jj64TLp7cs` (`b1`) and
`f3jj64iVxmjM`, `f3jj64zQ751q` (`b4`) pdebug 1h. Stage provenance, re-checked:
`rb_stage/bin/adaptive_mesh_bubble`, the production install `inrvs7n`'s binary
and `rb_stage/COMMIT` all carry md5 `92cced2b6b146d2827b3a296ae14e96a`; the
production checkout is still at `4284671`; `COMMIT` records the dev head
`fc33e8c` (after `2bd43f8` and T0's `bfb802e`) and the reference head
`ec7d7bf` with its one-line `--source-quadrature` diff. `rb_stage/{noflip,flip}.args`
`diff` identical to `scripts/tuolumne/rb_compare/`. `rb_compare_beatnik.pdebug-60m.flux`
and `rb_compare_python.pbatch-300m.flux` `diff` identical to the committed
scripts; `rb_compare_python.pbatch-240m.flux` differs only in `# flux: -t`.
Each copy declares `--nodes=1`, `--exclusive`, `-q`, `-t`, `--bank=unm` and the
`rb_logs/` output. The scripts read only from the stage (the Conventions grep
for `beatnik_exe|research-bridges|rev-parse` prints nothing) and echo
`COMMIT` (`rb_compare_beatnik.flux:130-131`, `rb_compare_python.flux:150-151`).
No build was part of T3j. Whether the jobs succeed is T3's question.

No findings. Removes is nothing; no prompt file remains under `tasks/`.

**Affects:** none — T3 may start once the eight jobs end (it also depends on
T2, which passed).

## T3

**Commits:** the docs commit carrying this section (design doc and log only;
nothing in the tree changed).

**Jobs:** the eight T3j jobs, read here; no job was submitted by T3. Job logs
`/p/lustre5/stewartj/beatnik/rb_logs/rb_compare_{beatnik,python}.<id>.log`,
launch logs `<out>/<tag>.launch.log`; all kept.
- `f3jj64Cyd5F5` `b1` noflip → `rb1/noflip`: COMPLETED rc 0; `b1 rc=0 wall=55.9 end=t_end`.
- `f3jj64TLp7cs` `b1` flip → `rb1/flip`: COMPLETED rc 0; `b1 rc=0 wall=58.0 end=t_end`.
- `f3jj64iVxmjM` `b4` noflip → `rb4/noflip`: COMPLETED rc 0; `b4 rc=0 wall=64.3 end=t_end`.
- `f3jj64zQ751q` `b4` flip → `rb4/flip`: COMPLETED rc 0; `b4 rc=0 wall=61.2 end=t_end`.
- `f3jj5zTNiVDZ` `pd` noflip → `rb_python/noflip/direct`: COMPLETED rc 0; `pd rc=0 wall=2645.7 end=t_end`.
- `f3jj5zi3hNyV` `pd` flip → `rb_python/flip/direct`: FAILED rc 1; `pd rc=0 wall=2341.1 end=solver_stop`.
- `f3jj62JXYaZ5` `pt` noflip → `rb_python/noflip/treecode`: COMPLETED rc 0; `pt rc=0 wall=2292.0 end=t_end`.
- `f3jj62YjqhEo` `pt` flip → `rb_python/flip/treecode`: FAILED rc 1; `pt rc=0 wall=1897.2 end=solver_stop`.
- Comparison run's log: `/p/lustre5/stewartj/beatnik/rb_smoke/t3/rb_report.run.log`
  (see Decisions); report `/p/lustre5/stewartj/beatnik/rb_report/rb_compare.{md,json}`.

The four `pdebug` jobs started 5–9 min after submission and ran 1.27–1.41
min; the four `pbatch` jobs all started at 15:58:11, 1 h 54 min after
submission, and ran 32.0–44.5 min.

### Audit (Do 1)

Every job log echoes `rb_stage/COMMIT` with `staged_at 2026-11-12T21:17:32Z`,
`beatnik_dev_head fc33e8c…` and `bin/adaptive_mesh_bubble md5
92cced2b6b146d2827b3a296ae14e96a`, equal to the file itself. The Python logs
show `nproc (flux run -N 1 -n 1) = 1`. Each launch log's first line is
epoch-stamped with the full argument list, no launch log contains
`interrupted at step=`, and each launch log's last progress line and
`rss_kb=` line match the job log. The Beatnik launch logs carry two (four for
`b4`) `libz.so.1: no version information available` lines at start-up, as
T1's `rb_smoke/b1` does; the runs are unaffected. Each Beatnik directory holds
232 checkpoint files (116 times); `pd`/`pt` noflip 116, `pd` flip 102, `pt`
flip 105.

| run | job | rc | wall (s) | end | last step | last `t` | `V` | `F` | `max\|S\|` | peak `rss_kb` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1 noflip | `f3jj64Cyd5F5` | 0 | 55.9 | t_end | 2298 | 3.4470 | 2660 | 5316 | 0.919 | 883,908 |
| b4 noflip | `f3jj64iVxmjM` | 0 | 64.3 | t_end | 2298 | 3.4470 | 2658 | 5312 | 0.919 | 1,072,332 (max of 4 ranks) |
| pd noflip | `f3jj5zTNiVDZ` | 0 | 2645.7 | t_end | 2298 | 3.4470 | 2544 | 5084 | 0.794 | 192,924 |
| pt noflip | `f3jj62JXYaZ5` | 0 | 2292.0 | t_end | 2298 | 3.4470 | 2554 | 5104 | 0.789 | 177,392 |
| b1 flip | `f3jj64TLp7cs` | 0 | 58.0 | t_end | 2298 | 3.4470 | 2651 | 5298 | 0.784 | 885,468 |
| b4 flip | `f3jj64zQ751q` | 0 | 61.2 | t_end | 2298 | 3.4470 | 2615 | 5226 | 1.725 | 1,072,568 (max of 4 ranks) |
| pd flip | `f3jj5zi3hNyV` | 0 (job 1) | 2341.1 | solver_stop | 2137 | 2.9973 | 1946 | 3890 | 8.844 | 197,824 |
| pt flip | `f3jj62YjqhEo` | 0 (job 1) | 1897.2 | solver_stop | 2058 | 3.0870 | 1879 | 3754 | 0.741 | 153,672 |

`rc` is the summary line's (the launch's); the job's own exit status is in
**Jobs:**. Every run's peak `V` is on its last progress line.

Runs whose `end` is not `t_end`:
- **`pd` flip** (`f3jj5zi3hNyV`): `stopping at step=2205 t=3.0163: nonfinite
  mesh-RHS state`, then `saved final finite checkpoint
  …/checkpoint_t00003p016280_step0002204.npz`. `max|S|` goes 0.686 (`t =
  2.937`) → 96.5 at `t = 2.967` with `dt` 4.79e-5, `V` 1796 → 1930,
  `minEdge` 0.0112 → 7.8e-4; then 8.84 at `t = 2.9973` (`dt` 4.12e-4), the last
  progress line. numpy overflow `RuntimeWarning`s precede the stop line.
- **`pt` flip** (`f3jj62YjqhEo`): `stopping at step=2078 t=3.0987: nonfinite
  mesh-RHS state`, then `saved final finite checkpoint
  …/checkpoint_t00003p098678_step0002077.npz`. Its last progress line
  (`t = 3.087`, `max|S|` 0.741, `dt` 1.5e-3) shows no spike; the overflow
  warnings start in `treecode.py:67` (`w ** 3.5`).

The job's exit 1 for both is `rb_compare_python.flux:77-78`'s status for
`end=solver_stop`; the driver itself exited 0 (`rc=0`).

### Comparison (Do 3)

`/usr/tce/bin/python3 -I scripts/tuolumne/rb_compare.py --stage
/p/lustre5/stewartj/beatnik/rb_stage` with the eight `--run
<tag>:<variant>=<dir>` above and `--out /p/lustre5/stewartj/beatnik/rb_report`
(absent at start), from the repository root on the login node, script
unchanged at `aea2010` (`git diff --quiet aea2010 -- scripts/tuolumne/rb_compare.py`).
Started about 08:59:33, report stamped 09:09:27 (about 10 min); final line
`rb_compare: 16 pairs compared, 0 skipped; 0 non-finite numbers; wrote
/p/lustre5/stewartj/beatnik/rb_report/rb_compare.{json,md}`. No `nan`/`inf` in
`rb_compare.md`.

**R2 cuts** (the report's runs table): `pd` flip at **2.9670** (`max|S| 96.5 >
10 x 0.685 3 lines earlier`); `pt` flip at **3.0987** (`nonfinite stop:
stopping at step=2078 t=3.0987: nonfinite mesh-RHS state`). No other run is
cut. So flip pairs with `pd` compare `t` ≤ 2.937 (98 progress times, 99
checkpoint pairs), flip pairs with `pt` but not `pd` to 3.087 (103, 104), and
every noflip pair and flip `b1–b4` to 3.447 (115, 116). `b4` flip's final
`max|S|` 1.725 is 2.4× the value three lines earlier, under the 10× rule, so
it is not cut.

**`t_pd`:** noflip **3.4470**, flip **2.9973** (each `pd` run's last progress
time). Flip's `t_pd` lies past its R2 cut; the wall there includes the
post-spike small-`dt` steps.

Accuracy, noflip, scalars, max |B − A| over `[0.0015, 3.447]`:

| pair | centroid_z | zmax | max\|S\| | V | minQ | minEdge |
| --- | --- | --- | --- | --- | --- | --- |
| b1–pd | 2.182e-03 | 2.890e-03 | 1.246e-01 | 291 | 3.303e-01 | 1.044e-02 |
| b4–pd | 2.185e-03 | 2.890e-03 | 1.246e-01 | 290 | 3.303e-01 | 1.044e-02 |
| b1–pt | 2.914e-03 | 2.390e-03 | 2.058e-01 | 446 | 3.713e-01 | 1.309e-02 |
| b4–pt | 2.917e-03 | 2.390e-03 | 2.058e-01 | 445 | 3.713e-01 | 1.309e-02 |
| pd–pt | 1.460e-03 | 2.540e-03 | 1.950e-01 | 155 | 3.100e-01 | 1.161e-02 |
| b1–b4 | 3.000e-06 | 0 | 1.300e-05 | 2 | 3.500e-02 | 0 |

Accuracy, flip, scalars (`b1/b4–pd`, `pd–pt` to 2.937; `b1/b4–pt` to 3.087;
`b1–b4` to 3.447):

| pair | centroid_z | zmax | max\|S\| | V | minQ | minEdge |
| --- | --- | --- | --- | --- | --- | --- |
| b1–pd | 4.019e-03 | 3.190e-03 | 1.405e-01 | 67 | 2.030e-01 | 3.700e-03 |
| b4–pd | 4.019e-03 | 3.190e-03 | 1.405e-01 | 67 | 2.030e-01 | 3.700e-03 |
| b1–pt | 3.290e-03 | 3.016e-03 | 1.453e-01 | 67 | 1.930e-01 | 8.170e-03 |
| b4–pt | 3.288e-03 | 3.016e-03 | 1.453e-01 | 74 | 1.930e-01 | 8.170e-03 |
| pd–pt | 1.232e-03 | 1.841e-03 | 5.199e-02 | 29 | 1.670e-01 | 3.400e-03 |
| b1–b4 | 3.000e-05 | 3.000e-05 | 9.414e-01 | 125 | 4.660e-01 | 1.220e-03 |

`volRel` differs by at most 4.6e-11 in every pair, `dt` by 0.

Shape, from the JSON (every checkpoint pair); `area_rel` and `rise` at
`t ≈ 1.2, 2.1, 3.0` and the last pair, and the max |·| over the window:

| variant pair | area_rel 1.2 / 2.1 / 3.0 / last | max \|area_rel\| | max \|rise\| | dr max / rms at last |
| --- | --- | --- | --- | --- |
| noflip b1–pd | 3.1e-4 / −2.7e-3 / −9.2e-3 / −1.71e-2 (3.45) | 1.71e-2 | 2.19e-3 | 4.44e-2 / 1.26e-2 |
| noflip b1–pt | 3.5e-5 / −2.8e-3 / −1.17e-2 / −2.41e-2 (3.45) | 2.41e-2 | 2.92e-3 | 4.03e-2 / 8.9e-3 |
| noflip pd–pt | −2.7e-4 / −1.3e-4 / −2.5e-3 / −7.2e-3 (3.45) | 7.19e-3 | 1.46e-3 | 4.09e-2 / 1.11e-2 |
| noflip b1–b4 | ≤ 2e-15 to 3.0 / 1.16e-5 (3.45) | 1.16e-5 | 3.0e-6 | 1.48e-4 / 1.6e-5 |
| flip b1–pd | 8.3e-4 / 4.9e-5 / — / 1.7e-4 (2.94) | 1.82e-3 | 4.04e-3 | 2.39e-2 / 5.9e-3 |
| flip b1–pt | 9.4e-4 / 2.6e-3 / 6.2e-4 / 7.1e-4 (3.09) | 3.35e-3 | 3.30e-3 | 3.33e-2 / 7.5e-3 |
| flip pd–pt | 1.1e-4 / 2.6e-3 / — / 3.1e-4 (2.94) | 2.66e-3 | 1.24e-3 | 1.94e-2 / 5.7e-3 |
| flip b1–b4 | ≤ 2e-15 to 3.0 / 6.7e-4 (3.45) | 6.81e-4 | 3.17e-5 | 1.91e-3 / 2.4e-4 |

`b4` rows equal `b1` rows to the digits shown wherever `b1–b4` is bitwise.
`volume_rel` is ≤ 1e-11 throughout. From `t = 2.1` on, 206–240 of the 864
rays miss one mesh (the rolled-up sheet is no longer star-shaped about the
centroid), so `dr` covers the rest. Every cross-mesh pair, the `pd–pt` floor
and the four `noflip–flip` pairs included, has a single `dr max` outlier of
0.10–0.14 at the checkpoint near `t = 1.741` (`1.711` for `pt` noflip–flip)
with neighbours at 0.01–0.02; `b1–b4` does not. A ray grazing the sheet there
explains it; it is not a gap between codes.

Wall (report sections "Wall time"; one MI300A GPU per Beatnik rank against one
CPU core of the same node type for Python):

| variant | at `t` | `pt/b1` | `pt/b4` | `pd/b1` | `pd/b4` |
| --- | --- | --- | --- | --- | --- |
| noflip | 3.4470 (largest common; = `t_pd`) | **40.9** | **35.6** | **47.2** | 41.1 |
| flip | 3.0870 (largest `pt`–Beatnik common) | **45.9** | **39.0** | — | — |
| flip | 2.9973 (`t_pd`) | 46.6 | 39.4 | **58.2** | 49.1 |

Walls at the largest common `t` (since the launch-log start stamp): noflip
`b1` 55.9 s, `b4` 64.2, `pd` 2637.7, `pt` 2285.8; flip `b1` 40.7 at 3.087 and
38.2 at 2.997, `b4` 47.8 and 45.3, `pd` 2225.2 at 2.997, `pt` 1866.0 at 3.087.
Overall s/step: `b1` 0.024–0.025, `b4` 0.027–0.028, `pd` 1.15 (noflip) and 1.04
(flip), `pt` 0.99 and 0.91. The speedup rises from 10–18 at `t = 0.3` (Beatnik
start-up: `b1` noflip's step-1 line comes 7.9 s after its start stamp, of
11.7 s at `t = 0.3`) to its plateau by about `t = 2.1`; `b4` is
slower than `b1` at this size (`V` ≤ 2,660).

### R4/R5 reading

`V` difference (B − A) at the checkpoints nearest `t = 0.03, 0.06, 0.15, 0.3,
0.6, …, 3.0, 3.15, 3.3, 3.45`:
```
noflip b1–pd   -109 -105 -110 -102 -99 -96 -101 -84 -84 -66 -78 -8 -16 -216 -217 -115
noflip pd–pt     -4   -6   -8   -6  -4  -9   -5 -16 -13 -18   5 -26 -7  -22  -56   31
noflip b1–b4      0 … 0 (to 3.0)                                       -1   -1   -2
b1 noflip–flip  -34  -34  -50  -47 -48 -51  -66 -64 -77 -83 -85 -77 -17 -205 -233    2
flip b1–pd      -67  -66  -61  -58 -56 -54  -52 -37 -35 -22 -10   3   (cut)
flip pd–pt        0    0    1    1   3   1   10  -6   8  26   8  23   (cut)
flip b1–b4        0 … 0 (to 3.0)                                        8  101  -30
```
- **R4.** Beatnik and Python `V` part at the first checkpoint after `t = 0`
  (`t = 0.0315`; T2's smoke already showed it by step 7, Beatnik 1510 against
  Python 1420) by about 110 vertices in noflip and 67 in flip — abruptly, at
  the first remesh passes, and by more than both the `b1–b4` (0) and
  `noflip–flip` (34 at that time) differences. The offset then drifts down to
  under 20 near `t = 2.7–3.0` and opens again to about 216 at `t = 3.15–3.3`,
  where Beatnik's own `noflip–flip` difference jumps by the same amount
  (−205, −233): that late burst is Beatnik's remesher adding about 200 vertices
  between `t = 3.1` and 3.3. The early parting happens while `V` is
  falling from 1514 in Python (collapses), not rising, so it is a collapse
  selection difference rather than the split cap binding — but neither code
  reports per-pass counts, so this is not proven. Recorded; an instrumentation
  task is proposed under **Affects:**.
- **R5.** No defect signature. Before the first remesh the codes agree: the
  step-1 progress lines (`t = 0.0015`, the one progress time before the first
  checkpoint) of `b1`, `b4`, `pd` and `pt` read identically
  (`V=1514 F=3024 centroid_z=+2.50000e-01 zmax=+5.00000e-01 volRel=+1.39e-13`) and the `t = 0` shapes agree to 4e-16; by the
  first checkpoint `V` already differs, so no window exists where the gap could
  exceed the floors on a shared mesh. `V` and `F` never agree after that (the
  near-equal counts at `t ≈ 2.7` are a crossing of two different meshes). The
  noflip gap stays well under the M1-D3 mesh-realisation gap (area 1.06e-2,
  rise 2.5e-3 at `t = 1.24`) through `t = 1.2` (area 3.1e-4, rise 5.8e-4) and
  reaches that order only at the end (`b1–pd` area 1.7e-2, rise 2.2e-3 at
  3.45). It exceeds the `b1–b4` floor (bitwise to `t = 3.1`) everywhere after
  the first remesh, and the `pd–pt` floor by about 2–3× in area late in the
  run (1.7e-2 against 7.2e-3 at 3.45) and 1.5× in rise (2.2e-3 against
  1.5e-3). In flip the area gap (≤ 3.4e-3) is close to `pd–pt` (2.7e-3) and the
  rise gap (4.0e-3 `b1–pd`, 3.3e-3 `b1–pt`) is about 3× `pd–pt`'s 1.2e-3 and
  1.6× M1-D3's rise. Beatnik's area is the larger late in noflip (`area_rel`
  < 0 for `b1–pd`), in step with its 100–200 more vertices.
- **Floors.** `b1–b4` is bitwise (≤ 1e-14) until the meshes first differ — at
  the `t = 3.15` checkpoint in noflip (one vertex), at `t = 3.09` in flip (8
  vertices by 3.15). In flip it
  then grows to 101 vertices at 3.3 and `max|S|` 0.94 at 3.447 (`b4` flip ends
  at `max|S|` 1.725, `minQ` 0.184, against `b1` flip's 0.784 and 0.65): the
  flip decisions amplify reduction-order differences. Measured flip `b1–b4`
  floor over `[0, 3.447]`: area 6.8e-4, rise 3.2e-5, `dr` 1.9e-3, `max|S|` 0.94,
  `V` 125. The `pd–pt` floor is in the tables above.

### Measured against the design's estimates

Approach, "The Python direct run is time-boxed", and R1 estimate `pd` at about
18 s/step at 6,500 vertices and 10–25 h to `t = 3.45`, so `pd` was time-boxed
to a 5-hour job and expected to stop early. Measured: peak `V` 2,544 (`pd`
noflip) and 1,946 (`pd` flip), 2,554 and 1,879 for `pt`, 2,615–2,660 for
Beatnik, never near 6,500; `pd` noflip reached `t = 3.45` in 2,646 s (1.15
s/step), `pt` noflip in 2,292 s (0.99 s/step). Beatnik took 56–64 s per run,
against "Beatnik runs fit pdebug"'s 3–15 min. R1 did not fire and no run hit
its cap. This measurement overtakes the estimate; the design text is left to
the sweep (**Affects:**).

### Decisions

From the prompt:
- The exit 1 of `f3jj5zi3hNyV` (`pd` flip) and `f3jj62YjqhEo` (`pt` flip) is
  the `solver_stop` path working as designed. They are reported as
  `end=solver_stop` with their last finite `t` (above) and are not rerun.
- No parameter, tolerance or script change responds to the flip `solver_stop`s
  or to `b4` flip's `max|S|`; R2's earliest cut is applied and stated. Any
  defect becomes its own task, proposed under **Affects:**.
- `rb_compare.py` ran once on all eight directories, unchanged at `aea2010`.
- No run ended on `cap`, so Do 2's restart was not needed and no job was
  submitted.

Mine:
- The comparison run's log is `/p/lustre5/stewartj/beatnik/rb_smoke/t3/rb_report.run.log`,
  not the prompt's `/p/lustre5/stewartj/beatnik/rb_report.run.log`: the loop's
  guard refuses writes to `/p/lustre5/stewartj/beatnik/` itself, and
  `rb_smoke/` is writable, on the parallel filesystem, and outside `rb_report/`,
  so `--out` was empty at start. The log's first line is the TCE `python3`
  wrapper's harmless `/proc/1/cmdline: No such file or directory`.
- Design doc: Current state rewritten in the present tense (the eight runs and
  their two `solver_stop`s, `rb_report/`); T3 marked DONE with its **Met.**
  paragraph. Approach and R1 left as they are (prompt).

**Affects:**
- `sweep` — reconcile Approach "The Python direct run is time-boxed", "Beatnik
  runs fit pdebug" and R1 with the measured walls and peak `V` above (`pd`
  reaches `t = 3.45` in 44 min at peak `V` 2,544; Beatnik 1 min).
- Proposed task (user's call, not started): **remesh-pass instrumentation** —
  per-pass split and collapse counts, and whether `--remesh-max-splits` /
  `--remesh-max-collapses` bound, printed by both codes, to tell whether the
  70–110-vertex `V` offset that opens at the first remesh passes (R4) is a
  selection difference or a cap. It would also settle Current state's
  "Neither code reports whether `--remesh-max-splits` bound in a pass".
- Proposed task (user's call, not started): the flip variant's late
  instability — `pd` and `pt` flip stop on `nonfinite mesh-RHS state` at
  `t = 3.02–3.10`, and `b4` flip's `max|S|` reaches 1.73 at 3.447 while
  `b1` flip's is 0.78 — falls inside R2's "do not tune within this design";
  investigating it is a separate design.

## T3 review

**Verdict:** Passed
**Reviewed:** `cd3fc8c^..cd3fc8c` (design doc and this log only; T3 changes
nothing in the tree). `rb_compare.py` is unchanged since T2's `aea2010`
(`git diff --quiet aea2010 -- scripts/tuolumne/rb_compare.py`).
**Evidence:** no verification job; T3's criterion is a report file plus log
content, checked directly on the login node by reading. The eight T3j jobs,
from `flux jobs`: `f3jj64Cyd5F5`, `f3jj64TLp7cs`, `f3jj64iVxmjM`,
`f3jj64zQ751q` (pdebug) COMPLETED rc 0, queue wait 5.5–9 min, run 1.27–1.41
min; `f3jj5zTNiVDZ`, `f3jj62JXYaZ5` (pbatch) COMPLETED rc 0 and
`f3jj5zi3hNyV`, `f3jj62YjqhEo` (pbatch) FAILED rc 1, all started 15:58:11
(queue wait 1 h 54 min), run 32.0–44.5 min. Each job log in
`/p/lustre5/stewartj/beatnik/rb_logs/` echoes `staged_at
2026-11-12T21:17:32Z` and md5 `92cced2b…`, and its summary line equals the
`## T3` job table (`rc`, `wall`, `end`). Both flip Python launch logs carry the
`stopping at … nonfinite mesh-RHS state` line at `t = 3.0163` / `3.0987` and
`saved final finite checkpoint`; no launch log contains `interrupted at step=`.
`rb_report/rb_compare.md` has the runs table (with both R2 cuts), the six
pairs `b1–pd b4–pd b1–pt b4–pt pd–pt b1–b4` in each variant, the
`noflip–flip` section, both wall sections, and no `nan`/`inf`; the run log
`rb_smoke/t3/rb_report.run.log` ends `16 pairs compared, 0 skipped; 0
non-finite numbers`. Every speedup the **Met.** paragraph states is the
report's "largest common" row: noflip `pt/b1` 40.9, `pt/b4` 35.6, `pd/b1` 47.2
at 3.4470; flip `pt/b1` 45.9 at 3.0870 and `pd/b1` 58.2 at 2.9973; the scalar
tables in `## T3` match the report's. Both directions: the two non-`t_end`
runs are named with stop reason and last `t`, and the six others end
`t_end`.

No findings. Removes is nothing; no prompt file remains under `tasks/`. The
log's two proposed tasks and the sweep reconciliation of Approach/R1 are
recorded under `## T3` **Affects:** and are the user's and the sweep's, not
findings against T3.

**Affects:** none — every task is DONE; the next step is the sweep.

## Sweep

**Verdict:** Passed
**Reviewed:** `2bd43f8^..94a4bac` — the code commits are `2bd43f8` (T1: job
scripts and arguments files), `bfb802e` (T0: `src/Beatnik_MeshInterface.hpp`,
`src/Beatnik_InitialCondition.hpp`, `scripts/tuolumne/rb_compare-latlon-dev.flux`)
and `aea2010` (T2: `scripts/tuolumne/rb_compare.py`); every other commit touches
only `tasks/`.
**Evidence:** the design adds no test and changes no tier (Out of scope); the
feature's test evidence is the regression gate, verified from T0's run.
`f3jich5qGamD` (`scripts/tuolumne/run_regression_minset.flux`, log
`beatnik_regression_minset.f3jich5qGamD.log`): COMPLETED rc 0, queue wait 0 s,
run 7.8 min, at HEAD `4284671` on the dev view built from it; 210 `[PASS]`
lines (5 members × 42, SERIAL and HIP, ranks 1–6) and `[gate] PASS
(label=regression)`. Provenance holds for the whole feature:
`git diff --stat 4284671..HEAD -- src examples tests CMakeLists.txt cmake` is
empty, so every later commit touches only `scripts/tuolumne/` and `tasks/`.
The failure direction is the gate's own deliberate comparator mismatch in
`InitialConditions` (logged in `## T0`). The measurement's own evidence — the
eight runs and `rb_report/` — was verified in `## T3 review`.

Mechanical pass (`review_checks.py` over the range): the only candidates were
S4 hits for `BEATNIK_NOT_IMPLEMENTED` and `generateLatLonSphere`, both names
that are meant to remain (the macro serves other stubs; the function is now
implemented). Dismissed. `grep -L SPDX-License-Identifier` over the new
scripts and `.args` prints nothing; the staged-only grep
(`beatnik_exe|research-bridges|rev-parse` over `rb_compare_*.flux`) prints
nothing. No `SurfaceMesh`/`generateLatLonSphere` `BEATNIK_NOT_IMPLEMENTED`
remains (T0 Removes). No prompt file `tasks/rising_bubble_python_beatnik_*.md`
remains.

Cross-task staleness: everything the feature added is used —
`rb_compare_{beatnik,python}.flux` and the two `.args` by T1–T3j's jobs,
`rb_compare.py` by T2/T3, `generateLatLonSphere` by
`src/Beatnik_InitialCondition.hpp:119`. Conventions are applied the same way
across T1, T2 and T3j (resolver first, stage-only reads, appended-argument set
matching `rb_compare.py`'s parity strip). The only `src/` change is T0's, a
Deliberate deviation.

Design doc: Current state describes the eight runs and the report as they
are. Per `## T3` **Affects:**, Approach "The Python direct run is time-boxed"
and "Beatnik runs fit pdebug" now state the measured peak `V`, s/step and
walls beside the estimates, and R1 and R3 state that they did not occur.
R2 (fired in flip, cut stated) and R4 (unproven, instrumentation proposed)
stay as written; R5–R8 were read in T3. Status set to COMPLETE.

1. [nit] `scripts/tuolumne/rb_compare-latlon-dev.flux` — T0's one-off dev
   check, required by T0's Do, has no further use. Project practice keeps
   such scripts (e.g. `run_v0_smoke.flux`); accepted, the user may delete it.
2. [follow-up] The two tasks proposed under `## T3` **Affects:**
   (remesh-pass instrumentation; the flip variant's late instability) are the
   user's to open as separate designs.
3. [follow-up] `src/Beatnik_InitialCondition.hpp:80` and
   `tests/regression_tests/Beatnik_Test_DirectSolve10Steps.cpp:320` cite
   "T5a" for other stubs (pre-existing, `## T0 review`).

**Affects:** none — the design is COMPLETE.
