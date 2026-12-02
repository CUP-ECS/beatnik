# Large roll-up benchmark — progress log

Session record for steve-large-rollup. Companion to `steve-large-rollup.md`,
which holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `steve-large-rollup.md` can
cite it by ID. No dates: the order of the sections is the chronology. If a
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

## T1

**Commits:** `8d9fed6` (tool, CMake, README, `sl_refine.flux`); the commit that
adds this entry (design doc **DONE**, this log).

**Jobs:** all pdebug, 1 node, from the dev stage
`/p/lustre5/stewartj/beatnik/rb/t1_check/stage/`; input
`rb1/noflip/checkpoint_t00003p001500_step0002001.h5` (md5
`c10518ec1df811e3aa230239517f75ee`).

| Job | Script | Args (after the stage) | Job log | Launch log | Direction |
| --- | --- | --- | --- | --- | --- |
| `f3oSDHhWAdy9` | `stage/jobs/sl_refine.flux` | `<in> t1_check/s1 1` | `rb/logs/sl_refine.f3oSDHhWAdy9.log` | `t1_check/s1/refine.log` (first record) | pass: `V=1889->7550 F=3774->15096`, rc 0 |
| `f3oSDHr4pVNf` | `stage/jobs/sl_refine.flux` | `<in> t1_check/s2 2` | `rb/logs/sl_refine.f3oSDHr4pVNf.log` | `t1_check/s2/refine.log` | pass: `V=1889->30194 F=3774->60384`, rc 0 |
| `f3oSDHzCGYzK` | `stage/jobs/sl_refine.flux` | `<in> t1_check/bad0 0` | `rb/logs/sl_refine.f3oSDHzCGYzK.log` | `t1_check/bad0/refine.log` | refusal: `--splits must be at least 1, got 0`, rc 1, no `.h5` |
| `f3oSE3sxMJbR` | `stage/jobs/sl_refine.flux` | `<in> t1_check/s1 1` (after the first `s1` finished) | `rb/logs/sl_refine.f3oSE3sxMJbR.log` | `t1_check/s1/refine.log` (second record) | refusal: `--output-dir '…/s1' already holds 'checkpoint_t00003p001500_step0002001.h5'`, rc 1, `s1/` files untouched (mtime 14:13:27, the first job's) |
| `f3oSEncyWPQB` | `stage/jobs/rb_compare_beatnik.pdebug-15m.flux` | `stage/t1.args 4 t1_check/run_s2 4.0 s2 t1_check/s2/checkpoint_t00003p001500_step0002001.h5` | `/p/lustre5/stewartj/beatnik/rb_logs/rb_compare_beatnik.f3oSEncyWPQB.log` | `t1_check/run_s2/s2.launch.log` | pass: `[rb_compare] s2 rc=0 wall=10.7 end=t_end`; step 2002 `V=30194 F=60384` |

All paths are under `/p/lustre5/stewartj/beatnik/`. Run 2c's job log is in
`rb_logs/`, not `rb/logs/`: the copy differs from the committed
`rb_compare_beatnik.flux` only in its `-t` line, so it keeps that script's
`--output` directive.

**Decisions taken as given** (from the task prompt, not reopened):
- `sl_refine.flux` has no dev mode. It runs `<stage>/bin/refine_checkpoint`
  and echoes `<stage>/COMMIT`; the check ran from the dev stage
  `rb/t1_check/stage/`, laid out like `rb/stage/`. So
  `grep -nE 'beatnik_exe|rev-parse' scripts/tuolumne/sl_*.flux` stays empty.
- `sl_refine.flux` makes no populated-directory or `k` check of its own; the
  two refusals above are the tool's.
- Six separate submissions, not one combined job. Run 2c used
  `rb_compare_beatnik.flux` unchanged (its `$6` restart path).

**Implementation notes.**
- The populated-directory check runs on rank 0 before `CheckpointIO` is
  constructed, and the first `*.h5` found is broadcast so every rank throws
  together.
- `SurfaceState` takes `io.readHeader( input ).state_model`. The header written
  copies `time`, `step`, `initial_volume` and `initial_min_edge` from the
  returned `RestartState` and sets `has_material_position = true`.
- Each pass rebuilds the host mask `std::vector<char>( ownedEdgeCount(), 1 )`.
  It brackets `splitEdges` with `haloExchange()` before (so ghost fields
  are current when a midpoint averages a ghost endpoint) and after (as
  `AdaptiveMesh::refine` and `DynamicRemesh` do).
- `refine.log` is appended to, not truncated, so a refused second launch into
  the same directory keeps the first launch's record above its own. That is
  what preserved `s1`'s record.
- `t` and `initial_min_edge` print with `%.17g`, so the summary line round-trips
  the stored doubles: `initial_min_edge=0.0031389491248951457`, not `0.00314`.

**Departures from the Do steps.**
- **Staged from the install prefix, not the view.** After the dev
  `spack install`, the dev view had no `bin/refine_checkpoint` link: a
  develop spec's hash does not change with its source, so the view counted as
  current, and `spack env view regenerate` was a no-op. The view's
  `adaptive_mesh_bubble` links into the same prefix
  (`beatnik-develop-ckhvawf…/bin`), so both binaries were copied from there.
  `COMMIT` records this.
- The binary's banner reads `Beatnik 0.1.0 (7d85b38…)`, the HEAD at configure
  time. The code was committed (`8d9fed6`) after the build and before staging,
  with no edit in between, so `COMMIT`'s `dev HEAD: 8d9fed6` is the source of
  the staged binaries.

**Build.** Dev env only, spack mode, `HIPCC_*_FLAGS_APPEND` unset, one
`spack install` (14 min, a full rebuild of beatnik `ckhvawf`). The project
build's warnings are all 80 instances of the Canopy FMM
`failed to meet occupancy target … [-Wpass-failed]` from other targets; none
comes from `refine_checkpoint.cpp`. The dev install holds
`bin/refine_checkpoint` (md5 `872f2ff78b3df736954d3915257d1f7d`;
`adaptive_mesh_bubble` `e01e7459e6ae08a0f04ce16cfd2e2c8a`). `ldd` resolves
every library (recorded in `COMMIT`). Under the production runtime environment
every launch printed only the benign `libz.so.1: no version information
available (required by libamd_comgr.so.3)` loader notice, also seen with the
driver.

**Measured, at np 4.**
- Refine wall: about 11 s per launch, almost all process start-up (about 6 s
  to the first output line, then Kokkos/HIP initialization). Inside the tool:
  load 0.21–0.25 s, a pass 0.30 s (1889 → 7550) and 0.14–0.19 s (to 30194),
  write 0.02–0.04 s. The 15m pdebug walltime leaves a 277–280 s launch cap.
- Output size: 2,992,976 B at `V = 7550` and 11,914,712 B at `V = 30194`,
  about 395 B per vertex. That puts 4 splits of `V0 = 1887` (482,562 vertices)
  near 190 MB, as "Cost estimates" assumes.
- Run 2c on the 2-split file: `dt = 1.26e-3` at `minEdge = 0.00288` under
  `--dt-edge-power 2`, `volRel = 7.1e-12` after one step, rss about 1.04 GB
  per rank.

**Step-3 check** (`/usr/tce/bin/python3 -I`, not committed):

```python
import sys
sys.path.insert(0, "/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik/tests/regression_tests")
import glob
import numpy as np
import compare_output as c

R = "/p/lustre5/stewartj/beatnik/rb/t1_check"
inp = "/p/lustre5/stewartj/beatnik/rb1/noflip/checkpoint_t00003p001500_step0002001.h5"
files = {"input": inp}
for tag in ("s1", "s2"):
    (f,) = [p for p in glob.glob(f"{R}/{tag}/*.h5") if not p.endswith("_latest.h5")]
    files[tag] = f
d = {k: c.load_any(p) for k, p in files.items()}

def geom(m):
    x = m["vertices"]; f = m["faces"].astype(np.int64)
    a, b, cc = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    cr = np.cross(b - a, cc - a)
    area = 0.5 * np.linalg.norm(cr, axis=1).sum()
    vol = np.einsum("ij,ij->i", a, np.cross(b, cc)).sum() / 6.0
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    e = np.unique(e, axis=0)
    h = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    return area, vol, h.min(), len(x), len(f), len(e)

def rel(a, b):
    return abs(a - b) / abs(b)

g = {k: geom(m) for k, m in d.items()}
A0, V0vol, h0, V0, F0, E0 = g["input"]
print(f"input: V={V0} F={F0} E={E0} chi={V0-E0+F0} area={A0!r} vol={V0vol!r} minEdge={h0!r}")
ok = True
for tag, k in (("s1", 1), ("s2", 2)):
    A, Vv, h, V, F, E = g[tag]
    want_V = 4 * V0 - 6 if k == 1 else 16 * V0 - 30
    want_F = 4 ** k * F0
    print(f"{tag}: V={V} (want {want_V}) F={F} (want {want_F}) chi={V-E+F} "
          f"area rel={rel(A, A0):.3e} vol rel={rel(Vv, V0vol):.3e} "
          f"minEdge ratio={h/h0!r} rel err vs 1/{2**k}={rel(h, h0/2**k):.3e}")
    ok &= V == want_V and F == want_F
    ok &= rel(A, A0) <= 1e-12 and rel(Vv, V0vol) <= 1e-12
    if k == 2:
        ok &= rel(h, h0 / 4) <= 1e-12
    for key in ("state_model", "time", "step", "initial_volume", "initial_min_edge"):
        same = d[tag][key] == d["input"][key]
        print(f"  {key}: {c.scalar_str(d[tag][key])} == input: {bool(same)}")
        ok &= bool(same)

# Every input vertex appears in s2 (matched by exact position), potential bit-equal.
pos2 = {tuple(p): i for i, p in enumerate(d["s2"]["vertices"])}
missing = 0; phi_diff = 0
for p, phi in zip(d["input"]["vertices"], d["input"]["potential"]):
    i = pos2.get(tuple(p))
    if i is None:
        missing += 1
    elif d["s2"]["potential"][i].tobytes() != phi.tobytes():
        phi_diff += 1
print(f"s2 vertex match: {V0 - missing}/{V0} input vertices found by exact position, "
      f"{phi_diff} with potential not bit-equal")
ok &= missing == 0 and phi_diff == 0
print("ALL CHECKS PASS" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
```

Output:

```
input: V=1889 F=3774 E=5661 chi=2 area=np.float64(1.650982527643313) vol=np.float64(0.06510727506542735) minEdge=np.float64(0.01150263720708678)
s1: V=7550 (want 7550) F=15096 (want 15096) chi=2 area rel=1.345e-16 vol rel=0.000e+00 minEdge ratio=np.float64(0.49999999999999706) rel err vs 1/2=5.882e-15
  state_model: potential == input: True
  time: 3.001499995156692 == input: True
  step: 2001 == input: True
  initial_volume: 0.06510727506542731 == input: True
  initial_min_edge: 0.0031389491248951457 == input: True
s2: V=30194 (want 30194) F=60384 (want 60384) chi=2 area rel=1.345e-16 vol rel=6.395e-16 minEdge ratio=np.float64(0.24999999999999528) rel err vs 1/4=1.885e-14
  state_model: potential == input: True
  time: 3.001499995156692 == input: True
  step: 2001 == input: True
  initial_volume: 0.06510727506542731 == input: True
  initial_min_edge: 0.0031389491248951457 == input: True
s2 vertex match: 1889/1889 input vertices found by exact position, 0 with potential not bit-equal
ALL CHECKS PASS
```

The `minEdge` here is the input's current shortest edge (0.0115), not
`initial_min_edge` (`h0_min`, 0.00314), which the files carry unchanged.

**Affects:** T2. (1) Its Do step 2 copies binaries "from the production view".
A develop spec keeps its hash when its source moves, so after the production
`spack install` the production view may lack `bin/refine_checkpoint`, as the
dev view did. Copy from `spack location -i beatnik` in the production env,
check that the file exists, and record the prefix in `COMMIT`. (2) Its exit
criterion's `initial_min_edge=0.00314…` should compare numerically: the line
prints `%.17g`, `initial_min_edge=0.0031389491248951457`, which does not begin
with the characters `0.00314`. The arguments and the summary line's shape are
as T2 assumes, and the refine wall (about 11 s at 30k vertices, dominated by
start-up) fits its pdebug 15m.

## T1 review

**Verdict:** Passed
**Reviewed:** `8d9fed6^..8d9fed6`
**Evidence:** implementing session's jobs, output read. All five ran the dev
stage `rb/t1_check/stage/`, whose `COMMIT` names `8d9fed6` (the only later
commit, `92a08e4`, touches only `tasks/`); staged md5s `872f2ff7…`
(`refine_checkpoint`) and `e01e7459…` (`adaptive_mesh_bubble`). Scheduler
record (`flux jobs -a`), queue wait / run time:

| Job | Status, rc | Queue wait | Run | Showed |
| --- | --- | --- | --- | --- |
| `f3oSDHhWAdy9` (`s1`, k 1) | COMPLETED 0 | 57 s | 34.0 s | `V=1889->7550 F=3774->15096`, summary line last |
| `f3oSDHr4pVNf` (`s2`, k 2) | COMPLETED 0 | 2 min 5 s | 31.6 s | `V=1889->30194 F=3774->60384` |
| `f3oSDHzCGYzK` (`bad0`, k 0) | FAILED 1 | 2 min 37 s | 32.5 s | `refine_checkpoint: error: --splits must be at least 1, got 0`; `bad0/` holds only `refine.log` |
| `f3oSE3sxMJbR` (`s1` again) | FAILED 1 | 1 min 11 s | 32.2 s | `--output-dir '…/t1_check/s1' already holds 'checkpoint_t00003p001500_step0002001.h5'`; `s1/` `.h5` mtime 14:13, the first job's |
| `f3oSEncyWPQB` (run 2c) | COMPLETED 0 | 12 s | 31.1 s | `[rb_compare] s2 rc=0 wall=10.7 end=t_end`; restart line `V=30194 F=60384`, step 2002 `V=30194 F=60384` |

Both directions are present: the two refines and the restart pass, and the
two refusals fail for their stated reasons without writing an `.h5`. The
step-3 Python check in `## T1` was re-run unchanged by the reviewer
(`/usr/tce/bin/python3 -I`, login node, read-only) and reproduced its output
line for line, ending `ALL CHECKS PASS`: counts, header fields bit-equal,
area and volume to ≤ `6.4e-16`, `minEdge` ratio `1/4` to `1.9e-14`, all 1889
input vertices bit-equal in position and `potential` in `s2`.

Code read against the Conventions table: no `src/`/`tests/` change; no
`Tessera::` in the tool; SPDX in both new files; `beatnik_exe`/`rev-parse`
grep over `sl_*.flux` empty; README documents the tool; CMake mirrors the
driver (target, link, install, `unit` `--help` test). Collectives are
uniform: argument errors are identical on every rank, the populated-directory
check broadcasts rank 0's finding, and the count check compares global counts,
so every throw is taken by all ranks together before the status
`MPI_Allreduce`. The mechanical pass gave two candidates, both dismissed
(a wrapped comment line; the `--help` test, which mirrors the driver's).

1. [nit] `scripts/tuolumne/sl_refine.flux:143` — the job log echoes
   `grep … refine.log | tail -n 40` from an appended launch log, so a refused
   second launch's job log (`f3oSE3sxMJbR`) repeats the first launch's success
   summary line above its own error. The `rc=` line is correct, but a reader
   grepping a job log for `[refine_checkpoint] in=` gets a stale match.
   Harmless in T2, whose `split4/` is fresh. Accepted.
2. [nit] `scripts/tuolumne/sl_refine.flux:103` — `spack find -lv beatnik`
   prints the production env's spec (`inrvs7n`), which is not the source of
   the staged binary in a dev-stage run. `COMMIT` is the authoritative
   provenance and is echoed right below it. The same block is in the reviewed
   `rb_compare_beatnik.flux`. Accepted.

**Affects:** none

## T2

**Commits:** `2b237c6` (`sl_run.flux`, `large.args`); the commit that adds
this entry (design doc **DONE** and Current state, this log).

**Jobs:** all pdebug `-t 15m`, 1 node, from `rb/stage/` (paths under
`/p/lustre5/stewartj/beatnik/`; restart file `RF` =
`rb/restart/checkpoint_t00003p000000_step0002001.h5`).

| Job | Script copy | Args | Job log | Launch log | Direction |
| --- | --- | --- | --- | --- | --- |
| `f3oSZJo3RFvf` | `stage/jobs/rb_compare_beatnik.pdebug-15m.flux` | `stage/small.args 4 rb/small 3.0 b4` | `rb_logs/rb_compare_beatnik.f3oSZJo3RFvf.log` | `rb/small/b4.launch.log` | pass: `[rb_compare] b4 rc=0 wall=48.7 end=t_end`; final file `t = 3.0`, step 2001 |
| `f3oSaVdCoKtB` | `stage/jobs/sl_refine.flux` | `stage RF rb/restart/split4 4` | `rb/logs/sl_refine.f3oSaVdCoKtB.log` | `rb/restart/split4/refine.log` | pass: `V=1889->483074 F=3774->966144`, `[sl_refine] rc=0 wall=17.4` |
| `f3oSaVmqu98j` | `stage/jobs/sl_run.pdebug-15m.flux` | `stage/large.args 4 direct rb/runs/c4 c4 RF` | `rb/logs/sl_run.f3oSaVmqu98j.log` | `rb/runs/c4/c4.launch.log` | pass: `[sl_run] c4 rc=0 wall=11.4 end=steps` |
| `f3oSaVvFf4rB` | `stage/jobs/sl_run.pdebug-15m.flux` | `stage/large.args 1 direct rb/runs/c1 c1 RF` | `rb/logs/sl_run.f3oSaVvFf4rB.log` | `rb/runs/c1/c1.launch.log` | pass: `[sl_run] c1 rc=0 wall=7.9 end=steps` |
| `f3oSbkxVrtnT` | `stage/jobs/sl_run.pdebug-15m.flux` | `stage/large.args 4 direct rb/runs/c4 c4 RF` (after `c4` finished) | `rb/logs/sl_run.f3oSbkxVrtnT.log` | none written | refusal: `[sl_run] FAIL: …/rb/runs/c4 already holds checkpoints (*.h5); refusing to mix runs.`, `c4 rc=1 wall=0.0 end=failure`, job exit 1 |

The small run's job log is in `rb_logs/` because the copy keeps
`rb_compare_beatnik.flux`'s `--output`; the copy differs from the committed
script only in `-t 60m` → `15m`. The `sl_run` copy is byte-identical to the
committed script (its directives are already pdebug 15m).

**Decisions taken as given** (from the task prompt, not reopened):
- The small run keeps `--t-end 3.0` and `small.args` verbatim, and ends at
  step 2001: step 2000 stops 4.843e-9 short of 3.0 and a clamped step lands on
  `t = 3.0`. The file obtained, `checkpoint_t00003p000000_step0002001.h5`,
  matches that exactly (`time = 3.0`, `step = 2001`), so no name was adapted.
- Both binaries are staged from the production install prefix
  (`spack location -i beatnik`, prod env), never from the view; the prefix is
  in `rb/stage/COMMIT`.
- `refine.log`'s `initial_min_edge` is judged by value against the coarse
  file's `/beatnik/initial_min_edge`.

**Production install.** `flux jobs` (this user) before the install, with
`$TASKLOOP_SUBMIT` unset:

```
$ flux jobs
       JOBID USER     NAME       ST NTASKS NNODES     TIME INFO
$ flux jobs -a | head -6
       JOBID QUEUE    USER     NAME       ST NTASKS NNODES     TIME INFO
f3oSEncyWPQB pdebug   stewartj rb_compar+ CD      1      1   31.05s tuolumne1042
f3oSE3sxMJbR pdebug   stewartj sl_refine   F      1      1    32.2s tuolumne1010
f3oSDHzCGYzK pdebug   stewartj sl_refine   F      1      1   32.47s tuolumne1015
f3oSDHr4pVNf pdebug   stewartj sl_refine  CD      1      1   31.57s tuolumne1030
f3oSDHhWAdy9 pdebug   stewartj sl_refine  CD      1      1   34.04s tuolumne1015
```

The production checkout was clean, on `4284671`, tracking
`origin/large-rollup`; `git pull --ff-only` fast-forwarded it to `6389360`
(the pushed dev HEAD at the time). Then, from `~`, with
`HIPCC_LINK_FLAGS_APPEND` and `HIPCC_COMPILE_FLAGS_APPEND` unset,
`spack -e ~/spack_envs/tuolumne_beatnik_production install`: rc 0, only beatnik
rebuilt (`inrvs7n`, 13m54s; the hash is unchanged, as for any develop spec).
No `spack install` into the production env happened after that, and the dev
env was not touched.

```
inrvs7n beatnik@develop+canopy~cuda+examples~ipo~openmp+profiling+rocm+testing amdgpu_target:=gfx942 build_system=cmake build_type=RelWithDebInfo dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik_production/beatnik generator=make profiling_level=1
ppjhykm canopy@develop~cuda~examples~ipo~openmp~openmptarget~profiling+rocm~testing~threads amdgpu_target:=gfx942 build_system=cmake build_type=Release dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik_production/canopy generator=make profiling_level=default
```

Prefix `/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt`:

```
a9944d9eee823439b66ba192e3912728  bin/adaptive_mesh_bubble
7dd6d6c80d5ed40e8c77a21b4160faf8  bin/refine_checkpoint
```

**Stage.** `rb/stage/COMMIT` records dev HEAD `2b237c6` (the commit carrying
`sl_run.flux` and `large.args`; it was committed after the stage was built and
the line updated before any job ran), production-checkout HEAD `6389360`, the
`spack find` above, the prefix, the md5s above (the staged copies equal the
prefix's), `ldd bin/refine_checkpoint` (every library resolves; only the
`libz.so.1: no version information available` notice of T1) and `staged_at:
2026-12-01T14:55:39-08:00`. `small.args` is `noflip.args` and `large.args`
the committed file, both `cp -p`. Every launch printed only that loader
notice and the driver's three `accepted for CLI compatibility and ignored`
warnings (`--stride`, `--no-video`, `--output`). No shared-library failure.

**Small run against `rb4/noflip`.** 100 progress lines, steps 1–1998, all
present in `rb4/noflip/b4.launch.log`. `V`, `F` and `centroid_z` are equal at
every one (worst `|Δcentroid_z| = 0` as printed). Of the 18 printed fields,
only `volRel` ever differs: on 29 lines it flips sign at `±2.22e-16` (first at
step 162, `-2.22e-16` vs `+2.22e-16`). Same `src/` and rank count; a one-ulp
difference in the enclosed-volume sum, which feeds nothing else visible. Under
R5 that is a reproducibility note, not a staging error. Last line: `step= 1998
t=2.9970 V=1887 F=3770 centroid_z=+8.28191e-01`.

**Restart files.**

```
1e67d15452e19983bdb659e7c43d7053  checkpoint_t00003p000000_step0002001.h5
ed1d743881227ea607981f84aaa93ea7  split4/checkpoint_t00003p000000_step0002001.h5
```

(`rb/restart/MD5SUMS`, `md5sum -c` OK). The coarse file is 762,542 B with
`V0 = 1889`, `F0 = 3774`, `E = 5661`: step 2001 is a remesh step and adds two
vertices after step 1998's `V=1887`, as `rb1/noflip`'s step-2001 file (T1's
input, `V0 = 1889`) also shows. The design's `1,887` and `482,562` are the
step-1998 count and its refinement; the real restart counts are `1889` and
`483,074`. Both files' headers: `time = 3.0`, `step = 2001`,
`initial_volume = 0.06510727506542731`,
`initial_min_edge = 0.0031389491248951457`, equal in every field.

**Refine at 483,074 vertices**, np 4: launch wall 17.4 s (job 37 s). Inside
the tool: load 0.21 s, passes 0.21 / 0.16 / 0.78 / 4.24 s (to 7550, 30194,
120770, 483074), write 1.05 s. Output 190,349,432 B, about 394 B per vertex,
as T1 projected.

**Coarse controls.** Both restart `at step=2001 t=3.000000 with V=1889
F=3774` and print a progress line at exactly steps 2002–2051, with `V=1889`,
`F=3774` and `dt=1.50e-03` at every one, ending `t=3.0750`. Checkpoints at
2001, 2010, 2020, 2030, 2040, 2050, 2051. Peak `rss_kb` about 1.0 GB per rank
(`c4`), 0.87 GB (`c1`).

| Run | Launch wall | Setup (start → step 2002 line) | Steps 2002 → 2051 in stamps | s/step bound |
| --- | --- | --- | --- | --- |
| `c1` | 7.9 s | 7.51 s | 0.413 s | ≤ 8.4 ms |
| `c4` | 11.4 s | 10.89 s | 0.484 s | ≤ 9.9 ms |

Those per-step numbers are bounds, not measurements. The progress lines are
flushed (`std::endl`, `src/Beatnik_Diagnostics.hpp:378`), but the stamp loop
forks `date` once per line, about 3 ms, and the stamps run 2.6–5.1 ms apart
with one 0.27 s (`c1`) or 0.32 s (`c4`) gap. So the solver finishes a coarse
step in less than the stamp loop takes per line, and the stamps measure the
loop. That is irrelevant at the refined runs' estimated seconds per step.

**Departures from the Do steps.** None in substance. `sl_run.flux` echoes
the restart file's md5 before its refusals, so the refused `c4` job log
carries it too. The refusal checks run before `mkdir -p <out>`, the launch
cap, the RSS sampler and the launch log.

**Affects:** T4j: the stage, `sl_run.flux`'s interface
(`<args file> <np> <br> <out> <tag> <restart path>`) and the restart file
names are as it assumes, with the `split4` file at
`rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`. Its expected
vertex count is `483,074` (`F = 966,144`), not `482,562`; the cost estimates
scale by about 1.002. T3: the first launch-log line and the summary line are
exactly as designed. `c1`/`c4` s/step from stamps is stamp-loop-limited
(≤ 10 ms/step, above), so the `c1–c4` wall row should not be read as the
solver's cost. Each launch log also holds a `restarted from … at step=2001 …`
line before the first progress line, which `rb_compare.py` skips (it keys on
bodies starting `step=`). T4: the restart `V0` is 1889, so "unrefined (1,887
vertices)" in the end-state table reads 1,889.

## T3

**Commits:** `e258eec` (`sl_compare.py`, `rb_compare.list_checkpoints`); the
commit that adds this entry (design doc **DONE**, Current state, this log).

**Checks** (no jobs; all on login node `tuolumne2151` from the checkout root,
`R=/p/lustre5/stewartj/beatnik/rb`, `T=$R/t3_check`):

| Check | Command | Output | Result |
| --- | --- | --- | --- |
| pass | `/usr/tce/bin/python3 -I scripts/tuolumne/sl_compare.py --stage $R/stage --run c1=$R/runs/c1 --run c4=$R/runs/c4 --out $T/pass` | `$T/pass/sl_compare.{json,md}` | rc 0, `1 pairs compared, 3 skipped; 0 non-finite numbers; 7.4 s` |
| `--eps` | same with `--run c4=$T/c4_eps --out $T/out_c4_eps` | none: `$T/out_c4_eps` does not exist | rc 1, `argument parity: run c4 ($T/c4_eps/c4.launch.log) differs from $R/stage/large.args in --eps: 0.05 vs 0.04 (run's value vs large.args)` |
| `--restart-from` | same with `--run c4=$T/c4_split4 --out $T/out_c4_split4` | none: `$T/out_c4_split4` does not exist | rc 1, `argument parity: run c4 ($T/c4_split4/c4.launch.log) --restart-from $R/restart/split4/checkpoint_t00003p000000_step0002001.h5, expected $R/restart/checkpoint_t00003p000000_step0002001.h5` |

`$T/c4_eps` and `$T/c4_split4` are `cp -a` copies of `rb/runs/c4` with one
`sed` on line 1 of `c4.launch.log` each; `diff -rq` against `rb/runs/c4`
lists only that file, and `diff` only line 1. Also refused, creating nothing:
`--out $T/pass` again (`refusing to write into non-empty --out`) and
`--run ld4=$R/runs/ld4` (`run ld4 (…): directory does not exist`).
`rb/runs/`, `rb/restart/` were not written; `rb/report/` does not exist.
`py_compile` of both scripts passes. The cut was exercised on scratchpad
copies (not under `rb/`): `max|S|=nan` at step 2041 cut at `t = 3.06`
(scalars to 3.0585, shape rows 2001–2040), and a
`stopping at step=2036 t=3.0525: nonfinite …` line cut just after step 2035
(scalars to 3.0510, shape rows 2001–2030).

**Decisions taken as given** (from the task prompt, not reopened):
- `rb_compare.list_checkpoints` takes the extension from `run.get("ext")`
  when it is not `None`, else from the tag rule; that is the whole
  `rb_compare.py` diff. `sl_compare.py`'s run dicts set `ext="h5"`, because
  `Checkpoints` is imported and the tag rule would pick `.npz` for every
  `sl_*` tag.
- `--reference` defaults to `/p/lustre5/stewartj/beatnik/rb_stage/reference`
  (`rb/stage/` has none) and the report records it.
- Cut only at a non-finite compared progress scalar or a `nonfinite` stop
  line; no `max|S|`-spike or `--min-dt` cut, since R4's transient could trip
  the spike rule in `ld*`. A stop line at step `s` cuts just after the last
  progress line with step `< s`, so that line stays in.
- Pairs run with the first-named run as A, `shape_pair` tolerance 0; so
  `c4–ld4` will have only the `t = 3.0` shape row.
- The two edited copies live under `rb/t3_check/`, one fault each.

**What the script is.** It imports `split_options`, `options_dict`,
`parse_progress`, `read_args_file`, `describe_difference`, `Checkpoints`,
`scalar_pair`, `shape_pair`, `directions`, `count_nonfinite`, `g`,
`md_table` and `Fail` from `rb_compare` (`raycast`, `centroid`, `face_areas`
are reached through `shape_pair`/`Checkpoints`) and copies none. Its own
launch-log reader matches the `[sl_run]` first line, checks the tag's `np`
and `br` (`c1`/`ld1` 1, others 4; `lf4` `fmm`, others `direct`) and that
`--br-approximation` agrees, takes `step_0` from the `restarted from … at
step=` line (required), skips that line as a progress line by keying on
bodies starting `step=`, and takes peak `rss_kb` from the `/usr/bin/time`
lines. Every parity and `--restart-from` failure is collected and reported
together, before `Checkpoints` reads any file and before `--out` is created;
`os.makedirs(out)` is the last step before writing. With Python 3.13, `-I`
implies `-P`, so the script inserts its own directory into `sys.path`; the
other two entries are `tests/regression_tests` and `--reference`.

**The `c1–c4` numbers** (`$T/pass/sl_compare.md`):
- Scalars: 50 common times, `t = 3.0015 → 3.0750`; `max|B − A|` and the
  last-time `B − A` are `0.000e+00` for all nine keys as printed.
- Shape: seven rows, steps 2001, 2010, …, 2050, 2051, `|Δt| = 0`, `V` 1889
  both; the largest entry is `rise = 2.442e-15` at step 2010; `dr max` grows
  `0 → 8.327e-16`, `dr rms` `0 → 8.228e-17`. Rays missed: 240 of 864 at
  steps 2001–2020, falling to 229 by 2050. That is geometry (rays from the
  area-weighted centroid of the rolled-up surface leave through its open
  side), the same in both runs, so `dr` is over about 625 rays.
- Wall: `c1` setup 7.513 s, median 2.843e-3 s/step, mean 8.422e-3, wall to
  step 2051 7.925 s, 50 steps, peak `rss_kb` 868,016; `c4` setup 10.894 s,
  median 3.404e-3, mean 9.885e-3, 11.379 s, 50 steps, 1,009,120. `c1/c4`:
  median s/step 0.835, wall to step 2051 0.697. The report marks all three
  rows "stamp-loop-limited (≤ 10 ms/step bound), not solver cost": the medians
  are the stamp loop's ~3 ms per line, and the means carry the one 0.27/0.32 s
  gap T2 noted.

**Login-node wall (R7).** `/usr/bin/time`: 8.08 s wall, 269 MB max RSS; the
script's own clock 7.4 s, of which checkpoint headers 0.5 s (14 full
`load_any` reads, since `Checkpoints.meta` loads the whole file) and the
`c1–c4` shape rows 5.6 s (14 `rollup_observables`, 7 cached A casts and 7 B
casts at 3,774 faces). An estimate, not a measurement: `raycast` and
`rollup_observables` scale at least linearly in faces, and the refined runs
have 256× the faces, so roughly 100 s per refined checkpoint load+cast;
`ld4–lf4` and `ld1–ld4` need 28 refined casts (`c4–ld4` one more) and 21 refined
`rollup_observables`, plus three runs × 7 headers of 190 MB each read in
full — order of an hour. `Checkpoints` also caches `X` and faces for every
loaded checkpoint, about 35 MB per refined file, ~0.8 GB for 21. `raycast`'s
batch drops to 2 rays per batch at 966,144 faces (`RAY_BATCH_ENTRIES`
`2e6`), so its per-batch arrays stay near 50 MB.

**Departures from the Do steps.** None in substance. The `c1/c4` wall ratio
is reported beside `lf4/ld4` and `ld1/ld4` (the design names only those
two), marked stamp-loop-limited. The script checks each tag's `np` and `br`
on the first line, which the design does not list but `rb_compare` does for
its tags.

**Affects:** T4: invocation as in "The comparison", with `--out
/p/lustre5/stewartj/beatnik/rb/report` (absent now; the script creates it)
and `--reference` left at its default (the report records it). Run it in a
batch job, not on the login node: the R7 estimate above is order of an hour
and ~1 GB, and the only measurement is at 3,774 faces; record the job's
wall. The progress line prints `t` with four decimals (`t=%.4f`), and the
refined runs' `dt` is about 8e-5, so several consecutive steps print the same
`t`; `series` keeps the later of each repeat (the runs table shows
`progress lines (N distinct t)`), and scalar pairs are matched on those
rounded times. Wall rows use every progress line by step and are unaffected;
shape rows use the checkpoint files' exact `time`. Read the `ld*` scalar rows
with that in mind. T4j: none.

## T4j

**Commits:** the commit that adds this entry (design doc **DONE** and the
three stale-count fixes, this log). T4j changes no code.

**Jobs:** submitted 2026-12-01 15:18:04 PST with `flux batch` from the repo
root, 1 node each. Paths under `/p/lustre5/stewartj/beatnik/`;
`S` = `rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`.

| Job | Tag | Job copy | Args | Job log | Launch log | Direction |
| --- | --- | --- | --- | --- | --- | --- |
| `f3oSjRCmtswd` | `ld4` | `rb/stage/jobs/sl_run.pdebug-30m.flux` (pdebug, `-t 30m`) | `rb/stage/large.args 4 direct rb/runs/ld4 ld4 S` | `rb/logs/sl_run.f3oSjRCmtswd.log` | `rb/runs/ld4/ld4.launch.log` | pending: read by T4 |
| `f3oSjRSop5ew` | `ld1` | `rb/stage/jobs/sl_run.pdebug-45m.flux` (pdebug, `-t 45m`) | `rb/stage/large.args 1 direct rb/runs/ld1 ld1 S` | `rb/logs/sl_run.f3oSjRSop5ew.log` | `rb/runs/ld1/ld1.launch.log` | pending: read by T4 |
| `f3oSjRhKu3io` | `lf4` | `rb/stage/jobs/sl_run.pbatch-240m.flux` (pbatch, `-t 240m`) | `rb/stage/large.args 4 fmm rb/runs/lf4 lf4 S` | `rb/logs/sl_run.f3oSjRhKu3io.log` | `rb/runs/lf4/lf4.launch.log` | pending: read by T4 |

The literal submit lines (`R=/p/lustre5/stewartj/beatnik/rb`, `S` as above),
each followed by its one acceptance query:

```
$ flux batch $R/stage/jobs/sl_run.pdebug-30m.flux $R/stage/large.args 4 direct $R/runs/ld4 ld4 $S
f3oSjRCmtswd pdebug   stewartj sl_run      S      1      1      30m
$ flux batch $R/stage/jobs/sl_run.pdebug-45m.flux $R/stage/large.args 1 direct $R/runs/ld1 ld1 $S
f3oSjRSop5ew pdebug   stewartj sl_run      S      1      1      45m
$ flux batch $R/stage/jobs/sl_run.pbatch-240m.flux $R/stage/large.args 4 fmm $R/runs/lf4 lf4 $S
f3oSjRhKu3io pbatch   stewartj sl_run      S      1      1       4h
```

`rb/runs/ld4`, `ld1` and `lf4` did not exist before submission (`ls -d`:
`No such file or directory` for each). `flux jobs` right after:

```
       JOBID QUEUE    USER     NAME       ST NTASKS NNODES     TIME INFO
f3oSjRCmtswd pdebug   stewartj sl_run      S      1      1      30m eta:5.294m
f3oSjRSop5ew pdebug   stewartj sl_run      S      1      1      45m eta:5.294m
f3oSjRhKu3io pbatch   stewartj sl_run      S      1      1       4h eta:1.061h
```

**Decisions taken as given** (from the task prompt, not reopened):
- **How to submit.** `$TASKLOOP_SUBMIT` was unset in the shell, so each job
  went through `flux batch <job copy> <args>` from the repo root, as T2 did.
  `.taskloop/` holds `large_rollup`, `milestone1` and
  `rising_bubble_python_beatnik`, and none of them is a `steve-large-rollup`
  policy. The job copies' `# flux:` directives carry queue, walltime, node
  count and bank.
- **The job copies.** `cp -p scripts/tuolumne/sl_run.flux` to
  `rb/stage/jobs/sl_run.{pdebug-30m,pdebug-45m,pbatch-240m}.flux`, then a
  `sed` of the `# flux: -t` and `# flux: -q` lines only. `sl_run.pdebug-15m.flux`
  is untouched (md5 `6963a48f…`, the same as the committed script).
- **No rebuild and no restage.** The production install `inrvs7n` (production
  checkout `6389360`) is current: commits after `2b237c6` touch only
  `sl_compare.py`, `rb_compare.py` and `tasks/`. No `spack install` ran in
  either env, and `rb/stage/bin/`, `rb/stage/COMMIT` and `rb/restart/` were
  not written.

**Job-copy diffs** against the committed script:

```
$ diff scripts/tuolumne/sl_run.flux rb/stage/jobs/sl_run.pdebug-30m.flux
5c5
< # flux: -t 15m
---
> # flux: -t 30m
$ diff scripts/tuolumne/sl_run.flux rb/stage/jobs/sl_run.pdebug-45m.flux
5c5
< # flux: -t 15m
---
> # flux: -t 45m
$ diff scripts/tuolumne/sl_run.flux rb/stage/jobs/sl_run.pbatch-240m.flux
5c5
< # flux: -t 15m
---
> # flux: -t 240m
7c7
< # flux: -q pdebug
---
> # flux: -q pbatch
```

The committed script already says `-q pdebug`, so the two pdebug copies differ
only in `-t`.

**Pre-submit checks** (login node `tuolumne2151`, `R` as above):

1. Staged binaries, `COMMIT` and the production prefix agree:

   ```
   $ md5sum $R/stage/bin/*
   a9944d9eee823439b66ba192e3912728  /p/lustre5/stewartj/beatnik/rb/stage/bin/adaptive_mesh_bubble
   7dd6d6c80d5ed40e8c77a21b4160faf8  /p/lustre5/stewartj/beatnik/rb/stage/bin/refine_checkpoint
   $ grep -E '[0-9a-f]{32}' $R/stage/COMMIT
   dev HEAD: 2b237c6ae62d0a4fdc2ca2e6f91afea63f3007fc (/g/g20/stewartj/spack_envs/tuolumne_beatnik/beatnik)
   production-checkout HEAD: 6389360eadeba6c1193b20455f060c79d22ffdd0 (/g/g20/stewartj/spack_envs/tuolumne_beatnik_production/beatnik)
     a9944d9eee823439b66ba192e3912728  bin/adaptive_mesh_bubble
     7dd6d6c80d5ed40e8c77a21b4160faf8  bin/refine_checkpoint
   $ P=$(spack -e ~/spack_envs/tuolumne_beatnik_production location -i beatnik)
   /usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt
   $ md5sum $P/bin/{adaptive_mesh_bubble,refine_checkpoint}
   a9944d9eee823439b66ba192e3912728  …/beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt/bin/adaptive_mesh_bubble
   7dd6d6c80d5ed40e8c77a21b4160faf8  …/beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt/bin/refine_checkpoint
   ```

2. Restart files:

   ```
   $ (cd $R/restart && md5sum -c MD5SUMS)
   checkpoint_t00003p000000_step0002001.h5: OK
   split4/checkpoint_t00003p000000_step0002001.h5: OK
   ```

3. No production install pending (R6). No job of this user is live, the
   latest are T2's finished jobs, and `ps -u stewartj` shows no `spack`
   process:

   ```
   $ flux jobs
          JOBID USER     NAME       ST NTASKS NNODES     TIME INFO
   $ flux jobs -a | head -8
          JOBID QUEUE    USER     NAME       ST NTASKS NNODES     TIME INFO
   f3oSbkxVrtnT pdebug   stewartj sl_run      F      1      1   20.38s tuolumne1041
   f3oSaVvFf4rB pdebug   stewartj sl_run     CD      1      1   28.36s tuolumne1022
   f3oSaVmqu98j pdebug   stewartj sl_run     CD      1      1   31.42s tuolumne1041
   f3oSaVdCoKtB pdebug   stewartj sl_refine  CD      1      1   37.07s tuolumne1022
   f3oSZJo3RFvf pdebug   stewartj rb_compar+ CD      1      1   1.172m tuolumne1022
   f3oSEncyWPQB pdebug   stewartj rb_compar+ CD      1      1   31.05s tuolumne1042
   f3oSE3sxMJbR pdebug   stewartj sl_refine   F      1      1    32.2s tuolumne1010
   ```

**Queue state at submission** (15:17:56 PST):

```
pdebug: 23 running, 97 pending; 40 nodes, 0 free
pbatch: 636 running, 9552 pending; 1052 allocated, 42 free, 4 down
```

**Finish estimate: 200 min from submission, about 18:38 PST.**
`flux jobs -a -q <q> -o "{t_submit!d} {t_run!d}"` lists only this user's
jobs. That gives no pbatch sample newer than 2026-11-12 and ten pdebug ones
(1–2.6 min wait). So the wait figures below are from every user's jobs that
started in the last 6 h (`flux jobs -A -a -q <q> --since=-6h`), in minutes:

| Queue | 1-node jobs | p50 | p75 | p90 |
| --- | --- | --- | --- | --- |
| pdebug | 348 | 2.2 | 16.7 | 59.4 |
| pbatch | 798 | 2.3 | 48.7 | 374.9 |

The scheduler's own eta at submission was 5.3 min for both pdebug jobs and
1.06 h for `lf4`. `lf4` dominates: wait about 64 min (the eta, which is above
the p75) plus 135 min, the top of its 50–135 min estimate, gives 199 min,
rounded up to 200. Its hard ceiling is the wait plus the 240-min walltime.
`ld4` (about 4 min plus load) and `ld1` (about 13 min) in pdebug should be done
well within the first hour.

**Departures from the Do steps.** Submitted with `flux batch`, not
`"$TASKLOOP_SUBMIT"`, because no task loop is configured for this design.
The launch provenance line therefore still prints the
`"$TASKLOOP_SUBMIT" --purpose "..."` template (`sl_run.flux:143`), followed by
the real arguments. The command used is the one in the table above.

**Affects:** T4: none. All three jobs were accepted as specified, with no
walltime or queue change. Their start and end times are in the job logs. If
`lf4` starts later than the 1.06 h eta, the finish time moves with it.

## T4

**Commits:** `54587e6` (`scripts/tuolumne/sl_compare.flux`, committed before
submission; the job ran the scripts at that commit); the commit that adds
this entry (design doc **DONE**, stale-count and Current-state corrections,
this log). `reports/steve_large_rollup.md` and `reports/steve_large_rollup/`
are written and left untracked.

**Jobs:** paths under `/p/lustre5/stewartj/beatnik/rb/`.

| Job | Script | Job log | Output | Direction |
| --- | --- | --- | --- | --- |
| `f3oSrwEkBbuH` | `scripts/tuolumne/sl_compare.flux` (`54587e6`), pbatch `-t 120m`, 1 node, from the repo root | `logs/sl_compare.f3oSrwEkBbuH.log` | `report/sl_compare.md` (11,209 B), `report/sl_compare.json` (42,663 B) | pass: exit 0, `4 pairs compared, 0 skipped; 0 non-finite numbers; 1649.2 s` |
| `f3oSjRCmtswd` (T4j) | `stage/jobs/sl_run.pdebug-30m.flux` | `logs/sl_run.f3oSjRCmtswd.log` | `runs/ld4/` | audited: `[sl_run] ld4 rc=0 wall=164.8 end=steps` |
| `f3oSjRSop5ew` (T4j) | `stage/jobs/sl_run.pdebug-45m.flux` | `logs/sl_run.f3oSjRSop5ew.log` | `runs/ld1/` | audited: `[sl_run] ld1 rc=0 wall=514.4 end=steps` |
| `f3oSjRhKu3io` (T4j) | `stage/jobs/sl_run.pbatch-240m.flux` | `logs/sl_run.f3oSjRhKu3io.log` | `runs/lf4/` | audited: `[sl_run] lf4 rc=0 wall=231.7 end=steps` |

**Audit of the T4j jobs.** One `flux jobs -a` query on the three IDs:

```
  f3oSjRCmtswd sl_run       INACTIVE   COMPLETED     0 2026-12-01T15:18:03 2026-12-01T15:18:37 2026-12-01T15:21:44     3.102m
  f3oSjRSop5ew sl_run       INACTIVE   COMPLETED     0 2026-12-01T15:18:03 2026-12-01T15:19:08 2026-12-01T15:28:03     8.908m
  f3oSjRhKu3io sl_run       INACTIVE   COMPLETED     0 2026-12-01T15:18:04 2026-12-01T15:19:43 2026-12-01T15:23:58     4.225m
```

All three had finished; T4j's 18:38 PST estimate was far too long, because
`lf4` started within 2 min and ran 4 min. Each job log was read whole. Their first
140 lines (resolver summary, `spack find`, `COMMIT` echo) are byte-identical
across the three. `rb/stage/COMMIT` and its echo in every job log name dev HEAD
`2b237c6`, production checkout `6389360`, `a9944d9eee823439b66ba192e3912728`
(`adaptive_mesh_bubble`) and `7dd6d6c80d5ed40e8c77a21b4160faf8`
(`refine_checkpoint`). Every job log echoes `restart md5 =
ed1d743881227ea607981f84aaa93ea7` for `restart/split4/checkpoint_t00003p000000_step0002001.h5`.
Every launch log prints the driver banner `Beatnik 0.1.0 (6389360…)`,
`restarted from …/split4/… at step=2001 t=3.000000 with V=483074
F=966144`, and exactly 50 progress lines, steps 2002–2051. Each launch log
also shows mpibind's one-GPU-per-rank binding (`ld1`: one task on GPUs
0–3), the `libz.so.1` loader notice and the three `accepted for CLI
compatibility and ignored` warnings that T2 saw. Nothing else appears, apart from the Canopy
warning below. The `[sl_run]` argument echo equals `large.args` plus the BR flags,
`--checkpoint-dir`, `--output` and `--restart-from`, which the comparison's
parity check also confirms.

**`lf4`'s Canopy warning.** `lf4.launch.log` holds 600 copies of
`[Canopy] M2L op count exceeded cap 32768 (configured count cap 32768, byte
budget 2147483648 B at 3200 B per key); remaining pairs route to fallback
path.`, 12 before each of the 50 progress lines. `Canopy_DownwardSweep.hpp:2108-2124` warns once per
M2L table build, so 12 per step is one per rank per build, consistent with
three BR evaluations per step. Per that file's comment at `:296-305`, a pair refused
a table column takes `M2LOverflow::PerPairTranslate`, the per-pair
`m2l_translate`; `Canopy_CartesianTaylorBasis.hpp:1047` notes a test
asserting the fused and fallback paths agree exactly. So it is a cost
matter, not an accuracy one. `lf4` still ran at 1.456× `ld4`'s s/step.
Whether a larger table makes it faster is an open question, outside this
design (no FMM tuning).

**Run table** (T4 **Do** step 1; last progress line of each run, peak
`rss_kb` the largest rank's):

| Run | rc | wall (s) | end | steps | `t` | `V` | `F` | `max\|S\|` | `minEdge` | `dt` | peak `rss_kb` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c1` | 0 | 7.9 | steps | 2002–2051 (50) | 3.0750 | 1889 | 3774 | 6.61898e-01 | 0.0119 | 1.50e-03 | 868,016 |
| `c4` | 0 | 11.4 | steps | 2002–2051 (50) | 3.0750 | 1889 | 3774 | 6.61898e-01 | 0.0119 | 1.50e-03 | 1,009,120 |
| `ld1` | 0 | 514.4 | steps | 2002–2051 (50) | 3.0039 | 483074 | 966144 | 7.00325e-01 | 0.000719 | 7.88e-05 | 3,480,992 |
| `ld4` | 0 | 164.8 | steps | 2002–2051 (50) | 3.0039 | 483074 | 966144 | 7.00325e-01 | 0.000719 | 7.88e-05 | 1,594,452 |
| `lf4` | 0 | 231.7 | steps | 2002–2051 (50) | 3.0039 | 483074 | 966144 | 7.00348e-01 | 0.000719 | 7.88e-05 | 2,037,464 |

Every run ended `end=steps`. None ended `cap`, `solver_stop` or `failure`,
so R1, R2 and R3 did not occur and nothing is cut. `dt` in the refined runs
goes from 7.86e-05 (step 2002) to 7.88e-05 (step 2051). With `minEdge =
0.000719` and `μ = 0.002` that is `dt·μ/h² ≈ 0.30`, as "The large runs'
arguments" planned.

**The report** (`rb/report/sl_compare.md`; the runs table there lists
`ld1`, `ld4`, `lf4` as `50 (39 distinct t)` progress lines and `c1`, `c4` as
`50 (50 distinct t)`). In the refined runs the progress line prints `t` to
four decimals while `dt ≈ 7.9e-5`, so several steps share a printed `t`,
`series` keeps the later of each repeat, and the scalar pairs are matched on
those rounded times (`## T3`, **Affects:**). Every `ld*`/`lf4` scalar gap
below carries that caveat. The shape rows use the checkpoints' exact `time`,
and the wall rows use every progress line by step.

Scalars, `max |B − A|` over the common interval:

| pair | t from | t to | n | centroid_z | zmax | volRel | max\|S\| | V | F | minQ | minEdge | dt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ld4–lf4 | 3.0001 | 3.0039 | 39 | 1.000e-06 | 0.000e+00 | 1.210e-14 | 2.300e-05 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.000e-07 |
| ld1–ld4 | 3.0001 | 3.0039 | 39 | 0.000e+00 | 0.000e+00 | 1.998e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| c4–ld4 | 3.0015 | 3.0039 | 25 | 2.800e-05 | 2.667e-05 | 3.504e-11 | 1.485e-03 | 4.812e+05 | 9.624e+05 | 0.000e+00 | 1.078e-02 | 1.421e-03 |
| c1–c4 | 3.0015 | 3.0750 | 50 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |

Scalars, `B − A` at the last common time:

| pair | t | centroid_z | zmax | volRel | max\|S\| | V | F | minQ | minEdge | dt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ld4–lf4 | 3.0039 | 0.000e+00 | 0.000e+00 | -4.440e-15 | 2.300e-05 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| ld1–ld4 | 3.0039 | 0.000e+00 | 0.000e+00 | 1.000e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| c4–ld4 | 3.0039 | 2.800e-05 | 2.200e-05 | -3.504e-11 | 1.461e-03 | 4.812e+05 | 9.624e+05 | 0.000e+00 | -1.078e-02 | -1.421e-03 |
| c1–c4 | 3.0750 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |

Shape and roll-up, every checkpoint pair:

| pair | t_A | \|Δt\| | step A/B | V A/B | area_rel | volume_rel | rise | \|Δcenter\| | ring_R | ring_Z | roll_up_radius | max_height | total_circ_rel | max_Smag | dr max | dr rms | rays missed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ld4–lf4 | 3.0000 | 0.000e+00 | 2001/2001 | 483074/483074 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 240 |
| ld4–lf4 | 3.0007 | 2.580e-08 | 2010/2010 | 483074/483074 | -2.159e-10 | -2.220e-16 | -3.421e-09 | 0.000e+00 | -2.936e-09 | -3.076e-09 | 2.305e-09 | -2.715e-08 | 4.239e-09 | -2.467e-08 | 3.110e-07 | 4.262e-08 | 240 |
| ld4–lf4 | 3.0015 | 1.195e-07 | 2020/2020 | 483074/483074 | -2.785e-08 | 3.331e-15 | -2.333e-08 | 0.000e+00 | -8.069e-09 | -2.130e-08 | 4.950e-09 | -7.588e-08 | 8.869e-09 | 9.134e-06 | 6.656e-07 | 9.138e-08 | 240 |
| ld4–lf4 | 3.0023 | 2.622e-07 | 2030/2030 | 483074/483074 | -7.540e-08 | -8.549e-15 | -5.537e-08 | 0.000e+00 | -1.459e-08 | -5.116e-08 | 7.255e-09 | -1.385e-07 | 7.190e-09 | 1.155e-05 | 1.027e-06 | 1.437e-07 | 240 |
| ld4–lf4 | 3.0031 | 4.476e-07 | 2040/2040 | 483074/483074 | -1.406e-07 | -8.882e-16 | -9.807e-08 | 0.000e+00 | -2.234e-08 | -9.141e-08 | 9.204e-09 | -2.465e-07 | -6.636e-10 | 1.323e-05 | 1.395e-06 | 2.004e-07 | 240 |
| ld4–lf4 | 3.0039 | 6.813e-07 | 2050/2050 | 483074/483074 | -2.267e-07 | 8.882e-16 | -1.527e-07 | 0.000e+00 | -3.149e-08 | -1.432e-07 | 1.076e-08 | -3.204e-07 | -1.456e-08 | 1.429e-05 | 1.769e-06 | 2.612e-07 | 240 |
| ld1–ld4 | 3.0000 | 0.000e+00 | 2001/2001 | 483074/483074 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.665e-16 | 1.110e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | -7.772e-16 | 0.000e+00 | 0.000e+00 | 240 |
| ld1–ld4 | 3.0007 | 0.000e+00 | 2010/2010 | 483074/483074 | 0.000e+00 | -2.220e-16 | -1.110e-16 | 0.000e+00 | 0.000e+00 | 2.220e-16 | -2.776e-17 | 0.000e+00 | 2.220e-16 | -5.551e-16 | 2.220e-16 | 2.548e-17 | 240 |
| ld1–ld4 | 3.0015 | 0.000e+00 | 2020/2020 | 483074/483074 | -1.110e-16 | 4.441e-16 | 1.110e-16 | 0.000e+00 | 5.551e-17 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.109e-15 | 4.441e-16 | 3.377e-17 | 240 |
| ld1–ld4 | 3.0023 | 0.000e+00 | 2030/2030 | 483074/483074 | 0.000e+00 | 2.220e-16 | -2.220e-16 | 0.000e+00 | -1.110e-16 | -2.220e-16 | 0.000e+00 | 0.000e+00 | 2.220e-16 | 1.221e-15 | 5.274e-16 | 4.360e-17 | 240 |
| ld1–ld4 | 3.0031 | 0.000e+00 | 2040/2040 | 483074/483074 | 0.000e+00 | -3.664e-15 | 6.661e-16 | 0.000e+00 | 0.000e+00 | -2.220e-16 | -2.776e-17 | 0.000e+00 | -2.220e-16 | 2.442e-15 | 6.106e-16 | 4.855e-17 | 240 |
| ld1–ld4 | 3.0039 | 0.000e+00 | 2050/2050 | 483074/483074 | 0.000e+00 | 8.882e-16 | -3.331e-16 | 0.000e+00 | -1.110e-16 | -2.220e-16 | 0.000e+00 | 0.000e+00 | -2.220e-16 | 1.998e-15 | 4.718e-16 | 5.020e-17 | 240 |
| ld1–ld4 | 3.0039 | 0.000e+00 | 2051/2051 | 483074/483074 | 0.000e+00 | -4.441e-16 | -2.220e-16 | 0.000e+00 | 1.110e-16 | 0.000e+00 | -2.776e-17 | 0.000e+00 | -2.220e-16 | 1.110e-15 | 5.551e-16 | 5.770e-17 | 240 |
| c4–ld4 | 3.0000 | 0.000e+00 | 2001/2001 | 1889/483074 | -4.441e-16 | -4.219e-15 | -3.275e-14 | 1.931e-04 | -3.700e-04 | 1.534e-04 | -3.487e-04 | 0.000e+00 | 1.721e-02 | 3.062e-02 | 2.776e-16 | 8.610e-17 | 240 |
| c1–c4 | 3.0000 | 0.000e+00 | 2001/2001 | 1889/1889 | 0.000e+00 | 0.000e+00 | 1.110e-16 | 0.000e+00 | -5.551e-17 | 0.000e+00 | -2.776e-17 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 240 |
| c1–c4 | 3.0135 | 0.000e+00 | 2010/2010 | 1889/1889 | 0.000e+00 | -2.220e-16 | 2.442e-15 | 0.000e+00 | 0.000e+00 | -2.220e-16 | -2.776e-17 | 0.000e+00 | 0.000e+00 | -3.331e-16 | 1.110e-16 | 1.652e-17 | 240 |
| c1–c4 | 3.0285 | 0.000e+00 | 2020/2020 | 1889/1889 | -1.110e-16 | 2.220e-16 | 4.441e-16 | 0.000e+00 | -5.551e-17 | 1.110e-16 | -2.776e-17 | 0.000e+00 | -2.220e-16 | -4.441e-16 | 1.665e-16 | 2.944e-17 | 240 |
| c1–c4 | 3.0435 | 0.000e+00 | 2030/2030 | 1889/1889 | 2.220e-16 | -4.441e-16 | 1.998e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | -2.220e-16 | 3.331e-16 | 4.355e-17 | 239 |
| c1–c4 | 3.0585 | 0.000e+00 | 2040/2040 | 1889/1889 | 0.000e+00 | 0.000e+00 | 6.661e-16 | 0.000e+00 | -5.551e-17 | -2.220e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.551e-16 | 5.692e-17 | 234 |
| c1–c4 | 3.0735 | 0.000e+00 | 2050/2050 | 1889/1889 | 0.000e+00 | 0.000e+00 | -1.110e-16 | 0.000e+00 | -5.551e-17 | 0.000e+00 | 2.776e-17 | 0.000e+00 | 0.000e+00 | -1.110e-16 | 8.327e-16 | 7.907e-17 | 229 |
| c1–c4 | 3.0750 | 0.000e+00 | 2051/2051 | 1889/1889 | 0.000e+00 | -2.220e-16 | 5.551e-16 | 0.000e+00 | 5.551e-17 | 1.110e-16 | 2.776e-17 | 0.000e+00 | -2.220e-16 | -2.220e-16 | 8.327e-16 | 8.228e-17 | 229 |

Wall time (`c1`/`c4` rows are stamp-loop bounds, ≤ 10 ms/step, `## T2`; not
solver cost and not quoted as measurements):

| run | step_0 | step last | steps | setup (s) | s/step median | s/step mean | intervals | wall to last step (s) | wall/(step − step_0) | peak rss_kb (per rank) | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| c1 | 2001 | 2051 | 50 | 7.513 | 2.843e-03 | 8.422e-03 | 49 | 7.925 | 1.585e-01 | 868016 | stamp-loop-limited (≤ 10 ms/step bound), not solver cost |
| c4 | 2001 | 2051 | 50 | 10.894 | 3.404e-03 | 9.885e-03 | 49 | 11.379 | 2.276e-01 | 1009120 | stamp-loop-limited (≤ 10 ms/step bound), not solver cost |
| ld1 | 2001 | 2051 | 50 | 51.079 | 9.230e+00 | 9.422e+00 | 49 | 512.752 | 1.026e+01 | 3480992 |  |
| ld4 | 2001 | 2051 | 50 | 21.353 | 2.841e+00 | 2.917e+00 | 49 | 164.310 | 3.286e+00 | 1594452 |  |
| lf4 | 2001 | 2051 | 50 | 24.285 | 4.137e+00 | 4.218e+00 | 49 | 230.988 | 4.620e+00 | 2037464 |  |

Ratios:

| ratio | median s/step | last common step | wall num (s) | wall den (s) | wall to common step | note |
| --- | --- | --- | --- | --- | --- | --- |
| lf4/ld4 | 1.456 | 2051 | 230.988 | 164.310 | 1.406 |  |
| ld1/ld4 | 3.248 | 2051 | 512.752 | 164.310 | 3.121 |  |
| c1/c4 | 0.8351 | 2051 | 7.925 | 11.379 | 0.6965 | stamp-loop-limited (≤ 10 ms/step bound), not solver cost |

`ld4–lf4` has six shape rows where the design said seven. `lf4`'s checkpoint
times fall slightly behind `ld4`'s: the shape rows' `|Δt|` grows to
`6.813e-07` at step 2050, and the step-2051 file names read `…003p003934…`
(`lf4`) against `…003p003935…` (`ld4`). With tolerance 0, only A's checkpoints inside B's
span get a row, so `ld4`'s step 2051 at `t = 3.003935` lies past `lf4`'s last
`3.003934`. That is the designed behaviour of `shape_pair`. The design's
"The comparison" now says six.

**Readings** ("The comparison").

- *`ld4–lf4` against `ld1–ld4`: the FMM's error against the rank floor.* The
  rank floor is round-off: `ld1–ld4` shape rows are at most `6.106e-16` in
  `dr max` (step 2040) and `2.442e-15` in `max_Smag`. Scalar
  gaps are `0` except `volRel` (`1.998e-15`). The FMM's gap is about ten orders
  above it and grows steadily with time. `dr max` goes `3.110e-07` (step 2010) →
  `1.769e-06` (step 2050), `dr rms` `4.262e-08` → `2.612e-07`, `area_rel`
  `-2.159e-10` → `-2.267e-07`, `max_Smag` up to `1.429e-05`. The volume stays at
  round-off (`volume_rel` ≤ `8.549e-15`) and the checkpoint `|Δt|` reaches
  `6.813e-07` by step 2050. In the scalars, `max|S|` differs by at most `2.300e-05`
  against `max|S| ≈ 0.700` (launch logs), about 3e-5 relative. `centroid_z`'s
  `1.000e-06` and `dt`'s `1.000e-07` are one unit in the last printed digit, and
  `zmax`, `minQ` and `minEdge` agree as printed. All are matched on 4-decimal `t`
  (above). None of these is the relative velocity error that the milestone claim
  `τ_A = 1.5e-3` bounds, and the report measures no velocity. Read only as
  context: the position and `max|S|` gaps after 50 steps are at the 1e-6 and
  3e-5 relative scales.
- *`c4–ld4` against `c1–c4`: refinement against the floor (R4).* `c1–c4` is
  zero in every scalar column and at most `2.442e-15` in the shape rows. At
  step 2001 `c4–ld4` has the shape at round-off: `area_rel` `-4.441e-16`,
  `volume_rel` `-4.219e-15`, `rise` `-3.275e-14`, `dr max` `2.776e-16`, `dr rms`
  `8.610e-17`. This is the identical piecewise-flat surface. The roll-up
  observables built from vertex fields differ: `total_circ_rel` `1.721e-02`,
  `max_Smag` `3.062e-02`, `ring_R` `-3.700e-04`, `|Δcenter|` `1.931e-04`. In the
  scalars over `t = 3.0015–3.0039` (25 times, from `c4`'s first progress line),
  `max|S|` differs by up to `1.485e-03`, `centroid_z` by `2.800e-05`, `volRel` by
  `3.504e-11`. `minQ` is equal (0.691). `V`, `F`, `minEdge` and `dt` differ by
  construction. This is R4's pattern: a `max|S|` gap and roll-up observables
  orders of magnitude above the zero floor, with the geometry at round-off at
  step 2001. It is the refinement transient, not a defect. The `minQ` gap that
  R4 anticipated did not appear. And `ld1–ld4` and `ld4–lf4` show no growth
  that lacks a `c4–ld4` counterpart: `ld1–ld4` stays at round-off.

**Measured direct cost at 483,074 vertices against "Cost estimates".**

| | estimate | measured (median s/step) | wall to step 2051 |
| --- | --- | --- | --- |
| `ld1`, direct, np 1 | about 15 s/step, about 13 min | 9.230 s/step | 512.752 s (8.5 min) |
| `ld4`, direct, np 4 | about 4 s/step, about 4 min | 2.841 s/step | 164.310 s (2.7 min) |
| `lf4`, FMM, np 4 | 15–40× direct, 50–135 min | 4.137 s/step (1.456× `ld4`) | 230.988 s (3.9 min) |

The direct sum costs 0.61× the `(V/40,962)²` scaling of the 0.108 s/step
measurement on np 1, and np 4 is 3.248× faster than np 1. The FMM's 50–135
min estimate is off by more than an order of magnitude, low by 13–35×: at
this size it costs 1.456× the direct sum, not 15–40×. The direct ring's
cost is expected to scale as V², and the FMM's roughly as V. The level 4–6 ratio behind the
estimate was measured at 2,562–40,962 vertices, where the direct sum is cheap.
Setup walls: `ld1` 51.079 s, `ld4` 21.353 s, `lf4` 24.285 s (launch start to
the step-2002 line: load, startup checkpoint, first step). Checkpoints are
190,349,432 B each, seven per refined run.

**The compare job against T3's R7 estimate.** T3 estimated about an hour and
about 1 GB. The job took 27:29.70 of `/usr/bin/time` wall (1,649.8 s by the
script's stamps; the script's own clock 1,649.2 s) and 1,475,100 kB peak RSS
(about 1.48 GB). `/usr/bin/time` reports 19,042.95 s user at 1186 % CPU,
so numpy ran threaded on the exclusive node. By phase: headers 8.0 s,
`ld4–lf4` shape 795.4 s, `ld1–ld4` 801.5 s, `c4–ld4` 38.8 s, `c1–c4` 3.6 s.
That is 19,043 CPU-seconds, about 5.3 h on one core, which a login node
would not have given it.

**Decisions taken as given** (from the task prompt, not reopened):
- `sl_compare.py` runs in a batch job, not on the login node:
  `scripts/tuolumne/sl_compare.flux`, 1 node, `-q pbatch`, `-t 120m`,
  `--bank=unm`, `--output=/p/lustre5/stewartj/beatnik/rb/logs/{{name}}.{{jobid}}.log`,
  the BSD-3-Clause/SPDX block, `sl_run.flux`'s preamble (`beatnik_find_repo`,
  `BEATNIK_USE_PROD=1`, resolver sourced before anything else). It runs
  `/usr/tce/bin/python3 -I` on the invocation of "The comparison" (five
  `--run`s, `--stage`, `--out rb/report`, `--reference` at its default) under
  `/usr/bin/time -v`, in the batch shell with no `flux run`, GPU or binding.
  It holds no `git rev-parse` or `beatnik_exe`, and it echoes the md5 of
  `sl_compare.py` (`4de36209…`), `rb_compare.py` (`2ec48d38…`),
  `tests/regression_tests/compare_output.py` (`dfe9536b…`) and the stage's
  `COMMIT`. It was committed (`54587e6`) before submission. The reason for
  pbatch is that T3's estimate of about an hour exceeds pdebug's 45 m cap.
- The summary report goes to `reports/steve_large_rollup.md`, with copies of
  `sl_compare.md` and `sl_compare.json` in `reports/steve_large_rollup/`,
  mirroring `reports/python_vs_beatnik.md`. It is written for Steve and the
  team, takes every number from `rb/report/sl_compare.md` or a launch log, is
  left untracked, and is named in T4's **Fill in:**.
- `rb/runs/`, `rb/restart/` and `rb/stage/` were not written. Nothing was
  rerun or resubmitted, and `sl_compare.py` and `rb_compare.py` are unchanged.

**Findings for the T3 review** (not fixed here, per the T4 prompt):
- `sl_compare.md`'s header line says `Generated … in 1649.2 s (login node).`
  The text is fixed at `sl_compare.py:334`, and its docstring (`:14`) says it
  "runs on the login node". This run was in pbatch. The label is wrong, though
  no number depends on it.
- It does not affect the tables, so T4 did not stop on it.

**Departures from the Do steps.**
- `sl_compare.flux` prints `[sl_compare] jobid = unknown`: `FLUX_JOB_ID` is
  not set in the batch shell. The job ID is in the job log's file name and in
  this entry. The script is left as it ran, so the log matches `54587e6`.
- `sl_compare.flux` is mode 755, while `sl_run.flux` is 644. It is submitted
  with `flux batch`, so the mode does not matter.

**Affects:** none: T4 is the last task. The design's status stays IN
PROGRESS until a `review-task` sweep. The T3 review should see the
`(login node)` label above, and the T4 review the `jobid = unknown` line.

## T2 review

**Verdict:** Passed
**Reviewed:** `2b237c6^..2b237c6`
**Evidence:** implementing session's jobs, output read. Every job ran
`rb/stage/`, whose `COMMIT` (echoed in each job log) names dev `2b237c6`,
production checkout `6389360` and the prefix `inrvs7n` md5s `a9944d9e…`
(`adaptive_mesh_bubble`), `7dd6d6c8…` (`refine_checkpoint`). Scheduler record
(`flux jobs -a`), queue wait / run time:

| Job | Status, rc | Queue wait | Run | Showed |
| --- | --- | --- | --- | --- |
| `f3oSZJo3RFvf` (small run) | COMPLETED 0 | 61 s | 1.17 min | `[rb_compare] b4 rc=0 wall=48.7 end=t_end` |
| `f3oSaVdCoKtB` (refine, k 4) | COMPLETED 0 | 41 s | 37.1 s | last line `… splits=4 V=1889->483074 F=3774->966144 t=3 step=2001 initial_min_edge=0.0031389491248951457` |
| `f3oSaVmqu98j` (`c4`) | COMPLETED 0 | 2 min 1 s | 31.4 s | `[sl_run] c4 rc=0 wall=11.4 end=steps` |
| `f3oSaVvFf4rB` (`c1`) | COMPLETED 0 | 2 min 23 s | 28.4 s | `[sl_run] c1 rc=0 wall=7.9 end=steps` |
| `f3oSbkxVrtnT` (`c4` again) | FAILED 1 | 52 s | 20.4 s | `[sl_run] FAIL: …/rb/runs/c4 already holds checkpoints (*.h5); refusing to mix runs.`, `end=failure`, no launch |

Both directions are present. Re-checked by the reviewer, read-only on the
login node: all 100 small-run progress lines through step 1998 equal
`rb4/noflip/b4.launch.log` in `V`, `F` and `centroid_z` as printed; `c1` and
`c4` each print exactly steps 2002–2051 with `V = 1889` and `dt = 1.50e-03`
on every line; `rb/runs/c4/` holds the seven checkpoints 2001, 2010–2050,
2051. `sl_run.flux` differs from the reviewed `rb_compare_beatnik.flux` only
in the BR argument, the required restart path, the dropped `--t-end`, the
refusal order (both refusals before `mkdir`) and the names; `large.args`
differs from `noflip.args` in exactly the five rows of "The large runs'
arguments". SPDX present, `bash -n` passes, the `beatnik_exe|rev-parse` grep
is empty. No findings.

**Affects:** none

## T3 review

**Verdict:** Passed
**Reviewed:** `e258eec^..e258eec`
**Evidence:** login-node checks re-run by the reviewer (no job; the criterion
needs none), `/usr/tce/bin/python3 -I scripts/tuolumne/sl_compare.py --stage
rb/stage --run c1=rb/runs/c1 --run c4=<dir>` into a scratch `--out`:
`c4=rb/runs/c4` exits 0, `1 pairs compared, 3 skipped; 0 non-finite numbers`,
5.6 s, 270 MB; `c4=rb/t3_check/c4_eps` exits 1 with `argument parity: run c4
(…/c4_eps/c4.launch.log) differs from …/large.args in --eps: 0.05 vs 0.04`
and creates no `--out`; `c4=rb/t3_check/c4_split4` exits 1 naming
`--restart-from …/split4/…, expected …/restart/…` and creates no `--out`.
The `rb_compare.py` diff is the three-line `list_checkpoints` change only;
`sl_compare.py` imports `rb_compare`'s functions and copies none. The T4 job
later ran this file unchanged (md5 `4de36209…` echoed in its log).

1. [nit] `scripts/tuolumne/sl_compare.py:14`, `:334` — the docstring says the
   script "runs on the login node" and the report header hard-codes
   `(login node)`. T4 ran it in pbatch, so `rb/report/sl_compare.md` (and its
   copy in `reports/steve_large_rollup/`) says `in 1649.2 s (login node)`,
   which is false. Rule: code and its output describe what is true
   (CLAUDE.md). No number depends on it. Accepted; dropping the parenthesis
   (or printing the hostname) is a one-line follow-up.

**Affects:** none

## T4j review

**Verdict:** Passed
**Reviewed:** no code (`6c73b2b` touches only `tasks/`)
**Evidence:** submit task, verified without a job. The scheduler knows all
three IDs, each COMPLETED with rc 0: `ld4` `f3oSjRCmtswd` (pdebug, wait 34 s,
run 3.10 min), `ld1` `f3oSjRSop5ew` (pdebug, wait 65 s, run 8.91 min), `lf4`
`f3oSjRhKu3io` (pbatch, wait 99 s, run 4.23 min). The staged `COMMIT` names
`2b237c6`, the last commit that touched anything these jobs read (the later
`e258eec` touches only the comparison scripts); each job log echoes it and the
`split4` md5 `ed1d7438…`, which `MD5SUMS` confirms. The three job copies
differ from `sl_run.flux` only in their `-q`/`-t` lines, and the script reads
only from the stage and the restart path. No rebuild happened. The
`flux batch` in place of `$TASKLOOP_SUBMIT` is recorded in the log with its
reason. No findings.

**Affects:** none

## T4 review

**Verdict:** Passed
**Reviewed:** `54587e6^..54587e6`
**Evidence:** implementing session's job, output read. `f3oSrwEkBbuH`,
`scripts/tuolumne/sl_compare.flux`, pbatch, queue wait 28 s, run 27.9 min,
COMPLETED 0; job log `rb/logs/sl_compare.f3oSrwEkBbuH.log` echoes the md5s of
`sl_compare.py` (`4de36209…`), `rb_compare.py` (`2ec48d38…`) and
`compare_output.py` (`dfe9536b…`), equal to those files at `54587e6` and at
HEAD, and `COMMIT` (`2b237c6`). It ends `4 pairs compared, 0 skipped; 0
non-finite numbers`, `/usr/bin/time` `Exit status: 0`, 27:29.70, 1,475,100 kB.
The three audited runs end `rc=0 … end=steps` in their job logs (read by the
reviewer), so no run needs a stop reason. `rb/report/sl_compare.md` carries
all four pairs, and the log's `## T4` gives the `lf4/ld4` (1.456) and
`ld1/ld4` (3.248) median ratios and the three setup walls. The report copy in
`reports/steve_large_rollup/` is byte-identical to `rb/report/`. SPDX present,
`bash -n` passes, the `beatnik_exe|rev-parse` grep is empty.

1. [nit] `scripts/tuolumne/sl_compare.flux:90` — echoes `${FLUX_JOB_ID:-unknown}`,
   which is unset in a batch shell, so the job log says `jobid = unknown`.
   `sl_run.flux:142` uses `flux getattr jobid`, which works (its logs print
   the ID). The ID is in the log file name, and the log records the departure.
   Accepted.

**Affects:** none

## Sweep

**Verdict:** Passed
**Reviewed:** `8d9fed6^..54587e6`
**Evidence:** the feature adds no `regression` or `milestone` member (only the
`unit`-tier `Beatnik_Example_02_refine_checkpoint_help`), so its end-to-end
evidence is the five restarts and the comparison: `ld4` `f3oSjRCmtswd`, `ld1`
`f3oSjRSop5ew`, `lf4` `f3oSjRhKu3io` (each `rc=0 … end=steps`, staged
`COMMIT` `2b237c6`, the last code commit any of them read) and `sl_compare`
`f3oSrwEkBbuH` (exit 0, `4 pairs compared, 0 skipped`, scripts at `54587e6`
by md5), read as recorded in the `## T2`–`## T4` reviews. Cross-task checks:
`git diff --stat 8d9fed6^ 54587e6 -- src tests` is empty; no task has a
**Removes:**; everything added is used (`refine_checkpoint` by
`sl_refine.flux`, `sl_refine.flux` and `sl_run.flux` by T2/T4j, `large.args`
by every restart, `list_checkpoints`' `ext` by `sl_compare.py`,
`sl_compare.py` by `sl_compare.flux`); SPDX in every new file; `bash -n` of
each `sl_*.flux` passes; the `beatnik_exe|rev-parse` grep over them is empty;
no `tasks/steve-large-rollup_*.md` prompt file remains. The mechanical pass
over the whole range gave only the two candidates the T1 review dismissed.
Conventions are applied alike across tasks: every batch script exports
`BEATNIK_USE_PROD=1` and sources the resolver first, and every job echoes
`COMMIT`. `sl_compare.flux` runs the comparison scripts from the checkout,
with their md5s echoed, as T4's **Fill in** specifies. The design's Current
state matches the code; its Known risks still read as open, so their
outcomes (from T4's **Met.**) are recorded there with the status change.

The T3 and T4 review nits (`(login node)` label, `jobid = unknown`) stand as
accepted.

**Affects:** none
