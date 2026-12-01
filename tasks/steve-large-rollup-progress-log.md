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
