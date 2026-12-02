# Large roll-up benchmark — a refined restart of the rising bubble at t = 3.0

**Status:** COMPLETE

## Problem

The rising-bubble benchmark of
[rising_bubble_python_beatnik.md](rising_bubble_python_beatnik.md) (`noflip`
variant: lat/lon sphere of 1,514 vertices, `A = 0.2`, `eps = 0.04`,
`--remesh-h-min 0.006`, `--remesh-max-splits 800`, direct sum) has only about
1,900 vertices at `t = 3.0` (b1 noflip, `step 1998 t=2.9970 V=1887`,
`/p/lustre5/stewartj/beatnik/rb1/noflip/b1.launch.log`). Growing a run to
200,000+ vertices from `t = 0` is slow, because the adaptive time step scales
with the shortest edge. An FMM benchmark does not need to start at `t = 0`.
The plan here is to restart late in the roll-up, from a uniformly refined copy
of the `t = 3.0` state. With `eps = 0.04` fixed, refinement resolves the same
problem more finely without changing it. The vertices are already concentrated
in the skirt, which is the realistic case for an adaptive tree.

**End state.** A report under `/p/lustre5/stewartj/beatnik/rb/report/`, with
these runs, all restarted from one `t = 3.0` state and each advanced **50
steps**:

| Run | Mesh at restart | BR | Ranks |
| --- | --- | --- | --- |
| `ld4` | refined, 4 splits (about 483,100 vertices) | direct | 4 |
| `lf4` | refined, 4 splits | Canopy FMM | 4 |
| `ld1` | refined, 4 splits | direct | 1 |
| `c4` | unrefined (1,889 vertices) | direct | 4 |
| `c1` | unrefined | direct | 1 |

The report carries the same metrics as `rb_report/rb_compare.md`:
progress-line scalars, shape and roll-up observables, wall time and s/step.
It covers the pairs `ld4–lf4` (the FMM's error), `ld1–ld4` (the rank-count
floor), `c4–ld4` (what refinement changes) and `c1–c4` (the coarse rank-count
floor). It also states FMM-over-direct and np4-over-np1 wall ratios.

**Out of scope:**

- Any change to `src/`. The new code is one example executable (T1) and
  scripts.
- Remeshing or AMR during the large runs (Approach, "Fixed connectivity").
- Tuning the FMM. Every FMM run uses `FmmParams`' defaults, written out.
- Running past 50 steps, or to `t = 3.5`.
- The Python reference. Nothing here runs it.
- A Beatnik-side test or any change to a ctest tier or the gate.

## Approach

**One small run, one refine, five 50-step restarts, one comparison.**

1. **Small run (T2).** Run the `noflip` configuration from `t = 0` to
   `--t-end 3.0`, direct sum, np4. Its time runs `4.843e-9` behind
   `step × 1.5e-3` from step 1941 on (`rb1/noflip`, `rb4/noflip` checkpoints:
   step 2001 is at `t = 3.001499995156692`), so step 2000 ends at
   `t ≈ 2.99999999516`, short of the stop test `t ≥ t_end − 1e-14`
   ([src/Beatnik_Solver.hpp:359-360](../src/Beatnik_Solver.hpp#L359-L360)).
   Step 2001 then takes `dt` clamped to `t_end − t ≈ 4.8e-9`
   ([:436-437](../src/Beatnik_Solver.hpp#L436-L437)) and lands on
   `t = 3.0`. Step 2001 is also a remesh step (`2001 % 3 = 0`). Its final
   checkpoint, `checkpoint_t00003p000000_step0002001.h5`, is the restart
   state, at step 2001.
2. **Restart directory (T2).** That file is copied into
   `/p/lustre5/stewartj/beatnik/rb/restart/`. The refine tool (T1) writes the
   4-split copy into `rb/restart/split4/`. Nothing else writes there, so
   both files can be reused by any number of restart jobs.
3. **Five restarts** of 50 steps each, each into its own directory
   `rb/runs/<tag>/` (T2: `c1`, `c4`; T4j: `ld1`, `ld4`, `lf4`).
4. **Compare** with `scripts/tuolumne/sl_compare.py` (T3, T4).

### Uniform refinement: the refine tool

Beatnik has no tool that refines a checkpoint, and the reference's Python
writes `.npz`, which `RestartReader` does not read. So T1 adds a second
executable to example 02, `refine_checkpoint`. It loads a checkpoint, splits
every edge `k` times, and writes a checkpoint the driver restarts from.

- **Load.** Exactly as `Solver::setup` does on a restart
  ([src/Beatnik_Solver.hpp:245-254](../src/Beatnik_Solver.hpp#L245-L254)):
  build one `CheckpointIO( comm, <output dir>, <prefix> )` and call
  `RestartReader::load( io, input, mesh, state )`
  ([src/Beatnik_Restart.hpp:203-237](../src/Beatnik_Restart.hpp#L203-L237)).
  `SurfaceState` is constructed with the model from `io.readHeader( input )`,
  because `load` throws on a model mismatch (`:206-214`). The reader does not
  depend on rank count: Tessera's reader re-partitions on load
  (`../tessera/src/Tessera_HDF5Reader.hpp:48`, `:65`).
- **Split.** `k` calls of `SurfaceMesh::splitEdges( mask )` with a mask of all
  ones, sized `ownedEdgeCount()`
  ([src/Beatnik_MeshInterface.hpp:1620-1634](../src/Beatnik_MeshInterface.hpp#L1620-L1634)).
  This is the Remesh-family edit Beatnik already uses. Every face becomes four
  (`|S| = 3`), and the result is conforming. Vertex user fields (`potential`,
  material position `u2`) at each midpoint are the linear average of the
  endpoints, through Tessera's `DefaultRefinePolicy`
  ([src/Beatnik_MeshInterface.hpp:74-102](../src/Beatnik_MeshInterface.hpp#L74-L102)).
  Old vertices keep their values. Face user fields are inherited verbatim and
  then re-based by `AdaptiveMesh::resetReferenceState` when the driver
  restarts ([src/Beatnik_Solver.hpp:294-306](../src/Beatnik_Solver.hpp#L294-L306)).
- **Counts.** On a closed genus-0 surface one pass maps `V → 4V − 6`,
  `F → 4F`. From `V = 1887`, `F = 3770`, four passes give `V = 482,562`,
  `F = 965,120`. The tool checks each pass against these relations and fails
  loudly on a mismatch.
- **Geometry.** Midpoint subdivision of flat triangles leaves the
  piecewise-flat surface unchanged. So area and enclosed volume are preserved
  to round-off, and the minimum edge length halves exactly each pass. The new
  interior edges are midsegments, half of the third side.
- **Header.** `time`, `step`, `initial_volume` and `initial_min_edge` are
  copied from the loaded `RestartState`, never recomputed. `initial_min_edge`
  is the `t = 0` value `h0_min = 3.14e-3` (`minEdge=0.00314` at step 1), and
  the adaptive `dt` is measured against it
  ([src/Beatnik_TimeIntegrator.hpp:228-276](../src/Beatnik_TimeIntegrator.hpp#L228-L276)).
- **Write.** `io.write( header, mesh )`
  ([src/Beatnik_IOInterface.hpp:778](../src/Beatnik_IOInterface.hpp#L778)),
  with the header filled as `Solver::writeCheckpoint` fills it
  ([src/Beatnik_Solver.hpp:1057-1075](../src/Beatnik_Solver.hpp#L1057-L1075)).

Command line:

```
refine_checkpoint --input <checkpoint.h5> --output-dir <dir> --splits <k> [--prefix <name>]
```

`--prefix` defaults to `checkpoint`, the driver's own default. The tool exits
non-zero, with a message naming the problem, in these cases:

- the input file is missing or unreadable;
- `k < 1`;
- `--output-dir` already holds a `*.h5`;
- any pass breaks `V → 4V − 6` or `F → 4F`.

Its last line on rank 0 is
`[refine_checkpoint] in=<path> out=<path> splits=<k> V=<V0>-><Vk> F=<F0>-><Fk> t=<t> step=<n> initial_min_edge=<h0>`.

### The large runs' arguments, and why they differ from the small run's

`rb/stage/small.args` is `scripts/tuolumne/rb_compare/noflip.args` verbatim.
`rb/stage/large.args` is the same file with exactly these edits, and no
others:

| Option | small | large | Reason |
| --- | --- | --- | --- |
| `--dt-edge-power` | absent (1) | `2` | Viscosity is explicit. large_rollup P1b found blow-up at `dt·μ/h_min² ≈ 0.5` (`tasks/large_rollup.md` "Level-7 np4 direct cost", line 355). After 4 splits, `minEdge = 0.0115/16 = 7.2e-4`. With power 1, `dt = 1.5e-3 × (7.2e-4/3.14e-3) = 3.4e-4` and `dt·μ/h² ≈ 1.3`. With power 2, `dt = 1.5e-3 × 0.229² ≈ 7.9e-5` and `dt·μ/h² ≈ 0.30`. |
| `--dynamic-remesh` | on | `--no-dynamic-remesh --refine-every 0` | Fixed connectivity (below). |
| `--steps` | `1000000` | `50` | 50-step benchmark. |
| `--progress-time-interval` | `0.03` | `1e-12` | A progress line every step: 50 steps cover only about `4e-3` of physical time. The throttle is `step == 1 ∨ step % (steps/10) == 0 ∨ Δt ≥ interval` ([src/Beatnik_Solver.hpp:1022-1030](../src/Beatnik_Solver.hpp#L1022-L1030)). |
| `--checkpoint-every-time` | `0.03` | `0` and `--checkpoint-every-steps 10` | Checkpoints fall at `step % 10 == 0` ([src/Beatnik_Solver.hpp:672-683](../src/Beatnik_Solver.hpp#L672-L683)). From the step-2001 restart that is seven: step 2001 (startup), steps 2010–2050, and step 2051 (final). |

Physics (`--A --g --eps --kernel-blob-mode --mu --viscosity-mode
--source-quadrature --dt --min-dt --max-sheet-dt-product`) and every remesh
option stay identical. The remesh options are inert under
`--no-dynamic-remesh`. `--isotropic-cleanup` runs only after a remesh
([src/Beatnik_Solver.hpp:563-572](../src/Beatnik_Solver.hpp#L563-L572)), so it
is inert as well.

**Fixed connectivity.** With the small run's remesh settings, nearly every
refined edge falls below the collapse threshold
`0.15·max(h_target, 0.006) ≥ 9e-4`
([src/Beatnik_DynamicRemesh.hpp:198-200](../src/Beatnik_DynamicRemesh.hpp#L198-L200)).
The remesher would then collapse up to 120 edges every 3 steps and undo the
refinement unevenly. Remeshing also dominates cost at large `V`: 35 s/step at
136,952 vertices, 97 % of it outside the BR sum (`tasks/large_rollup.md:472-474`).
FMM with a changing vertex count has never been run
(`tasks/large_rollup.md:63-69`). Under `--no-dynamic-remesh` the indicator AMR
runs instead unless `--refine-every 0`
([src/Beatnik_Solver.hpp:458-461](../src/Beatnik_Solver.hpp#L458-L461)). Its
default is 5, so `--refine-every 0` is required. The milestone FMM test freezes
connectivity the same way (`p.dynamic_remesh = false; p.amr.refine_every = 0`,
`tests/regression_tests/Beatnik_Test_Milestone0Fmm.cpp:1059-1063`).

**The coarse controls `c1`, `c4`** run `large.args` from the unrefined file.
There `minEdge = 0.0115 > h0_min`, so `dt = 1.5e-3` (the ratio is capped at
1), and 50 steps reach `t = 3.075`. The refined runs reach about `t = 3.004`.
Pairs are matched in physical time over the common interval.

**FMM settings.** `lf4` appends
`--br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3
--br-treecode-ncrit 64`. These are `FmmParams`' defaults
([src/Beatnik_Params.hpp:195](../src/Beatnik_Params.hpp#L195), `:230`, `:257`),
written out so the launch log shows them. At 483,074 vertices the far field is
live (`N ≫ 6720`,
[examples/02_adaptive_mesh_bubble/InputFile.hpp:490-494](../examples/02_adaptive_mesh_bubble/InputFile.hpp#L490-L494)).

### Cost estimates

- **Direct sum at 483,074 vertices.** The only measurement above 41k is
  an estimate: 0.108 s/step at 40,962 vertices on HIP np1
  (`tasks/large_rollup.md:256-260`; multi-rank scaling above 41k is
  unmeasured). Scaled by `(483,074/40,962)² ≈ 139`, that gives about
  15 s/step on np1. On np4 the ring
  ([src/Beatnik_BRSolverDirect.hpp:100-106](../src/Beatnik_BRSolverDirect.hpp#L100-L106))
  gives about 4 s/step if it scales. So `ld1` is about 13 min and `ld4` about
  4 min, plus restart load and checkpoints.
- **FMM.** Canopy has measured 15–40× slower than direct per step at levels
  4–6 (`tasks/large_rollup.md:60-63`). At about 4 s/step direct, `lf4` would
  take 50–135 min. No measurement exists at this size (R2).
- **Coarse controls.** Under a minute each (0.024–0.028 s/step at 1,900–2,700
  vertices, `rising_bubble_python_beatnik.md` "Beatnik runs fit pdebug").
- **Checkpoints.** About 16.2 MB at 40,962 vertices
  (`tasks/large_rollup.md:143`), so about 190 MB at 483,074. Seven per refined
  run.

| Job | Queue, `-t` | Why |
| --- | --- | --- |
| small run, refine, `c1`, `c4` | pdebug, 15m | minutes each |
| `ld4` | pdebug, 30m | about 4 min estimated |
| `ld1` | pdebug, 45m | about 13 min estimated; pdebug allows ≤ 45m on 1–2 nodes (`systems/tuolumne/claude.md`, "Choosing a queue") |
| `lf4` | pbatch, 240m | 50–135 min estimated, with no measurement at this size |

Every launch is capped at `flux job timeleft − 600 s` with `flux run -t`, as in
`rb_compare_beatnik.flux`. A run that hits the cap writes its last finite state
(`Solver::finalize`, [src/Beatnik_Solver.hpp:390-394](../src/Beatnik_Solver.hpp#L390-L394)) and is
compared up to its last step (R2).

### Production env, staged copy

Every run uses the **production** env (`BEATNIK_USE_PROD=1`:
`profiling_level=1`, canopy `~profiling`), so walls are not inflated by
level-2 timers ([systems/tuolumne/claude.md](../systems/tuolumne/claude.md)
§1). T1's tool must be in the production install, so T2 fast-forwards the
production checkout `~/spack_envs/tuolumne_beatnik_production/beatnik` and
runs the production `spack install` (HIPCC flags cleared, systems doc §3).
This happens only after `flux jobs` shows no production job live, pasted into
the log. That needs `spack install` authority, which the task loop's policy
does not grant an agent, so the user runs it or widens the policy.

Everything a job executes or reads is staged into
`/p/lustre5/stewartj/beatnik/rb/stage/`:

```
rb/stage/
  COMMIT        dev HEAD, production-checkout HEAD, `spack find -lv beatnik canopy`
                (prod env), md5 of each staged binary, staged_at
  bin/adaptive_mesh_bubble   bin/refine_checkpoint   copied from the production install prefix,
                `spack location -i beatnik` in the prod env (recorded in COMMIT)
  small.args  large.args
  jobs/         the job files actually submitted
```

The rest of `rb/`:

```
rb/logs/                 job logs ({{name}}.{{jobid}}.log)
rb/small/                the small run, t 0 → 3.0
rb/restart/              checkpoint_t00003p000000_step0002001.h5  (copy of the small run's final file)
                         MD5SUMS
rb/restart/split4/       refine_checkpoint's output (4 splits) and refine.log
rb/runs/{c1,c4,ld1,ld4,lf4}/   one 50-step restart each
rb/report/               sl_compare.{md,json}
```

`rb/restart/` is written only by T2 and is read-only afterwards. `MD5SUMS`
holds the md5 of both restart files, and every restart job's log echoes the
md5 of its `--restart-from` file.

**Scripts.**

- The small run uses the existing
  [scripts/tuolumne/rb_compare_beatnik.flux](../scripts/tuolumne/rb_compare_beatnik.flux)
  unchanged: `<rb/stage/small.args> 4 <rb/small> 3.0 b4`. It takes its stage
  (binary, `COMMIT`) from the args file's directory, so it runs `rb/stage/`'s
  binary.
- The refine job is `scripts/tuolumne/sl_refine.flux`:
  `<stage> <input.h5> <out dir> <k>`.
- The restarts use `scripts/tuolumne/sl_run.flux`:
  `<args file> <np> <br: direct|fmm> <out> <tag> <restart path>`. It is
  `rb_compare_beatnik.flux` with three changes: the BR argument (and the FMM
  flags above for `fmm`), no `--t-end`, and a required restart path. Its first
  launch-log line is
  `<epoch> [sl_run] <tag> start=<epoch> np=<n> nodes=1 br=<br> args: <full argument list>`.
  Its summary is `[sl_run] <tag> rc=<rc> wall=<s> end=<steps|cap|solver_stop|failure>`.

Jobs go through `"$TASKLOOP_SUBMIT" --purpose "<why>" <job file> -- <args>`.
That wrapper reads queue and walltime only from `# flux:` directives, so each
queue/walltime combination is its own copy in `rb/stage/jobs/`, named for them
(`sl_run.pbatch-240m.flux`), and differs from the committed script only in its
`-q`/`-t` lines. Submit from the repository root; the scripts find the checkout
from `PWD`.

### The comparison

`scripts/tuolumne/sl_compare.py` imports `rb_compare.py`'s parsing and
measurement functions and does not copy them: `split_options`,
`options_dict`, `parse_progress`, `Checkpoints`, `scalar_pair`, `shape_pair`,
`raycast`, `centroid`, `face_areas`
([scripts/tuolumne/rb_compare.py](../scripts/tuolumne/rb_compare.py)). It
replaces the fixed tag set (`TAGS`, `ACCURACY_PAIRS`, `:86-89`), the
first-line regex (`FIRST_LINE`, `:119-121`) and the wall section. It has its
own launch-log reader, because `rb_compare.read_launch_log` (`:191-288`) is
bound to `FIRST_LINE`, `EXPECTED_RANKS` and `EXPECTED_BR`.

`Checkpoints.__init__` lists files through `list_checkpoints` (`:345-352`),
which picks `.h5` only for the tags in `BEATNIK_TAGS = ("b1", "b4")` and
`.npz` otherwise. So `list_checkpoints` takes the extension from
`run.get("ext")` when the run dict sets it, and from the tag rule otherwise.
`rb_compare`'s own run dicts set no `ext`, so its behaviour is unchanged.
`sl_compare.py`'s run dicts set `ext="h5"`.

`--reference <dir>` names the reference checkout that holds
`zmodel3d/rollup_observables.py` and `zmodel3d/mesh_solver.py`. It defaults to
`/p/lustre5/stewartj/beatnik/rb_stage/reference`, because `rb/stage/` holds
no `reference/`. The report records the directory used. It is invoked as

```
/usr/tce/bin/python3 -I scripts/tuolumne/sl_compare.py \
    --stage /p/lustre5/stewartj/beatnik/rb/stage \
    --run c1=<dir> --run c4=<dir> --run ld1=<dir> --run ld4=<dir> --run lf4=<dir> \
    --out /p/lustre5/stewartj/beatnik/rb/report
```

- **Cut.** A run is compared up to its last finite step (R1, R2): it is cut
  at the first progress line with a non-finite scalar, or at a `nonfinite`
  stop line, whichever is earlier. `rb_compare`'s other cuts (a tenfold rise
  in `max|S|`, `dt` at `--min-dt`) do not apply.

- **Scalars** from the progress lines, parsed by key: `centroid_z`, `zmax`,
  `volRel`, `max|S|`, `V`, `F`, `minQ`, `minEdge`, `dt`. Interpolated onto the
  union of both runs' times over the common interval.
- **Shape and roll-up** from checkpoints paired by nearest time, `|Δt|` beside
  each row: area, volume, rise, center, the reference's `rollup_observables`,
  `dr` max/rms, rays missed. These are the same columns as
  `rb_report/rb_compare.md`. `shape_pair` runs with the pair's first-named
  run as A and tolerance 0 (`--checkpoint-every-time` is 0 in `large.args`),
  so only A's checkpoints inside B's time span get a row. `ld1–ld4` pairs
  all seven checkpoints. `ld4–lf4` pairs six: `lf4`'s step-2051 file
  (`t = 3.003934`) ends before `ld4`'s (`3.003935`), so `ld4`'s step 2051 has
  no row. `c4–ld4` has only the `t = 3.0` row,
  because `c4`'s later checkpoints lie past `ld4`'s last time.
- **Pairs:** `ld4–lf4`, `ld1–ld4`, `c4–ld4`, `c1–c4`. A pair with a member
  absent is skipped and listed.
- **Wall time.** Every number comes from the epoch stamps.
  - per run: setup wall (launch start to the first progress line, step 2002,
    which includes the restart load, the startup checkpoint and the first
    step); s/step as the median and the mean of the per-step intervals from
    the second progress line on; wall to the last step; steps reached; peak
    `rss_kb`;
  - ratios: `lf4/ld4` and `ld1/ld4` of median s/step and of wall to the last
    common step.
  - A restart's steps start at 2001, so s/step uses `step − step_0`.
    `rb_compare.run_wall`'s `wall/step` would be wrong here.
- **Argument parity**, loud: after removing `--br-approximation`, the three
  `--br-treecode-*` flags, `--checkpoint-dir`, `--output` and
  `--restart-from`, every run's argument list must equal `large.args`. Every
  `ld*`/`lf4` run's `--restart-from` must name the `split4` file, and every
  `c*` run's the coarse file.
- **Hardware line:** MI300A, one GPU per rank, one node.

The report draws no pass/fail line. Its readings are:

- `ld4–lf4` against `ld1–ld4`, the FMM error against the rank floor. For
  context, the milestone FMM claim is `τ_A = 1.5e-3` relative velocity at
  level 4 (CLAUDE.md, "The FMM members may now FAIL").
- `c4–ld4` against `c1–c4`, i.e. refinement against the floor (R4).

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| Every new file carries the BSD-3-Clause block with `SPDX-License-Identifier: BSD-3-Clause` in its comment style | Project header rule (CLAUDE.md) | `grep -L SPDX-License-Identifier` over the new files prints nothing |
| No file under `src/` or `tests/` changes; `examples/` gains only `refine_checkpoint.cpp` and its CMake lines; `rb_compare.py` changes only in `list_checkpoints`' extension choice | The tool composes existing API; a defect found is its own task; `rb_compare.py` is reviewed and keeps its behaviour | `git diff --stat` of each task; `git diff scripts/tuolumne/rb_compare.py` touches only `list_checkpoints` |
| The refine tool uses `RestartReader::load`, `SurfaceMesh::splitEdges` and `CheckpointIO::write` and reimplements none of them; it names no Tessera function directly | One load/split/write path, shared with the solver | `grep -n 'Tessera::' examples/02_adaptive_mesh_bubble/refine_checkpoint.cpp` prints nothing |
| The tool copies `time`, `step`, `initial_volume`, `initial_min_edge` from the loaded `RestartState`, never recomputing them | `dt` is measured against `t = 0`'s `h0_min`; volume drift against `t = 0`'s volume | by reading; T1's exit compares headers |
| Loud failure: missing input, `k < 1`, a populated output dir, or a count mismatch throws with the offending value named, and the tool exits non-zero with every rank agreeing (`MPI_Allreduce` of the status, as in `adaptive_mesh_bubble.cpp:254-258`) | A wrong refined file would yield a plausible run of the wrong thing | T1's exit criterion exercises two of them |
| Kokkos: the tool's Views live in a scope closed before `Kokkos::finalize()`; MPI init before Kokkos | Same lifetime rule as the driver (`adaptive_mesh_bubble.cpp:173-177`) | by reading |
| Collectives: every rank calls `load`, each `splitEdges`, the count reductions and `write` the same number of times; no branch on a rank-local count | `splitEdges` and `write` are collective | by reading; T1 runs at np 4 |
| The new executable is registered and installed like `adaptive_mesh_bubble`: `add_executable`, `target_link_libraries(... Beatnik)`, `install` under `Beatnik_INSTALL_EXAMPLES`, and a `unit`-labelled `--help` ctest | Example CMake convention (`examples/02_adaptive_mesh_bubble/CMakeLists.txt`) | by reading the CMake diff |
| README's `02_adaptive_mesh_bubble` section documents `refine_checkpoint`'s arguments | An example's accepted arguments live in README (CLAUDE.md) | `grep -n refine_checkpoint README.md` |
| Each batch script exports `BEATNIK_USE_PROD=1`, then sources `scripts/lib/beatnik_env.sh` before any other work but `beatnik_find_repo` | Resolver-first rule; production env | by reading |
| Jobs read only from `rb/stage/` and `rb/restart/` (T1's check jobs read the dev stage `rb/t1_check/stage/`, same layout, in their place): no `beatnik_exe`, no view path, no `git rev-parse` in a job | The checkout and env may move between submission and start | `grep -nE 'beatnik_exe\|rev-parse' scripts/tuolumne/sl_*.flux` prints nothing |
| Every launch-log line is prefixed with `date +%s.%N` | Wall time comes from the stamps | `head -1` of any `*.launch.log` starts with an epoch |
| A script refuses an output directory that already holds checkpoints | Never mix two runs' files | T2's refusal check |
| Solver arguments come only from the args file; `sl_run.flux` appends only BR flags, `--checkpoint-dir`, `--output`, `--restart-from` | Every run sees the same physics | `sl_compare.py`'s parity check |
| `sl_compare.py` runs as `/usr/tce/bin/python3 -I` and adds only `scripts/tuolumne`, the `--reference` directory and `tests/regression_tests` to `sys.path` | `-I` keeps the cwd off the import path; `rollup_observables` lives in the staged reference | by reading |
| No production `spack install` while any production job is live or any of this design's jobs is queued or running | A reinstall under a live job SIGBUSes it (CLAUDE.md) | `flux jobs` pasted into the log before the install |
| Formatter never run | CLAUDE.md | the diff shows no reflow of untouched lines |

### Deliberate deviations

- **The large runs do not remesh**, unlike the small run: `--no-dynamic-remesh
  --refine-every 0` (Approach, "Fixed connectivity").
- **`--dt-edge-power 2`** in the large runs only. The coarse controls carry it
  too, where it changes nothing (`dt = 1.5e-3`).
- **50 steps, not a physical end time.** About `t = 3.0 → 3.004` refined and
  `3.0 → 3.075` coarse. The benchmark measures cost and FMM error on the
  refined state, not the roll-up's evolution.
- **`refine_checkpoint` interpolates positions linearly.** Refined vertices
  lie on the coarse piecewise-flat surface, not on a smooth reconstruction of
  it. So the refined run starts from the coarse run's exact geometry (R4).

## Current state

- Example 02 builds two executables, `adaptive_mesh_bubble` and
  `refine_checkpoint`
  ([examples/02_adaptive_mesh_bubble/CMakeLists.txt](../examples/02_adaptive_mesh_bubble/CMakeLists.txt)).
  `refine_checkpoint` splits every edge of a checkpoint `k` times through
  `SurfaceMesh::splitEdges` with an all-ones mask.
- The driver restarts with `--restart-from <h5>` through `RestartReader::load`.
  A failure to load throws before the mesh is read and never falls back to a
  cold start ([src/Beatnik_Restart.hpp:184-198](../src/Beatnik_Restart.hpp#L184-L198)).
- FMM (`--br-approximation fmm`) has run at fixed connectivity at 483,074
  vertices (`lf4`): 50 steps at 4.137 s/step median on np 4, 1.456× the
  direct sum (`ld4`, 2.841 s/step). At that size Canopy's M2L operator table
  fills its 32,768-key cap and the remaining pairs take the per-pair fallback
  path; the launch log warns once per rank per BR evaluation.
- `scripts/tuolumne/rb_compare_beatnik.flux` and `rb_compare.py` exist and are
  reviewed (`rising_bubble_python_beatnik-progress-log.md`, `## Sweep`).
  `rb_compare.py`'s tag set is fixed to `b1 b4 pd pt`; its
  `list_checkpoints` takes the extension from a run dict's `ext` when set.
- `scripts/tuolumne/sl_compare.py` compares `c1 c4 ld1 ld4 lf4` per "The
  comparison". `scripts/tuolumne/sl_compare.flux` runs it on all five in a
  pbatch job (about 27.5 min, 1.48 GB peak RSS).
- The production install (`inrvs7n`, prefix
  `beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt`) is built from production
  checkout `6389360` and holds both executables (`adaptive_mesh_bubble` md5
  `a9944d9e…`, `refine_checkpoint` md5 `7dd6d6c8…`).
- `/p/lustre5/stewartj/beatnik/rb/` holds `stage/` (both binaries from that
  prefix, `COMMIT`, `small.args`, `large.args`, `jobs/`), `logs/`, `small/`
  (the `t = 0 → 3.0` run), `restart/`, `runs/{c1,c4,ld1,ld4,lf4}` (each
  50 steps, `end=steps`), `report/` (`sl_compare.{md,json}`, all four pairs),
  T1's `t1_check/` and T3's `t3_check/` (the passing report and the two
  edited `c4` copies). The summary for Steve and the team is
  `reports/steve_large_rollup.md` (untracked), with copies of the report in
  `reports/steve_large_rollup/`.
- The restart state is `rb/restart/checkpoint_t00003p000000_step0002001.h5`:
  `t = 3.0`, step 2001, `V0 = 1889`, `F0 = 3774`. Step 2001 is a remesh step,
  so `V0` is two more than the step-1998 progress line's `V = 1887`.
  `rb/restart/split4/` holds its 4-split copy under the same file name,
  `V = 483,074`, `F = 966,144`, 190 MB. `rb/restart/MD5SUMS` holds both md5s.

## Progress log

Consult [steve-large-rollup-progress-log.md](steve-large-rollup-progress-log.md)
before implementing a task, changing a script's interface, or reopening a
question this design treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

### T1 — `refine_checkpoint`, proven on an existing checkpoint — **DONE**

**Depends on:** none.

**Fill in:**
- `examples/02_adaptive_mesh_bubble/refine_checkpoint.cpp`: the tool of
  "Uniform refinement: the refine tool". Types are the solver's
  (`src/Beatnik_Solver.hpp:174-181`): `SurfaceMesh`, `SurfaceState`,
  `CheckpointIO`, `RestartReader` on `Kokkos::DefaultExecutionSpace`. Global
  counts come from `globalVertexCount()` / `globalFaceCount()`
  ([src/Beatnik_MeshInterface.hpp:1150-1170](../src/Beatnik_MeshInterface.hpp#L1150-L1170)).
  The file comment states units (lengths in the checkpoint's units), the
  `V → 4V − 6` relation and its genus-0 assumption, and that positions and
  fields are linearly interpolated.
- `examples/02_adaptive_mesh_bubble/CMakeLists.txt`: the target, link,
  install and a `unit`-labelled `--help` test, mirroring `adaptive_mesh_bubble`.
- `README.md`, `#### 02_adaptive_mesh_bubble`: the tool's arguments and
  summary line.
- `scripts/tuolumne/sl_refine.flux`: arguments `<stage> <input.h5> <out dir>
  <k>`; it runs `<stage>/bin/refine_checkpoint` under `flux run --ntasks=4
  --nodes=1 --gpus-per-task=1`, epoch-prefixes its output into
  `<out dir>/refine.log` and echoes `COMMIT` and the input's md5. Directives:
  1 node, `-q pdebug`, `-t 15m`, `--bank=unm`,
  `--output=/p/lustre5/stewartj/beatnik/rb/logs/{{name}}.{{jobid}}.log`. It
  runs `<stage>/bin/refine_checkpoint` and nothing else. It makes no
  populated-directory or `k` check of its own, so the refusals are the tool's.

**Removes:** nothing.

**Reference:** `src/Beatnik_Solver.hpp:241-306` (load and re-base),
`:1057-1075` (header); `src/Beatnik_Restart.hpp:203-237`;
`src/Beatnik_MeshInterface.hpp:1554-1634`;
`examples/02_adaptive_mesh_bubble/adaptive_mesh_bubble.cpp:161-262`
(init/finalize/exit-status shape).

**Do:**
1. Write the tool, CMake, README, script. Dev `spack install` (spack mode;
   HIPCC flags cleared).
2. Stage the dev view's `adaptive_mesh_bubble` and `refine_checkpoint` into
   `/p/lustre5/stewartj/beatnik/rb/t1_check/stage/bin/`, beside a `COMMIT`
   (dev HEAD, `spack find -lv beatnik canopy` for the dev env, md5 of each
   binary), `t1.args` (`scripts/tuolumne/rb_compare/noflip.args` followed by
   `--no-dynamic-remesh --refine-every 0 --dt-edge-power 2 --steps 2`) and
   `jobs/` holding the copies submitted. Then submit six pdebug jobs, each
   separately, with input
   `/p/lustre5/stewartj/beatnik/rb1/noflip/checkpoint_t00003p001500_step0002001.h5`
   and all outputs under `/p/lustre5/stewartj/beatnik/rb/t1_check/`:
   a. `sl_refine.flux` with `1` into `s1/`, and with `2` into `s2/`;
   b. `sl_refine.flux` with `0` into `bad0/`, and, once (a) has finished,
      with `1` into `s1/` again (populated);
   c. once `s2/` holds its file, `rb_compare_beatnik.flux` (unchanged) from
      a pdebug-15m copy in `t1_check/stage/jobs/`, with arguments
      `t1_check/stage/t1.args 4 t1_check/run_s2 4.0 s2 <s2's .h5>`. The
      script appends `--br-approximation direct --checkpoint-dir <out>
      --output <out>/unused.mp4 --t-end 4.0 --restart-from <s2's .h5>`;
      `--steps 2` ends the run before `t_end`.
3. A short `python3 -I` check (inline in the log, not committed) loads the
   input and `s1`/`s2` files through `tests/regression_tests/compare_output.py`
   `load_any`.

**Exit criterion:**
- `s1` and `s2` each print the summary line, with `V` `V0 → 4V0−6` and
  `16V0−30`, and `F` `F0 → 4F0`, `16F0`.
- Their headers equal the input's in `time`, `step`, `initial_volume` and
  `initial_min_edge` exactly.
- Total area and enclosed volume match the input's to relative `1e-12`.
- `minEdge(s2) = minEdge(input)/4` to relative `1e-12`.
- Every input vertex position appears in `s2` with its `potential` bit-equal.
- Run 2c prints `[rb_compare] s2 rc=0 … end=t_end` (the launch exited 0),
  and its step-1 progress line shows `V = 16V0−30`.
- The failure directions: `--splits 0` exits non-zero naming `--splits`, the
  repeated `s1` exits non-zero naming the populated directory, and neither
  writes an `.h5`.

**Met.** Code in `8d9fed6`. The input
(`rb1/noflip/checkpoint_t00003p001500_step0002001.h5`) has `V0 = 1889`,
`F0 = 3774` (`E = 5661`, `χ = 2`). Six pdebug jobs, each in the expected
direction (IDs, paths and the Python check are in the progress log, `## T1`):
`s1` printed `V=1889->7550 F=3774->15096` and `s2`
`V=1889->30194 F=3774->60384` (`4V0−6`, `16V0−30`, `4F0`, `16F0`), each
with `t=3.0014999951566921 step=2001 initial_min_edge=0.0031389491248951457`.
Read back through `compare_output.load_any`, both files' `state_model`, `time`,
`step`, `initial_volume` and `initial_min_edge` equal the input's exactly.
Total area matches to relative `1.3e-16` (`s1` and `s2`), enclosed volume to
`0` (`s1`) and `6.4e-16` (`s2`). The `minEdge` ratio to the input is
`0.49999999999999706` (`s1`) and `0.24999999999999528` (`s2`, relative error
`1.9e-14` against `1/4`). All 1889 input vertices appear in `s2` at bit-equal
positions, each with a bit-equal `potential`. Run 2c printed
`[rb_compare] s2 rc=0 wall=10.7 end=t_end`, and its first progress line
(step 2002) shows `V=30194 F=60384`. `--splits 0` exited 1 with
`refine_checkpoint: error: --splits must be at least 1, got 0`, and the repeated
`s1` exited 1 with `--output-dir '…/t1_check/s1' already holds
'checkpoint_t00003p001500_step0002001.h5'`. Neither wrote an `.h5`: `bad0/`
holds only `refine.log`, and every file in `s1/` keeps the first job's mtime.

### T2 — production install, stage, small run, restart files, coarse controls — **DONE**

**Depends on:** T1.

**Fill in:**
- `scripts/tuolumne/sl_run.flux` per "Production env, staged copy". Directives
  1 node, `--exclusive`, `-q pdebug`, `-t 15m`, `--bank=unm`, output to
  `rb/logs/`. Launch:
  `flux run -t <cap>s --ntasks=<np> --nodes=1 --exclusive --gpus-per-task=1
  --cores-per-task=24 /usr/bin/time -f rss_kb=%M <stage>/bin/adaptive_mesh_bubble
  <args> <br flags> --checkpoint-dir <out> --output <out>/unused.mp4
  --restart-from <path>`, with the RSS sampler and summary of
  `rb_compare_beatnik.flux`. It refuses a missing restart path and an output
  directory holding checkpoints.
- `scripts/tuolumne/steve_large_rollup/large.args` (committed), per "The large
  runs' arguments".

**Removes:** nothing.

**Do:**
1. Paste `flux jobs` into the log. With no production job live, fast-forward
   the production checkout to the dev HEAD that carries T1 and run the
   production `spack install` (systems doc §3). The user runs this step, or
   widens the loop policy. Record `spack find -lv beatnik canopy` and the md5
   of both installed binaries.
2. Stage `rb/stage/` (binaries, `COMMIT`, `small.args` copied from
   `scripts/tuolumne/rb_compare/noflip.args`, `large.args` copied from
   `scripts/tuolumne/steve_large_rollup/large.args`, `jobs/`) and
   `mkdir -p rb/logs`. Copy both binaries from `<prefix>/bin`, where
   `<prefix>` is `spack location -i beatnik` in the production env, after
   checking that `<prefix>/bin/refine_checkpoint` exists, and record
   `<prefix>` in `COMMIT`. The production view is not the source: a develop
   spec keeps its hash when its source moves, so a reinstall adds no view link
   for a new binary, and `spack env view regenerate` does nothing (log, `## T1`).
3. Small run, from `rb/stage/jobs/rb_compare_beatnik.pdebug-15m.flux`
   with `rb/stage/small.args 4 /p/lustre5/stewartj/beatnik/rb/small 3.0 b4`.
4. `cp -p rb/small/checkpoint_t00003p000000_step0002001.h5 rb/restart/`. Then
   `sl_refine.flux` with that file, `rb/restart/split4`, `4`. Write
   `rb/restart/MD5SUMS`.
5. `sl_run.flux`: `c4` (np 4) and `c1` (np 1), direct, `large.args`, from the
   coarse restart file into `rb/runs/c4`, `rb/runs/c1`. Then resubmit `c4`
   into its populated directory.

**Exit criterion:**
- The small run prints `[rb_compare] b4 rc=0 … end=t_end`, and its final
  checkpoint has `time = 3.0` and `step = 2001`.
- Its progress lines match `rb4/noflip/b4.launch.log` at equal steps in `V` and
  `F` and in `centroid_z` to `1e-10`, through step 1998. Same binary source and
  rank count, so any difference is a staging error.
- `refine.log` ends in the summary line with
  `V=<V0>-><256·V0 − 510> F=<F0>-><256·F0>` (`V0` from the coarse file; with
  `V0 = 1887`, `482,562`), and its `initial_min_edge` equals the coarse
  restart file's `/beatnik/initial_min_edge` (`0.0031389491248951457` in
  `rb4/noflip`; the tool prints it with `%.17g`).
- `c1` and `c4` each print `[sl_run] <tag> rc=0 … end=steps` with a progress line at
  every step 2002–2051, `V` constant and `dt = 1.5e-3`.
- The resubmitted `c4` exits non-zero naming `rb/runs/c4` as populated, having
  launched nothing.

**Met.** Code in `2b237c6`. Production checkout fast-forwarded to `6389360`
and reinstalled (`inrvs7n`, 13m54s, rc 0) with no job queued or running; both
binaries staged from its prefix into `rb/stage/` (IDs, paths and md5s in the
progress log, `## T2`). The small run printed
`[rb_compare] b4 rc=0 wall=48.7 end=t_end`, and its final checkpoint
`checkpoint_t00003p000000_step0002001.h5` has `time = 3.0` and `step = 2001`
exactly. Its 100 progress lines through step 1998 match
`rb4/noflip/b4.launch.log` at every step in `V` and `F`, and in `centroid_z`
with worst difference `0` (the printed values are identical); the only field
that differs anywhere is `volRel`, by sign at the `±2.22e-16` level, on 29
lines. The restart file has `V0 = 1889`, `F0 = 3774` (step 2001 remeshes; step
1998 shows `V=1887`). `refine.log` ends
`… splits=4 V=1889->483074 F=3774->966144 t=3 step=2001 initial_min_edge=0.0031389491248951457`
(`256·1889 − 510 = 483,074`, `256·3774 = 966,144`), and that
`initial_min_edge` equals the coarse file's `/beatnik/initial_min_edge`
(`0.0031389491248951457`) by value; the split file's `time`, `step`,
`initial_volume` and `initial_min_edge` equal the coarse file's. `c4` printed
`[sl_run] c4 rc=0 wall=11.4 end=steps` and `c1`
`[sl_run] c1 rc=0 wall=7.9 end=steps`. Each has a progress line at every step
2002–2051 and no other, `V = 1889` and `F = 3774` at every step,
`dt = 1.50e-03` at every step, and ends at `t = 3.0750`, with checkpoints at
steps 2001, 2010–2050 and 2051. Their 50 steps take at most 0.41 s (`c1`)
and 0.48 s (`c4`) of stamps, which resolve no finer than the ~3 ms the stamp
loop spends per line. The resubmitted `c4` exited 1 with
`[sl_run] FAIL: /p/lustre5/stewartj/beatnik/rb/runs/c4 already holds checkpoints (*.h5); refusing to mix runs.`
and `[sl_run] c4 rc=1 wall=0.0 end=failure`, wrote no launch-log line, and
left every file in `rb/runs/c4/` with its original mtime.

### T3 — the comparison script — **DONE**

**Depends on:** T2.

**Fill in:**
- `scripts/tuolumne/sl_compare.py`, per "The comparison". It writes
  `sl_compare.json` and `sl_compare.md`, and it refuses a non-empty `--out`.
- `scripts/tuolumne/rb_compare.py`, `list_checkpoints` (`:345-352`): the
  extension comes from `run.get("ext")` when set, else the tag rule.

**Removes:** nothing.

**Reference:** `scripts/tuolumne/rb_compare.py` (whole file);
`zmodel3d/rollup_observables.py:32` in `rb_stage/reference`.

**Do:** write the script. Run it on `c1` and `c4` alone, then again with
`rb/runs/c4` copied to a scratch directory under `rb/t3_check/` and its first
line's `--eps 0.04` edited to `0.05`.

**Exit criterion:**
- On `c1`, `c4`, it exits 0 and `sl_compare.md` has the `c1–c4` scalar, shape
  and wall rows with every number finite. The `ld*`/`lf4` pairs are listed as
  skipped.
- On the edited copy it exits non-zero with a parity message naming that run
  and `--eps`, and writes nothing.
- On a run whose `--restart-from` names the wrong file (the scratch copy with
  its path edited to `split4`'s), it exits non-zero naming the run and
  `--restart-from`.

**Met.** Code in `e258eec`. On `--run c1=rb/runs/c1 --run c4=rb/runs/c4
--out rb/t3_check/pass` it exits 0 in 8.1 s of login-node wall (269 MB peak
RSS) and prints `1 pairs compared, 3 skipped; 0 non-finite numbers`.
`sl_compare.md` has the `c1–c4` scalar rows (50 common times, 3.0015–3.0750,
every `max|B − A|` printed as `0.000e+00`), seven shape rows (steps
2001–2051, `|Δt| = 0`, every column at most `2.442e-15`, rays missed
229–240 of 864), and the `c1`, `c4` and `c1/c4` wall rows, each marked
stamp-loop-limited; it contains no `nan` or `inf`. `ld4–lf4`, `ld1–ld4` and
`c4–ld4` are listed as skipped (absent members). On `rb/t3_check/c4_eps`
(`--eps 0.05` on the first line only) it exits 1 with
`argument parity: run c4 (…/t3_check/c4_eps/c4.launch.log) differs from …/rb/stage/large.args in --eps: 0.05 vs 0.04`,
and its `--out` does not exist afterwards. On `rb/t3_check/c4_split4`
(`--restart-from` edited to the `split4` path only) it exits 1 with
`argument parity: run c4 (…) --restart-from …/restart/split4/checkpoint_t00003p000000_step0002001.h5, expected …/restart/checkpoint_t00003p000000_step0002001.h5`,
and its `--out` does not exist either. A non-empty `--out` and a missing run
directory are refused the same way. `rb_compare.py` compiles, and its diff
touches only `list_checkpoints`.

### T4j — submit the three refined runs — **DONE**

**Depends on:** T2.

**Fill in:** nothing in the tree; the log records the submissions.

**Submits:**
- `sl_run.flux` from `rb/stage/jobs/` copies, `rb/stage/large.args`, restart
  from `rb/restart/split4/<file>`:
  - `ld4`: np 4, direct, pdebug `-t 30m` (`sl_run.pdebug-30m.flux`); expected
    about 4 min of steps plus load. Estimate in "Cost estimates".
  - `ld1`: np 1, direct, pdebug `-t 45m`; expected about 13 min.
  - `lf4`: np 4, fmm, pbatch `-t 240m` (`sl_run.pbatch-240m.flux`); expected
    50–135 min, extrapolated, no measurement at this size.
- 1 node each; 5.25 node-h requested in total.
- Staged directory `rb/stage/`; outputs `rb/runs/{ld4,ld1,lf4}`; job logs
  `rb/logs/`.

**Removes:** nothing.

**Do:** confirm `rb/stage/COMMIT`'s binary md5s equal those in the production
install prefix's `bin/` (`spack location -i beatnik`, prod env) and that no production install is pending. Confirm `rb/restart/MD5SUMS`
matches. Submit all three through `"$TASKLOOP_SUBMIT"` from the repo root.

**Exit criterion:** `flux jobs` lists three accepted jobs with the queues and
limits above, and the log's `**Jobs:**` line carries each ID with its tag.

**Met.** Submitted 2026-12-01 15:18 PST with `flux batch` from the repo root
(`$TASKLOOP_SUBMIT` unset; no task loop is configured for this design):
`ld4` `f3oSjRCmtswd` (pdebug, `-t 30m`), `ld1` `f3oSjRSop5ew` (pdebug,
`-t 45m`), `lf4` `f3oSjRhKu3io` (pbatch, `-t 240m`). `flux jobs` lists all
three, accepted and pending (`S`), with those queues and limits. The job
copies in `rb/stage/jobs/` differ from `scripts/tuolumne/sl_run.flux` only in
their `-q`/`-t` lines. Pre-submit checks: the staged binaries' md5s equal
`COMMIT`'s and the production prefix `inrvs7n`'s (`a9944d9e…`, `7dd6d6c8…`);
`md5sum -c MD5SUMS` is OK for both restart files; `flux jobs` showed no job
of this user live and no production install pending. Nothing was rebuilt or
restaged. Diffs, checks and queue state are in the log, `## T4j`.

### T4 — audit, compare, report — **DONE**

**Depends on:** T4j, T3.

**Fill in:**
- `scripts/tuolumne/sl_compare.flux`: runs `sl_compare.py` on the five runs
  in a 1-node pbatch job (`-t 120m`), under `/usr/bin/time -v`, after echoing
  the md5 of the three comparison scripts and the stage's `COMMIT`.
- `reports/steve_large_rollup.md`, the summary for Steve and the team, with
  copies of `sl_compare.md` and `sl_compare.json` in
  `reports/steve_large_rollup/` (untracked, as `reports/` is).

**Do:**
1. For each of the five runs, record `rc`, `wall`, `end`, steps reached, last
   progress line (`t`, `V`, `F`, `max|S|`, `minEdge`, `dt`) and peak `rss_kb`.
   A run that ended on `cap` or `solver_stop` is reported as is, with its last
   finite step (R1, R2). It is not resubmitted within this design.
2. Run `sl_compare.py` on all five into `rb/report/`.
3. Append `## T4` to the log with:
   - the run table and the report's tables;
   - the readings of "The comparison";
   - the measured direct s/step at 483,074 vertices at np 1 and np 4, set
     against the estimates of "Cost estimates".

**Removes:** nothing.

**Exit criterion:**
- `rb/report/sl_compare.md` carries the four pairs, or names each skipped one
  with its reason.
- The log's `## T4` gives `lf4/ld4` and `ld1/ld4` median-s/step ratios and the
  setup wall of each refined run.
- Every run whose `end` is not `steps` is named with its stop reason and last
  step.

**Met.** The three T4j jobs completed with exit code 0: `ld4`
`f3oSjRCmtswd` `rc=0 wall=164.8 end=steps`, `ld1` `f3oSjRSop5ew` `rc=0
wall=514.4 end=steps`, `lf4` `f3oSjRhKu3io` `rc=0 wall=231.7 end=steps`.
Each job log echoes the `split4` md5 `ed1d7438…` and `COMMIT` with dev
`2b237c6`, production `6389360`, `a9944d9e…` and `7dd6d6c8…`; each launch
log restarts at step 2001 with `V=483074 F=966144` and prints steps
2002–2051, ending `t=3.0039`. `c1` and `c4` (T2) also end `end=steps`, so no
run ended `cap`, `solver_stop` or `failure`, and R1/R2 did not occur.
`sl_compare.flux` (`54587e6`) ran as `f3oSrwEkBbuH` in pbatch: exit 0,
27:29.7 wall, 1,475,100 kB peak RSS, `4 pairs compared, 0 skipped; 0
non-finite numbers`, writing `rb/report/sl_compare.{md,json}`. Median s/step
`lf4/ld4` 1.456 and `ld1/ld4` 3.248; setup walls `ld1` 51.079 s, `ld4`
21.353 s, `lf4` 24.285 s. `ld4–lf4` has six shape rows, not seven: `lf4`'s
step-2051 checkpoint (`t = 3.003934`) ends before `ld4`'s (`3.003935`), so
tolerance-0 pairing leaves `ld4`'s step 2051 out. `bash -n` of the script
passes, `grep -L SPDX-License-Identifier` prints nothing, and the
`beatnik_exe|rev-parse` grep over `scripts/tuolumne/sl_*.flux` prints
nothing. `reports/steve_large_rollup.md` and its copies exist. Tables and
readings are in the log, `## T4`.

## Known risks

**R1 — the refined runs are unstable.** At `dt·μ/h² ≈ 0.30` the start is
under P1b's 0.5. But the edge in question is the global minimum, and
`--max-sheet-dt-product` does not cover the viscous limit. It presents as a
`nonfinite` stop in `ld*` and `lf4` within the 50 steps while `c*` finish.
Report the last finite step. A follow-up may raise the edge power or lower
`--dt`; this design does not tune it.
**Outcome:** did not occur. `ld1`, `ld4` and `lf4` end `end=steps` after 50
steps, at `dt·μ/h² ≈ 0.30`.

**R2 — the FMM does not fit 240 minutes, or runs out of memory, at 483,074
vertices.** Never measured above 40,962. It presents as `end=cap` with fewer
than 50 steps, or `rc≠0` with an allocation error. Report steps reached and
s/step. The comparison runs over the common steps. If setup alone exceeds the
cap, record the job log and stop: an FMM sizing task is its own design.
**Outcome:** did not occur. `lf4` finishes 50 steps in 231.7 s (4.137 s/step
median), with 2.04 GB peak RSS per rank. Canopy's M2L operator table fills its
32,768-key cap, and the remaining pairs take the per-pair fallback path.

**R3 — the direct-sum estimate is off.** Multi-rank direct scaling above 41k
is unmeasured (`tasks/large_rollup.md:256-260`). If `ld1` exceeds pdebug's
45 min it presents as `end=cap`. Report its steps and s/step, which is all T4
needs.
**Outcome:** did not occur. `ld1` reaches its last step in 512.8 s, at
9.230 s/step median.

**R4 — the refinement transient.** Refined vertices sit on flat coarse faces,
so the discrete normals, curvatures and sheet strength at new vertices differ
from the coarse mesh's at the same point. It presents as `c4–ld4` gaps in
`max|S|` or `minQ` at the first progress lines that exceed `c1–c4` by orders
of magnitude, while `centroid_z`, `volRel` and the shape rows (area, volume,
`dr`) stay near round-off at step 2001. That pattern is the transient, not a
solver defect. A defect looks like `ld1–ld4` or `ld4–lf4` growing beyond the
coarse floor with no corresponding `c4–ld4` signal.
**Outcome:** occurs as described. At step 2001 the `c4–ld4` shape rows are at
round-off. The `max|S|` gap reaches `1.485e-3` and `total_circ_rel` is
`1.721e-2`. There is no `minQ` gap, and `ld1–ld4` stays at round-off.

**R5 — the restart state is not 1,887 vertices.** The small run is a fresh
run with a new binary. Its `V` at `t = 3.0` is what it is, and the refined
count is `256·V0 − 510` from that. T2's match against `rb4/noflip` catches a
staging error. A difference there with an identical `src/` is a
reproducibility finding to log, not to fix.
**Outcome:** occurs in the count only. The restart has `V0 = 1889`, because
step 2001 remeshes, so the refined count is 483,074. This is not a staging
error: the small run matches `rb4/noflip`.

**R6 — a production reinstall during these jobs.** Presents as `rc=135` with
no solver message. Rerun that job, and do not install while any of these jobs
is queued or running.
**Outcome:** did not occur. No install runs while these jobs are queued or
running.

**R7 — the comparison is slow at this size.** `raycast` over 966,144 faces
times 864 rays, and `rollup_observables` in numpy, are untested above about
5,300 faces. If `sl_compare.py` takes too long or too much memory on the login
node, run it inside a batch job. Record the wall. Do not subsample the mesh:
the shape rows must be from the full checkpoints.
**Outcome:** handled by `sl_compare.flux`, which runs the comparison in
pbatch: 27.5 min and 1.48 GB peak RSS, on the full checkpoints.
