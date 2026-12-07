# FMM phase profiling on the 483,074-vertex rising bubble

**Status:** COMPLETE

## Problem

Canopy's scaling figures (`../canopy/figures/`, see its `README.md` and
`CLAUDE.md`) break a Cartesian-Taylor FMM solve into its phases on a synthetic
500k-particle Laplace cloud. The cloud is driven by
`../canopy/examples/05_scaling_breakdown/scaling_breakdown.cpp`. This design
produces the same figures and analysis for Beatnik's production FMM problem:
the refined rising bubble of [steve-large-rollup.md](steve-large-rollup.md),
483,074 vertices restarted at `t = 3.0`, advanced **200 steps** under strong
scaling at 1, 4, 16, 32 and 64 ranks.

Two defects in the current FMM configuration make it unfit to profile as it
is:

- **The M2L operator table overflows.** In the 50-step FMM run `lf4`, every
  BR evaluation printed `[Canopy] M2L op count exceeded cap 32768`, once per
  rank (`/p/lustre5/stewartj/beatnik/rb/runs/lf4/lf4.launch.log`). Pairs past
  the cap take the per-pair fallback translate. When the cap overflows, the
  operator cache is emptied and refilled at every tree build, which defeats the
  quantized root's cache retention
  ([src/Beatnik_Params.hpp:436-461](../src/Beatnik_Params.hpp#L436-L461);
  README "FMM tunables", `quantize_root_half_width` row, "Caveat"). A
  profile of that state would measure the fallback path.
- **The production binary has no phase timers.** The production env builds
  Canopy `~profiling` and Beatnik at `profiling_level=1`
  ([systems/tuolumne/claude.md](../systems/tuolumne/claude.md) §1), so
  none of the keys the figures plot are compiled in.

**End state.**

- `--br-fmm-m2l-op-count-cap` sets `FmmParams::m2l_op_count_cap` from the
  example-02 command line.
- A third spack env, `~/spack_envs/tuolumne_beatnik_profiling`, is frozen like
  production and carries Canopy `+profiling profiling_level=2` and Beatnik
  `profiling_level=2`.
- A new example-02 executable, `profile_bubble`, prints per-step timer and
  diagnostic records.
- Five 200-step runs: `strong_np01`, `np04`, `np16`, `np32`, `np64`.
- Figures and analysis under `reports/steve_profiling/`, matching
  `../canopy/figures/`: the `default`, `extended` and `ilist_split` phase sets
  plus a Beatnik phase set, with a check script, its output and a `README.md`
  of findings.

**Out of scope:**

- Weak scaling.
- The non-quantized root. Every run uses `quantize_root_half_width = true`,
  the `FmmParams` default; the Laplace kernel is not run.
- Any change to the production env or its install.
- Canopy changes. Canopy's `M2L_OP_COUNT_CAP` default stays 32768.
- Tuning beyond the cap: θ, order and ncrit stay at the `lf4` values (0.3, 3,
  64).
- Accuracy studies. Only the progress-line identity check of T3 touches
  accuracy.
- Repeated reps, dynamic remeshing, checkpoints during profiled runs, and any
  ctest tier change.

## Approach

**Fix the cap, build a frozen profiling env, profile 200 restarted steps at
five rank counts, then reuse Canopy's figure pipeline.**

### The cap

`FmmParams::m2l_op_count_cap` already exists. `FarFieldSolver::buildConfig`
copies it into `Canopy::FmmConfig`
([src/Beatnik_FarFieldInterface.hpp:1176](../src/Beatnik_FarFieldInterface.hpp#L1176)),
and Canopy applies it through `DownwardSweep::set_m2l_op_count_cap`
(`../canopy/src/Canopy_Solver.hpp:260`). It has no CLI option. T1 adds
`--br-fmm-m2l-op-count-cap INT` to example 02's option table, beside
`--br-treecode-ncrit`
([examples/02_adaptive_mesh_bubble/InputFile.hpp:510-515](../examples/02_adaptive_mesh_bubble/InputFile.hpp#L510-L515)).
A negative value is rejected at parse time with a message that names the
option.

- **Raising the cap costs memory only for the keys actually used.** Canopy grows
  the operator cache geometrically to the realized key count and never
  preallocates it to the cap
  (`../canopy/src/Canopy_DownwardSweep.hpp:1056-1068`). The binding cap is
  `min(count cap, byte budget / bytes_per_key)`
  (`../canopy/src/Canopy_DownwardSweep.hpp:425`). At order 3 a key costs
  3200 B, so the 2 GiB default budget allows 671,088 keys.
- **Choosing the value (T3).** Run with the cap at 671,088, which means only
  the byte budget binds, and read `FarFieldDiagnostics::local_m2l_demanded_op_count`
  ([src/Beatnik_FarFieldInterface.hpp:357](../src/Beatnik_FarFieldInterface.hpp#L357))
  at np 1 and np 4. That count exists only in a profiling Canopy build, which
  is why T3 follows T2. The cap `C` is the smallest power of two at least 4×
  the worst demanded count, and at most 671,088. The factor of 4 covers two
  things. First, the quantized cache **accumulates** keys across trees, so a
  long run can exceed one tree's demand (README "FMM tunables",
  `quantize_root_half_width`, "Caveat"). Second, other rank counts see
  different subsets of the global tree's pairs. Every profiled run proves the
  choice: no overflow warning, `fb_count_cap = 0` and `overflow_clears = 0`
  at every step (T5).

### The profiling env

`~/spack_envs/tuolumne_beatnik_profiling` is a copy of the production env
`~/spack_envs/tuolumne_beatnik_production/spack.yaml` with exactly two spec
changes:

- `canopy@develop +profiling profiling_level=2 …`;
- `beatnik@develop … profiling_level=2 …`.

These are the dev env's two values (`systems/tuolumne/spack.yaml`). It has its
own clones of `beatnik`, `canopy`, `tessera` and `cabana`, all develop specs,
like production's. Canopy, Tessera and Cabana are pinned at production's
commits (canopy `9cb0682` on `profiling-canopy`, tessera `308885b`, cabana
`a62b012` on `aosoa-for-kokkos5`). Beatnik is pinned at the commit carrying T1.

- **Why its own env.** Its jobs can sit in a queue for hours, so dev rebuilds
  must not touch them (the reason production exists, systems doc §1). And the
  production binary must stay free of level-2 fences.
- **Why its own clones.** A develop spec's hash includes its source path, so
  separate clones give separate install prefixes. T2 checks that the prefix
  differs from both the dev and the production prefix.
- **How scripts select it.** No resolver change is needed. A job script
  exports
  `BEATNIK_SPACK_PROD_ENV=${HOME}/spack_envs/tuolumne_beatnik_profiling` and
  `BEATNIK_USE_PROD=1` before sourcing `scripts/lib/beatnik_env.sh`. The
  resolver keeps a pre-set knob (`: "${…:=}"`,
  [scripts/lib/beatnik_env.sh:75-78](../scripts/lib/beatnik_env.sh#L75-L78)).
  The script then fails unless `BEATNIK_ACTIVE_SPACK_ENV` ends in
  `tuolumne_beatnik_profiling`.
- **Snapshot.** `systems/tuolumne/spack-profiling.yaml` is committed. The
  systems doc §1 lists three envs and states the profiling env's difference
  from production.
- **Install.** As production's: clear `HIPCC_*_FLAGS_APPEND`, run
  `spack concretize -f`, then `spack install` (systems doc §3). Never install
  while a job of this design is queued or running. The user runs the install.

### `profile_bubble`

A third executable in example 02, `profile_bubble.cpp`. It takes
`adaptive_mesh_bubble`'s exact command line: it includes `InputFile.hpp` and
calls `parseCommandLine` and `reconcileDerivedParams`. It runs
`Solver::setup()`, then calls `Solver::advanceOneStep()`
([src/Beatnik_Solver.hpp:427](../src/Beatnik_Solver.hpp#L427)) `--steps`
times. It never calls `Solver::finalize()`, which would write a checkpoint.
The shape is the measurement loop of
[tests/regression_tests/Beatnik_Probe_FmmCost.cpp:820-880](../tests/regression_tests/Beatnik_Probe_FmmCost.cpp#L820-L880)
(snapshot, fence, step, fence, difference). The output grammar is
`scaling_breakdown`'s
(`../canopy/examples/05_scaling_breakdown/scaling_breakdown.cpp:125-260`).

**Refusals, before setup**, each exiting non-zero with
`profile_bubble: error:` and the offending option:

- `--br-approximation` is not `fmm`;
- no `--restart-from`;
- a non-empty `--checkpoint-dir` (checkpoint writes would land inside the
  step wall);
- `--dynamic-remesh` on, or `--refine-every` not 0 (the step records assume
  fixed connectivity).

**After each step**, it fails if the global vertex or face count changed, if
the step was non-finite (`advanceOneStep` returned false), or if a Beatnik
timer key and a Canopy timer key have the same name.

**Per step `k` (1-based within the run):**

1. Snapshot Beatnik's and Canopy's `timer_totals()`
   ([src/Profiling.hpp:99](../src/Profiling.hpp#L99),
   `../canopy/src/Canopy_Profiling.hpp:207`). Also snapshot the driving
   solver's cumulative `FarFieldDiagnostics` counters: `evaluations`,
   `maintenance_counts`, `local_m2l_op_keys_built`, `root_width_changes` and
   `op_cache_overflow_clears`
   ([src/Beatnik_FarFieldInterface.hpp:216-357](../src/Beatnik_FarFieldInterface.hpp#L216-L357)).
   The solver is reached through `Solver::brSolver()` downcast to
   `BRSolverFMM` and `farField().diagnostics()`, as the probe does
   ([:793-798](../tests/regression_tests/Beatnik_Probe_FmmCost.cpp#L793-L798)).
2. `Kokkos::fence(); MPI_Barrier;` start the wall clock, `advanceOneStep()`,
   `Kokkos::fence();` stop the wall clock.
3. Difference the snapshots. The key set is the union over ranks
   (`MPI_Allgatherv`, as `all_timer_keys` does), with 0 for a key a rank lacks.
   Add `drv_step_wall`.
4. Print the records below on rank 0.

`Canopy::Profiling::set_reporting(false)` is called before setup, on every
rank (`../canopy/src/Canopy_Profiling.hpp:43-64`), so Canopy's own tables
stay out of the log. The overflow warning is an unconditional `fprintf`
(`../canopy/src/Canopy_DownwardSweep.hpp:2116-2125`), so it still prints.

**Records** (rank 0, stdout, each line complete). `<ctx>` is
`np=<ranks> N=<global V> state=<first|steady> sample=<k> step=<solver step>`.
`state` is `first` for `k = 1` and `steady` otherwise.

```
### BEATNIK_PROFILE config np=<n> N=<V> F=<F> basis=cartesian_taylor order=<p> theta=<t> ncrit=<n> quantize_root=<0|1> m2l_op_count_cap=<C> steps=<n> restart=<path> t0=<t> step0=<n> exec_space=<name> canopy_profiling_level=<L> beatnik_profiling_level=<L>
### BEATNIK_PROFILE begin <ctx>
PROFILE_RANKS <ctx> key=<k> v=<rank0>,<rank1>,...
PROFILE_TIMER <ctx> key=<k> min_s=<> max_s=<> mean_s=<>
### BEATNIK_PROFILE end <ctx> evals=<e> maint_setup=<> maint_migrate=<> maint_rebalance=<> maint_rebuild=<> keys_built_max=<> op_cache_size_max=<> op_cap_min=<> demanded_max=<> demand_saturated=<0|1> width_changes_max=<> overflow_clears_max=<> fb_range_guard=<> fb_count_cap=<> fb_dropped=<> m2l_pairs=<> m2l_fallback=<> p2p_frac=<> occupied_depths_max=<> v_owned_min=<> v_owned_max=<> step_wall_max_s=<>
### BEATNIK_PROFILE done np=<n> N=<V> steps=<n>
```

- Timer values are **per step** totals in seconds. A step holds `evals`
  BR evaluations: 3 under TVD-RK3.
- `maint_*`, `keys_built_max`, `width_changes_max` and `overflow_clears_max`
  are deltas over the step. The `.._max` and `.._min` reductions run over
  ranks.
- `fb_*`, `m2l_*` and `p2p_frac` are the global values of the step's last
  evaluation. A field not compiled in prints `-1`, as the probe's grammar
  does.
- `v_owned_*` is `SurfaceMesh::ownedVertexCount()`
  ([src/Beatnik_MeshInterface.hpp:1105](../src/Beatnik_MeshInterface.hpp#L1105)).

### Runs

- **Input.** All runs restart from
  `/p/lustre5/stewartj/beatnik/rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`
  (`V = 483,074`, `F = 966,144`, md5 in `rb/restart/MD5SUMS`). That directory
  is read-only.
- **Arguments.** `scripts/tuolumne/steve_profiling/profile.args` is
  `scripts/tuolumne/steve_large_rollup/large.args` with these edits and no
  others:
  - `--steps 200` replaces `--steps 50`;
  - `--checkpoint-every-steps 0` replaces `--checkpoint-every-steps 10`;
  - this line is appended:
    `--br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap <C>`.

  `--progress-time-interval 1e-12` stays, so every step prints its progress
  line, as `lf4` did. The script appends only `--restart-from`.
- **Rank counts.** np 1, 4, 16, 32 and 64, at 4 ranks per node, on 1, 1, 4, 8
  and 16 nodes. Strong scaling only. One run per rank count: the 199 steady
  steps replace Canopy's 3 reps.

### Cost estimates and queues

T3 measured the profiling build at cap 262,144 (log `## T3`, Do 4): np 1
setup 42.1 s and 4.585 s/step, np 4 setup 17.0 s and 2.157 s/step (steady
median of `drv_step_wall` max). `lf4`'s production figure, with the cap
fallback, is a 4.137 s/step median at np 4 (`rb/report/sl_compare.md`).

`sp_run.flux` caps the launch at `flux job timeleft − 600 s` and counts a
launch wall within 60 s of that cap as a cap kill
([scripts/tuolumne/sp_run.flux:155-163](../scripts/tuolumne/sp_run.flux#L155-L163)).
So each job's limit is

`-t = ceil((1.5 × (setup + 200 × s/step) + 600 s) / 60)` minutes, at least 15,

using the np 1 figure for np 1 and the np 4 figure for np 4, 16, 32 and 64:

| run | launch estimate | `-t` | queue |
| --- | --- | --- | --- |
| np 1 | 42.1 + 200 × 4.585 ≈ 959 s | ceil((1438.7 + 600) / 60) = 34m | pdebug |
| np 4, np 16 | 17.0 + 200 × 2.157 ≈ 448 s | ceil((672.6 + 600) / 60) = 22m | pdebug |
| np 32, np 64 | multi-node setup ≈ 460 s + 200 × ≈ 1.44 s | 45m | pbatch |

Setup is normally 13–38 s at every np (log `## T5`). One 8- and 16-node
allocation spent about 460 s before the first `begin` record: at np 64, 236 s
to the program's first output line and 230 s more to `restarted from`; at
np 32, 458 s to the first output line, after its job script itself took 254 s
before launching (`sp/runs/strong_np{32,64}/*.launch.log`,
`sp/logs/sp_run.f3octnZN4mQK.log`). Both 22m runs in that allocation ended
`rc=142 … end=cap`: np 32 with no sample, np 64 after 158 of 200. np 64's
steady step is about 1.4 s. So np 32 and np 64 run at `-t 45m`, the most a
16-node pbatch job of this design requests: generous for a normal allocation
(the `_r2` reruns' job walls were under 300 s), sized for a slow one.

**Queue rule for this design:** a job with `-t ≤ 45m` and **at most 16
ranks** (4 nodes) goes to `pdebug`. Every other job goes to `pbatch`. So
np 32 and np 64 always go to pbatch.

### Analysis tooling

`scripts/tuolumne/steve_profiling/` holds ports of Canopy's pipeline. Each file
cites its source, `../canopy` at commit `9cb0682`:

| file | port of | changes |
| --- | --- | --- |
| `parse_profile.py` | `scripts/tuolumne/scaling/parse_scaling.py` | reads `BEATNIK_PROFILE` / `PROFILE_TIMER` / `PROFILE_RANKS`; writes `profile_timers.csv`, `profile_steps.csv` and `profile_ranks.csv` with columns `scaling,np,N,state,sample,step,timer_name,…`; `scaling` is always `strong`; it divides nothing |
| `plot_profile.py` | `figures/plot_scaling.py` | states `first`, `steady`; ranks 1, 4, 16, 32, 64 with a 5-step ramp; bar = median over samples of the across-rank mean, **divided by `evals`**, so a bar is ms per BR evaluation, comparable to Canopy's per-solve bars; error bars = median over samples of the across-rank min and max, likewise divided; same `--phases` JSON shape and `other` row |
| `check_profile.py` | `figures/check_figures.py` | "other" share; sample spread over steady steps in place of rep spread; steady `ilist_s4_op_table_build` and `dn_build_ilist` |
| `make_figures.sh` | `figures/make_figures.sh` | one basis (`cartesian_taylor_quantized`), four phase sets |
| `phases_extended.json`, `phases_ilist_split.json` | the same files | verbatim |
| `phases_beatnik.json` | — | the ten `ff_*` phases tiling `ff_evaluate_total` (`src/Profiling.hpp:70-79`; `ff_evaluate_total` is at `:69`); the solve total for its `other` row is `ff_evaluate_total` |

The default phase set is `plot_profile.py`'s `PHASES`, which is Canopy's
`PHASES` verbatim. Each figure's `other` row uses Canopy's solve total,
`upward_total + downward_total + p2p_total`.

One `first` sample holds the cold evaluation plus two warm ones, so the
`first` figures are the mean over those three. That is stated in each figure
title.

Figures, CSVs, `check_profile.txt` and the findings `README.md` go to
`reports/steve_profiling/<set>/fmm_strong_{first,steady}.{pdf,png,csv}`.
`reports/` is untracked. The parsed CSVs stay on lustre under
`/p/lustre5/stewartj/beatnik/sp/results/`.

### Lustre layout

```
/p/lustre5/stewartj/beatnik/sp/
  stage/      COMMIT, bin/profile_bubble, bin/adaptive_mesh_bubble, profile.args,
              t2_<variant>.args, t3_<variant>.args, jobs/
  logs/       job logs ({{name}}.{{jobid}}.log)
  t2_check/   T2's smoke and refusal runs
  t3_cap/     T3's cap measurement runs
  runs/strong_np{01,04,16,32,64}/   one 200-step run each (np 32 and np 64
              ended at the walltime cap; kept as evidence)
  runs/strong_np{32,64}_r2/         T5's 45m reruns of np 32 and np 64
  results/    parse_profile.py output
```

`stage/COMMIT` records:

- the dev HEAD;
- the HEAD of each of the profiling env's four clones;
- `spack find -lv beatnik canopy` in the profiling env;
- the install prefix (`spack location -i beatnik` in the profiling env);
- the md5 of each staged binary.

Binaries are copied from that prefix's `bin/`, not from the env's view (log of
steve-large-rollup, `## T1`: a develop spec keeps its hash when its source
moves, so a view can hold a stale link).

### Job script `scripts/tuolumne/sp_run.flux`

Usage: `<args file> <np> <out> <tag> <restart path>`.

- **Environment.** It exports the profiling-env knobs, sources the resolver
  and fails unless the active env is the profiling env.
- **Inputs.** It reads `<stage>/bin/profile_bubble` and `<stage>/COMMIT`
  from the args file's directory, and echoes COMMIT and the restart file's
  md5.
- **Refusals.** It refuses a missing restart path, an `<out>` already holding
  `<tag>.launch.log`, and an np that is not 1, 4, 16, 32 or 64.
- **Launch.** It computes `nodes = ceil(np/4)` and runs
  `flux run -t <cap>s --ntasks=<np> --nodes=<nodes> --exclusive --gpus-per-task=1 --cores-per-task=24 --setopt=mpibind=verbose:1 /usr/bin/time -f rss_kb=%M <stage>/bin/profile_bubble <args> --restart-from <path>`.
  The cap is `flux job timeleft − 600 s`, as in `sl_run.flux`. Every line goes
  into `<out>/<tag>.launch.log`, prefixed with `date +%s.%N`.
- **Launch log.** Its first line is
  `<epoch> [sp_run] <tag> start=<epoch> np=<n> nodes=<m> args: <full argument list>`.
- **Summary.** The job log's summary line is
  `[sp_run] <tag> rc=<rc> wall=<s> end=<done|cap|failure>`. `end=done`
  requires the `### BEATNIK_PROFILE done` line.

Job copies in `sp/stage/jobs/` are named
`sp_run.n<nodes>.<queue>-<t>m.flux`. Each differs from the committed script
only in its `--nodes`, `-q` and `-t` directives. Submit with `flux batch` from
the repository root.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| Every new file carries the BSD-3-Clause block with `SPDX-License-Identifier: BSD-3-Clause` in its comment style | Project header rule (CLAUDE.md) | `grep -L SPDX-License-Identifier <new files>` prints nothing |
| `src/` changes are comments only: the `FmmParams` comments that say the count cap has no CLI option | Behaviour comes from example code; comments describe the code as it is (CLAUDE.md) | `git diff src/` touches only `///` and `//` lines |
| A new example option updates `InputFile.hpp`'s table, `printSchema` and README in the same commit | Example CMake header; CLAUDE.md "Keep README in sync" | `grep -n br-fmm-m2l-op-count-cap README.md examples/02_adaptive_mesh_bubble/InputFile.hpp` shows the table entry, the schema line and the README row |
| `profile_bubble` uses `parseCommandLine`, `Solver::setup`, `advanceOneStep`, `brSolver()` and `farField().diagnostics()`, and reimplements no solver logic | One physics path, shared with `adaptive_mesh_bubble` | by reading; `grep -n 'Tessera::\|Canopy::Solver' profile_bubble.cpp` prints nothing |
| Loud failure: every refusal and in-loop check throws naming the option or quantity, and every rank agrees on the exit status (`MPI_Allreduce` MAX, as `adaptive_mesh_bubble.cpp:248-258`) | A silent partial profile looks complete | T2's refusal jobs |
| MPI before Kokkos; every View in a scope closed before `Kokkos::finalize()` | Driver lifetime rule (`adaptive_mesh_bubble.cpp:164-177`) | by reading |
| Collectives: every rank makes the same key-union, gather and reduce calls each step; no branch on a rank-local count | The gathers deadlock otherwise | by reading; T2 runs at np 4 |
| `Canopy::Profiling::set_reporting(false)` on every rank before setup | Its print functions are collectives (`Canopy_Profiling.hpp:43-52`) | by reading |
| Registered like `refine_checkpoint`: `add_executable`, `target_link_libraries(... Beatnik)`, in the `install(TARGETS …)` list, and a `unit`-labelled `--help` test | Example CMake convention | by reading the CMake diff |
| Job scripts export the profiling-env knobs, then source `scripts/lib/beatnik_env.sh` before any work except `beatnik_find_repo`, and fail unless the active env ends in `tuolumne_beatnik_profiling` | Resolver-first rule; this design's env | by reading; a job log's `beatnik_env_summary` |
| Jobs read only `sp/stage/` and `rb/restart/split4/`: no `beatnik_exe`, view path or `git rev-parse` in a job | The checkout and env may move between submission and start | `grep -nE 'beatnik_exe\|rev-parse\|/view' scripts/tuolumne/sp_run.flux` prints nothing |
| Every launch-log line is prefixed with `date +%s.%N` | Setup wall comes from the stamps | `head -1` of any `*.launch.log` |
| Queue: `pdebug` only when `-t ≤ 45m` and np ≤ 16; otherwise `pbatch` | This design's queue rule | each job copy's `-q`/`-t`/`--nodes` against its np, in the log's `**Jobs:**` line |
| No `spack install` into the profiling env while a job of this design is queued or running; none into the production env at all | A reinstall under a live job SIGBUSes it (CLAUDE.md) | `flux jobs` pasted into the log before each install |
| Python tooling runs as `/usr/tce/bin/python3 -I` and adds no path but its own directory | Keeps the cwd off the import path | by reading |
| Ported scripts name their source file and the Canopy commit `9cb0682` in their docstring | Provenance | `grep -n 9cb0682 scripts/tuolumne/steve_profiling/*.py` |
| Formatter never run | CLAUDE.md | the diff shows no reflow of untouched lines |

### Deliberate deviations

- **The queue rule** differs from the systems doc's "1–2 nodes and ≤ 45 min →
  pdebug". Here pdebug takes up to 16 ranks (4 nodes) at ≤ 45 min.
- **Profiled binaries carry level-2 fences.** Their walls are higher than the
  production binary's. The figures describe the phase split, and the step
  walls are reported beside `lf4`'s production figure, not substituted for it.
- **States are `first` and `steady`, not `cold`/`warmA`/`warmB`.** Every
  Beatnik evaluation is maintain plus solve on particles that moved, so
  Canopy's back-to-back `warmA` never happens.
- **One run per point.** The error bars are the median across-rank min and max
  over steady steps, not over reps.
- **No checkpoints in profiled runs.** `profile_bubble` refuses
  `--checkpoint-dir`.
- **Ports, not imports, of Canopy's scripts.** Canopy's plotter fixes its
  states, its 4-step colour ramp and its labels, and its CSVs key on `rep`.

## Current state

Every task is done and reviewed; the end state of "Problem" holds.

- `--br-fmm-m2l-op-count-cap INT`
  ([InputFile.hpp:522-530](../examples/02_adaptive_mesh_bubble/InputFile.hpp#L522-L530),
  schema line `:1141`) sets `FmmParams::m2l_op_count_cap` and rejects a
  negative value at parse, naming the option. It is the only FMM-only knob
  with an option; `quantize_root_half_width` (default `true`) has none. README
  "FMM tunables" (`README.md:450`, rows `:464` and `:502`) documents both.
- Example 02 builds a third executable, `profile_bubble`
  (`examples/02_adaptive_mesh_bubble/profile_bubble.cpp`), with a `unit`
  `--help` test, `Beatnik_Example_02_profile_bubble_help`. README
  "Profiling a restart: `profile_bubble`" (`README.md:337`) documents it.
- Three spack envs exist: dev, production, and
  `~/spack_envs/tuolumne_beatnik_profiling` (beatnik clone `fe26605`, prefix
  `beatnik-develop-4425v4b…`), snapshotted as
  `systems/tuolumne/spack-profiling.yaml` and described in
  `systems/tuolumne/claude.md` §1.
- `/p/lustre5/stewartj/beatnik/sp/` holds the stage (binary md5
  `4d453207…`), the T2 and T3 check runs, the seven 200-step runs and the
  parsed CSVs, per "Lustre layout". `profile.args` carries
  `--br-fmm-m2l-op-count-cap 262144`.
- `reports/steve_profiling/` (untracked) holds the four phase sets' figures,
  `check_profile.txt` and the findings `README.md`.
- Two known minor defects stay open (log `## Sweep`): `sp_run.flux:207`'s
  unanchored `done` grep also matches `--help`'s grammar text, and
  `check_profile.py:131-132` prints 0 for a missing steady series.

## Progress log

Consult [steve-profiling-progress-log.md](steve-profiling-progress-log.md)
before implementing a task, changing a script's interface, or reopening a
question this design treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

### T1 — the cap option, `profile_bubble`, `sp_run.flux` — **DONE**

**Depends on:** none.

**Fill in:**

- `examples/02_adaptive_mesh_bubble/InputFile.hpp`:
  - `--br-fmm-m2l-op-count-cap` beside `--br-treecode-ncrit` (`:510-515`),
    setting `fmm.m2l_op_count_cap` through `parseIntValue`, and throwing
    `std::invalid_argument` naming the option on a negative value;
  - its `printSchema` line after `--br-treecode-ncrit` (`:1123`);
  - the comment at `:495-497` rewritten to name the knobs that still have no
    option.
- `src/Beatnik_Params.hpp`, comments only:
  - `:411-412` names the option;
  - `:424-430` says a negative CLI value is rejected at parse, and a
    programmer's literal by Canopy;
  - `:438-439` drops "like the two table knobs above".
- `examples/02_adaptive_mesh_bubble/profile_bubble.cpp`, per Approach,
  "`profile_bubble`". The file comment states that timers are per-step totals
  in seconds, `evals` per step, and the record grammar. Types are the
  solver's: `Beatnik::Solver<Kokkos::DefaultExecutionSpace, …>`. Canopy
  profiling calls are guarded by `BEATNIK_ENABLE_CANOPY` and
  `CANOPY_ENABLE_PROFILING`. Without the latter, the Canopy keys are absent,
  `canopy_profiling_level=0` is printed, and the run proceeds.
- `examples/02_adaptive_mesh_bubble/CMakeLists.txt`: the target, link,
  `install` and a `unit` `--help` test (`PASS_REGULAR_EXPRESSION "Usage: profile_bubble"`).
- `README.md`:
  - `--br-fmm-m2l-op-count-cap` in the FMM tunables table (`:398-466`), with
    `m2l_op_count_cap`'s row updated;
  - a `##### Profiling a restart: profile_bubble` subsection after
    `refine_checkpoint`'s (`:291-335`): the invocation, the refusals, the
    record grammar and the units.
- `scripts/tuolumne/sp_run.flux`, per Approach, "Job script". Directives:
  `--nodes=1`, `--exclusive`, `-q pdebug`, `-t 15m`, `--bank=unm`,
  `--output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log`.

**Removes:** nothing.

**Reference:**

- `examples/02_adaptive_mesh_bubble/adaptive_mesh_bubble.cpp:161-262`
  (init, parse, exit status);
- `tests/regression_tests/Beatnik_Probe_FmmCost.cpp:85-120`, `:780-900`
  (snapshot and difference, diagnostics access);
- `../canopy/examples/05_scaling_breakdown/scaling_breakdown.cpp:125-260`
  (key union, gather, reduce, grammar);
- `scripts/tuolumne/sl_run.flux` (cap, stamps, refusals, RSS).

**Do:** write the code and scripts, then run a dev `spack install` (spack
mode; HIPCC flags cleared). No job runs in this task: every job of this design
runs from the profiling env, so T2 tests behaviour.

**Exit criterion:**

- The dev `spack install` exits 0. Its build log has no warning in
  `profile_bubble.cpp` or `InputFile.hpp`:
  `grep -nE 'profile_bubble.cpp|InputFile.hpp' <log> | grep -i warning`
  prints nothing.
- `<dev prefix>/bin/profile_bubble` exists.
- `bash -n scripts/tuolumne/sp_run.flux` passes.
- The Conventions checks for SPDX, `src/` comment-only, README sync and
  `beatnik_exe|rev-parse` print what they require.

**Met.** Commit `8f146f9`. The dev `spack install` (HIPCC flags cleared)
exited 0 and installed `beatnik@develop` at
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-ckhvawfcsuwhhgyltu2jhd3w7qh5zqfg`;
`bin/profile_bubble` exists there. The warning grep, run on that prefix's
`.spack/spack-build-out.txt.gz` through `zcat` (the full compile log;
`profile_bubble.cpp` built at its line 930), printed nothing. The only
warnings in the `profile_bubble` translation unit are Kokkos'
`Kokkos_HIP_KernelLaunch.hpp:59` occupancy warnings, which every HIP
translation unit of the build emits. `bash -n scripts/tuolumne/sp_run.flux`
passed. `grep -L SPDX-License-Identifier` on the two new files printed
nothing; `git diff -U0 src/` has no non-comment line; the README-sync grep
shows the table entry (`InputFile.hpp:522`), the schema line (`:1141`) and
the README rows (`README.md:452`, `:464`, `:502`);
`grep -nE 'beatnik_exe|rev-parse|/view' scripts/tuolumne/sp_run.flux` and
`grep -n 'Tessera::\|Canopy::Solver' profile_bubble.cpp` printed nothing. No
binary was run; behaviour is T2's.

### T2 — profiling env, stage, smoke and refusals — **DONE**

**Met.** The profiling env (`~/spack_envs/tuolumne_beatnik_profiling`, beatnik
clone at `fe26605`) installed at prefix `beatnik-develop-4425v4b…`, distinct
from the dev and production prefixes; its `spack.yaml` differs from
production's in the two spec lines only. At np 4 in pdebug: `help` rc=0 with
`Usage: profile_bubble` and `--br-fmm-m2l-op-count-cap`; `smoke` `rc=0 …
end=done` with one `config` line carrying all five required fields, two `end`
lines with `evals=3`, the six required `PROFILE_TIMER` keys, `demanded_max`
46967 and 46962, the overflow warning and `fb_count_cap` ≈ 1.83e6, its step
2002 line equal to `lf4`'s in all five fields, and four distinct GPUs bound;
`bad_br` and `bad_cap` refuse naming their options, `bad_br` with no `begin`;
the repeated `smoke` refuses naming the populated launch log and leaves it
unchanged. `sp_run.flux`'s header comment was reworded so `flux batch`
accepts it (user's ruling). Jobs and outputs: progress log `## T2`.

**Depends on:** T1.

**Fill in:**

- `systems/tuolumne/spack-profiling.yaml`: the profiling env's `spack.yaml`.
- `systems/tuolumne/claude.md` §1: three envs, the profiling env's purpose,
  and its two spec differences from production.
- `docs/environment-and-build.md`, only if it enumerates the envs (check;
  otherwise nothing).

**Removes:** nothing.

**Do:**

1. Create `~/spack_envs/tuolumne_beatnik_profiling/`:
   - `spack.yaml` = production's plus the two spec changes;
   - clones of `beatnik`, `canopy`, `tessera` and `cabana` checked out at
     T1's commit (beatnik) and production's commits (the rest).
2. Paste `flux jobs` into the log. Clear the HIPCC flags, then
   `spack -e <env> concretize -f && spack -e <env> install`. The user runs this
   step. Record `spack find -lv beatnik canopy` and the prefix, and check that
   the prefix differs from `spack -e ~/spack_envs/tuolumne_beatnik location -i beatnik`
   and from the production prefix.
3. Stage `sp/stage/` (`COMMIT`, both binaries from `<prefix>/bin`, `jobs/`)
   and `mkdir -p sp/logs`. Write the check args files into the stage itself,
   as `sp/stage/t2_<variant>.args`, because `sp_run.flux` takes the stage to
   be the args file's directory
   ([scripts/tuolumne/sp_run.flux:117-126](../scripts/tuolumne/sp_run.flux#L117-L126)).
   `t2_smoke.args` is `profile.args`'s content with `--steps 2` and no cap
   option (default 32768); the other variants are below.
4. Submit, each from a `sp_run.n1.pdebug-15m.flux` copy at np 4, with
   outputs under `sp/t2_check/`:
   1. `help`: `t2_help.args`, holding `--help`.
   2. `smoke`: `t2_smoke.args`.
   3. `bad_br`: `t2_bad_br.args`, the 2-step args with
      `--br-approximation direct`.
   4. `bad_cap`: `t2_bad_cap.args`, the 2-step args plus
      `--br-fmm-m2l-op-count-cap -1`.
   5. `smoke` again into its populated directory, once (2) has finished.

**Exit criterion:**

- `help` ends `rc=0`, and its launch log contains `Usage: profile_bubble` and
  `--br-fmm-m2l-op-count-cap`.
- `smoke` prints `[sp_run] smoke rc=0 … end=done`, plus:
  - one `config` line with `canopy_profiling_level=2 beatnik_profiling_level=2 quantize_root=1 m2l_op_count_cap=32768 N=483074`;
  - two `end` lines with `evals=3`;
  - `PROFILE_TIMER` keys including `dn_build_ilist`,
    `ilist_s3_classify_pairs`, `ilist_s4_op_table_build`, `m2l_kernel`,
    `p2p_total` and `ff_evaluate_total`;
  - `demanded_max` ≥ 0 on both `end` lines;
  - the overflow warning present, and `fb_count_cap > 0`.

  The smoke's progress line at step 2002 equals `lf4`'s in `centroid_z`,
  `zmax`, `max|S|`, `minQ` and `minEdge` (same cap, same arithmetic).
- `bad_br` exits non-zero with `profile_bubble: error:` naming
  `--br-approximation` and prints no `BEATNIK_PROFILE begin`. `bad_cap` exits
  non-zero naming `--br-fmm-m2l-op-count-cap`.
- The repeated `smoke` prints `[sp_run] FAIL:` naming the populated directory,
  `end=failure`, and writes no new launch-log line.

### T3 — measure the M2L key demand and fix the cap — **DONE**

**Met.** Both demand runs (cap 671,088, 3 steps, pdebug) ended `end=done`
with `demand_saturated=0` and `demanded_max` 57572/57626/57600 at np 1 and
46967/46962/47086 at np 4, all ≥ 0. `D` = 57,626 (np 1, sample 2), 4D =
230,504, so `C` = 262,144 = 2¹⁸ and 4D ≤ C ≤ 671,088. `profile.args` carries
that cap; its non-comment diff against `large.args` is the three edits in
"Runs". `verify_np04` (`profile.args` with `--steps 3`, np 4, four distinct
GPUs) ended `rc=0 … end=done`, printed no `M2L op count exceeded` line, and
had `fb_count_cap=0`, `overflow_clears_max=0`, `fb_dropped=0` on all three
`end` lines and `width_changes_max=0` on samples 2 and 3, against T2's `smoke`
(cap 32768: 24 warnings, `fb_count_cap` ≈ 1.83e6). Its step-2002 line equals
`smoke`'s in all five compared fields. Steady s/step: np 4 2.157 s (`smoke`
3.981 s), np 1 4.585 s; setup wall 17.0 s and 42.1 s. Jobs, measurements
and outputs: progress log `## T3`.

**Depends on:** T2.

**Fill in:**

- `scripts/tuolumne/steve_profiling/profile.args`, per Approach, "Runs",
  with the chosen `C`.

**Removes:** nothing.

**Do:**

1. Two jobs with `sp/stage/t3_demand.args`, which is `t2_smoke.args` with
   `--steps 3` and `--br-fmm-m2l-op-count-cap 671088`: np 1 and np 4,
   pdebug 15m, into `sp/t3_cap/demand_np01`, `demand_np04`.
2. `D` = the largest `demanded_max` over both runs and all steps. If
   `demand_saturated=1` anywhere, stop: the demand exceeds 2²⁰ keys, and the
   design's sizing does not hold (R1). Set `C` = the smallest power of two
   ≥ 4D, at most 671,088. Write and commit `profile.args`, and copy it to
   `sp/stage/profile.args`.
3. One job: `sp/stage/profile.args` with `--steps 3`, np 4, into
   `sp/t3_cap/verify_np04`.
4. Record per run: s/step (median over samples 2–3 of `drv_step_wall` max),
   setup wall (launch start to the first `begin` line), `op_cache_size_max`,
   `keys_built_max` per sample and peak `rss_kb`. Compare `verify_np04`'s
   steady s/step with `smoke`'s (T2, cap 32768, same build): that is the cap
   fix's effect.

**Exit criterion:**

- `demanded_max ≥ 0` and `demand_saturated=0` on every `end` line of both
  demand runs. The log states `D`, `C` and `4D ≤ C ≤ 671,088`.
- `verify_np04` ends `end=done`, prints no `M2L op count exceeded` line, and
  has `fb_count_cap=0`, `overflow_clears_max=0` and `fb_dropped=0` on every
  `end` line. `width_changes_max=0` on samples 2 and 3.
- The failure direction is T2's `smoke`: same build, cap 32768, warning
  present, `fb_count_cap > 0`.
- `verify_np04`'s step-2002 progress line equals `smoke`'s in the fields T2
  compares, to the printed digits, or the difference is logged with the two
  lines.

### T4 — parse, plot and check scripts, tested on T3's runs — **DONE**

**Depends on:** T3.

**Met.** Commit `fc2c5a9`, run on the login node with no job. On
`sp/t3_cap/demand_np01` (cap 671,088) and `verify_np04` (cap 262,144),
`parse_profile.py --ranks` and `make_figures.sh` exited 0 and wrote the 24
files `sp/t4_check/figures/{default,extended,ilist_split,beatnik}/fmm_strong_{first,steady}.{pdf,png,csv}`.
Every CSV holds rows for np 1 and np 4. `check_profile.py` exited 0 and
printed the "other" share of all eight figures: `default` 0.9 %/5.8 % first
and 0.7 %/4.4 % steady (np 1/np 4); `extended`, `ilist_split` and `beatnik`
each 0.0 %–0.1 %. The `extended` share is small. The truncated copy
(`done` deleted) made `parse_profile.py` exit 1 with an error naming the log
and the missing `done` record. With `--allow-partial` it exited 0 with a
warning. T2's `help.launch.log` was rejected with rc 1: its usage-text `done`
line (line 270) is not a real record. Nesting: no set plots `dn_build_ilist`
beside its split. In `ilist_split` it appears only as "Ilist: rest", with S3
and S4 subtracted, so its net coefficient is 1 and S3's and S4's are 0.
`phases_beatnik.json`'s keys are exactly the ten `ff_*` phases. Every key
named by `PHASES` and the JSONs, and every key the two "other" totals use,
occurs in `verify_np04`'s `PROFILE_TIMER` records. Steady step walls from
`check_profile.py` (4.585 s, 2.157 s) equal T3's.

**Fill in:** `scripts/tuolumne/steve_profiling/{parse_profile.py,plot_profile.py,check_profile.py,make_figures.sh,phases_extended.json,phases_ilist_split.json,phases_beatnik.json}`,
per Approach, "Analysis tooling". `parse_profile.py`:

- takes run directories or launch logs, plus `--out-dir` and `--ranks`;
- exits non-zero naming the run when a log has no `### BEATNIK_PROFILE done`,
  unless `--allow-partial` is given;
- drops a sample whose `end` line is missing.

`make_figures.sh` takes the results directory and the output directory as
arguments.

**Removes:** nothing.

**Reference:**

- `../canopy/scripts/tuolumne/scaling/parse_scaling.py`;
- `../canopy/figures/{plot_scaling.py,check_figures.py,make_figures.sh,phases_extended.json,phases_ilist_split.json,CLAUDE.md}`
  ("Phase sets and nesting": what may not be plotted together).

**Do:** run the pipeline on `sp/t3_cap/demand_np01` and `verify_np04` into a
scratch directory under `sp/t4_check/`. Then run it on a copy of
`verify_np04`'s launch log with its `done` line deleted.

**Exit criterion:**

- On the two T3 runs, `make_figures.sh` exits 0 and writes, for each of the
  four phase sets, `fmm_strong_first` and `fmm_strong_steady` `.pdf`, `.png`
  and `.csv`, each with bars for np 1 and np 4.
- `check_profile.py` prints the "other" share for every figure and exits 0.
  The `extended` set's "other" share is reported, not bounded: a large share
  is a finding for T5.
- On the truncated copy, `parse_profile.py` exits non-zero naming that log and
  the missing `done`. With `--allow-partial` it exits 0 and prints a warning.
- Phase nesting: no JSON plots `dn_build_ilist` beside its `ilist_s*` split,
  and `phases_beatnik.json`'s keys are exactly the ten `ff_*` phases.

### T5j — submit the five 200-step runs — **DONE**

**Depends on:** T3.

**Met.** No code changed; the binary is T2's (`4d453207…`, profiling clone
`fe26605`). The four pre-submit checks passed: the staged `profile_bubble` and
`adaptive_mesh_bubble` md5s (`4d453207…`, `8ac33962…`) equal `COMMIT`'s and the
profiling prefix's `bin/`; `md5sum -c` of the `split4` restart against
`rb/restart/MD5SUMS` printed `OK`; `cmp` of `sp/stage/profile.args` with the
committed file was silent; `flux jobs` listed no active job, so no
profiling-env install was pending. Each of the five job copies in
`sp/stage/jobs/` differs from `sp_run.flux` only in its `--nodes`, `-t` and
`-q` lines (`diff`) and passes `bash -n`. `flux jobs` reported all five
accepted (SCHED): `f3octhmVKNsh` strong_np01 1 node pdebug 2040 s;
`f3octk77hg9M` strong_np04 1 node pdebug 1320 s; `f3octkNNnHPD` strong_np16
4 nodes pdebug 1320 s; `f3octnZN4mQK` strong_np32 8 nodes pbatch 1320 s;
`f3octnsQk2Mm` strong_np64 16 nodes pbatch 1320 s. The log's `## T5j` has the
table and the outputs.

**Fill in:** nothing in the tree. The log records the submissions.

**Submits:**

- `sp_run.flux` copies in `sp/stage/jobs/`, args `sp/stage/profile.args`,
  restart from the `split4` file, tags `strong_np01` … `strong_np64`, outputs
  `sp/runs/<tag>/`.
- np 1, 4, 16, 32, 64 on 1, 1, 4, 8, 16 nodes.
- Limits and queues from Approach, "Cost estimates and queues": np 1
  `sp_run.n1.pdebug-34m.flux`; np 4 `sp_run.n1.pdebug-22m.flux`; np 16
  `sp_run.n4.pdebug-22m.flux`; np 32 `sp_run.n8.pbatch-22m.flux`; np 64
  `sp_run.n16.pbatch-22m.flux`.
- Expected run time about 16 min for np 1 and under 8 min for the others
  (T3's measurements). np 32 and np 64 queue in pbatch for an unknown time
  (R8), so the five jobs together outlast a session, which is why this is a
  submit task.
- Staged directory `sp/stage/`; job logs `sp/logs/`.

**Removes:** nothing.

**Do:**

- Before submitting, confirm that:
  - the staged binary md5s equal `COMMIT`'s and the profiling prefix's;
  - `md5sum -c rb/restart/MD5SUMS` passes;
  - `sp/stage/profile.args` equals the committed file;
  - `flux jobs` shows no profiling-env install pending.
- Write one job copy per (nodes, queue, `-t`), and submit all five.

**Exit criterion:** `flux jobs` lists five accepted jobs, each with the nodes,
queue and limit the log's table gives for its np. The log's `**Jobs:**` line
carries each ID with its tag.

### T5 — audit, figures, analysis — **DONE**

**Depends on:** T5j, T4.

**Met.** No code changed; the binary is T2's (`4d453207…`, profiling clone
`fe26605`), echoed by all seven job logs. T5j's np 1, 4 and 16 runs and the
45m reruns `strong_np32_r2` (`f3ozRorDGgUo`) and `strong_np64_r2`
(`f3ozTXmzX23h`) each ended rc 0, `end=done`, with a real `done … steps=200`
record and 200/200 samples; the capped 22m runs ended `rc=142 end=cap`, np 32
with no sample and np 64 at sample 158 (step 2159). All seven are in the log's
`## T5` table. In the five complete runs no `M2L op count exceeded` line
appears, `fb_count_cap = 0` on every `end` line, overflow clears and width
changes sum to 0, the cache peaks at 58,302 keys against `C = 262,144`, and
every rank has its own GPU. `parse_profile.py` (no `--allow-partial`),
`make_figures.sh` and `check_profile.py` ran rc 0 on those five;
`reports/steve_profiling/` holds both states' `.pdf`/`.png`/`.csv` for all
four phase sets, every CSV with bars at np 1, 4, 16, 32 and 64, plus
`check_profile.txt` and `README.md`. Steady s/step: 4.306, 2.139, 1.445,
1.355, 1.385; np 4's 2.139 against `lf4`'s 4.137.

**Fill in:**

- `reports/steve_profiling/`: the four phase-set directories,
  `check_profile.txt`, and `README.md`, modelled on
  `../canopy/figures/README.md`:
  - layout;
  - which phase set to use, with its "other" shares;
  - run checks;
  - a findings table of median ms per evaluation and s/step at each np;
  - the dominant phases in `first` and `steady`;
  - the scaling of the interaction-list build and its S3 / S4 split;
  - communication phases at np 32 and np 64;
  - Beatnik's share of the step outside `ff_solve`;
  - the cap fix's effect (T3);
  - caveats: level-2 fences, one run per point, and `first` as the mean of
    three evaluations.

**Removes:** nothing.

**Do:**

1. For each run, record `rc`, `end`, samples completed and setup wall, plus:
   - steady median s/step and peak `rss_kb`;
   - the maximum over steps of `op_cache_size_max`, against `C`;
   - totals of `width_changes_max` and `overflow_clears_max`;
   - `fb_count_cap` and `fb_range_guard`;
   - whether every `mpibind` line names a distinct GPU.

   Report a run that ended `cap` or `failure` with its last complete sample.
   Do not resubmit within this design unless the output shows a defect in
   this design's code or its walltime sizing. Such a defect is fixed and
   resubmitted.
2. Resubmit np 32 and np 64, whose 22m runs ended at the cap (Approach, "Cost
   estimates and queues"). Each runs from a new job copy in `sp/stage/jobs/`,
   `sp_run.n8.pbatch-45m.flux` and `sp_run.n16.pbatch-45m.flux`, differing
   from `sp_run.flux` only in `--nodes`, `-q pbatch` and `-t 45m`. Tags are
   `strong_np32_r2` and `strong_np64_r2`, outputs `sp/runs/<tag>/`; the
   capped runs' directories stay untouched. Args, restart and stage are
   T5j's, after T5j's four pre-submit checks are repeated. The pbatch queue
   wait runs to hours (R8), so the wait goes to the controller.
3. Once both reruns finish, run `parse_profile.py --ranks` on `strong_np01`,
   `strong_np04`, `strong_np16`, `strong_np32_r2` and `strong_np64_r2` into
   `sp/results/`, then `make_figures.sh` and `check_profile.py` into
   `reports/steve_profiling/`.
4. Write `README.md` and append `## T5` to the log: the run table (all seven
   runs, the capped ones included), the multi-node setup wall, the
   whole-step s/step at each np, the np 4 profiled s/step beside `lf4`'s
   4.137, and the findings.

**Exit criterion:**

- Every run's status is in the log's `## T5` table. A run without
  `end=done` is named with its last sample and stop reason.
- `reports/steve_profiling/` holds, for each of the four phase sets, both
  states' `.pdf`/`.png`/`.csv` with bars at every np that completed, np 32
  and np 64 taken from the `_r2` runs. It also holds `check_profile.txt` and
  `README.md`.
- In every completed run, no `M2L op count exceeded` line appears and
  `fb_count_cap = 0` on every `end` line. Any run where either fails is named
  in the README's run checks, with the step it first failed at, and the
  figures for that np are captioned as including fallback.

## Known risks

**R1 — the demand exceeds the byte budget.** `demand_saturated=1`, or
`4D > 671,088`. This presents in T3. If `D ≤ 671,088`, set `C = 671,088` and
note the reduced margin. If `D > 671,088`, the 2 GiB budget binds, and raising
`m2l_op_table_byte_budget` needs its own CLI option and a decision. Stop and
log it. **Closed by T3:** `D` = 57,626, `4D` ≤ `C` = 262,144; no saturation.

**R2 — the cache outgrows `C` over 200 steps.** `overflow_clears_max > 0`
part-way through a T5 run. `op_cache_size_max` against `C` tells it apart from
a per-tree overflow: a cache that reaches `C` after growing is accumulation,
and an overflow at sample 1 is demand. Report the step it happened at. A rerun
with a larger `C` is a T5 defect fix. **Closed by T5:** the cache peaked at
58,302 keys over 1,000 steps, with no overflow clear.

**R3 — restart with an empty `--checkpoint-dir`.** `Solver::setup` builds
`CheckpointIO` with the checkpoint directory before `RestartReader::load`
([src/Beatnik_Solver.hpp:245-252](../src/Beatnik_Solver.hpp#L245-L252),
`:1047-1052`). If an empty directory breaks the reader, T2's `smoke` fails at
`restarted from` with an IO error. The fix belongs in `profile_bubble`: pass a
read-only scratch directory, and still write nothing. It must not be fixed in
`src/`. **Closed by T2:** the restart read the checkpoint and wrote nothing.

**R4 — the level-2 fences distort the picture.** This presents as a profiled
np 4 s/step well above `lf4`'s 4.137 even after the cap fix. Separate it by
comparing `drv_step_wall` against the summed plotted phases ("other") and
against `ff_evaluate_total`. A large "other" with a small `ff_*` remainder is
fence and driver overhead, not FMM work. It is reported, not tuned. **Did not present (T3, T5):** np 4 profiled
2.139 s/step against `lf4`'s 4.137.

**R5 — strong scaling runs out of work at np 64.** About 7,550 vertices per
rank at np 64. A `ncrit = 64` tree then has very few leaves per rank, and
replicated-cell communication dominates, as in Canopy's weak np 64 points.
This presents as comm bars that grow with np. It is a finding, not a defect. **Presented in part (T5):** steady comm is flat
from np 16 to np 64 and stops shrinking; `first` comm grows with nodes. It is
in the README's findings.

**R6 — Canopy's multi-node exit segfault.** Canopy's README Known Issues
describe a segfault at exit after `done` on multi-node runs. This presents as
`rc=139` with the `done` line present. `sp_run.flux`'s `end=done` keys on the
`done` line, so the data counts as complete. The README notes the rc. **Did not present (T5):** no multi-node run ended
rc 139.

**R7 — the profiling env picks up a dependency rebuild.** Cabana and Tessera
are develop specs with their own clones, so the first install builds them.
This presents as a long install, or the HIPCC `--hip-link .` link error
(systems doc §3). Clear the flags and re-concretize. **Closed by T2:** the env installed; its
cabana clone is a detached HEAD at `refs/pull/47/head` (`a62b012`).

**R8 — pbatch queue wait.** np 32 and 64 may queue for hours. T5j does not wait for them. T5 starts when all five have
finished or failed, and hands the wait for its np 32 and np 64 reruns to the
controller. **Presented (T5j, T5):** the 22m pair waited about 37.5 h; the
reruns 2.7 h and 7.9 h.
