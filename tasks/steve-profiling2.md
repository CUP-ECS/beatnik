# FMM phase profiling of the rising bubble under the optimized Canopy: `ExactTopology` against `AdmissibleTopology`

**Status:** IN PROGRESS

## Problem

[steve-profiling.md](steve-profiling.md) (COMPLETE) profiled Beatnik's
production FMM problem with Canopy `9cb0682`. That problem is the
483,074-vertex rising bubble restarted at `t = 3.0` and advanced 200 steps at
np 1, 4, 16, 32 and 64. Its figures and findings are in
`reports/steve_profiling/README.md`. Its steady step is 4.306, 2.139, 1.445,
1.355 and 1.385 s. `ff_maintain`, Canopy's `auto_maintain` under
`ExactTopology`, takes 1.960 s of the 4.306 s step at np 1 and 0.744 of
2.139 s at np 4. It is the largest Beatnik phase after `ff_solve`.

Canopy `develop` is now at `d6df8a2`. Between `9cb0682` and `d6df8a2`, five
optimization designs landed in `../canopy/tasks/`: `opt-ilist-build`,
`opt-admissible-maintain`, `opt-exact-maintain` and `optimizations1`, plus the
`cheap-maintain` policy work that precedes them. Two of them change one
maintenance policy each:

- **`ExactTopology`** (Canopy's default): build a fresh tree, compare cell
  keys, and rebalance on any change (`../canopy/src/Canopy_Solver.hpp:604-634`).
  `opt-exact-maintain` made its re-key, comm-plan finalize and partition
  graph cheaper.
- **`AdmissibleTopology`**: keep the existing complete-octant tree while every
  particle re-bins into an existing leaf, no leaf exceeds
  `max_leaf_occupancy_factor × ncrit`, and the per-rank imbalance stays within
  tolerance (`:41-58`, `:879-948`). `opt-admissible-maintain` and
  `optimizations1` cut its kept-path sweep setup and compacted the empty cells
  out of the M2L and P2P lists.

Beatnik cannot select either policy. `FarFieldSolver::buildConfig`
([src/Beatnik_FarFieldInterface.hpp:1148-1182](../src/Beatnik_FarFieldInterface.hpp#L1148-L1182))
sets neither `FmmConfig::maintain_policy`, `complete_octants` nor
`empty_leaf_pairs`, so every Beatnik run uses Canopy's defaults: `ExactTopology`,
no complete octants, `EmptyLeafPairs::All`.

This design reruns steve-profiling's measurement against Canopy `d6df8a2`
twice and compares three configurations:

| label | Canopy | `maintain_policy` | `complete_octants` | `empty_leaf_pairs` |
| --- | --- | --- | --- | --- |
| `baseline` | `9cb0682` | `ExactTopology` | 0 | `All` |
| `exact` | `d6df8a2` | `ExactTopology` | 0 | `All` |
| `admissible` | `d6df8a2` | `AdmissibleTopology` | 1 | `NearOccupied` |

`admissible` is Canopy's own `rep_adm` configuration
(`../canopy/scripts/tuolumne/opt_profile/README.md:35`), with
`max_leaf_occupancy_factor` 2.0 and `rebalance_imbalance_tolerance` 0.10 at
their defaults. `exact` builds the same tree as `baseline`, so `exact` against
`baseline` isolates the Canopy optimizations. `admissible` against `exact`
compares the two policies on the optimized code.

**End state.**

- Example 02 takes `--br-fmm-maintain-policy exact|admissible`,
  `--br-fmm-complete-octants 0|1` and `--br-fmm-empty-leaf-pairs all|near-occupied`.
  They set three new `FmmParams` fields that `buildConfig` copies into
  `Canopy::FmmConfig`, with defaults equal to Canopy's.
- `profile_bubble`'s `config` record names the three settings.
- The profiling env `~/spack_envs/tuolumne_beatnik_profiling` builds Canopy
  `d6df8a2` and Beatnik at T1r's commit.
- Ten 200-step runs: `exact_np{01,04,16,32,64}` and `adm_np{01,04,16,32,64}`.
- `reports/steve_profiling2/` holds the steve-profiling figure set for each of
  the three configurations, plus a `maintain` phase set and comparison figures
  across the three. A `README.md` answers two questions: how the optimized
  Canopy compares with the baseline, and which policy is faster for the rising
  bubble at each np.

**Out of scope:**

- Re-running the baseline. Its five complete runs
  (`/p/lustre5/stewartj/beatnik/sp/runs/strong_np{01,04,16}`,
  `strong_np{32,64}_r2`) are re-parsed, not re-run.
- Tuning the admissible thresholds (`max_leaf_occupancy_factor`,
  `rebalance_imbalance_tolerance`), `tree_balance_max_level_delta`, θ, order
  and ncrit. These stay at 0.3, 3 and 64.
- Exposing `MaintenanceReport::Reason` (why a step rebalanced). Only the
  action counts that `profile_bubble` already prints are analysed.
- Accuracy studies, weak scaling, repeated reps, dynamic remeshing, checkpoints
  during profiled runs.
- The production env and its install, and Canopy source changes.
- Re-running the regression gate or the `milestone` tier against Canopy
  `d6df8a2`. The new `FmmParams` fields default to Canopy's own values, so
  Beatnik passes the same `FmmConfig` as before.

## Approach

**Expose the three Canopy knobs, rebuild the profiling env on the optimized
Canopy, re-measure the M2L key demand for both policies, run ten 200-step
runs, and extend steve-profiling's pipeline with a maintenance phase set and
three-way comparison figures.**

### The three options

T1 adds two Beatnik enums in `src/Beatnik_Types.hpp`, beside `FarFieldBasis`
([:189-193](../src/Beatnik_Types.hpp#L189-L193)). Each mirrors a Canopy enum,
so `Beatnik_Params.hpp` does not include Canopy, which is optional
(`BEATNIK_ENABLE_CANOPY`):

- `enum class FmmMaintainPolicy { ExactTopology, AdmissibleTopology }`
  mirrors `Canopy::MaintainPolicy` (`../canopy/src/Canopy_Solver.hpp:53-57`);
- `enum class FmmEmptyLeafPairs { All, NearOccupied }` mirrors
  `Canopy::EmptyLeafPairs` (`../canopy/src/Canopy_CommunicationPlan.hpp:147-151`).

`FmmParams` ([src/Beatnik_Params.hpp:169-539](../src/Beatnik_Params.hpp#L169-L539))
gains three fields. Each carries a doc comment naming the `FmmConfig` member
it reaches and Canopy's constraint on it:

- `FmmMaintainPolicy maintain_policy = FmmMaintainPolicy::ExactTopology`;
- `bool complete_octants = false`;
- `FmmEmptyLeafPairs empty_leaf_pairs = FmmEmptyLeafPairs::All`.

`buildConfig` maps them with an exhaustive `switch`, as `autoMaintain` maps
Canopy's action ([:912-928](../src/Beatnik_FarFieldInterface.hpp#L912-L928)).
Adding defaulted members changes no signature, so no caller changes.

Example 02's option table gains three entries after
`--br-fmm-m2l-op-count-cap`
([InputFile.hpp:522-532](../examples/02_adaptive_mesh_bubble/InputFile.hpp#L522-L532)).
Each goes through `parseEnumValue` (`:121`), which throws on an unknown value
and names the option:

- `--br-fmm-maintain-policy` takes `exact` or `admissible`;
- `--br-fmm-complete-octants` takes `0` or `1`, through `parseEnumValue<bool>`
  or an explicit two-value check;
- `--br-fmm-empty-leaf-pairs` takes `all` or `near-occupied`.

The cross-option constraints stay Canopy's. The `Canopy::Solver` constructor
throws `std::invalid_argument` for `AdmissibleTopology` or `NearOccupied`
without `complete_octants`, naming both members
(`../canopy/src/Canopy_Solver.hpp:354-375`). Beatnik does not duplicate the
check. T2's `bad_adm` job shows that the message reaches the launch log and
that the exit status is non-zero.

### `profile_bubble`

The `config` record
([profile_bubble.cpp:316-326](../examples/02_adaptive_mesh_bubble/profile_bubble.cpp#L316-L326))
gains three fields after `m2l_op_count_cap`:
`maintain_policy=<exact|admissible> complete_octants=<0|1> empty_leaf_pairs=<all|near_occupied>`.
The grammar comment (`:50-52`), the `--help` grammar (`:232-233`) and the
README "Profiling a restart" grammar change with it. Nothing else in
`profile_bubble` changes. The `end` record's `maint_setup`, `maint_migrate`,
`maint_rebalance` and `maint_rebuild` already count the actions per step.

### The profiling env

`~/spack_envs/tuolumne_beatnik_profiling` is reused. Its `spack.yaml` is
unchanged: it differs from production's only in the two `profiling_level=2`
spec lines. Its clones are pinned as follows:

- `canopy`: `d6df8a2` (branch `develop`);
- `tessera`: `308885b`, the same as the dev env's;
- `cabana`: `a62b012`, the same as the dev env's;
- `beatnik`: T1r's commit.

Moving its Canopy clone makes the env's install describe the optimized Canopy.
The baseline binary stays in steve-profiling's stage,
`/p/lustre5/stewartj/beatnik/sp/stage/bin/profile_bubble` (md5 `4d453207…`).
Job scripts select the env with steve-profiling's mechanism (`sp_run.flux`
exports `BEATNIK_SPACK_PROD_ENV` and `BEATNIK_USE_PROD=1`). The install
follows systems doc §3: clear `HIPCC_*_FLAGS_APPEND`, run
`spack concretize -f`, then `spack install`. Never install while a job of
this design is queued or running.

### The cap

`C` is chosen by steve-profiling's rule, with both policies measured.
Complete octants add empty leaves, and with them M2L pairs and possibly
operator keys. `opt-ilist-build` C also re-keyed the operator cache on the
physical half-width (`../canopy/tasks/opt-ilist-build.md`, "Problem").
T3 runs each policy at cap 671,088 (only the 2 GiB byte budget binds) at np 1
and np 4 and reads `demanded_max`. `D` = the largest `demanded_max` over the
four runs. `C` = the smallest power of two ≥ max(4D, 262,144), and at most
671,088. The floor of 262,144 keeps steve-profiling's cap, so the three
configurations share it unless the demand forces otherwise. Both policies run
with the same `C`.

### Runs

- **Input.** Steve-profiling's restart:
  `/p/lustre5/stewartj/beatnik/rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`
  (md5 in `rb/restart/MD5SUMS`; the directory is read-only).
- **Arguments.** Two committed files in
  `scripts/tuolumne/steve_profiling/`. Each is `profile.args` with its
  `--br-fmm-m2l-op-count-cap` value set to `C`, plus one appended line:
  - `profile_exact.args`:
    `--br-fmm-maintain-policy exact --br-fmm-complete-octants 0 --br-fmm-empty-leaf-pairs all`;
  - `profile_admissible.args`:
    `--br-fmm-maintain-policy admissible --br-fmm-complete-octants 1 --br-fmm-empty-leaf-pairs near-occupied`.

  `profile.args` itself is unchanged: it is the baseline's record.
- **Rank counts.** np 1, 4, 16, 32 and 64, at 4 ranks per node, on 1, 1, 4, 8
  and 16 nodes. One run per (policy, np). Tags are `exact_np01` … `exact_np64`
  and `adm_np01` … `adm_np64`.
- **Limits.** Steve-profiling's formula:
  `-t = ceil((1.5 × (setup + 200 × s/step) + 600 s) / 60)` minutes, at least
  15. The inputs are T3's measured setup and steady s/step per policy: np 1's
  figures for np 1, and np 4's for np 4 and np 16. np 32 and np 64 run at
  `-t 45m` in pbatch. One multi-node allocation in steve-profiling spent about
  460 s before its first record (`steve-profiling.md`, "Cost estimates and
  queues").
- **Queue rule:** `pdebug` when `-t ≤ 45m` and np ≤ 16; otherwise `pbatch`.

### Analysis tooling

steve-profiling's pipeline in `scripts/tuolumne/steve_profiling/` is extended
in place. Each change is additive and keeps the baseline's logs parseable:

| file | change |
| --- | --- |
| `parse_profile.py` | five new columns: `maintain_policy`, `complete_octants`, `empty_leaf_pairs`, `theta` and `ncrit`. Each is read from the `config` record, as `order` is (`parse_profile.py:132-135`); a log whose `config` record lacks the field gets `unrecorded`. The baseline binary prints `theta` and `ncrit` but none of the other three. |
| `plot_profile.py` | an opt-in `--absent-as-zero` flag: a phase key absent from a sample counts as 0 instead of raising in `phase_stats` (`:133-137`). Without the flag a missing key is still an error. Only the `maintain` set passes it. |
| `make_figures.sh` | a third argument, `exact` or `admissible`. It fails if `profile_steps.csv`'s `maintain_policy` holds any value other than that argument, or `unrecorded` with `exact`. It adds the phase set `maintain` from `phases_maintain_<argument>.json` with `--total ff_maintain --absent-as-zero`. |
| `phases_maintain_exact.json`, `phases_maintain_admissible.json` | new: `ff_maintain` tiled by Canopy's maintenance timers. Both files use the labels below, so the comparison lines them up. |
| `check_profile.py` | the `other` share for the `maintain` set; per-np step-action fractions (`maint_migrate`, `maint_rebalance`, `maint_rebuild` over `evals`, steady samples). A missing steady series raises an error naming the series (steve-profiling `## Sweep` follow-up 2, `check_profile.py:131-132`). |
| `compare_profile.py` | new, described below. |
| `make_compare.sh` | new: runs `compare_profile.py` for every figure below. |

**The `maintain` phase sets.** The keys are Canopy's
(`../canopy/src/Canopy_Profiling.hpp:96-102`, `:183-201`). Their nesting is
read from `Canopy_Solver.hpp`. `maint_admissibility` encloses `maint_rebin`
and, on the admissible path only, `redistribute` (`:886-911`). Rebuild's
`setup_total` encloses `builder_build`, `partition`, `sort_by_leaf` and
`comm_plan_build` (`:953-1040`). `partition_graph` and `partition_parmetis`
are inside `partition`/`repartition`. So no set lists an enclosing key beside
its children:

| label | exact keys | admissible keys |
| --- | --- | --- |
| Escape check | `maint_rebuild_check` | `maint_rebuild_check` |
| Policy decision | `maint_key_snapshot`, `maint_compare_build`, `maint_key_diff` | `maint_admissibility` minus `redistribute` |
| Redistribute | `redistribute` | `redistribute` |
| Tree build / re-key | `builder_build` | `builder_build` |
| Repartition | `repartition`, `partition` | `repartition`, `partition` |
| Sort by leaf | `sort_by_leaf` | `sort_by_leaf` |
| Comm plan build | `comm_plan_build` | `comm_plan_build` |
| Sweep setup / refresh | `maint_sweep_setup` | `maint_sweep_setup` |

The total is `ff_maintain`. It encloses `auto_maintain` plus the Beatnik
`switch` ([src/Beatnik_FarFieldInterface.hpp:1624-1626](../src/Beatnik_FarFieldInterface.hpp#L1624-L1626)),
and on the first evaluation solver construction and `setup`
(`:1573`, `:1644`). A `Rebuild` step's `setup_total` remainder therefore shows
in `other`. Before any job runs, T4 checks every nesting claim in this table
against the Canopy source and records the line numbers in the log.

Canopy prints a timer key only once the run has hit it; from then on it prints
the key in every sample, as 0 when idle. A run under `exact` that rebalances on
every step never records `redistribute` (the Migrate path,
`Canopy_Solver.hpp:745`), and a run under `admissible` that never rebalances
never records `repartition` (`:1049`, `:1063`). T3's runs show both, and the
baseline CSVs hold no `redistribute`. A key first hit part-way through a run is
absent from the samples before it. So the `maintain` set is plotted with
`--absent-as-zero`, both JSONs keep every row of the table, and the other sets
keep the absent-key error.

**`compare_profile.py`.** It takes `--run LABEL=RESULTS_DIR`, repeated (the
three labels in "Problem", in that order), plus `--out-dir`. It imports
`plot_profile.py`'s loading and `phase_stats` (same directory; no copies). A
bar is the same statistic as `plot_profile.py`'s: the median over samples of
the across-rank mean, divided by `evals`, in ms per BR evaluation. It refuses
input dirs that differ in `N`, `order`, `theta`, `ncrit` or `basis`, or whose
sets of np differ. It names a differing `m2l_op_count_cap` in each figure
title. It writes to `<out>/compare/`:

- `step_wall.{pdf,png,csv}`: steady median `step_wall_max_s` against np, one
  line per label, log-2 x axis. The `first` step wall is a second panel. The
  CSV adds the speed-up of each label against `baseline` and of `admissible`
  against `exact` at each np.
- `<set>_<state>.{pdf,png,csv}` for set ∈ {`beatnik`, `extended`, `maintain`}
  and state ∈ {`first`, `steady`}: one panel per np, phases on x, three bars
  per phase (one per label), with error bars from `plot_profile.py`.
  `maintain` uses each label's own JSON, matched by label, with absent keys
  as 0, as `--absent-as-zero` does.
- `maintain_actions.{pdf,png,csv}`: per np, the fraction of steady
  evaluations that were Migrate, Rebalance and Rebuild, as one stacked bar per
  label.

Every file cites its source in its docstring. The ported ones keep their
existing citation of Canopy commit `9cb0682`.

### Report

```
reports/steve_profiling2/            (untracked, like reports/steve_profiling)
  README.md
  check_profile_{baseline,exact,admissible}.txt
  baseline/<set>/fmm_strong_{first,steady}.{pdf,png,csv}
  exact/<set>/…
  admissible/<set>/…
  compare/…
```

`<set>` is `default`, `extended`, `ilist_split`, `beatnik` or `maintain`.
`baseline/` is regenerated from re-parsed baseline logs, so that it has a
`maintain` set and the new columns.

### Lustre layout

```
/p/lustre5/stewartj/beatnik/sp2/
  stage/    COMMIT, bin/profile_bubble, bin/adaptive_mesh_bubble,
            profile_exact.args, profile_admissible.args,
            t2_<variant>.args, t3_<variant>.args, jobs/
  logs/     job logs ({{name}}.{{jobid}}.log) and install logs
  t2_check/ T2's smoke and refusal runs
  t3_cap/   T3's demand and verify runs
  runs/{exact,adm}_np{01,04,16,32,64}/
  results/{baseline,exact,admissible}/   parse_profile.py output
```

`stage/COMMIT` records the same items as steve-profiling's: the dev HEAD,
the HEAD of each of the profiling env's four clones, `spack find -lv beatnik canopy`,
the install prefix, and the md5 of each staged binary. Binaries are copied
from the prefix's `bin/`, never from the view.

### Job script

`scripts/tuolumne/sp_run.flux` is reused unchanged in interface:
`<args file> <np> <out> <tag> <restart path>`, where the stage is the args
file's directory. T1 makes one change: the end test at `:207` becomes
anchored, `grep -qE '^[0-9.]+ ### BEATNIK_PROFILE done np=[0-9]'`, so that the
grammar line of `--help` no longer counts as `done` (steve-profiling
`## Sweep` follow-up 1). T5 changes the cap test at `:203` to count only
the scheduler's `type=timeout` or `wall ≥ CAP_DETECT`, so a task crash reads
`end=failure`, and may add diagnostics that leave the computation and the
walls unchanged. Job copies go in `sp2/stage/jobs/` as
`sp_run.n<nodes>.<queue>-<t>m.flux`. Each differs from the committed script
only in `--nodes`, `-q`, `-t` and the `--output` directive, which names
`/p/lustre5/stewartj/beatnik/sp2/logs/`. Submit them with `flux batch` from
the repository root.

### Conventions

| Convention | Why | Check |
| --- | --- | --- |
| Every new file carries the BSD-3-Clause block with `SPDX-License-Identifier: BSD-3-Clause` in its comment style (JSON and args files excepted, as in steve-profiling) | Project header rule (CLAUDE.md) | `grep -L SPDX-License-Identifier <new .py/.sh/.cpp/.hpp>` prints nothing |
| The new `FmmParams` fields default to Canopy's defaults; `buildConfig` maps every enumerator with a `switch` that has no `default:` | No behaviour change for any existing caller; `-Wswitch` catches a new enumerator | `git diff src/` by reading; the build log has no `-Wswitch` warning |
| Beatnik enums mirror Canopy's; `Beatnik_Params.hpp` and `Beatnik_Types.hpp` include no Canopy header | Canopy is optional (`BEATNIK_ENABLE_CANOPY`) | `grep -n Canopy src/Beatnik_Params.hpp src/Beatnik_Types.hpp` shows comments only |
| The cross-option constraints are Canopy's alone; no Beatnik re-check | One source of truth; Canopy's message names both members | `grep -n complete_octants examples/02_adaptive_mesh_bubble/InputFile.hpp` shows no conditional on `maintain_policy`; T2 `bad_adm` |
| An unknown option value throws `std::runtime_error` naming the option, via `parseEnumValue` | Loud failure at parse | T2 `bad_policy` |
| A new example option updates `InputFile.hpp`'s table, its `printSchema` text and the README FMM-tunables table in the same commit; the comment at `InputFile.hpp:495-500` names the knobs that still have no option | Example CMake header; "Keep README in sync" (CLAUDE.md) | `grep -n -E 'br-fmm-(maintain-policy\|complete-octants\|empty-leaf-pairs)' README.md examples/02_adaptive_mesh_bubble/InputFile.hpp` shows table, schema and README rows for all three |
| `profile_bubble` changes only its `config` record and grammar text | It is the same measurement as the baseline's | `git diff examples/02_adaptive_mesh_bubble/profile_bubble.cpp` by reading |
| Jobs export the profiling-env knobs, source `scripts/lib/beatnik_env.sh` first, and fail unless the active env ends in `tuolumne_beatnik_profiling` | Resolver-first rule; this design's env | `sp_run.flux` unchanged in that block (`git diff`) |
| Jobs read only `sp2/stage/` and `rb/restart/split4/` | The checkout and env may move between submission and start | `grep -nE 'beatnik_exe\|rev-parse\|/view' scripts/tuolumne/sp_run.flux` prints nothing |
| Job copies differ from `sp_run.flux` only in `--nodes`, `-q`, `-t`, `--output` | Reviewable launches | `diff` of each copy against the committed script |
| Queue: `pdebug` only when `-t ≤ 45m` and np ≤ 16; otherwise `pbatch` | Queue rule of this design | each copy's directives against its np, in the log's `**Jobs:**` line |
| No `spack install` into the profiling env while a job of this design is queued or running; none into the production env | A reinstall under a live job SIGBUSes it (CLAUDE.md) | `flux jobs` pasted into the log before each install |
| Python runs as `/usr/tce/bin/python3 -I`, adding no path but its own directory | Keeps the cwd off the import path | by reading |
| `compare_profile.py` imports `plot_profile.py`'s statistics rather than reimplementing them | One definition of a bar | `grep -n 'import plot_profile\|from plot_profile' scripts/tuolumne/steve_profiling/compare_profile.py` |
| Changes to the steve-profiling scripts leave the baseline parseable: re-parsing the baseline logs reproduces `sp/results/*.csv` on every shared column | The baseline is reused, not re-run | T4's `cmp` of shared columns |
| No phase set lists an enclosing timer beside its children | Double counting | T4's nesting record; `check_profile` `other` ≥ −1 % |
| Formatter never run | CLAUDE.md | the diff shows no reflow of untouched lines |

### Deliberate deviations

- **The baseline is not re-run.** Its runs are on a different allocation and
  date. steve-profiling reproduced np 4 within 1 % (T3 2.157 s, T5 2.139 s per
  step), which bounds the comparison's noise. The README states this.
- **The profiling env is reused, not duplicated.** Its develop-spec hashes do
  not change with the clones' commits, so its install overwrites
  steve-profiling's prefixes (`beatnik-develop-4425v4b…`) in place and cannot
  rebuild the baseline binary. That binary and its `COMMIT` stay
  staged in `sp/stage/`.
- **`exact` and `admissible` build different trees.** Their step-2002
  progress lines differ within FMM accuracy; only `exact` is compared with the
  baseline to printed digits (T2).
- **Profiled binaries carry level-2 fences**, as in steve-profiling. Walls
  are compared only among the three profiled configurations.

## Current state

- The profiling env's Canopy clone is at `d6df8a2` (branch `develop`). Its
  Tessera (`308885b`) and Cabana (`a62b012`) are at the dev env's commits. Its
  Beatnik clone is on `large-rollup` at `9c22369`, which equals T1r's commit
  `1a05df2` outside `tasks/`. The env is installed with Canopy `d6df8a2` and
  that Beatnik (rc 0, no Beatnik warnings), in place over steve-profiling's
  prefixes `canopy-develop-tmlhwf3…` and `beatnik-develop-4425v4b…`. Its
  `bin/profile_bubble` md5 is `a0a6e413c38047af16862e4929db0757`. The log
  is `/p/lustre5/stewartj/beatnik/sp2/logs/install_profiling_env.T2.log`,
  and the progress log has the details under `## T2`.
- Beatnik has the three options at T1's commit `d23dd63`:
  `FmmParams::maintain_policy`, `complete_octants` and `empty_leaf_pairs`,
  set by example 02's `--br-fmm-maintain-policy`, `--br-fmm-complete-octants`
  and `--br-fmm-empty-leaf-pairs`, and printed in `profile_bubble`'s `config`
  record. The defaults are Canopy's (`ExactTopology`, no complete octants,
  `EmptyLeafPairs::All`). The dev env is installed at that commit, and the
  profiling env at T1r's commit `1a05df2`. The `FmmParams` class comment
  (`src/Beatnik_Params.hpp:141-146`) names the four FMM-only members with a
  CLI option: `m2l_op_count_cap`, `maintain_policy`, `complete_octants` and
  `empty_leaf_pairs`.
- `profile_bubble` exists as steve-profiling left it. `sp_run.flux` (T5,
  `1410753`) matches `done` anchored, `^[0-9.]+ ### BEATNIK_PROFILE done
  np=[0-9]` (T1). Its end classification `sp_classify` counts a cap only on
  the scheduler's `job.exception … type=timeout`, or a wall at or past
  `CAP_DETECT`, so a task crash reads `end=failure`. It also carries
  diagnostics that change no computation or timed wall: an unlimited core
  limit with cores written to `<out>` (`%h-%e-%p.core`), ROCr VM- and
  queue-fault messages, HIP error-only logging (`AMD_LOG_LEVEL=1`),
  `flux run -vvv`, `MPICH_VERSION_DISPLAY=1`, and a 300 s start-up
  watchdog that writes per-node `eu-stack` dumps to `<out>/stacks.*` if no
  `restarted from` line appears.
- The analysis scripts in `scripts/tuolumne/steve_profiling/` are as Approach,
  "Analysis tooling" describes (T4, `39aa83a`): `parse_profile.py` writes the
  five config columns, `plot_profile.py` has `--absent-as-zero` and the shared
  `phase_row`, `make_figures.sh` takes `<results> <out> <exact|admissible>`
  and writes five sets, `check_profile.py` reports the `maintain` `other` and
  action fractions and fails on a missing steady series, and
  `phases_maintain_{exact,admissible}.json`, `compare_profile.py` and
  `make_compare.sh` exist.
- The baseline's parsed CSVs are in `/p/lustre5/stewartj/beatnik/sp/results/`,
  and its figures in `reports/steve_profiling/`.
- Under `/p/lustre5/stewartj/beatnik/sp2/`, `logs/`, `stage/` and
  `t2_check/` exist. `stage/` holds `COMMIT`, `bin/profile_bubble` and
  `bin/adaptive_mesh_bubble` (copied from the prefix), the five
  `t2_<variant>.args` and `jobs/sp_run.n1.pdebug-15m.flux`. `t2_check/`
  holds T2's five launch logs.
- `scripts/tuolumne/steve_profiling/profile_exact.args` and
  `profile_admissible.args` exist (T3, commit `56b97f8`), with
  `--br-fmm-m2l-op-count-cap 524288`. `sp2/stage/` holds `cmp`-equal copies
  of both, beside T3's `t3_demand_{exact,admissible}.args` and
  `t3_verify_{exact,admissible}.args`. `sp2/t3_cap/` holds T3's six launch
  logs, one directory per tag.
- `sp2/t4_check/` holds T4's outputs: `baseline/` (the five baseline logs
  re-parsed, equal to `sp/results/` on every shared column),
  `baseline_np01_04/` (its np-1 and np-4 rows), `exact/` and `admissible/`
  (T3's np-1 demand and np-4 verify runs), `figs/<config>/` (`make_figures.sh`
  output), `check_profile_<config>.txt`, `figures/compare/` (`make_compare.sh`
  output), `shared/` (the projected CSVs of the shared-column `cmp`) and
  `exact_ncrit32/` (Step 4's edited input).
- `sp2/stage/jobs/` holds T5j's eight `sp_run.flux` copies
  (`sp_run.n1.pdebug-{30,21,22,19}m`, `sp_run.n4.pdebug-{21,19}m`,
  `sp_run.n8.pbatch-45m`, `sp_run.n16.pbatch-45m`) beside T2's
  `sp_run.n1.pdebug-15m.flux`. The ten T5j jobs (IDs in the progress log,
  `## T5j`) wrote to `sp2/runs/<tag>/` and their job logs to
  `sp2/logs/sp_run.<jobid>.log`. Seven ended `end=done`:
  `exact_np{01,16,32,64}` and `adm_np{01,16,32}`. Three hold no complete
  run (log `## T5j review`):
  - `exact_np04` and `adm_np04` crashed with `Memory access fault by GPU node-<n>`
    (signal 6, rc 134) after 55 and 88 complete samples;
  - `adm_np64` hung before its first record, and its 45-minute limit killed
    it (rc 255).
- T5 reran those three once each, unchanged, from new copies of the fixed
  `sp_run.flux` (`sp2/stage/jobs/sp_run.n1.pdebug-{21,19}m.r2.flux`,
  `sp_run.n16.pbatch-45m.r2.flux`), as `exact_np04_r2` (`f3qvT9uFoECX`),
  `adm_np04_r2` (`f3qvTAAu7efZ`) and `adm_np64_r2` (`f3qvTASshuo5`), into
  `sp2/runs/<tag>_r2/`. All three ended `end=done` with 200 samples, so
  neither failure recurred, and each replaces its original.
- `sp2/results/{baseline,exact,admissible}/` hold the parsed CSVs of the
  runs the report uses (baseline: steve-profiling's five; exact and
  admissible: T5j's completed runs plus the three reruns).
- `reports/steve_profiling2/` (untracked) holds the report: `README.md` with
  the run checks, comparison and policy verdict, the five figure sets per
  label at np 1–64, `compare/` (24 files), `check_profile_<label>.txt`, and
  the run audits (`audit_runs.py`, `audit_t5j.md`,
  `audit_r2_np{04,64}.md`). The figures come from
  `scripts/tuolumne/steve_profiling/` at `39aa83a`. From `a98f7bd` onwards
  the `beatnik` set needs the `ff_fwd_wait`/`ff_rev_wait` timers, which this
  binary lacks (log `## T5`).
- Verdict: `admissible` has the lower steady s/step than `exact` at every
  np, 1.39×, 1.29×, 1.10×, 1.03× and 1.24× at np 1, 4, 16, 32 and 64.

## Progress log

Consult [steve-profiling2-progress-log.md](steve-profiling2-progress-log.md)
before implementing a task, changing a script's interface, or reopening a
question this design treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

## Task sequence

### T1 — the three options, the `config` fields, the anchored `done` test — **DONE**

**Depends on:** none.

**Fill in:**

- `src/Beatnik_Types.hpp`: `FmmMaintainPolicy` and `FmmEmptyLeafPairs`,
  after `FarFieldBasis` (`:189-193`), each with a doc comment naming the
  Canopy enum it mirrors.
- `src/Beatnik_Params.hpp`: the three `FmmParams` fields, after
  `quantize_root_half_width` (`:463`). Each doc comment states the
  `FmmConfig` member, the default, and Canopy's `complete_octants`
  requirement.
- `src/Beatnik_FarFieldInterface.hpp`: `buildConfig` (`:1148-1182`) sets
  `cfg.maintain_policy`, `cfg.complete_octants` and `cfg.empty_leaf_pairs`.
- `examples/02_adaptive_mesh_bubble/InputFile.hpp`:
  - the three options after `--br-fmm-m2l-op-count-cap` (`:522-532`);
  - their `printSchema` lines after `:1141-1143`;
  - the comment at `:495-500` rewritten to name the FMM knobs that still have
    no option.
- `examples/02_adaptive_mesh_bubble/profile_bubble.cpp`: the `config` fields
  (`:316-326`), the grammar comment (`:50-52`) and the `--help` grammar
  (`:232-233`).
- `README.md`:
  - three rows in the FMM tunables option table (`:452-464`);
  - the sentence at `:452` that counts the options;
  - three rows in the `FmmParams` table, near `m2l_op_count_cap` (`:502`);
  - the `config` grammar in "Profiling a restart: `profile_bubble`" (`:337`
    onward).
- `scripts/tuolumne/sp_run.flux:207`: the anchored `done` test from Approach,
  "Job script".

**Removes:** the unanchored `grep -q '### BEATNIK_PROFILE done'` at
`sp_run.flux:207`, and the "no CLI option" wording for the three knobs
wherever it appears (`InputFile.hpp:495-500`, `README.md:452`).

**Reference:**

- `../canopy/src/Canopy_Solver.hpp:41-58` and `:186-206` (enum, fields,
  defaults);
- `:354-375` (constructor checks);
- `../canopy/src/Canopy_CommunicationPlan.hpp:133-151`;
- `../canopy/examples/06_maintain_replay/maintain_replay.cpp:394-402`, `:512-533`
  (Canopy's own option spellings and help text).

**Do:**

1. Write the change and commit it.
2. Run a dev `spack install` (spack mode; HIPCC flags cleared). The dev env's
   Canopy clone is already at `d6df8a2`, so this is also the dev build
   against the optimized Canopy.

   If Beatnik fails to compile against Canopy `d6df8a2` (R1), fix the
   failure in this task. Name each changed call site in the log.

**Exit criterion:**

- The dev `spack install` exits 0.
  `zcat <dev prefix>/.spack/spack-build-out.txt.gz | grep -nE 'profile_bubble.cpp|InputFile.hpp|Beatnik_FarFieldInterface.hpp|Beatnik_Params.hpp|Beatnik_Types.hpp' | grep -i warning`
  prints nothing beyond Kokkos' `Kokkos_HIP_KernelLaunch.hpp:59` occupancy
  warnings.
- `bash -n scripts/tuolumne/sp_run.flux` passes.
- The SPDX, README-sync, Canopy-include, `switch` and
  `beatnik_exe|rev-parse|/view` checks of Conventions print what they require.
- No binary runs in this task. Behaviour is T2's, from the profiling env.

**Met.** At commit `d23dd63`, the dev `spack install` exited 0 (log
`/p/lustre5/stewartj/beatnik/sp2/logs/install_dev_env.T1.log`; Beatnik built
in 16m50s) into
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-ckhvawfcsuwhhgyltu2jhd3w7qh5zqfg`.
Its build log compiled `adaptive_mesh_bubble.cpp`, `profile_bubble.cpp` and
`refine_checkpoint.cpp`; the exit-criterion warning grep over the five files
printed nothing at all, and the log's only compile warnings are 85 of Kokkos'
`Kokkos_HIP_KernelLaunch.hpp:59` occupancy warnings, with no `-Wswitch`.
`strings bin/profile_bubble` shows the three option names, their `--help`
lines and the new `config` format (md5 `61465d3f2a9dc3e3b6f3a111f783972a`).
`bash -n scripts/tuolumne/sp_run.flux` passes, and the SPDX, README-sync,
Canopy-include, `switch` and `beatnik_exe|rev-parse|/view` checks print what
they require (outputs in the log, `## T1`). No binary ran.

### T1r — Resolve the T1 review — **DONE**

**Depends on:** T1.

**Fill in:** `src/Beatnik_Params.hpp`: the `FmmParams` class comment
(`:134-168`). Its sentence at `:141-143` ("everything else here is FMM-only,
and of it only `m2l_op_count_cap` has a CLI option
(`--br-fmm-m2l-op-count-cap`)") names the four FMM-only members that have an
option, `m2l_op_count_cap`, `maintain_policy`, `complete_octants` and
`empty_leaf_pairs`, with their options, as `InputFile.hpp:495-504` and
README `:496-497` do. This is finding 1 of the log's `## T1 review`.

**Removes:** the sentence's claim that only `m2l_op_count_cap` has a CLI
option.

**Do:**

1. Rewrite the sentence and commit it. No other line changes.
2. Do not reinstall. The change is inside a comment, so the binaries are
   T1's. T2's profiling-env install builds this commit.

**Exit criterion:**

- `git grep -nE 'only .m2l_op_count_cap. has' src/` prints nothing. At
  `d23dd63` it prints `src/Beatnik_Params.hpp:142`.
- `git grep -nE 'br-fmm-(maintain-policy|complete-octants|empty-leaf-pairs)' src/Beatnik_Params.hpp`
  shows the class comment naming all three options.
- `git diff d23dd63 <T1r commit> -- . ':!tasks'` touches only
  `src/Beatnik_Params.hpp`, and only lines inside the `/** … */` block that
  precedes `struct FmmParams`.

**Met.** At commit `1a05df2`: `git grep -nE 'only .m2l_op_count_cap. has' src/`
prints nothing (rc 1); the `br-fmm-(maintain-policy|complete-octants|empty-leaf-pairs)`
grep shows the class comment at `src/Beatnik_Params.hpp:144-146` naming all
three options, besides the per-member comments at `:473`, `:482` and `:489`;
and `git diff d23dd63 1a05df2 -- . ':!tasks'` touches only
`src/Beatnik_Params.hpp`, replacing two comment lines (`:142-143`) with five
(`:142-146`) inside the `/** … */` block before `struct FmmParams`. Nothing
was built or run (outputs in the log, `## T1r`).

### T2 — Beatnik into the profiling env, stage, smoke and refusals — **DONE**

**Depends on:** T1r.

**Fill in:** nothing in the tree, unless `systems/tuolumne/claude.md` §1 names
the profiling env's Canopy commit. If it does, update it to `d6df8a2`. Also
address steve-profiling `## Sweep` follow-up 3 there if the paragraph is
touched. The log records the rest.

**Removes:** nothing.

**Do:**

1. Paste `flux jobs` into the log. Check out T1r's commit in the profiling
   env's `beatnik` clone. Confirm that `canopy` is at `d6df8a2` and that
   `tessera` and `cabana` are unchanged.
2. Clear the HIPCC flags, then run
   `spack -e ~/spack_envs/tuolumne_beatnik_profiling concretize -f && spack -e … install`.
   Record `spack find -lv beatnik canopy` and the Beatnik prefix. A develop
   spec's hash does not change when its clone's commit moves, so the prefix
   is steve-profiling's `beatnik-develop-4425v4b…`, reinstalled in place. Check
   instead that `<prefix>/bin/profile_bubble --help`'s text (read with
   `strings`) names `--br-fmm-maintain-policy`, and that its md5 differs
   from the baseline's `4d453207…`.
3. Stage `sp2/stage/`: `COMMIT`, both binaries from `<prefix>/bin`, `jobs/`,
   and `sp_run.n1.pdebug-15m.flux` (`--output` into `sp2/logs/`). Write the
   check args files into the stage. `t2_<policy>.args` is
   `profile_<policy>.args`'s content with `--steps 2` and the cap at 262,144.
   The committed args files do not exist yet: T3 writes them, so here the
   appended line from Approach, "Runs" is used directly.
4. Submit at np 4, outputs under `sp2/t2_check/`:
   1. `help`: `--help`.
   2. `smoke_exact`: `t2_exact.args`.
   3. `smoke_adm`: `t2_admissible.args`.
   4. `bad_policy`: `t2_exact.args` with `--br-fmm-maintain-policy fast`.
   5. `bad_adm`: `t2_exact.args` with `--br-fmm-maintain-policy admissible`
      and `--br-fmm-complete-octants 0`.

**Exit criterion:**

- `help` ends `rc=0`. Its launch log has `Usage: profile_bubble` and all three
  option names, and its job summary says `end=failure`, not `end=done`: the
  anchored test rejects the grammar line.
- `smoke_exact` and `smoke_adm` each end `rc=0 … end=done` with:
  - a `config` line carrying `canopy_profiling_level=2 beatnik_profiling_level=2 quantize_root=1 m2l_op_count_cap=262144 N=483074` and their own `maintain_policy`, `complete_octants` and `empty_leaf_pairs`;
  - two `end` lines with `evals=3`, `fb_count_cap=0` and `demanded_max ≥ 0`.
  - `smoke_adm` has `maint_migrate > 0` on at least one `end` line: the
    admissible path kept the tree at least once. If it has none, log it as a
    finding for T5 rather than a failure.
- `smoke_exact`'s step-2002 progress line equals steve-profiling T3
  `verify_np04`'s in `centroid_z`, `zmax`, `max|S|`, `minQ` and `minEdge`, or
  the difference is logged with both lines. `smoke_adm`'s line is logged
  beside them.
- `bad_policy` exits non-zero with `profile_bubble: error:` naming
  `--br-fmm-maintain-policy`, and prints no `BEATNIK_PROFILE begin`.
- `bad_adm` exits non-zero, and its launch log carries Canopy's
  `maintain_policy AdmissibleTopology requires FmmConfig::complete_octants`.

**Met.** The profiling env was reinstalled (rc 0, Beatnik 16m42s) in place
at `beatnik-develop-4425v4b…`; its `profile_bubble` md5 is
`a0a6e413c38047af16862e4929db0757`, differing from `4d453207…` and
`0a757218…`, and `strings` shows all three options. It is staged in
`sp2/stage/`. All five np-4 jobs ran from the staged binary, and each job's
exe md5 matches the staged copy. `help`: `rc=0 … end=failure`, with
`Usage: profile_bubble` and the three option names. `smoke_exact` and
`smoke_adm`: `rc=0 … end=done`, with `config` lines carrying the required
fields and their own policy fields, and two `end` lines each with `evals=3`,
`fb_count_cap=0` and `demanded_max` of 46967/46962 (exact) and 61647/61647
(admissible). `smoke_adm` has `maint_migrate` = 2 and 3. Step 2002 of
`smoke_exact` equals `verify_np04`'s in all five fields (and in `volRel`);
`smoke_adm`'s also equals them in all five. `bad_policy` gives `rc=1` with
`profile_bubble: error: while parsing '--br-fmm-maintain-policy'` and no
`begin`. `bad_adm` gives `rc=1` with Canopy's `maintain_policy
AdmissibleTopology requires FmmConfig::complete_octants`. The jobs, lines and
the mpibind check are in the log's `## T2`.

### T3 — the M2L key demand under both policies, and `C` — **DONE**

**Depends on:** T2.

**Fill in:** `scripts/tuolumne/steve_profiling/profile_exact.args` and
`profile_admissible.args`, per Approach, "Runs", with the chosen `C`.

**Removes:** nothing.

**Do:**

1. Four jobs, pdebug 15m, into `sp2/t3_cap/`. Each uses its policy's
   `t2_<policy>.args` with `--steps 3` and `--br-fmm-m2l-op-count-cap 671088`:
   `demand_exact_np01`, `demand_exact_np04`, `demand_adm_np01`,
   `demand_adm_np04`.
2. `D` = the largest `demanded_max` over the four runs and all steps. If
   `demand_saturated=1` anywhere, stop and log it (R2). Set
   `C` = smallest power of two ≥ max(4D, 262,144), at most 671,088. Write and
   commit both args files. Copy them to `sp2/stage/`.
3. Two verify jobs, np 4, from `sp2/stage/t3_verify_<policy>.args` (the
   staged `profile_<policy>.args` with `--steps 3` for `--steps 200`, since
   `sp_run.flux` cannot override `--steps`): `verify_exact_np04` and
   `verify_adm_np04`.
4. Record per run, in a table:
   - s/step (median of samples 2–3 of `step_wall_max_s`);
   - setup wall (launch start to the first `begin`);
   - `op_cache_size_max`, `keys_built_max` and `maint_migrate` /
     `maint_rebalance` per sample;
   - peak `rss_kb`.

   Compare the np 4 s/step of `verify_exact_np04` with steve-profiling's 2.157.

**Exit criterion:**

- Every `end` line of the four demand runs has `demanded_max ≥ 0` and
  `demand_saturated=0`. The log states `D`, `C` and the inequality
  `max(4D, 262,144) ≤ C ≤ 671,088`.
- Both verify runs end `end=done`. Each prints no `M2L op count exceeded`
  line, and has `fb_count_cap=0`, `overflow_clears_max=0` and `fb_dropped=0`
  on every `end` line.
- The failure direction is steve-profiling T2's `smoke`: cap 32,768, 24
  warnings, `fb_count_cap` ≈ 1.83e6.
- The non-comment diff of each args file against `profile.args` is the cap
  value plus the one appended line.

**Met.** All six jobs ran from T2's staged `profile_bubble` (md5
`a0a6e413…`, echoed by every job log), pdebug, 1 node, each `CD` rc 0 with
`end=done` and a real `done np=<n> N=483074 steps=3` record. The 12 `end`
lines of the four demand runs all have `demand_saturated=0` and
`demanded_max` ≥ 46,962; the largest is **`D` = 67,438** (`demand_adm_np01`,
every sample), so 4D = 269,752 and **`C` = 524,288 = 2¹⁹**, with
max(4D, 262,144) = 269,752 ≤ 524,288 ≤ 671,088. R2 did not present. Both
committed args files (`56b97f8`) differ from `profile.args` outside comments
by exactly the cap value and the appended policy line, and their stage copies
`cmp` equal. `verify_exact_np04` and `verify_adm_np04` (cap 524,288 in their
`config` records) print no `M2L op count exceeded` line and have
`fb_count_cap=0 overflow_clears_max=0 fb_dropped=0` on all three `end` lines.
The failure direction is cited from `sp/t2_check/smoke.launch.log` (cap
32,768: 24 warnings, `fb_count_cap` 1,834,924 / 1,836,200), not re-run.
Steady s/step at np 4 is 1.960 s (exact) and 1.520 s (admissible), against
steve-profiling's 2.157 s.

### T4 — maintain phase sets, comparison script, tested on T3's runs — **DONE**

**Depends on:** T3.

**Fill in:** `scripts/tuolumne/steve_profiling/`:

- `parse_profile.py`, `plot_profile.py`, `make_figures.sh` and
  `check_profile.py`, changed as in Approach, "Analysis tooling";
- new: `phases_maintain_exact.json`, `phases_maintain_admissible.json`,
  `compare_profile.py` and `make_compare.sh`. `make_compare.sh` takes
  `<baseline results> <exact results> <admissible results> <output dir>`.

**Removes:** `check_profile.py`'s 0-for-missing behaviour at `:131-132`.

**Reference:**

- `../canopy/src/Canopy_Solver.hpp:636-948`, `:953-1200` (timer nesting);
- `scripts/tuolumne/steve_profiling/plot_profile.py:133-150` (`phase_stats`,
  subtraction).

**Do:**

1. Read every `CANOPY_SCOPED_TIMER` in `auto_maintain`, `_auto_maintain_admissible`,
   `_full_setup`, `_finish_topology_change`, `_finish_topology_stable`,
   `_sort_and_setup_kept`, `_sort_and_refresh_kept` and
   `TreePartitioner::repartition` / `partition`. Record each key's enclosing
   key with file:line in the log, and correct the JSONs if the table in
   Approach is wrong.
2. Re-parse the baseline logs (steve-profiling's five) into
   `sp2/t4_check/baseline/`. Check that every column `sp/results/*.csv` has is
   identical. The new columns hold `unrecorded`.
3. Parse T3's `demand_exact_np01` with `verify_exact_np04` into
   `sp2/t4_check/exact/`, and `demand_adm_np01` with `verify_adm_np04` into
   `sp2/t4_check/admissible/`. Run `make_figures.sh` and `check_profile.py` on
   each. Run `make_compare.sh` on the three into `sp2/t4_check/figures/`. The
   baseline is restricted to np 1 and 4 by a copy of its CSVs filtered to
   those np, because the comparison refuses differing np sets.
4. Failure direction: run `make_figures.sh` on the exact dir with argument
   `admissible`, and `compare_profile.py` with an input whose `ncrit` is
   edited to 32.

**Exit criterion:**

- Step 2's shared-column comparison is identical (the log shows the command
  and its empty output).
- Step 3 exits 0 and writes, for each config, both states'
  `.pdf/.png/.csv` for all five sets. It also writes every `compare/` file in
  Approach, each with bars or points at np 1 and 4.
- `check_profile.py` prints the `maintain` set's `other` share for every
  config and state, and the action fractions. The `other` is within −1 % and
  +5 % of `ff_maintain` in `steady`, or its excess is explained in the log by
  a named untimed region.
- Step 4: `make_figures.sh` exits non-zero naming the policy mismatch, and
  `compare_profile.py` exits non-zero naming `ncrit`.

**Met.** Commit `39aa83a`. Every nesting claim of the Approach table holds
against Canopy `d6df8a2` (file:line record in the log's `## T4`); no JSON or
table correction. Step 2: the five baseline logs re-parsed into
`sp2/t4_check/baseline/`; projected onto `sp/results/*.csv`'s columns, `cmp`
and `diff` print nothing for all three CSVs (the timers and ranks CSVs are
byte-identical unprojected), and the five new columns read `theta=0.29999999999999999
ncrit=64` and `unrecorded` ×3 on all 1000 rows. Step 3: `make_figures.sh` exits
0 for baseline and exact (argument `exact`) and admissible, writing 30 files
each (five sets × two states × three formats); `check_profile.py` exits 0 on
all three and prints the `maintain` `other` share and the steady action
fractions (exact: rebalance 1.000 at np 1 and 4; admissible: migrate 1.000;
baseline: rebalance 1.000 at all five np). `make_compare.sh` exits 0 and
writes all 24 `compare/` files, each CSV holding np 1 and 4. The steady
`maintain` `other` is within −1 % and +5 % everywhere except exact np 4
(5.3 %), whose excess is the ranks' wait in the untimed `MPI_Allreduce` of
`_fill_report` → `_rank_imbalance` (`Canopy_Solver.hpp:860`, `:828`): the
slowest rank's own `other` is 0.3 %. Step 4: `make_figures.sh` on the exact
dir with `admissible` exits 1 with `error: maintain policy mismatch: …`, and
`compare_profile.py` with `ncrit` edited to 32 exits 1 with `error: inputs
differ in ncrit: baseline=64, exact=32, admissible=64`. `check_profile.py`'s
0-for-missing defaults are gone; a missing steady series exits 1 naming it.

### T5j — submit the ten 200-step runs — **DONE**

**Depends on:** T3.

**Fill in:** nothing in the tree. The log records the submissions.

**Submits:**

- `sp_run.flux` copies in `sp2/stage/jobs/`, args
  `sp2/stage/profile_{exact,admissible}.args`, restart from the `split4`
  file, tags `exact_np01` … `adm_np64`, outputs `sp2/runs/<tag>/`.
- np 1, 4, 16, 32, 64 on 1, 1, 4, 8, 16 nodes, for each policy.
- Limits and queues per Approach, "Runs", from T3's measurements. np 32 and
  np 64 run at `-t 45m` in pbatch.
- Expected run time 5–16 min per job: steve-profiling T5's job walls were
  290.6–904.1 s, and T3 measures each policy's s/step. np 32 and np 64 queue
  in pbatch for hours (R5), so this is a submit task.
- Staged directory `sp2/stage/`; job logs `sp2/logs/`.

**Removes:** nothing.

**Do:**

- Before submitting, confirm that:
  - the staged binary md5s equal `COMMIT`'s and the profiling prefix's;
  - `md5sum -c rb/restart/MD5SUMS` passes;
  - each staged args file equals its committed one (`cmp`);
  - `flux jobs` shows no profiling-env install pending.
- Write one job copy per (nodes, queue, `-t`), and submit all ten.

**Exit criterion:** `flux jobs` lists ten accepted jobs, each with the nodes,
queue and limit the log's table gives for its tag. The log's `**Jobs:**` line
carries each ID with its tag.

**Met.** The four pre-submit checks passed: the staged and prefix
`profile_bubble`/`adaptive_mesh_bubble` md5s equal `COMMIT`'s
(`a0a6e413…`, `68d2882e…`); the split4 restart's `MD5SUMS` line checks `OK`;
both `profile_{exact,admissible}.args` `cmp`-equal their committed copies;
`flux jobs` showed nothing active. Eight job copies were `cp`'d from
`sp_run.flux`, and each `diff` shows only the `--nodes`, `-t`, `--output`
(`sp2/logs/`) and `-q` lines; `bash -n` passed on all. All ten submissions
returned rc 0, and `flux jobs` lists the ten (`f3qPCLuK7JbR` …
`f3qPCPJiuma7`) in `SCHED`, each with its row's nodes, queue and limit in
seconds. The jobs were not waited on.

### T5 — audit, figures, comparison, findings — **DONE**

**Depends on:** T5j, T4.

**Fill in:**

- `scripts/tuolumne/sp_run.flux`:
  - the cap test at `:203-205` counts a run as capped only on the
    scheduler's own `type=timeout`, or `wall ≥ CAP_DETECT`. A task crash
    then reads `end=failure`.
  - Diagnostics for the reruns, where they help locate the GPU fault or the
    start-up hang. Each must leave both what the binary computes and its
    measured walls unchanged, so the rerun's samples remain profiling data.
    No serialized kernels, and no extra synchronization inside the timed
    step.
- `Known_issues.md`: an entry for each failure that recurs on its rerun.
- `reports/steve_profiling2/`, per Approach, "Report".

The `README.md` is modelled on `reports/steve_profiling/README.md` and
contains:

- layout and the commands that regenerate everything;
- run checks for the runs whose data the figures use, one per label and np:
  a rerun that completed stands in for the run it replaced, which the README
  does not list. A point with no completed run (a recurring failure) is
  listed with its stop reason, its first failing step and its
  `Known_issues.md` entry;
- **the comparison with the baseline**: steady and `first` s/step at each np
  for the three labels, the speed-up of `exact` and `admissible` against
  `baseline`, and the phases that moved most (`extended`, `beatnik`,
  `maintain`), in ms per evaluation;
- **the policy verdict**: which policy has the lower steady s/step at each np,
  by how much, and why, from the `maintain` set (decision cost, comm-plan
  build, sweep setup) and the solve phases (empty-cell work in
  `m2l_kernel`/`p2p`/`dn_build_ilist` under complete octants). Include the
  action fractions;
- the final (step 2201) progress line of all three labels at np 4, side by
  side;
- caveats: the baseline is from another allocation, level-2 fences, one run
  per point, and `first` is the mean of three evaluations.

**Removes:** the `expired` alternative of `sp_run.flux`'s cap test (`:203`).

**Do:**

1. For each run record:
   - `rc`, `end`, samples completed and setup wall;
   - steady median s/step and peak `rss_kb`;
   - the maximum `op_cache_size_max` against `C`;
   - the totals of `width_changes_max` and `overflow_clears_max`;
   - `fb_count_cap` and `fb_range_guard`;
   - whether every `mpibind` line names a distinct GPU.

   Classify each run's end from its launch log as well as the `[sp_run]`
   summary. A fault line, or `Command terminated by signal`, means
   `failure`, whatever the summary says.
2. Fix `sp_run.flux`'s cap test and add the diagnostics (**Fill in**).
   Commit after `bash -n scripts/tuolumne/sp_run.flux` passes, before any
   rerun.
3. Rerun the three incomplete runs once, unchanged in binary, args, restart,
   nodes, queue and `-t`: `exact_np04_r2` (1 node, pdebug, 21m),
   `adm_np04_r2` (1 node, pdebug, 19m) and `adm_np64_r2` (16 nodes, pbatch,
   45m). Their job copies are new copies of the fixed `sp_run.flux`, named
   `sp_run.n<nodes>.<queue>-<t>m.r2.flux` in `sp2/stage/jobs/`, beside T5j's
   copies, which stay unchanged. The queue wait is handed to the controller.
   If a rerun completes, it replaces the original at that point.
   If it fails the same way again:
   - **np-4 fault:** that point uses the complete samples before the fault
     (`parse_profile.py`'s incomplete-run mode, `:157`), from whichever of
     the two runs has more. The README's run checks and every figure that
     contains the point caption it as partial, naming the sample count.
   - **np-64 hang:** `admissible` has no np-64 point. The README says so,
     and the `admissible` figures and the `compare/` figures carry np 1–32
     for it.
   - Either way, record it in `Known_issues.md` (what fails, the steps and
     ranks, the job IDs, and that it predates this task). Then write a
     design doc for its diagnosis and fix with `design-doc-writer`: one doc
     per recurring failure, named `tasks/sp2-np4-gpu-fault.md` or
     `tasks/sp2-np64-hang.md`, each with its progress-log skeleton.

   A run that ended `cap` (by the fixed test) is resubmitted once with `-t`
   raised by half, as tag `<tag>_r2`.
4. Parse into `sp2/results/{exact,admissible}/` with `parse_profile.py --ranks`.
   Re-parse the baseline into `sp2/results/baseline/`.
5. Run `make_figures.sh` for each label into `reports/steve_profiling2/<label>/`
   and `check_profile.py` into `check_profile_<label>.txt`. Then run
   `make_compare.sh` into `reports/steve_profiling2/`.
6. Write `README.md`. Append `## T5` to the log: the run table, the
   comparison and the verdict.

**Exit criterion:**

- Every run's status, the ten T5j runs and the three reruns, is in the log's
  `## T5` table. A run without `end=done` is named with its last sample and
  stop reason.
- The README's run checks list exactly the runs the figures use. Neither
  `exact_np04` nor `adm_np04` appears there when its `_r2` rerun completed.
- `bash -n scripts/tuolumne/sp_run.flux` passes. Run against
  `sp2/runs/exact_np04/exact_np04.launch.log`, the fixed classification gives
  `failure`, where the T5j job logged `end=cap`. Against a launch log
  carrying `type=timeout`, such as `sp2/runs/adm_np64/adm_np64.launch.log`,
  it still gives `cap`.
- The three reruns have ended, and the log's `## T5` table gives each one's
  state.
- `reports/steve_profiling2/` holds, for each label and each of the five
  sets, both states' `.pdf/.png/.csv` with bars at np 1, 4, 16, 32 and 64.
  The two exceptions apply only when a rerun failed again, as Do 3 states:
  - np 4 may be a partial point, captioned as partial;
  - `admissible` may lack np 64.

  It also holds every `compare/` file, the three `check_profile_*.txt` files
  and `README.md`.
- Each failure that recurred has a `Known_issues.md` entry and a design doc
  with its progress log under `tasks/`.
- In every complete run, no `M2L op count exceeded` line appears and
  `fb_count_cap = 0` on every `end` line. Any run where either fails is named
  in the README's run checks with its first failing step, and its figures are
  captioned as including fallback.
- The README states the policy verdict at each np with the two steady s/step
  numbers it rests on.

**Met.** The log's `## T5` table holds all thirteen runs. The two T5j np-4
runs are `failure` (rc 134, GPU fault, signal 6) after 55 and 88 samples, and
T5j's `adm_np64` is `cap` (rc 255, start-up hang, 0 records). The other ten are
`done` with 200 samples. `bash -n scripts/tuolumne/sp_run.flux` passes, and
`grep -c expired` on it is 0. The extracted `sp_classify` gives `failure` on
`exact_np04.launch.log` and `cap` on `adm_np64.launch.log`, and still gives
`cap` there with wall 0. The three reruns ended COMPLETED, rc 0, `end=done`.
Each job log echoes exe md5 `a0a6e413…`, COMMIT `9c22369` and restart md5
`ed1d7438…`. Each launch log was searched for fault and signal lines (none),
for `mpibind` (GPUs 0–3 per node: 1 node at np 4, all 16 at np 64), and for
its task exit (`signaled 0, exitcode 0`). So no failure recurred, and no
`Known_issues.md` entry or `tasks/sp2-*.md` doc was needed. Each of the
30 label × set × state figure sets has `.pdf/.png/.csv`, with CSV bars at
np 1, 4, 16, 32 and 64. `compare/` has all 24 files, with np 1–64 in each of
its 8 CSVs. The three `check_profile_*.txt` exit 0. These figures were made
with the analysis scripts at `39aa83a`, because `a98f7bd` added timer keys
this binary lacks. Every complete run has 0 `exceeded` lines and
`fb_count_cap` total 0. The README's run checks list only the 10 `exact` and
`admissible` runs the figures use, and its verdict table gives both steady
s/step numbers at each np.

## Known risks

**R1 — Beatnik does not compile against Canopy `d6df8a2`.** This presents as a
failure of the dev install in T1, or of the profiling-env install. The latter
was run before T1 against Beatnik `fe26605`; see the log's `## Env setup`. The
fix is a Beatnik call-site change in T1, with each site named in the log.
Canopy is not changed.

**R2 — the demand exceeds the byte budget under complete octants.**
`demand_saturated=1`, or `4D > 671,088`, in T3's admissible runs.

- If `D ≤ 671,088`, set `C = 671,088` and note the reduced margin.
- If `D > 671,088`, the 2 GiB budget binds. Raising
  `m2l_op_table_byte_budget` needs its own option and a decision. Stop and
  ask.

**R3 — the cache outgrows `C` over 200 steps.** `overflow_clears_max > 0`
part-way through a T5 run. `op_cache_size_max` against `C` separates
accumulation (the cache reached `C` after growing) from demand (overflow at
sample 1). Report the step. A rerun at a larger `C` is a T5 defect fix.

**R4 — the admissible policy rebalances on nearly every evaluation.** The
bubble's sheet moves every step, so particles may stray from their leaves.
This presents as `maint_rebalance ≈ evals` under `admissible`. Then the policy
pays the decision cost plus every exact-policy cost, on a larger tree. This is
a finding, not a defect. The README reports the fractions and the policy
verdict follows from the walls. Canopy's diag line, which says why a step
rebalanced, is out of scope.

**R5 — pbatch queue wait.** np 32 and np 64 may queue for hours: 37.5 h in
steve-profiling T5j. T5j does not wait. T5 starts when all ten have ended.

**R6 — the multi-node exit segfault.** Canopy's Known_issues records
`rc=139` after the final record on multi-node HIP runs, including
`maintain_replay` at np 16 on `d6df8a2`'s predecessors. `sp_run.flux`'s
`end=done` keys on the `done` record, so the data counts as complete. The
README notes the rc.

**R7 — allocation-to-allocation variance masks small differences.** One run
per point, and the baseline is from another allocation. Treat a difference
under 3 % in steady s/step as a tie, unless the per-phase bars show a
consistent cause. The bound comes from steve-profiling's np 4 repeat (1 %),
with margin. A tie at a given np is reported as a tie.
