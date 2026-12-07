# FMM phase profiling on the 483,074-vertex rising bubble — progress log

Session record for steve-profiling. Companion to `steve-profiling.md`, which
holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `steve-profiling.md` can cite
it by ID. No dates: the order of the sections is the chronology. If a session
covers more than one task, name them all; if it belongs to no task, name the
topic.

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

**Commits:** `8f146f9` (code: option, `profile_bubble`, `sp_run.flux`, README,
`FmmParams` comments), and the commit after it, which carries this section,
T1's **DONE** and the design-doc line-number corrections. **T2 pins the
profiling env's beatnik clone to `8f146f9`** (or any later commit on this
branch: the docs commit changes no code).

No job ran. The dev install prefix is
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-ckhvawfcsuwhhgyltu2jhd3w7qh5zqfg`
(`spack install` rc 0, a full rebuild, about 14 min, because
`Beatnik_Params.hpp` changed).

Decisions, made before the session and recorded here as instructed:

- **`profile_bubble --help` prints its own usage first.** `printSchema`
  hard-codes `Usage: adaptive_mesh_bubble [OPTIONS]`, which would fail the
  `Usage: profile_bubble` test regex. So `--help` prints `Usage:
  profile_bubble [OPTIONS]`, a paragraph on what it does, its refusals and the
  record grammar, then calls `printSchema` for the option list. `printSchema`
  and `adaptive_mesh_bubble` change only by the new option's schema line.
- **Validation of the cap option.** A negative value throws
  `std::invalid_argument` inside the option's setter, with a message naming
  `--br-fmm-m2l-op-count-cap`. `parseCommandLine` rewraps every setter
  exception as `std::runtime_error("while parsing '--br-fmm-m2l-op-count-cap': …")`,
  so the user sees the option named twice. 0 is accepted.
- **No job runs in T1.** `sp_run.flux` was checked with `bash -n` only. Its
  directives are the Fill in's, in `sl_run.flux`'s form; job name `sp_run`.

Implementation choices (mine, within Fill in):

- **`src/Beatnik_Params.hpp`: two comment lines beyond the three listed.** The
  `FmmParams` struct comment (`:140-143`) said everything FMM-only "has no CLI
  option"; it now names `m2l_op_count_cap` as the exception. And
  `device_op_table_assembly`'s "like the knobs above" would have included the
  cap, so it now says "like `quantize_root_half_width` above". Both are
  comment-only, required by CLAUDE.md's describe-as-it-is rule.
- **README.** The cap is a fourth row of the CLI-option table (its
  "transfers" cell says it has no Python counterpart), the intro sentence
  names it, the "FMM-only members" lead-in says only `m2l_op_count_cap` has an
  option, and its member row gains the CLI name, the grow-to-demand memory
  note and the parse-time rejection.
- **Name-collision check.** Both registries' keys are gathered in one
  `MPI_Allgatherv` of tagged lines (`B<key>`/`C<key>`), so every rank holds
  the same two key sets and the collision verdict is global without a separate
  reduce. All three in-loop checks (non-finite, entity counts, collision) are
  on globally identical quantities, so every rank throws together.
- **`end`-line fields** come from one `reduce3` (min/max/mean `MPI_Reduce`)
  over the timer values with fourteen diagnostic values appended, as
  `scaling_breakdown` does. `op_cache_size_max`, `op_cap_min`, `demanded_max`,
  `demand_saturated` and `occupied_depths_max` are the step's last
  evaluation's rank-local values reduced over ranks (Approach left that
  implicit); `demanded_max` is `-1` without Canopy profiling because every
  rank reports `-1`.
- **`step=` in `<ctx>`** is `Solver::step() + 1` read before the step, i.e.
  the solver step the sample takes (equal to `Solver::step()` after it).
- **The `begin` line precedes the barrier and step**, as `scaling_breakdown`
  prints its begin line before the call, so the solver's progress line for
  the step falls between `begin` and the step's first `PROFILE_RANKS`.
- **`requireSupportedConfiguration()` is not called.** It is private to
  `Solver` and called by `solve()`. Its three remesh rejections need
  `--dynamic-remesh`, which `profile_bubble` refuses; a `--field-filter-every
  > 0` run would reach the T5c stub inside `advanceOneStep` and throw on every
  rank. No refusal beyond the design's four was added.
- **No `--t-end` handling.** `advanceOneStep` clamps `dt` to `t_end`, and
  `profile.args` sets no `--t-end`; `profile_bubble` adds no refusal for it.
- **`sp_run.flux`.** Its end classification is: the `### BEATNIK_PROFILE
  done` line present → `end=done`, exit 0, whatever the rc (R6); else a cap
  kill → `end=cap`, exit 1 (a capped profile is incomplete, and there is no
  checkpoint to resume from, unlike `sl_run`'s `end=cap`); else
  `end=failure` with the launch rc, or 1 if that rc was 0. The rank-count
  refusal goes through `refuse`, so it prints the summary line like the other
  refusals. `--nodes` on the `flux run` line is computed as `ceil(np/4)`;
  each staged job copy must also set the `# flux: --nodes` directive. The
  provenance block adds the staged binary's md5 and lists `spack find -lv
  beatnik canopy`. The job-log echo greps for `BEATNIK_PROFILE (config|done)`,
  `restarted from`, `nonfinite`, `rss_kb=`, `exceeded cap` and errors.
  `sp_run.flux` keeps mode 644, as `sl_run.flux` has; `flux batch` does not
  need the execute bit.
- **clang-tidy not run.** The repository has no `.clang-tidy`, so the
  conditional step does not apply.

Departures from the Approach: none in behaviour. The one addition is the
`end=cap` / `end=failure` exit-status rule above, which the Approach leaves
unstated.

Design-doc corrections (cosmetic, made in this session): T1 Fill in's
`:422-428` → `:424-430` and `:438-440` → `:438-439` (also in "Current
state"); the `phases_beatnik.json` row's `src/Profiling.hpp:63-73` →
`:70-79`, with `ff_evaluate_total` at `:69`.

**Affects:** T2 — pin the profiling clone at `8f146f9` or later; T2's smoke
should check the `--help` usage lines and that the refusal messages name the
option (the cap's negative-value message comes wrapped as `while parsing
'--br-fmm-m2l-op-count-cap': --br-fmm-m2l-op-count-cap must be >= 0, got …`);
each staged `sp_run` copy needs its `# flux: --nodes` directive set to
`ceil(np/4)`. T4 — `parse_profile.py` should expect `step=` to be the
post-step solver step and the `end` field order given in the README.

## T1 review

**Verdict:** Passed
**Reviewed:** `8f146f9^..8f146f9` (code); `a24361a` touches only `tasks/`.
**Evidence:** no job — the exit criterion is a build plus login-node checks,
re-run by the reviewer. The dev install
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-ckhvawfcsuwhhgyltu2jhd3w7qh5zqfg`
holds `bin/profile_bubble` (built 10:57; every T1 source file's mtime
precedes it and the working tree is clean against `8f146f9`, so the install
is of that commit's sources). Its `.spack/spack-build-out.txt.gz` compiles
`profile_bubble.cpp` with `BEATNIK_PROFILING_LEVEL=2` and
`CANOPY_PROFILING_LEVEL=2`, and
`grep -nE 'profile_bubble.cpp|InputFile.hpp' | grep -i warning` on it prints
nothing. `bash -n scripts/tuolumne/sp_run.flux` exits 0. The SPDX,
`src/`-comment-only (`git diff -U0 8f146f9^ 8f146f9 -- src/` changes only
`///`/` *` lines), README-sync, `beatnik_exe|rev-parse|/view` and
`Tessera::|Canopy::Solver` checks print what the Conventions require. No
binary was run; behaviour is T2's criterion, as the task states.

Read and confirmed by the reviewer: every in-loop check is on a globally
identical quantity (`advanceOneStep`'s finite verdict, global entity counts,
the gathered key sets), so every rank throws together; each step makes the
same `Allgather`/`Allgatherv`/`Gather`/three `Reduce` calls on every rank;
the `fb_*`/`m2l_*` fields are already reduced by `FarFieldSolver`'s
per-evaluation `MPI_Allreduce` (`src/Beatnik_FarFieldInterface.hpp:1835`)
before they are printed from rank 0; `set_reporting` exists as a no-op without
`CANOPY_ENABLE_PROFILING` and `BEATNIK_PROFILING_LEVEL` always has a value
(`src/Profiling.hpp:38-44`), so the production env's `~profiling` /
level-1 build still compiles the target. The `end`-line indices into the
reduced vector match the grammar's field order. The mechanical pass's six M3
candidates are `std::vector` host buffers (dismissed); its B2 candidate is the
`unit` `--help` test, registered as `refine_checkpoint`'s is. Removes is
empty; no stale "no CLI option" claim about the count cap remains.

1. [follow-up] `scripts/tuolumne/sp_run.flux:117-121` — the script takes the
   stage as the args file's directory (as the design's "Job script" section
   says), but T2 Do 3 writes its args files to `sp/t2_check/*.args` and T3
   Do 1 derives its demand-run args from those. Launched as written, every T2
   and T3 job would refuse with `staged file missing:
   sp/t2_check/bin/profile_bubble`. Not a T1 defect — the code follows the
   design — but T2 must reconcile it before submitting: put the check args
   files under `sp/stage/` (e.g. `sp/stage/t2_*.args`), or give the
   check-args directories `bin/` and `COMMIT`.

**Affects:** T2 — its args files must live where `sp_run.flux` finds
`bin/profile_bubble` and `COMMIT` (finding 1); T3 — the same for the
demand-run args files.

## T2

**Commits:** the one commit carrying this section: `systems/tuolumne/spack-profiling.yaml`,
`systems/tuolumne/claude.md` §1, the `sp_run.flux` comment fix, T2's
**DONE** and this section. The code under test is `8f146f9` (T1), built from
the profiling clone at `fe26605`.

**Jobs:** all from `/p/lustre5/stewartj/beatnik/sp/stage/jobs/sp_run.n1.pdebug-15m.flux`
(np 4, 1 node, `-q pdebug`, `-t 15m`: within the queue rule), args
`sp/stage/t2_<variant>.args`, launch logs `sp/t2_check/<tag>.launch.log`, job
logs `sp/logs/sp_run.<jobid>.log`, restart
`rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`.

| tag | jobid | summary line | direction |
| --- | --- | --- | --- |
| `help` | `f3ocgbqxRMcK` | `[sp_run] help rc=0 wall=11.4 end=done` | succeeds |
| `smoke` | `f3ocgcAbCL3h` | `[sp_run] smoke rc=0 wall=26.4 end=done` | succeeds |
| `bad_br` | `f3ocgcRxCtQw` | `[sp_run] bad_br rc=1 wall=11.1 end=failure` | refuses |
| `bad_cap` | `f3ocgcgbhntX` | `[sp_run] bad_cap rc=1 wall=10.8 end=failure` | refuses |
| `smoke` (repeat) | `f3och5g1jTLT` | `[sp_run] smoke rc=1 wall=0.0 end=failure` | refuses |

Decisions, made before the session and recorded here as instructed:

- **Check args files live in the stage**, as `sp/stage/t2_<variant>.args`
  (`t2_help`, `t2_smoke`, `t2_bad_br`, `t2_bad_cap`), because `sp_run.flux`
  takes the stage to be the args file's directory (`sp_run.flux:117-126`);
  anywhere else is refused with `staged file missing`. Job outputs stay under
  `sp/t2_check/`. `sp_run.flux` is unchanged. T3's args files follow the same
  rule (`sp/stage/t3_<variant>.args`).
- **`t2_smoke.args`** is `large.args` with `--steps 2` for `--steps 50`,
  `--checkpoint-every-steps 0` for `10`, and the appended line
  `--br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64`
  with no cap option (`profile.args` is T3's). `t2_bad_br.args` replaces
  `fmm` with `direct`; `t2_bad_cap.args` appends
  `--br-fmm-m2l-op-count-cap -1`; `t2_help.args` holds `--help`.
- **Pins.** Canopy `9cb0682` (`profiling-canopy`), tessera `308885b`
  (`develop`), cabana `a62b012` (`aosoa-for-kokkos5`), production's HEADs.
  Beatnik: the user's ruling, given when the T1 commits were not yet on
  GitHub, was "push the local commits, and pin the clone off the head of
  large-rollup". The loop's guard refuses agent pushes, so the user pushed
  `large-rollup` themselves; `origin/large-rollup` = `fe26605`, and the clone
  is the head of `large-rollup` at `fe26605` (T1 code `8f146f9` plus
  `tasks/`-only commits).

Do 1, as done:

- `~/spack_envs/tuolumne_beatnik_profiling/` holds `spack.yaml` and four
  clones, each from its production clone's `origin` URL:
  - `beatnik`: `https://github.com/CUP-ECS/beatnik.git`, `git clone -b
    large-rollup`, HEAD `fe26605f20676631fb1cebc97308703e225389ed` on
    `large-rollup`.
  - `canopy`: `https://github.com/JStewart28/Canopy.git`, `-b
    profiling-canopy`, HEAD `9cb068254a42a68a238bf4271025c14c93dfabd2` (the
    branch head is the pin, so no checkout was needed).
  - `tessera`: `https://github.com/JStewart28/Tessera.git`, `-b develop`,
    HEAD `308885beaddbd820b041f00392f37a8ad625be0a`.
  - `cabana`: `git@github.com:CUP-ECS/Cabana.git`. **Found by running:** the
    branch `aosoa-for-kokkos5` no longer exists on that remote (`git clone -b
    aosoa-for-kokkos5` → `Remote branch aosoa-for-kokkos5 not found in
    upstream origin`). `a62b012` is reachable as `refs/pull/47/head`, so the
    clone is `git clone --revision=refs/pull/47/head`, a detached HEAD at
    `a62b01249864122317b0dc14d9e36619ffecbdd3`. Production's clone holds the
    same commit on its local `aosoa-for-kokkos5` branch. Spack develop builds
    the working tree, so the branch name does not matter to the build.
- **`spack.yaml`** is production's copy with the two spec lines changed.
  Production's `develop:` entries carry no `path:`, so spack resolves each to
  `<env>/<pkg>`: the new clones are picked up with no `develop:` edit, and the
  diff shows nothing else:

  ```
  16,17c16,17
  <   - canopy@develop amdgpu_target=gfx942 ldflags="-L/opt/cray/pe/mpich/9.0.1/gtl/lib" ldlibs="-lmpi_gtl_hsa" %cce
  <   - beatnik@develop +testing +canopy +examples +profiling profiling_level=1 +rocm amdgpu_target=gfx942 build_type=RelWithDebInfo %cce
  ---
  >   - canopy@develop +profiling profiling_level=2 amdgpu_target=gfx942 ldflags="-L/opt/cray/pe/mpich/9.0.1/gtl/lib" ldlibs="-lmpi_gtl_hsa" %cce
  >   - beatnik@develop +testing +canopy +examples +profiling profiling_level=2 +rocm amdgpu_target=gfx942 build_type=RelWithDebInfo %cce
  ```

  `systems/tuolumne/spack-profiling.yaml` is a byte-identical copy (`cmp`).
  It carries no SPDX header, as the other two snapshots
  (`spack.yaml`, `spack-production.yaml`) do not: a header would put a third
  difference into the diff against production that this task forbids.
- **`systems/tuolumne/claude.md` §1** lists three envs, the profiling env's
  purpose, its two spec differences, how jobs select it, and the snapshot row.
- **`docs/environment-and-build.md`** does not enumerate the envs: `:26-27`
  is the dev-env quickstart, and `:124-127` are resolver knobs
  (`BEATNIK_SPACK_ENV`, `BEATNIK_SPACK_PROD_ENV`, `BEATNIK_USE_PROD`). It is
  unchanged.

`flux jobs` before the install (2026-12-02T11:21:53-08:00), empty:

```
       JOBID USER     NAME       ST NTASKS NNODES     TIME INFO
```

Do 2, first attempt: the user reported the install as failed and pasted
`~/spack_envs/tuolumne_beatnik_profiling install`, i.e. the second command run
without its `spack -e` prefix. `concretize -f` had succeeded (`spack.lock`
written 11:24): the lock's `beatnik` (`4425v4b`) and `canopy` (`tmlhwf3`) have
`profiling=True profiling_level=2`, and all four develop specs have `dev_path`
under `~/spack_envs/tuolumne_beatnik_profiling/`. Nothing was installed
(`spack find` matches no beatnik or canopy). The install was asked for again.

Do 2, second attempt: the user's paste was `bash:
/g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling: Is a directory`, the
same missing-`spack -e` failure; still nothing installed, `flux jobs` empty.
The commands were put in `sp/stage/install_profiling_env.sh` (lustre, not the
repo: unset HIPCC flags, refuse if any flux job is active, `concretize -f`,
`install`, then `find -lv` and `location -i`), so the user runs one short
line: `bash /p/lustre5/stewartj/beatnik/sp/stage/install_profiling_env.sh`.

Do 2 done: the user ran the install (finished 12:17; how the paste problem
was resolved is not recorded beyond the installed result).
`spack -e ~/spack_envs/tuolumne_beatnik_profiling find -Ilv beatnik canopy`
shows `[+] 4425v4b beatnik@develop … profiling_level=2 dev_path=<profiling>/beatnik`
and `[+] tmlhwf3 canopy@develop … +profiling … profiling_level=2
dev_path=<profiling>/canopy`. Prefixes (`location -i beatnik`):

- profiling `/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj`
- dev `…/beatnik-develop-ckhvawfcsuwhhgyltu2jhd3w7qh5zqfg`
- production `…/beatnik-develop-inrvs7nioprdxmrpgnpmsxjr7bfkn4dt`

All three differ.

Do 3: `sp/stage/bin/{profile_bubble,adaptive_mesh_bubble}` copied from the
prefix's `bin/` (md5 `4d453207ced8a24c9e00e634c125c26d` and
`8ac33962d618953a08640d19c9c35e85`, equal to the prefix's), `sp/stage/COMMIT`
written (dev HEAD and the four clone HEADs, `find -lv`, prefix, md5s),
`sp/{logs,t2_check,stage/jobs}` created, the four `t2_*.args` staged (each
with the SPDX header), and `sp/stage/jobs/sp_run.n1.pdebug-15m.flux` a
byte-identical copy of the committed script. Restart md5: `md5sum -c` against
`rb/restart/MD5SUMS` → `split4/checkpoint_t00003p000000_step0002001.h5: OK`.

**Found by running: `sp_run.flux` cannot be submitted.** All four Do 4
submissions (`help`, `smoke`, `bad_br`, `bad_cap`) were refused by
`flux batch` (wrapper exit 5):

```
flux-batch: ERROR: /p/lustre5/stewartj/beatnik/sp/stage/jobs/sp_run.n1.pdebug-15m.flux: line 25: sentinel changed from '# flux:' to '# `# flux:'

All directives in a file must use the same sentinel.
```

The usage comment at `sp_run.flux:24-25` quotes the directive prefix
(`` `# flux: --nodes`, `# flux: -q` and `# flux: -t` lines ``), and
`flux batch` parses any `# flux:` in the header as a directive. T1 checked the
script with `bash -n` only, which cannot see this. The prompt forbids changing
`sp_run.flux` in T2, so the fix was put to the user.

**The `sp_run.flux` fix (user's ruling).** Asked whether to fix the comment,
the user answered "Yes: reword the comment in sp_run.flux, recopy, and run the
T2 jobs". `sp_run.flux:24-25` now says the copy "differs from this file only
in its --nodes, -q and -t directive lines", with no literal `# flux:`. `grep -n
'flux:'` on the script then lists only the seven directive lines `:2-8`.
`bash -n` passes. The stage copy was recopied and is byte-identical (`cmp`).

Results against the exit criterion:

- **`help`**: `rc=0`. The launch log has `Usage: profile_bubble` (1 line) and
  `--br-fmm-m2l-op-count-cap` (1 line). **Found by running:** its summary
  reads `end=done`, not the `end=failure` the prompt predicted. `--help`
  prints the record grammar, including the line `### BEATNIK_PROFILE done np=
  N= steps=` (`help.launch.log:270`), and `sp_run.flux:207`'s unanchored
  `grep -q '### BEATNIK_PROFILE done'` matches it. It is harmless for the
  criterion (rc=0 is the launch's rc) and for real runs, which never print
  usage. A run that printed usage would be classified as done, though. A
  stricter test, such as `'### BEATNIK_PROFILE done np=[0-9]'`, would close
  this; it is recorded, not changed, as T2 forbids further `sp_run.flux`
  edits.
- **`smoke`**: `[sp_run] smoke rc=0 wall=26.4 end=done`.
  - One `config` line: `N=483074 … quantize_root=1 m2l_op_count_cap=32768 …
    canopy_profiling_level=2 beatnik_profiling_level=2`.
  - Two `end` lines, both `evals=3`:

    ```
    ### BEATNIK_PROFILE end np=4 N=483074 state=first sample=1 step=2002 evals=3 maint_setup=1 maint_migrate=0 maint_rebalance=2 maint_rebuild=0 keys_built_max=98304 op_cache_size_max=32768 op_cap_min=32768 demanded_max=46967 demand_saturated=0 width_changes_max=0 overflow_clears_max=2 fb_range_guard=90248 fb_count_cap=1834924 fb_dropped=0 m2l_pairs=8021396 m2l_fallback=1925172 p2p_frac=1.270866956e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=5.142933902e+00
    ### BEATNIK_PROFILE end np=4 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=0 maint_rebalance=3 maint_rebuild=0 keys_built_max=98304 op_cache_size_max=32768 op_cap_min=32768 demanded_max=46962 demand_saturated=0 width_changes_max=0 overflow_clears_max=3 fb_range_guard=90192 fb_count_cap=1836200 fb_dropped=0 m2l_pairs=8026338 m2l_fallback=1926392 p2p_frac=1.268267129e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=3.981389862e+00
    ```

  - `PROFILE_TIMER` has `dn_build_ilist`, `ilist_s3_classify_pairs`,
    `ilist_s4_op_table_build`, `m2l_kernel`, `p2p_total`, `ff_evaluate_total`
    and `drv_step_wall`, each twice (one per sample).
  - `demanded_max` is 46967 and 46962 (≥ 0). The overflow warning (`[Canopy]
    M2L op count exceeded cap 32768 …`) prints 24 times, and `fb_count_cap` is
    1834924 and 1836200 (> 0).
  - Step 2002, smoke then `lf4.launch.log:49`, equal in `centroid_z`,
    `zmax`, `max|S|`, `minQ` and `minEdge` (`volRel`, roundoff, is not
    compared):

    ```
    step= 2002 t=3.0001 dt=7.86e-05 V=483074 F=966144 centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-4.00e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
    step= 2002 t=3.0001 dt=7.86e-05 V=483074 F=966144 centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-3.89e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
    ```

  - Timing: setup wall (launch-log start stamp to the first `begin`) is
    16.8 s, with `restarted from` at 16.8 s. `step_wall_max_s` is 5.143 s
    (first) and 3.981 s (steady). `lf4`'s median is 4.137 s/step, with the cap
    fallback in both, and two samples say nothing more yet (T3 measures).
    Peak RSS is about 2.0 GB per rank.
  - `mpibind`: tasks 0–3 bound to GPUs 0, 1, 2 and 3, four distinct devices,
    24 cpus each.
  - Provenance (job log): `spack_env =
    /g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling`, and the exe md5
    `4d453207ced8a24c9e00e634c125c26d` equals `COMMIT`'s. R3 did not present:
    the restart with an empty `--checkpoint-dir` read the checkpoint, and no
    file was written outside `sp/t2_check/`.
- **`bad_br`**: `profile_bubble: error: --br-approximation must be fmm (got
  direct): profile_bubble profiles the FMM path`, rc=1, and no `BEATNIK_PROFILE
  begin` in its launch log.
- **`bad_cap`**: `profile_bubble: error: while parsing
  '--br-fmm-m2l-op-count-cap': --br-fmm-m2l-op-count-cap must be >= 0, got -1`,
  rc=1, and no `begin`.
- **Repeated `smoke`**: `[sp_run] FAIL:
  /p/lustre5/stewartj/beatnik/sp/t2_check/smoke.launch.log exists; refusing to
  mix runs.` and `end=failure`. The launch log is the same 301 lines, with md5
  `a289d82d499bef32d6626dfaeef543a0` before and after.

Implementation choices (mine): the install was handed over as
`sp/stage/install_profiling_env.sh`. It stays on lustre as a convenience for
the next reinstall, but it is not committed and nothing in the design depends
on it. `sp/stage/COMMIT` also lists the prefix's md5s next to the staged ones.
No job was cancelled or left running.

**Affects:** T3 — its args files go in the stage as
`sp/stage/t3_<variant>.args` (and `profile.args` in `sp/stage/`); the
profiling prefix is
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj`,
with staged `profile_bubble` md5 `4d453207ced8a24c9e00e634c125c26d`; at the
default cap np 4 already demands about 47k keys per rank (`demanded_max`
46967), so `C` must exceed that, and T3's measurement should start from it.
T4/T5 — `sp_run.flux`'s `end=done` test also matches the usage text's
grammar line (above); a `done` line with an empty `np=` is not a real record.
Any reinstall of the profiling env: the cabana clone is a
detached HEAD at `refs/pull/47/head` (`a62b012`), since `aosoa-for-kokkos5`
is gone from the remote.

## T2 review

**Verdict:** Passed
**Reviewed:** `82a26f3^..82a26f3` (the only commit touching code or config:
`systems/tuolumne/spack-profiling.yaml`, `systems/tuolumne/claude.md` §1, the
`sp_run.flux` header comment); `fe26605` touches only `tasks/`.
**Evidence:** implementing session's jobs, output read — all from
`sp/stage/jobs/sp_run.n1.pdebug-15m.flux` (byte-identical to the committed
`sp_run.flux` at `82a26f3`, `cmp`), np 4, pdebug. Scheduler: `f3ocgbqxRMcK`
(help) COMPLETED rc 0, 45.8 s; `f3ocgcAbCL3h` (smoke) COMPLETED rc 0, 49.6 s;
`f3ocgcRxCtQw` (bad_br) FAILED rc 1, 45.2 s; `f3ocgcgbhntX` (bad_cap) FAILED
rc 1, 33.4 s; `f3och5g1jTLT` (repeat smoke) FAILED rc 1, 29.9 s; queue wait
≤ 1 s for each. Provenance: every job log shows `spack_env =
…/tuolumne_beatnik_profiling`, exe md5 `4d453207…` equal to the profiling
prefix's `bin/profile_bubble`, and `COMMIT` naming the profiling clone at
`fe26605` (T1 code `8f146f9` plus `tasks/`-only commits). Re-read by the
reviewer from `sp/t2_check/*.launch.log`: help has `Usage: profile_bubble`
and `--br-fmm-m2l-op-count-cap`; smoke has one `config` line with
`N=483074 quantize_root=1 m2l_op_count_cap=32768 canopy_profiling_level=2
beatnik_profiling_level=2`, two `end` lines with `evals=3`, each of the six
required `PROFILE_TIMER` keys twice, `demanded_max` 46967/46962,
`fb_count_cap` 1834924/1836200, 24 overflow warnings, a real `done np=4
N=483074 steps=2` line, and a step-2002 line equal to `lf4.launch.log`'s in
`centroid_z`, `zmax`, `max|S|`, `minQ`, `minEdge`. Failure direction:
`bad_br` and `bad_cap` print `profile_bubble: error:` naming their options
with no `begin`; the repeat smoke prints `[sp_run] FAIL: …smoke.launch.log
exists` and `end=failure`, and the launch log is still 301 lines with mtime
before the repeat. Env checks re-run: `diff` production vs profiling
`spack.yaml` shows only lines 16-17; the snapshot `cmp`s equal to the live
file; its canopy and beatnik lines equal the dev snapshot's; staged binary
md5s equal the prefix's. Mechanical pass: no candidates.

1. [nit] `systems/tuolumne/spack-profiling.yaml:1` — no SPDX header, against
   the Conventions' header row. The log records why (the snapshot must stay
   byte-identical to the live env, which may differ from production in two
   spec lines only, and the other two snapshots carry none); accepted.
2. [nit] `systems/tuolumne/claude.md:66` — "The two differ in exactly two
   places" now follows the new profiling paragraph and a three-row table, so
   "the two" no longer has an obvious referent; "The dev and production
   snapshots differ…" would say it. Accepted; fold into any later edit of §1.
3. [follow-up] `scripts/tuolumne/sp_run.flux:207` — the unanchored `grep -q
   '### BEATNIK_PROFILE done'` matches the usage text's grammar line, so a
   run that printed usage is classed `end=done` (as `help` was). T1 code,
   recorded by T2; anchoring it (`done np=[0-9]`) is a candidate change before
   T5j, and T4's parser must likewise ignore a `done` line with empty fields.

**Affects:** none beyond what `## T2` already states (T3 args files in
`sp/stage/`; T4/T5 and the `done` match, finding 3).

## T3

**Commits:** the one commit carrying `scripts/tuolumne/steve_profiling/profile.args`,
T3's **DONE** in `steve-profiling.md` (with the `**Status:**` line corrected
from `NOT STARTED` to `IN PROGRESS`) and this section. T3 changes no code: the
binary under test is T2's staged `profile_bubble` (md5
`4d453207ced8a24c9e00e634c125c26d`, checked before the first submission and
echoed by every job), built from the profiling clone at `fe26605`.

**Jobs:** all from `/p/lustre5/stewartj/beatnik/sp/stage/jobs/sp_run.n1.pdebug-15m.flux`
(`cmp`-equal to the committed `scripts/tuolumne/sp_run.flux`; 1 node,
`-q pdebug`, `-t 15m`, within the queue rule for np 1 and np 4), restart
`rb/restart/split4/checkpoint_t00003p000000_step0002001.h5` (md5
`ed1d743881227ea607981f84aaa93ea7`), job logs `sp/logs/sp_run.<jobid>.log`,
launch logs `sp/t3_cap/<tag>/<tag>.launch.log`. Scheduler: all three
`COMPLETED`, rc 0.

| tag | jobid | args file | np | summary line | direction |
| --- | --- | --- | --- | --- | --- |
| `demand_np01` | `f3ocjQBYp93d` | `sp/stage/t3_demand.args` | 1 | `[sp_run] demand_np01 rc=0 wall=58.0 end=done` | measures |
| `demand_np04` | `f3ocjQT6CcPH` | `sp/stage/t3_demand.args` | 4 | `[sp_run] demand_np04 rc=0 wall=27.4 end=done` | measures |
| `verify_np04` | `f3ockWnUf1Ls` | `sp/stage/t3_verify.args` | 4 | `[sp_run] verify_np04 rc=0 wall=25.7 end=done` | shows the fix |

Provenance, every job log: `spack_env =
/g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling`, exe md5
`4d453207ced8a24c9e00e634c125c26d`, restart md5 `ed1d7438…`, and `COMMIT`
naming the four profiling-clone HEADs of T2. Each `done` line is a real record
(`done np=<n> N=483074 steps=3`), not the usage text (`## T2 review`,
finding 3). `mpibind`: both np 4 runs bound tasks 0–3 to GPUs 0, 1, 2 and 3,
24 cpus each. The np 1 run's single task was given all four GPUs
(`gpus 0,1,2,3`, 168 cpus), since `--exclusive` hands the lone task the whole
node; it uses one device, so this does not change the measurement.

Decisions, made before the session and recorded here as instructed:

- **Every args file a job reads lives in `sp/stage/`**, because
  `sp_run.flux` takes the stage to be the args file's directory. T3's three:
  - `t3_demand.args`: `t2_smoke.args` with `--steps 3` for `--steps 2` and
    `--br-fmm-m2l-op-count-cap 671088` appended to the FMM line;
  - `profile.args`: a byte-identical copy (`cmp`) of the committed
    `scripts/tuolumne/steve_profiling/profile.args`;
  - `t3_verify.args`: `profile.args` with `--steps 3` for `--steps 200` and
    no other edit. `sp_run.flux` appends only `--restart-from`, so the step
    count cannot be overridden at submit time; this file is what T3 Do 3's
    "`sp/stage/profile.args` with `--steps 3`" means.

  Each carries the SPDX header and a comment naming its source and edits,
  as `t2_smoke.args` does. Their non-comment diffs against their sources
  show exactly those edits.
- **The committed `profile.args`** is `large.args` with the three edits of
  Approach, "Runs", and `C` = 262144.
- **No rebuild and no restage of binaries.** The staged `bin/profile_bubble`
  and `COMMIT` from T2 are unchanged.
- **`sp_run.flux`'s unanchored `done` grep** (`## T2 review`, finding 3) is
  out of scope; `sp_run.flux` is unchanged.

Do 1 and Do 2, the demand. Every `end` line of both runs:

| run | sample | `demanded_max` | `demand_saturated` | `keys_built_max` | `op_cache_size_max` | `fb_count_cap` | `overflow_clears_max` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `demand_np01` | 1 | 57572 | 0 | 57642 | 57642 | 0 | 0 |
| `demand_np01` | 2 | **57626** | 0 | 42 | 57684 | 0 | 0 |
| `demand_np01` | 3 | 57600 | 0 | 18 | 57702 | 0 | 0 |
| `demand_np04` | 1 | 46967 | 0 | 47140 | 47140 | 0 | 0 |
| `demand_np04` | 2 | 46962 | 0 | 245 | 47216 | 0 | 0 |
| `demand_np04` | 3 | 47086 | 0 | 209 | 47360 | 0 | 0 |

The worst `end` line, `demand_np01` sample 2:

```
### BEATNIK_PROFILE end np=1 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=0 maint_rebalance=3 maint_rebuild=0 keys_built_max=42 op_cache_size_max=57684 op_cap_min=671088 demanded_max=57626 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90192 fb_count_cap=0 fb_dropped=0 m2l_pairs=8026338 m2l_fallback=90192 p2p_frac=1.268267129e-02 occupied_depths_max=9 v_owned_min=483074 v_owned_max=483074 step_wall_max_s=4.588561952e+00
```

- **`D` = 57,626**, at np 1. 4D = 230,504. The smallest power of two ≥ 4D is
  2¹⁸ = 262,144, below the 671,088 byte-budget ceiling, so **`C` =
  262,144** and **4D = 230,504 ≤ C = 262,144 ≤ 671,088**. R1 did not present.
- np 1 demands only 1.23× np 4's per-rank count, not the "several times" the
  prompt allowed for. The np 1 tree sees all pairs, but most M2L keys are
  translation offsets shared across the tree, so the per-rank key set is
  close to the global one already at np 4.
- With the cap lifted, `m2l_fallback` equals `fb_range_guard` on every
  sample (e.g. 90248 = 90248): the only remaining fallback is the range guard,
  which the cap does not govern.
- The cache accumulates slowly: `op_cache_size_max` grows by 130 keys at np 1
  and 220 at np 4 over three samples, while each step builds 18–245 new keys.
  Over 200 steps at np 4's rate (about 110 keys per step) that is about 22k
  more keys, well inside the
  4× margin (R2).

`profile.args` against `large.args` (`diff large.args profile.args`); the
only non-comment differences are `--steps 200`, `--checkpoint-every-steps 0`
and the appended FMM line:

```
11,18c11,18
< # steve-large-rollup (`tasks/steve-large-rollup.md`, "The large runs'
< # arguments"): the solver arguments of the 50-step restarts c1, c4, ld1, ld4
< # and lf4, read by sl_run.flux. It is rb_compare/noflip.args with five edits:
< # --dt-edge-power 2; --no-dynamic-remesh --refine-every 0 (fixed
< # connectivity); --steps 50; --progress-time-interval 1e-12 (a progress line
< # every step); --checkpoint-every-time 0 --checkpoint-every-steps 10. Lines
< # starting with `#` are dropped; the rest are joined with spaces. The script
< # appends only the BR flags, --checkpoint-dir, --output and --restart-from.
---
> # steve-profiling (`tasks/steve-profiling.md`, Approach, "Runs"): the solver
> # arguments of the 200-step profiled restarts strong_np{01,04,16,32,64}, read
> # by sp_run.flux from its stage copy sp/stage/profile.args. It is
> # scripts/tuolumne/steve_large_rollup/large.args with three edits: --steps
> # 200; --checkpoint-every-steps 0; and the FMM line appended. The M2L op count
> # cap 262144 is the smallest power of two >= 4x the worst demanded key count
> # measured in T3 (57,626 at np 1). Lines starting with `#` are dropped; the
> # rest are joined with spaces. The script appends only --restart-from.
27,28c27,29
< --steps 50 --stride 1000000 --progress-time-interval 1e-12
< --checkpoint-every-time 0 --checkpoint-every-steps 10 --no-video
---
> --steps 200 --stride 1000000 --progress-time-interval 1e-12
> --checkpoint-every-time 0 --checkpoint-every-steps 0 --no-video
> --br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap 262144
```

Do 3, the verify run. `verify_np04`'s three `end` lines:

```
### BEATNIK_PROFILE end np=4 N=483074 state=first sample=1 step=2002 evals=3 maint_setup=1 maint_migrate=0 maint_rebalance=2 maint_rebuild=0 keys_built_max=47140 op_cache_size_max=47140 op_cap_min=262144 demanded_max=46967 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90248 fb_count_cap=0 fb_dropped=0 m2l_pairs=8021396 m2l_fallback=90248 p2p_frac=1.270866956e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=3.865435607e+00
### BEATNIK_PROFILE end np=4 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=0 maint_rebalance=3 maint_rebuild=0 keys_built_max=245 op_cache_size_max=47216 op_cap_min=262144 demanded_max=46962 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90192 fb_count_cap=0 fb_dropped=0 m2l_pairs=8026338 m2l_fallback=90192 p2p_frac=1.268267129e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=2.156561431e+00
### BEATNIK_PROFILE end np=4 N=483074 state=steady sample=3 step=2004 evals=3 maint_setup=0 maint_migrate=0 maint_rebalance=3 maint_rebuild=0 keys_built_max=209 op_cache_size_max=47360 op_cap_min=262144 demanded_max=47086 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90392 fb_count_cap=0 fb_dropped=0 m2l_pairs=8030062 m2l_fallback=90392 p2p_frac=1.267728634e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=2.157860761e+00
```

- `end=done`; `grep -c 'M2L op count exceeded'` on the launch log is 0;
  `fb_count_cap=0`, `overflow_clears_max=0` and `fb_dropped=0` on all three;
  `width_changes_max=0` on samples 2 and 3 (and 1). `config` reports
  `m2l_op_count_cap=262144`, confirming the staged `profile.args` reached the
  binary.
- `verify_np04` and `demand_np04` agree in every counter field except
  `op_cap_min` (262144 vs 671088): with neither cap binding, the cap value
  does not affect the run.

The cap-fix comparison against T2's `smoke` (same binary, np 4, default cap
32768), its failure direction:

| | `smoke` (cap 32768) | `verify_np04` (cap 262144) |
| --- | --- | --- |
| overflow warnings | 24 | 0 |
| `fb_count_cap` (sample 1 / 2) | 1834924 / 1836200 | 0 / 0 |
| `overflow_clears_max` (sample 1 / 2) | 2 / 3 | 0 / 0 |
| `m2l_fallback` (sample 1 / 2) | 1925172 / 1926392 | 90248 / 90192 |
| `op_cache_size_max` | 32768 (pinned at the cap) | 47140 → 47360 |
| `step_wall_max_s` first | 5.143 s | 3.865 s |
| `step_wall_max_s` steady | 3.981 s (sample 2 only) | 2.157 s (median of samples 2–3) |

The steady step is 1.85× faster with the cap lifted (3.981 → 2.157 s). The
first step is 1.33× faster, and it carries the tree setup. `smoke` has only one
steady sample, so its figure is a single value, not a median.

Step 2002, `verify_np04` then `smoke` (T2 log), cut after `minEdge`:

```
step= 2002 t=3.0001 dt=7.86e-05 V=483074 F=966144 centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-3.89e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
step= 2002 t=3.0001 dt=7.86e-05 V=483074 F=966144 centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-4.00e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
```

Equal in `centroid_z`, `zmax`, `max|S|`, `minQ` and `minEdge` to the printed
digits. Only `volRel`, which is roundoff and not compared, differs. Removing
the fallback changes the M2L arithmetic below the printed precision. Steps
2003 and 2004 also agree between `verify_np04` and `demand_np04` in every
printed field.

Do 4, measurements. s/step is the median over samples 2–3 of
`drv_step_wall` max (`PROFILE_TIMER`, equal to `step_wall_max_s`); setup wall
is the launch-log start stamp to the first `begin` line; peak RSS is the
largest `rss_kb` over ranks.

| run | np | cap | setup wall | s/step sample 1 / 2 / 3 | **s/step (median 2–3)** | `op_cache_size_max` 1 / 2 / 3 | `keys_built_max` 1 / 2 / 3 | peak `rss_kb` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `demand_np01` | 1 | 671088 | **42.1 s** | 5.841 / 4.589 / 4.581 | **4.585** | 57642 / 57684 / 57702 | 57642 / 42 / 18 | 3480836 |
| `demand_np04` | 4 | 671088 | 18.8 s | 3.828 / 2.165 / 2.154 | 2.160 | 47140 / 47216 / 47360 | 47140 / 245 / 209 | 2200092 |
| `verify_np04` | 4 | 262144 | **17.0 s** | 3.865 / 2.157 / 2.158 | **2.157** | 47140 / 47216 / 47360 | 47140 / 245 / 209 | 2195836 |

Stamps: `demand_np01` start `1796243462.175`, first `begin`
`1796243504.236`; `demand_np04` `1796243461.742` → `1796243480.571`;
`verify_np04` `1796243581.238` → `1796243598.270`. `smoke`'s setup wall was
16.8 s.

- **np 1 is 2.12× np 4**, not the 3.248× `ld1/ld4` the design's cost
  estimate used. `ld1`/`ld4` carried the cap fallback, which costs np 1 more:
  its single rank does all the fallback work. With the cap lifted, the
  profiled build's np 4 step (2.157 s) is also well under `lf4`'s 4.137 s
  median, so R4 (fence distortion) does not present at this sample size.
- For T5j's rule `-t = ceil(1.5 × (setup + 200 × s/step))` minutes, at least
  15: np 1 → 1.5 × (42.1 + 917.0) = 1438.7 s → **24 min**; np 4 → 1.5 ×
  (17.0 + 431.4) = 672.6 s → 12 min → **15 min**. Both are well under the
  design's 47 min and 14.5 min estimates. At 24 min and np 1, the np 1 job
  falls inside the queue rule's `pdebug` bound (`-t ≤ 45m`, np ≤ 16), not
  `pbatch` as "Cost estimates and queues" predicts.

T3 compiles nothing, and `profile.args` is data, so the clean-rebuild and
clang-tidy steps do not apply. **Removes:** empty. No job was cancelled or
left running (`flux jobs` empty at the end).

Implementation choices (mine): the stage copy of `profile.args` was made with
`cp` and checked with `cmp`. `t3_verify.args` was written in full rather than
generated, and checked with a non-comment `diff` against `profile.args`
(one line: `--steps 3` for `--steps 200`).

**Affects:** T4 — runs on `sp/t3_cap/demand_np01` and
`sp/t3_cap/verify_np04` (3 samples each: one `first`, two `steady`; every
counter non-negative; `demand_np01` has `v_owned_min = v_owned_max`). T5j —
`profile.args` carries `--br-fmm-m2l-op-count-cap 262144`. Use np 1 setup
42.1 s and 4.585 s/step, and np 4 setup 17.0 s and 2.157 s/step, giving `-t`
24 min for np 1 and 15 min for np 4, 16, 32 and 64. By the design's queue
rule the np 1 job therefore goes to `pdebug`, not `pbatch` as "Cost estimates
and queues" expects. T5 — R2 margin: about 22k keys of accumulation expected
over 200 steps against C − D ≈ 205k.

## T3 review

**Verdict:** Passed
**Reviewed:** `4672128^..4672128` (the single T3 commit; its only file outside
`tasks/` is `scripts/tuolumne/steve_profiling/profile.args`, which is T3's
whole **Fill in**).
**Evidence:** implementing session's jobs, output read — all from
`sp/stage/jobs/sp_run.n1.pdebug-15m.flux` (`cmp`-equal to the committed
`scripts/tuolumne/sp_run.flux`), pdebug, 1 node. Scheduler: `f3ocjQBYp93d`
(`demand_np01`) COMPLETED rc 0, queue wait < 1 s, run 1.83 min;
`f3ocjQT6CcPH` (`demand_np04`) COMPLETED rc 0, wait 1 s, run 1.29 min;
`f3ockWnUf1Ls` (`verify_np04`) COMPLETED rc 0, wait 1 s, run 49.5 s.
Provenance: every job log shows `spack_env = …/tuolumne_beatnik_profiling`,
`beatnik 4425v4b … profiling_level=2`, `canopy tmlhwf3 +profiling
profiling_level=2`, and exe md5 `4d453207…`, equal to the staged
`bin/profile_bubble` today; T3 changes no code, so the binary under test is
T2's reviewed one. Re-read by the reviewer from `sp/t3_cap/*/<tag>.launch.log`:
each ends with a real `done np=<n> N=483074 steps=3` line and its job log with
`rc=0 … end=done`; every `end` line of both demand runs has
`demand_saturated=0` and `demanded_max` 57572/57626/57600 (np 1) and
46967/46962/47086 (np 4), so `D` = 57,626 and `C` = 262,144 = 2¹⁸ is the
smallest power of two ≥ 4D = 230,504 and ≤ 671,088. `verify_np04`: `config`
shows `m2l_op_count_cap=262144`, zero `M2L op count exceeded` lines, and
`fb_count_cap=0 overflow_clears_max=0 fb_dropped=0 width_changes_max=0` on all
three `end` lines. Failure direction, `sp/t2_check/smoke.launch.log` (same
binary, cap 32768): 24 warnings, `fb_count_cap` 1834924/1836200. The step-2002
lines of `verify_np04` and `smoke` are equal in `centroid_z`, `zmax`,
`max|S|`, `minQ` and `minEdge`. The `step_wall_max_s` and stamp values in
`## T3`'s tables match the logs. Data checks: non-comment `diff` of
`large.args` against `profile.args` is exactly the three edits of Approach,
"Runs"; `sp/stage/profile.args` `cmp`s equal to the committed file;
`t3_demand.args` and `t3_verify.args` differ from their sources only in the
edits `## T3` states. `profile.args` carries the SPDX block. Mechanical pass:
no candidates.

1. [nit] `tasks/steve-profiling.md:251-254` and `:678-679` (Approach, "Cost
   estimates and queues", and T5j's **Submits**) still predict np 1 at about
   47 min in `pbatch` and `-t` ≈ 75m. T3's measurements give `-t` 24 min for
   np 1, which the unchanged queue rule sends to `pdebug`. The rule is
   followed, not changed, and `## T3`'s **Affects:** already tells T5j; the
   stale estimate text is for `write-prompt`'s reconciliation of T5j.
2. [nit] `## T3`'s **Commits:** line describes its commit rather than naming
   it (the section is in that commit); the SHA is `4672128`.

**Affects:** none beyond what `## T3` already states (T5j uses T3's s/step and
setup, so np 1 goes to `pdebug` with `-t` 24 min; finding 1).

## T4

**Commits:** `fc2c5a9` (the seven files of the **Fill in** under
`scripts/tuolumne/steve_profiling/`), and the commit after it, which carries
this section and T4's **DONE**.

No job ran. Everything below ran on the login node as
`/usr/tce/bin/python3 -I` (3.10, matplotlib 3.10.0, numpy 2.1.2). The outputs
stay in `/p/lustre5/stewartj/beatnik/sp/t4_check/` so the review can reuse
them:

- `results/`: `profile_{timers,steps,ranks}.csv` from the two T3 runs;
- `figures/<set>/`: the 24 figure files;
- `truncated/verify_np04.launch.log`: `verify_np04`'s log with only its `done`
  line deleted (`diff` shows the single line `400d399`);
- `truncated/verify_np04_noend3.launch.log`: the same, also without sample 3's
  `end` line;
- `truncated_results/`, `noend3_results/`: the `--allow-partial` outputs.

Commands, from the repository root, with `S=scripts/tuolumne/steve_profiling`
and `T=/p/lustre5/stewartj/beatnik/sp/t4_check`:

```
/usr/tce/bin/python3 -I $S/parse_profile.py --ranks --out-dir $T/results \
    /p/lustre5/stewartj/beatnik/sp/t3_cap/demand_np01 /p/lustre5/stewartj/beatnik/sp/t3_cap/verify_np04
bash $S/make_figures.sh $T/results $T/figures
/usr/tce/bin/python3 -I $S/check_profile.py $T/results $T/figures
/usr/tce/bin/python3 -I $S/parse_profile.py --ranks --out-dir $T/truncated_results $T/truncated/verify_np04.launch.log
/usr/tce/bin/python3 -I $S/parse_profile.py --ranks --allow-partial --out-dir $T/truncated_results $T/truncated/verify_np04.launch.log
/usr/tce/bin/python3 -I $S/parse_profile.py --out-dir $T/help_results /p/lustre5/stewartj/beatnik/sp/t2_check/help.launch.log
```

Decisions, made before the session and recorded here as instructed:

- **The timestamp prefix is stripped before matching.** `parse_profile.py`
  removes one leading `<digits>.<digits> ` token (regex `^\d+\.\d+ `) from
  each line, then matches with `startswith`, as Canopy does. A line without
  the prefix is matched as it is.
- **A `done` line counts only when it is a real record.** The match is
  `^### BEATNIK_PROFILE done np=(\d+) N=(\d+) steps=(\d+)\s*$` on the stripped
  line. A line that only looks like a done line is counted, and its first line
  number is reported in the error. `sp_run.flux` is unchanged.
- **`step=` is parsed as given**: the solver step the sample took, with no
  adjustment.
- **Runs with different caps are parsed together.** `m2l_op_count_cap` comes
  from each log's `config` line. It is a column of all three parsed CSVs and
  of every figure CSV (671088 on the np 1 rows, 262144 on the np 4 rows).
- **The pipeline runs on the login node**, and no job was submitted.

Port choices (mine, within the **Fill in**):

- **`parse_profile.py`.**
  - A directory input uses its newest `*.launch.log` that holds a real done
    record, or failing that its newest one.
  - Without a real done record, the log is an error unless `--allow-partial`
    is given. Errors are collected across all inputs, and nothing is written
    when there is any.
  - Two inputs with the same `(np, sample)` are an error, because there is one
    run per point.
  - A done record whose `steps=` differs from the number of complete samples
    draws a warning.
  - A sample with no `end` line is dropped from the timers and ranks CSVs, and
    a warning names it. `profile_steps.csv` keeps its row with `complete=0`,
    as Canopy's `scaling_calls.csv` does. The plotter and the checker read
    only `complete=1` rows. Checked on `verify_np04_noend3.launch.log`:
    `2/3 samples complete, 124 timer rows`, with the warning
    `sample 3 (step 2004) has no end line; dropped`.
  - Every row carries `scaling,np,N,state,sample,step` first, then
    `m2l_op_count_cap,basis,source`. `basis` is `cartesian_taylor_quantized`
    here: the config line's `basis` with `_quantized` appended when
    `quantize_root=1`, as Canopy builds it.
  - `profile_steps.csv` also carries all 22 `end` fields and the config's
    `order`. Nothing is divided.
- **`plot_profile.py`.**
  - `evals` is read per sample from `profile_steps.csv`. It defaults to the
    file beside `--timers`, and `make_figures.sh` passes it explicitly. Each
    sample's min, max and mean are divided by that sample's `evals` before the
    medians are taken.
  - The `other` row's total is set with `--total`. It defaults to Canopy's
    `upward_total,downward_total,p2p_total`, and `make_figures.sh` passes
    `--total ff_evaluate_total` for the `beatnik` set only. The JSON stays
    Canopy's list shape.
  - A phase or total key absent from a sample is an error. Canopy's plotter
    used 0, which would hide a missing key.
  - Figure stems are `fmm_<scaling>_<state>`, per Approach.
  - The five-step ramp is Canopy's four colours with a lighter `#b3d1f5`
    added at the light end.
  - The title takes the order from the config: "Cartesian-Taylor p=3,
    quantized root". The title is three lines, because the `first` state
    label was clipped on one. The `first` title reads "first step, mean of its
    three evaluations (cold + warm)", with the number taken from the samples'
    `evals`.
  - The CSV columns are `bar_mean_ms_per_eval`, `min_ms_per_eval`,
    `max_ms_per_eval` and `n_samples`. The `other` label names its total keys.
  - `--out-dir` is required, since the script's own directory is in the tree.
- **`check_profile.py`.**
  - It takes `<results dir> <figures dir>` as positional arguments, in place
    of Canopy's hard-coded paths, and scans the sets
    `default, extended, ilist_split, beatnik`.
  - Sample spread runs over steady samples only, per evaluation. Its key list
    is Canopy's `SPREAD_KEYS`, with `drv_step_wall` in place of
    `drv_call_wall` and the eleven `ff_*` keys added.
  - Section 3 prints, per np: steady `ilist_s4_op_table_build` and
    `dn_build_ilist` in ms per evaluation, and the steady step wall in s (the
    median of `drv_step_wall` max).
  - It exits 1 when there is no figure CSV, or when a figure CSV lacks an
    `other` row for some np.
- **`make_figures.sh`.**
  - Usage: `make_figures.sh <results dir> <output dir>`. Any other argument
    count prints the usage and exits 2.
  - It reads `profile_ranks.csv`, which the `extended` and `ilist_split`
    subtractions need, so `parse_profile.py` must run with `--ranks` first.
  - The file is mode 644, like the other scripts in `scripts/tuolumne/`. Run
    it with `bash`.
- **SPDX and JSON.** The four scripts carry the repository's `#` BSD-3-Clause
  block, as `sl_compare.py` and `profile.args` do. The three JSONs carry no
  header, which is an exception to the Conventions' SPDX row. JSON has no
  comment syntax. Canopy's JSONs have no header, and this repository has no
  JSON header convention: its only tracked JSON, `.claude/settings.json`,
  carries none. The two Canopy files must be verbatim (`cmp`-equal to
  `../canopy/figures/*.json` at `9cb0682`). `phases_beatnik.json` follows the
  same form, because the plotter loads Canopy's list shape.

Exit criterion, each direction.

The 24 outputs, from `ls -1 */fmm_strong_*` in `$T/figures` (count 24):

```
beatnik/fmm_strong_first.{csv,pdf,png}     beatnik/fmm_strong_steady.{csv,pdf,png}
default/fmm_strong_first.{csv,pdf,png}     default/fmm_strong_steady.{csv,pdf,png}
extended/fmm_strong_first.{csv,pdf,png}    extended/fmm_strong_steady.{csv,pdf,png}
ilist_split/fmm_strong_first.{csv,pdf,png} ilist_split/fmm_strong_steady.{csv,pdf,png}
```

`make_figures.sh` exited 0. Each steady CSV was opened and holds both np rows,
and so does each first CSV (`cut -f4 | sort -u` gives `1 4` for all eight).
Steady `beatnik` CSV, in ms per evaluation for np 1 then np 4:

| phase | np 1 | np 4 (min–max) |
| --- | --- | --- |
| Pack | 0.055 | 0.034 |
| Forward distribute | 0.567 | 0.794 |
| Forward migrate | 4.056 | 3.412 |
| Maintain | 679.611 | 223.567 (216.2–228.8) |
| Solve | 751.728 | 316.669 (250.1–456.2) |
| Contract | 0.032 | 0.025 |
| Reverse distribute | 0.713 | 143.271 (0.74–204.6) |
| Reverse migrate | 4.247 | 3.699 |
| Scatter | 0.278 | 0.234 |
| Diagnostics | 70.410 | 18.849 |
| other (`ff_evaluate_total` − plotted) | 0.632 | 0.382 |

Steady `default` np 1 and np 4: Interaction-list build 302.753 and 93.438,
M2L kernel 146.095 and 47.227, P2P 291.535 and 142.832 (81.4–285.3).
`extended` steady adds Upward multipole exchange (untimed) 1.077 and 7.636.
`ilist_split` steady splits the build into S3 192.374 and 56.635, S4 0.093
and 0.375, and rest 110.286 and 36.427.

`check_profile.py`, exit 0:

```
## 'other' / total, phase set 'default'
fmm_strong_first         np1=  0.9% np4=  5.8%
fmm_strong_steady        np1=  0.7% np4=  4.4%

## 'other' / total, phase set 'extended'
fmm_strong_first         np1=  0.0% np4=  0.0%
fmm_strong_steady        np1=  0.0% np4=  0.1%

## 'other' / total, phase set 'ilist_split'
fmm_strong_first         np1=  0.0% np4=  0.0%
fmm_strong_steady        np1=  0.0% np4=  0.1%

## 'other' / total, phase set 'beatnik'
fmm_strong_first         np1=  0.0% np4=  0.0%
fmm_strong_steady        np1=  0.0% np4=  0.1%

## steady sample spread above 15% (phases > 1 ms per evaluation)
np1   dn_pre_m2l            16%  median      1.96 ms over 2 samples
np4   ff_fwd_migrate        16%  median      3.41 ms over 2 samples
np4   m2l_comm              15%  median      3.98 ms over 2 samples
np4   m2m_allreduce         24%  median      1.45 ms over 2 samples

## steady operator build / ilist build (ms per evaluation) / step wall (s)
np1       0.09 /   302.75 /   4.585
np4       0.37 /    93.44 /   2.157
```

The step walls equal T3's medians (4.585 s and 2.157 s), which cross-checks
the parse against `## T3`. **The `extended` "other" share is small**: at most
0.1 % in either state at np 1 and np 4. The `default` set leaves 4.4 %–5.8 %
unplotted at np 4, mostly the untimed upward exchange that `extended` adds.

Truncated copy, strict, rc 1:

```
error: /p/lustre5/stewartj/beatnik/sp/t4_check/truncated/verify_np04.launch.log: no real '### BEATNIK_PROFILE done np=<n> N=<n> steps=<n>' record; the run is incomplete (--allow-partial parses its 3 complete sample(s))
```

Nothing was written. With `--allow-partial`, rc 0:

```
warning: /p/lustre5/stewartj/beatnik/sp/t4_check/truncated/verify_np04.launch.log: no real '### BEATNIK_PROFILE done np=<n> N=<n> steps=<n>' record; incomplete run, parsing its 3 complete sample(s) as partial data
```

T2's `help.launch.log`, whose line 270 is the usage text
`### BEATNIK_PROFILE done np= N= steps=`, rc 1:

```
error: /p/lustre5/stewartj/beatnik/sp/t2_check/help.launch.log: no real '### BEATNIK_PROFILE done np=<n> N=<n> steps=<n>' record (1 done-like line(s) that are not a real record, first at line 270); the run is incomplete (--allow-partial parses its 0 complete sample(s))
```

Phase nesting, computed from `PHASES` (read from `plot_profile.py`) and the
three JSONs as the net coefficient of each key (+1 per sum, −1 per
subtraction):

- `default` and `extended` give `dn_build_ilist` 1 and plot no `ilist_s*` key.
- `ilist_split` gives `dn_build_ilist` 1, `ilist_s3_classify_pairs` 0 and
  `ilist_s4_op_table_build` 0. `dn_build_ilist` appears only as the base of
  "Ilist: rest", with S3 and S4 subtracted, so no bar plots it beside its
  split.
- No set counts any key twice.
- `phases_beatnik.json`'s keys equal, in order, `ff_pack, ff_fwd_distribute,
  ff_fwd_migrate, ff_maintain, ff_solve, ff_contract, ff_rev_distribute,
  ff_rev_migrate, ff_scatter, ff_diagnostics`, and `ff_evaluate_total` is not
  among them.
- Every key named by any set, including the subtracted ones, and the totals
  `upward_total`, `downward_total`, `p2p_total` and `ff_evaluate_total`,
  occurs in `verify_np04`'s sample-2 `PROFILE_TIMER` key set. np 1 and np 4
  have the same 62 keys.

Conventions: `grep -L SPDX-License-Identifier` on the four scripts prints
nothing, and `grep -c 9cb0682` is 1 in each. No formatter was run. **Removes:**
empty. There is nothing to compile, so the clean-rebuild and clang-tidy steps
do not apply.

Findings for T5, at 3 samples only:

- At np 4, steady "Reverse distribute" (`ff_rev_distribute`) is 143 ms per
  evaluation on mean, but its range runs from 0.74 to 204.6 ms. That looks
  like ranks waiting on the slowest rank's solve: "Solve" ranges from 250 to
  456 ms, and P2P from 81 to 285 ms. It is load imbalance that the
  `beatnik` set shows and the Canopy sets do not.
- S4 (the operator build) is under 0.4 ms per evaluation in steady state. The
  interaction-list cost is S3 plus the rest.

**Affects:** T5. Exact invocations, from the repository root:

```
/usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/parse_profile.py --ranks \
    --out-dir /p/lustre5/stewartj/beatnik/sp/results /p/lustre5/stewartj/beatnik/sp/runs/strong_np{01,04,16,32,64}
bash scripts/tuolumne/steve_profiling/make_figures.sh /p/lustre5/stewartj/beatnik/sp/results reports/steve_profiling
/usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/check_profile.py \
    /p/lustre5/stewartj/beatnik/sp/results reports/steve_profiling
```

- A run without `end=done` needs `--allow-partial`, and the warning names it.
- `check_profile.py` prints to stdout, so T5 redirects that into
  `reports/steve_profiling/check_profile.txt`.
- The `extended` "other" share is small at np 1 and np 4 (≤ 0.1 %). It is
  not yet a finding, and T5 re-reports it at np 16–64.
- `--np` defaults to `1,4,16,32,64`, and a missing np is skipped, not an
  error.

## T4 review

**Verdict:** Passed
**Reviewed:** `fc2c5a9^..fc2c5a9` (the T4 code commit; its seven files are
exactly T4's **Fill in** under `scripts/tuolumne/steve_profiling/`; `9c8a324`
carries only `tasks/`).
**Evidence:** no job is needed: the criterion runs on the login node. The
reviewer re-ran it independently, at HEAD `9c8a324` (no code after
`fc2c5a9`), into a fresh scratch directory, from the repository root with
`/usr/tce/bin/python3 -I`:

- Passing direction: `parse_profile.py --ranks` on
  `sp/t3_cap/demand_np01` and `sp/t3_cap/verify_np04` exited 0 (3/3 samples
  each, 186 timer rows, caps 671088 and 262144). `make_figures.sh` exited 0
  and wrote 24 files, `{default,extended,ilist_split,beatnik}/fmm_strong_{first,steady}.{pdf,png,csv}`.
  All eight CSVs hold np 1 and np 4 rows. `check_profile.py` exited 0 and
  printed the same "other" shares, spread lines and step walls
  (4.585 s, 2.157 s) as `## T4`. The steady `beatnik` PNG was viewed: ten
  labelled bars per np, a three-line title, and error bars matching the CSV.
- Failure direction: a copy of `verify_np04.launch.log` with only its `done`
  line removed (`diff`: `400d399`) made `parse_profile.py` exit 1, naming the
  log and the missing done record, and write nothing. With `--allow-partial`
  it exited 0 with a warning. A further copy without sample 3's `end` line gave
  2/3 samples, the `has no end line; dropped` warning, and timer rows for
  samples 1 and 2 only. T2's `help.launch.log` was rejected with rc 1, naming
  line 270. `verify_np04` and `demand_np04` parsed together were rejected,
  naming each duplicate `(np, sample)`.
- Data checks: `phases_extended.json` and `phases_ilist_split.json` `cmp`-equal
  `../canopy/figures/*.json` at `9cb0682`. `plot_profile.py`'s `PHASES` and
  `SOLVE_TOTAL_KEYS` match Canopy's verbatim. `phases_beatnik.json` holds
  exactly the ten `ff_*` keys of `src/Profiling.hpp:70-79`, without
  `ff_evaluate_total`, and `make_figures.sh` passes `--total ff_evaluate_total`
  for that set only. Nesting: `ilist_split` plots `dn_build_ilist` only as the
  base of "Ilist: rest", with S3 and S4 subtracted.
- Conventions: `grep -L SPDX-License-Identifier` on the four scripts printed
  nothing. `grep -c 9cb0682` gives 1 in each. The JSONs carry no header, a
  decision `## T4` records. Python runs as `-I`. Mechanical pass: no
  candidates.

1. [nit] `scripts/tuolumne/steve_profiling/check_profile.py:131-132` — a
   missing steady `ilist_s4_op_table_build`, `dn_build_ilist` or
   `drv_step_wall` series prints as 0 (`d.get(..., [0])`) instead of failing.
   That breaks the design's loud-failure convention. Every T3 and T5 log
   carries those keys, so it cannot hide data in this design. If a fix task
   ever touches the file, make it print `n/a` or exit non-zero.

**Affects:** none. T5 uses the invocations in `## T4`'s **Affects:** as
written.

## T5j

**Commits:** the one commit carrying this section and T5j's **DONE** in
`tasks/steve-profiling.md`. No code changed. The binary under test is T2's
staged `bin/profile_bubble` (md5 `4d453207ced8a24c9e00e634c125c26d`,
profiling clone `fe26605`). Nothing was compiled and **Removes:** is empty, so
the clean-rebuild and clang-tidy steps do not apply.

**Jobs:** submitted 2026-12-02 12:50 PT from the repository root through
`$TASKLOOP_SUBMIT`. Stage `/p/lustre5/stewartj/beatnik/sp/stage/`; args
`sp/stage/profile.args` (cap 262144); restart
`/p/lustre5/stewartj/beatnik/rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`.
All paths below are under `/p/lustre5/stewartj/beatnik/`.

| job ID | tag | np | job copy | nodes | queue | `-t` | output | job log | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f3octhmVKNsh` | `strong_np01` | 1 | `sp/stage/jobs/sp_run.n1.pdebug-34m.flux` | 1 | pdebug | 34m | `sp/runs/strong_np01/strong_np01.launch.log` | `sp/logs/sp_run.f3octhmVKNsh.log` | pending: read by T5 |
| `f3octk77hg9M` | `strong_np04` | 4 | `sp/stage/jobs/sp_run.n1.pdebug-22m.flux` | 1 | pdebug | 22m | `sp/runs/strong_np04/strong_np04.launch.log` | `sp/logs/sp_run.f3octk77hg9M.log` | pending: read by T5 |
| `f3octkNNnHPD` | `strong_np16` | 16 | `sp/stage/jobs/sp_run.n4.pdebug-22m.flux` | 4 | pdebug | 22m | `sp/runs/strong_np16/strong_np16.launch.log` | `sp/logs/sp_run.f3octkNNnHPD.log` | pending: read by T5 |
| `f3octnZN4mQK` | `strong_np32` | 32 | `sp/stage/jobs/sp_run.n8.pbatch-22m.flux` | 8 | pbatch | 22m | `sp/runs/strong_np32/strong_np32.launch.log` | `sp/logs/sp_run.f3octnZN4mQK.log` | pending: read by T5 |
| `f3octnsQk2Mm` | `strong_np64` | 64 | `sp/stage/jobs/sp_run.n16.pbatch-22m.flux` | 16 | pbatch | 22m | `sp/runs/strong_np64/strong_np64.launch.log` | `sp/logs/sp_run.f3octnsQk2Mm.log` | pending: read by T5 |

Acceptance, `flux jobs --no-header -o "{id.f58} {name} {status} {nnodes} {queue} {duration}"`:

```
f3octhmVKNsh sp_run SCHED 1 pdebug 2040.0
f3octk77hg9M sp_run SCHED 1 pdebug 1320.0
f3octkNNnHPD sp_run SCHED 4 pdebug 1320.0
f3octnZN4mQK sp_run SCHED 8 pbatch 1320.0
f3octnsQk2Mm sp_run SCHED 16 pbatch 1320.0
```

Each matches its row: nodes, queue, and limit (34 min = 2040 s, 22 min =
1320 s). All five submissions returned rc 0 on the first try.

**Pre-submit checks** (all passed):

1. Staged binaries against `COMMIT` and the profiling prefix
   (`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj/bin/`):
   ```
   4d453207ced8a24c9e00e634c125c26d  /p/lustre5/stewartj/beatnik/sp/stage/bin/profile_bubble
   8ac33962d618953a08640d19c9c35e85  /p/lustre5/stewartj/beatnik/sp/stage/bin/adaptive_mesh_bubble
   4d453207ced8a24c9e00e634c125c26d  <prefix>/bin/profile_bubble
   8ac33962d618953a08640d19c9c35e85  <prefix>/bin/adaptive_mesh_bubble
   ```
   Both pairs equal the md5s `sp/stage/COMMIT` records.
2. Restart md5, run in `rb/restart/` (`grep` of the file's line in `MD5SUMS`
   piped to `md5sum -c -`):
   ```
   split4/checkpoint_t00003p000000_step0002001.h5: OK
   ```
3. `cmp sp/stage/profile.args scripts/tuolumne/steve_profiling/profile.args`:
   no output, rc 0.
4. `flux jobs` (active jobs): empty, so no profiling-env install was pending
   or running. `flux jobs -a` showed only the completed and failed T2/T3
   `sp_run` jobs and earlier `sl_*`/`rb_*` jobs.

**Job copies.** Each was `cp`'d from the committed `scripts/tuolumne/sp_run.flux`
and its directive lines edited. `diff scripts/tuolumne/sp_run.flux <copy>`
showed only:

```
n1.pdebug-34m:  5c5 -t 15m -> -t 34m
n1.pdebug-22m:  5c5 -t 15m -> -t 22m
n4.pdebug-22m:  3c3 --nodes=1 -> --nodes=4;  5c5 -t 22m
n8.pbatch-22m:  3c3 --nodes=1 -> --nodes=8;  5c5 -t 22m;  7c7 -q pdebug -> -q pbatch
n16.pbatch-22m: 3c3 --nodes=1 -> --nodes=16; 5c5 -t 22m;  7c7 -q pdebug -> -q pbatch
```

`bash -n` passed on all five. `sp/runs/` did not exist before submission.
T2's `sp_run.n1.pdebug-15m.flux` is left in place.

**Decisions** (made before this session; recorded as instructed):

- The walltime rule includes `sp_run.flux`'s 600 s launch reserve:
  `-t = ceil((1.5 × (setup + 200 × s/step) + 600 s) / 60)` min, at least 15.
  The script launches with `flux run -t (timeleft − 600 s)` and counts a
  launch wall within 60 s of that as a cap kill (`sp_run.flux:155-163`).
  Without the 600 s the design's original rule left np 4 about 250 s of
  launch time against a 448 s run. The user's ruling; the design doc carries
  it.
- The five jobs and their limits are the table above; each copy differs from
  `sp_run.flux` only in `--nodes`, `-q`, `-t`.
- No rebuild, no restage, no code change. `sp_run.flux` stays as committed;
  anchoring its `done` grep (`## T2 review`, finding 3) is out of scope, and
  T4's parser rejects a fake `done` line.

**Implementation note.** The guard rejected `sed -i` on the lustre copies (it
read the sed expression as a path), so the directive lines were changed with
the editor tool on `cp`'d copies; the `diff` above is the check.

**Wait estimate: about 880 min.** At submission pbatch had 1000+ pending jobs
(the listing cap) and 391 running; the 13 running pbatch jobs of 8 or more
nodes had waited 51,311 s (about 855 min) on average from submit to start.
pdebug had 15 pending, and the T2/T3 pdebug jobs today started within 1 s.
Run time from T3: about 16 min for np 1, about 8 min for np 4, less above.
The latest finish is the pbatch pair: about 855 min queue + 22 min limit,
rounded up to 880 min. A 22-minute job may backfill much sooner; the
estimate is an upper-end figure from the mean.

**Affects:** T5 reads these five runs (`sp/runs/strong_np*/`, the job logs
above). R8 is live: the pbatch pair may queue for many hours, so T5 may
start long after the pdebug trio finishes. Nothing else found.

## T5j review

**Verdict:** Passed
**Reviewed:** `9c3f04c^..98b5306` (both commits touch only `tasks/`; T5j
changes no code). The binary under test is T2's stage, built from beatnik
`fe26605`; the commits since then outside `tasks/` are `4672128`
(`profile.args`, which `cmp`-equals `sp/stage/profile.args`) and `fc2c5a9`
(T4's analysis scripts, which no job reads).
**Evidence:** submit task, verified without a verification job (review-task
§4):

- Scheduler: `flux jobs -a` knows all five IDs, each `SCHED` with the nodes,
  queue and limit of the `## T5j` table: `f3octhmVKNsh` 1 pdebug 2040 s,
  `f3octk77hg9M` 1 pdebug 1320 s, `f3octkNNnHPD` 4 pdebug 1320 s,
  `f3octnZN4mQK` 8 pbatch 1320 s, `f3octnsQk2Mm` 16 pbatch 1320 s, submitted
  12:50:36–12:50:48. Each job's jobspec carries `sp/stage/profile.args`, its
  np (1, 4, 16, 32, 64), `sp/runs/strong_np<NN>`, tag `strong_np<NN>` and the
  `split4` restart path, with cwd the repository root.
- Stage: `sp/stage/COMMIT` names dev HEAD and the profiling clone at
  `fe26605`, canopy `9cb0682`, tessera `308885b`, cabana `a62b012`, prefix
  `beatnik-develop-4425v4b…`, and md5s `4d453207…` (`profile_bubble`) and
  `8ac33962…` (`adaptive_mesh_bubble`), which the staged binaries still match.
  `sp/runs/` does not exist yet, so no job has started and the
  populated-output refusal cannot trip.
- Job copies: `diff` against `scripts/tuolumne/sp_run.flux` shows only the
  `--nodes`, `-t` and `-q` directives, matching the queue rule (pdebug only
  for np ≤ 16 at ≤ 45 min); `bash -n` passes on all five. The script reads
  the binary and `COMMIT` from the args file's directory
  (`sp_run.flux:117-123`) and echoes `COMMIT` (`:134-135`).
- Build: none in this task; T2's build is the one under test.

No findings. No prompt file `tasks/steve-profiling_T5j.md` remains.

**Affects:** none. T5 reads the five runs once they finish (R8).

## T5

**Commits:** the one commit carrying this section and T5's **DONE** in
`tasks/steve-profiling.md`. No code changed and nothing was compiled; the
binary under test is T2's staged `bin/profile_bubble` (md5
`4d453207ced8a24c9e00e634c125c26d`, profiling clone `fe26605`). **Removes:**
is empty, so the clean-rebuild and clang-tidy steps do not apply.
`reports/steve_profiling/` (figures, `check_profile.txt`, `README.md`,
`audit/audit_runs.py`) is untracked and not committed.

**Jobs:** all seven runs. Paths under `/p/lustre5/stewartj/beatnik/`; job
copies in `sp/stage/jobs/`, job logs `sp/logs/sp_run.<id>.log`, all kept.

| job ID | tag | job copy | launch log | status |
| --- | --- | --- | --- | --- |
| `f3octhmVKNsh` | `strong_np01` | `sp_run.n1.pdebug-34m.flux` | `sp/runs/strong_np01/strong_np01.launch.log` | COMPLETED rc 0, `end=done`, 200/200 |
| `f3octk77hg9M` | `strong_np04` | `sp_run.n1.pdebug-22m.flux` | `sp/runs/strong_np04/strong_np04.launch.log` | COMPLETED rc 0, `end=done`, 200/200 |
| `f3octkNNnHPD` | `strong_np16` | `sp_run.n4.pdebug-22m.flux` | `sp/runs/strong_np16/strong_np16.launch.log` | COMPLETED rc 0, `end=done`, 200/200 |
| `f3octnZN4mQK` | `strong_np32` | `sp_run.n8.pbatch-22m.flux` | `sp/runs/strong_np32/strong_np32.launch.log` | FAILED, `rc=142 end=cap`; no sample (no `begin` record); walltime timeout at 464.1 s of launch |
| `f3octnsQk2Mm` | `strong_np64` | `sp_run.n16.pbatch-22m.flux` | `sp/runs/strong_np64/strong_np64.launch.log` | FAILED, `rc=142 end=cap`; last sample 158 (step 2159); walltime timeout at 696.6 s of launch |
| `f3ozRorDGgUo` | `strong_np32_r2` | `sp_run.n8.pbatch-45m.flux` | `sp/runs/strong_np32_r2/strong_np32_r2.launch.log` | COMPLETED rc 0, `end=done`, 200/200 |
| `f3ozTXmzX23h` | `strong_np64_r2` | `sp_run.n16.pbatch-45m.flux` | `sp/runs/strong_np64_r2/strong_np64_r2.launch.log` | COMPLETED rc 0, `end=done`, 200/200 |

**T5j's five runs: state and provenance.** `flux jobs -a` (2026-12-04):
`f3octhmVKNsh` COMPLETED 0, `f3octk77hg9M` COMPLETED 0, `f3octkNNnHPD`
COMPLETED 0, `f3octnZN4mQK` FAILED 1, `f3octnsQk2Mm` FAILED 1. Every job log
echoes `exe md5 = 4d453207ced8a24c9e00e634c125c26d`, `COMMIT` with the
profiling clone at `fe26605`, and restart md5 `ed1d7438…`. Summary lines:

```
[sp_run] strong_np01 rc=0 wall=904.1 end=done
[sp_run] strong_np04 rc=0 wall=455.4 end=done
[sp_run] strong_np16 rc=0 wall=318.0 end=done
[sp_run] strong_np32 rc=142 wall=489.6 end=cap   (job.exception type=timeout at 464.1 s)
[sp_run] strong_np64 rc=142 wall=698.0 end=cap   (job.exception type=timeout at 696.6 s)
```

**Per-run audit (Do 1).** From each launch log, by
`reports/steve_profiling/audit/audit_runs.py` (untracked, login node). C =
262144 in every run. Setup = launch-log start to the first `begin` record.

| run | rc / end | samples | setup | steady median s/step (`step_wall_max_s`) | peak rss kB/rank | max `op_cache_size_max` | Σ width / Σ overflow clears | `fb_count_cap` | `fb_range_guard` | `M2L op count exceeded` | mpibind |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `strong_np01` | 0 / done | 200/200 | 38.1 s | 4.306 | 3,480,844 | 58,302 | 0 / 0 | 0 every step | 85,858–94,638 | 0 | one task, `gpus 0,1,2,3` |
| `strong_np04` | 0 / done | 200/200 | 17.1 s | 2.139 | 2,193,560 | 50,153 | 0 / 0 | 0 every step | 85,858–94,638 | 0 | GPUs 0–3, distinct |
| `strong_np16` | 0 / done | 200/200 | 14.1 s | 1.445 | 1,905,216 | 49,082 | 0 / 0 | 0 every step | 85,858–94,638 | 0 | 4 nodes × GPUs 0–3, distinct |
| `strong_np32` | 142 / cap | 0 (none) | — (first program output at 458.3 s) | — | — | — | — | — | — | 0 | 8 nodes × GPUs 0–3, distinct |
| `strong_np64` | 142 / cap | 158/200, last sample 158 at step 2159 | 466.0 s | 1.439 (157 steady) | 1,759,496 (`rss.log` sample) | 57,736 | 0 / 0 | 0 every step | 85,858–94,638 | 0 | 16 nodes × GPUs 0–3, distinct |

`demand_saturated` was 0 and `fb_dropped` 0 on every `end` line. np 1's
peak rss is `/usr/bin/time`'s; np 64's is `rss.log`'s last poll, since a cap
kill prints no `rss_kb`. np 4's profiled steady 2.139 s/step against `lf4`'s
4.137 (production binary, cap fallback) is a 48 % reduction.

**Decisions** (made before this session; recorded as instructed):

- np 32 and np 64 are resubmitted inside T5 as a walltime-sizing fix, not a
  code fix. The 22m limit assumed T3's single-node setup of 17 s. Measured
  from launch start to the first `begin` record, setup was 38 s at np 1, 17 s
  at np 4, 14 s at np 16 and 466 s at np 64. np 32 took 458 s just to reach
  its first program output line, and its job script spent 254 s before the
  launch (job start 02:12:39, launch-log start 02:16:53). np 64 ran 158
  samples at a median 1.439 s/step, with `fb_count_cap=0` and
  `overflow_clears_max=0` on every `end` line. Walltime rule as the design now
  states it: np 32 and np 64 at `-t 45m` in pbatch.
- Rerun shape: job copies `sp/stage/jobs/sp_run.n8.pbatch-45m.flux` (np 32)
  and `sp_run.n16.pbatch-45m.flux` (np 64), tags `strong_np32_r2` and
  `strong_np64_r2`, args `sp/stage/profile.args`, the same `split4` restart.
  `sp/runs/strong_np{32,64}/` are left untouched as evidence.
- Figures come from `strong_np01`, `strong_np04`, `strong_np16`,
  `strong_np32_r2` and `strong_np64_r2`; no capped directory goes to
  `parse_profile.py`.

**Pre-submit checks** (2026-12-04 12:11 PT, all passed):

1. ```
   4d453207ced8a24c9e00e634c125c26d  /p/lustre5/stewartj/beatnik/sp/stage/bin/profile_bubble
   8ac33962d618953a08640d19c9c35e85  /p/lustre5/stewartj/beatnik/sp/stage/bin/adaptive_mesh_bubble
   4d453207ced8a24c9e00e634c125c26d  <prefix>/bin/profile_bubble
   8ac33962d618953a08640d19c9c35e85  <prefix>/bin/adaptive_mesh_bubble
   ```
   equal to `COMMIT`'s (prefix `beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj`).
2. `split4/checkpoint_t00003p000000_step0002001.h5: OK`
3. `cmp sp/stage/profile.args scripts/tuolumne/steve_profiling/profile.args`:
   no output, rc 0.
4. `flux jobs`: header only, no active job, so no profiling-env install
   pending.

`sp/runs/strong_np{32,64}_r2/` did not exist.

**Job copies.** `cp`'d from `scripts/tuolumne/sp_run.flux` (last changed in
`82a26f3`), directive lines edited with the editor tool. `diff` showed only
`3c3 --nodes=1 -> --nodes=8` (resp. `16`), `5c5 -t 15m -> -t 45m`,
`7c7 -q pdebug -> -q pbatch`; `bash -n` rc 0 on both.

**Submissions.**

- np 32: `f3ozRorDGgUo`, submit rc 0; `flux jobs`:
  `f3ozRorDGgUo SCHED 8 pbatch 2700.0`.
- np 64: the wrapper returned exit 3, not submitted:
  `NEEDS APPROVAL (script sha256 1ea3a2d4139e): 12.00 node-hours exceeds max_node_hours_per_job 8; 12.00 node-hours would bring the run to 31.20, over budget_node_hours 30.`
  Put to the user as a job-approval question; the run is not shrunk.
  **User's ruling (2026-12-04):** approved, submit the same file unchanged,
  once. Resubmitted unchanged: `f3ozTXmzX23h`, submit rc 0; `flux jobs`:
  `f3ozTXmzX23h SCHED 16 pbatch 2700.0`.

**Wait estimate: about 2,300 min.** `flux jobs -A` gave no other users'
pbatch timing, so the estimate uses this design's own 8- and 16-node pbatch
jobs: T5j's `f3octnZN4mQK` waited 12:50:47 Dec 2 → 02:12:39 Dec 4 (2,242 min)
and `f3octnsQk2Mm` 12:50:48 → 02:23:52 (2,253 min), so about 37.5 h, not the
13.5 h R8 quotes. 2,253 min queue + 45 min limit, rounded up. Actual waits:
np 32 2 h 42 min (12:12:21 → 14:54:04), np 64 7 h 56 min (12:16:08 →
20:12:19), both 2026-12-04.

**The reruns, audited** (scheduler: both COMPLETED, rc 0):

```
[sp_run] strong_np32_r2 rc=0 wall=290.6 end=done
[sp_run] strong_np64_r2 rc=0 wall=298.9 end=done
```

Each launch log holds `### BEATNIK_PROFILE done np=32 N=483074 steps=200`
(resp. `np=64`), a real record; both job logs echo exe md5 `4d453207…`,
`COMMIT` with the profiling clone at `fe26605`, and restart md5 `ed1d7438…`.
The np 64 job log carries 40 of 64 `rss_kb` lines and no copy of the `done`
line (output interleaving in the job log); the launch log, which `end=done`
keys on, has both.

| run | samples | setup | steady median s/step | peak rss kB/rank | max `op_cache_size_max` | Σ width / Σ overflow clears | `fb_count_cap` | `fb_range_guard` | `M2L op count exceeded` | mpibind |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `strong_np32_r2` | 200/200 | 13.3 s | 1.355 | 1,981,224 | 56,248 | 0 / 0 | 0 every step | 85,858–94,638 | 0 | 8 nodes × GPUs 0–3, distinct |
| `strong_np64_r2` | 200/200 | 12.9 s | 1.385 | 1,889,040 | 57,933 | 0 / 0 | 0 every step | 85,858–94,638 | 0 | 16 nodes × GPUs 0–3, distinct |

`demand_saturated` 0 and `fb_dropped` 0 throughout. No rc 139: R6 did not
present on any multi-node run.

**Exit criterion.**

- All seven runs are in the **Jobs:** table above; the two without
  `end=done` are named with their last sample and stop reason.
- `reports/steve_profiling/{default,extended,ilist_split,beatnik}/` each hold
  `fmm_strong_{first,steady}.{pdf,png,csv}`, every CSV with bars at np 1, 4,
  16, 32 and 64, np 32 and np 64 from the `_r2` runs; `check_profile.txt` and
  `README.md` are there.
- In all five complete runs: no `M2L op count exceeded` line and
  `fb_count_cap = 0` on every `end` line. No figure includes fallback.

**Pipeline**, from the repository root, all rc 0:

```
/usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/parse_profile.py --ranks \
    --out-dir /p/lustre5/stewartj/beatnik/sp/results \
    /p/lustre5/stewartj/beatnik/sp/runs/strong_np01 /p/lustre5/stewartj/beatnik/sp/runs/strong_np04 \
    /p/lustre5/stewartj/beatnik/sp/runs/strong_np16 /p/lustre5/stewartj/beatnik/sp/runs/strong_np32_r2 \
    /p/lustre5/stewartj/beatnik/sp/runs/strong_np64_r2
bash scripts/tuolumne/steve_profiling/make_figures.sh /p/lustre5/stewartj/beatnik/sp/results reports/steve_profiling
/usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/check_profile.py \
    /p/lustre5/stewartj/beatnik/sp/results reports/steve_profiling > reports/steve_profiling/check_profile.txt
```

`parse_profile.py` reported 200/200 samples and 12,400 timer rows for each of
the five, `m2l_op_count_cap=262144`; no `--allow-partial`.

**s/step** (steady median of `drv_step_wall`, = `step_wall_max_s`):
np 1 4.306, np 4 2.139, np 16 1.445, np 32 1.355, np 64 1.385 (speed-up
over np 1: 2.01, 2.98, 3.18, 3.11). **np 4's profiled 2.139 s/step against
`lf4`'s 4.137** (production binary with the cap fallback): 48 % lower, and
within 1 % of T3's 3-step 2.157. R4 did not present.

**Findings** (detail and tables in `reports/steve_profiling/README.md`):

- **Strong scaling stops at np 32.** np 64 (1.385 s) is no faster than np 32
  (1.355 s).
- **The limiter is near-field load imbalance.** Steady `ff_rev_distribute`
  (0.33 → 0.58 s/step from np 4 to np 64) tracks the gap between the slowest
  rank's `ff_solve` and the mean (np 64: 0.749 − 0.333 s). The slowest rank's
  `p2p_total` stays at 0.73, 0.70, 0.69, 0.52 s at np 4–64 while the mean
  falls 0.41 → 0.12 s; owned vertices are balanced (np 64: 6,881–8,270). This
  confirms at np 16–64 T4's np 4 finding.
- **S4 is negligible in steady state** (≤ 0.05 ms per evaluation at every
  np); S3 scales 25× from np 1 to np 64 (183 → 7.3 ms). In `first`, S4 is
  138 ms at np 1 and still 72 ms at np 64, the largest part of the cold
  interaction-list build from np 16.
- **Steady communication is flat** at about 42 ms per evaluation from np 16
  to np 64 (sum of the six comm bars of `extended`), so it does not grow with
  np but stops shrinking; at np 64 it is about 38 % of the mean solve. The
  M2L shared-locals Allreduce is the only one that grows (11.0 → 16.9 ms).
  `first` comm grows steeply with nodes: P2P ghost comm 6.6 → 157 ms, L2L comm
  15 → 120 ms from np 16 to np 64 (R5, in the cold evaluation only).
- **Beatnik outside the far-field evaluation** is 1.2–1.6 % of the step at
  every np. Outside `ff_solve` but inside `ff_evaluate_total`, maintain and
  reverse distribute take 53 % (np 1) to 76 % (np 64) of the step. Maintain
  at np 1 is mostly `comm_plan_build` (1.45 of 1.96 s); at np 64 maintain
  rises again (0.273 → 0.412 s) with `repartition` (0.080 → 0.257 s).
- **Phase sets.** `extended`'s `other` is −0.2 … +1.4 %, so it is the set to
  read; `default` leaves up to 15.7 % unplotted (np 64 `first`). The
  `beatnik` set's `other` is ≤ 0.9 % except np 32 `steady`, 5.5 %
  (24.4 ms per evaluation), which no `ff_*` timer accounts for.
- **The cap never bound in 1,000 steps.** The cache grew from T3's 57,684
  keys to 58,302 at most (≤ 22 % of `C`): R2 did not present.
- **The multi-node setup wall was the allocation, not the node count.** The
  reruns set up in 13.3 s (np 32) and 12.9 s (np 64), against 466 s for the
  capped np 64 and > 458 s for the capped np 32, which ran in one window
  (2026-12-04 02:12–02:36). Each rerun's job wall was under 300 s, so 45m
  is conservative for a normal allocation; it was the right size for the
  slow one.

**Decisions in this session.**

- The per-run audit ran through an untracked helper,
  `reports/steve_profiling/audit/audit_runs.py` (login node, `python3 -I`),
  rather than hand greps; it is not part of the design's tooling.
- Peak RSS is the larger of the `/usr/bin/time` `rss_kb` lines and the
  `rss.log` polls; for the capped np 64 only `rss.log` exists.
- The job-copy `diff`s and pre-submit checks are above; the copies were edited
  with the editor tool, as T5j's were.

**Affects:** none; T5 is the last task. One fact for a reader of Approach,
"Cost estimates and queues": its ≈ 460 s multi-node setup was measured on
the capped runs' allocation only. The reruns on 8 and 16 nodes set up in
13 s, so the 45m rule is generous rather than tight.

## T5 review

**Verdict:** Passed
**Reviewed:** `3b20aaf^..3b20aaf` (touches only `tasks/`; T5 changes no
code). The binary under test is T2's stage (`profile_bubble` md5
`4d453207…`, profiling clone `fe26605`). The deliverables are the untracked
`reports/steve_profiling/` and the lustre runs and `sp/results/`.
**Evidence:** implementing session's jobs, output read (all four checks
passed, so no verification job). Scheduler (`flux jobs -a`):

| job | tag | state / rc | queue wait | run time |
| --- | --- | --- | --- | --- |
| `f3octhmVKNsh` | `strong_np01` | COMPLETED 0 | 8.4 min | 15.5 min |
| `f3octk77hg9M` | `strong_np04` | COMPLETED 0 | 8.3 min | 8.3 min |
| `f3octkNNnHPD` | `strong_np16` | COMPLETED 0 | 8.3 min | 5.8 min |
| `f3octnZN4mQK` | `strong_np32` | FAILED 1 (cap) | 37.4 h | 12.9 min |
| `f3octnsQk2Mm` | `strong_np64` | FAILED 1 (cap) | 37.6 h | 12.0 min |
| `f3ozRorDGgUo` | `strong_np32_r2` | COMPLETED 0 | 2.7 h | 5.3 min |
| `f3ozTXmzX23h` | `strong_np64_r2` | COMPLETED 0 | 7.9 h | 5.4 min |

- Provenance: every job log of the five complete runs echoes exe md5
  `4d453207ced8a24c9e00e634c125c26d`, the staged binary T2 built and T5j's
  review verified; no code commit since bears on it.
- Completion: each of the five launch logs holds one
  `### BEATNIK_PROFILE done np=<n> N=483074 steps=200` record, 200 `begin`
  and 200 `end` records, and its job log `[sp_run] <tag> rc=0 … end=done`.
- Both directions: in all five, 0 `M2L op count exceeded` lines, every `end`
  line has `fb_count_cap=0` and `overflow_clears_max=0`, and the config line
  carries `m2l_op_count_cap=262144`. The failure direction is T2's `smoke`
  (cap 32768, warning present, `fb_count_cap` ≈ 1.83e6), already reviewed;
  the two capped runs show the walltime-cap path ending `end=cap` as
  designed.
- Agreement: recomputed from `sp/results/profile_steps.csv` (200 samples at
  each of np 1, 4, 16, 32, 64; np 32/64 from the `_r2` logs), the steady
  median `step_wall_max_s` is 4.306, 2.139, 1.445, 1.355, 1.385 and the peak
  `op_cache_size_max` 58,302, 50,153, 49,082, 56,248, 57,933, as the **Met.**
  paragraph and README state. All 24 figure files exist under
  `reports/steve_profiling/{default,extended,ilist_split,beatnik}/`, every CSV
  with np 1, 4, 16, 32, 64; `check_profile.txt` and `README.md` exist, and
  the README covers every item **Fill in** lists. np 16's mpibind lines bind
  each of GPUs 0–3 exactly four times (one per node).

No findings against T5. No prompt file `tasks/steve-profiling_T5.md` remains.

1. [follow-up] `tasks/steve-profiling.md` Approach, "Cost estimates and
   queues" (`:254-261`) presents the ≈ 460 s multi-node setup as a property
   of 8 and 16 nodes; T5's reruns set up in 13 s, so it was one allocation's
   behaviour (log `## T5`, **Affects**). A wording fix for the sweep, not a
   T5 defect.

**Affects:** none.

## Sweep

**Verdict:** Passed
**Reviewed:** `8f146f9^..0016a9e`, the whole feature. Code and config commits:
`8f146f9` (T1), `82a26f3` (T2), `4672128` (T3), `fc2c5a9` (T4); the rest
touch only `tasks/`, except `6b9cb06`, which adds `paper/canopy-viability.html`
and belongs to no task of this design (not reviewed here).
**Evidence:** implementing session's jobs, output read, as `## T5 review`
recorded them: the five complete 200-step runs `strong_np01`, `strong_np04`,
`strong_np16` (`f3octhmVKNsh`, `f3octk77hg9M`, `f3octkNNnHPD`) and
`strong_np32_r2`, `strong_np64_r2` (`f3ozRorDGgUo`, `f3ozTXmzX23h`), all
COMPLETED rc 0, `end=done`, 200/200 samples; queue waits 8.3 min to 7.9 h, run
times 5.3–15.5 min. Provenance: each job echoes exe md5 `4d453207…`, which the
staged `sp/stage/bin/profile_bubble` still has; `git diff fe26605..HEAD -- src
examples tests CMakeLists.txt cmake` is empty, so the binary under test is the
last task's code. Both directions: in all five, 0 `M2L op count exceeded`
lines and `fb_count_cap=0` on every `end` line; the failure direction is T2's
`smoke` (cap 32768: 24 warnings, `fb_count_cap` ≈ 1.83e6) and its
`bad_br`/`bad_cap`/repeat refusals. The feature's only ctest is the `unit`
test `Beatnik_Example_02_profile_bubble_help` (`PASS_REGULAR_EXPRESSION
"Usage: profile_bubble"`); spack mode has no build tree, and T2's `help` job
ran the same `--help` on the same binary (rc 0, `Usage: profile_bubble`). The
regression gate needs no re-run: the feature's `src/` change is comments only,
and `InputFile.hpp` is included by no file under `src/` or `tests/`.

Checks:

- Mechanical pass over the whole range: one B2 candidate (the `unit` `--help`
  test, registered like `refine_checkpoint`'s) and six M3 candidates
  (`std::vector` host buffers in `profile_bubble.cpp`), all dismissed as in
  `## T1 review`.
- Cross-task staleness: everything added is used — `profile_bubble` by
  `sp_run.flux`, `sp_run.flux` by every job, `profile.args` by T5j and T5, the
  seven analysis files by T4 and T5's pipeline. Every **Removes:** is
  `nothing`; no rename is recorded, so there are no old names. No prompt file
  `tasks/steve-profiling_*.md` remains.
- Consistency: SPDX on every new script and source file (`grep -L` prints
  nothing); the JSONs and `spack-profiling.yaml` carry none, as `## T2` and
  `## T4` record. Python runs as `/usr/tce/bin/python3 -I` throughout; every
  job copy differs from `sp_run.flux` only in `--nodes`, `-q`, `-t`, within
  the queue rule.
- No stale "no CLI option" claim about the count cap remains in `src/`,
  `InputFile.hpp` or `README.md`.

Doc corrections applied (cosmetic, describing the code as it is): status
COMPLETE; "Current state" rewritten to the end state; each Known risk now ends
with its outcome and the task that closed or saw it; "Cost estimates and
queues" states the ≈ 460 s multi-node setup as one allocation's behaviour
(`## T5 review`, finding 1); R8's stale 13.5 h wait figure removed.

1. [follow-up] `scripts/tuolumne/sp_run.flux:207` — the unanchored
   `grep -q '### BEATNIK_PROFILE done'` also matches `--help`'s grammar line
   (`## T2 review`, finding 3). Harmless for this design's runs, whose parser
   rejects a fake `done`; anchor it (`done np=[0-9]`) if the script is reused.
2. [follow-up] `scripts/tuolumne/steve_profiling/check_profile.py:131-132` —
   a missing steady series prints 0 instead of failing (`## T4 review`,
   finding 1).
3. [follow-up] `systems/tuolumne/claude.md:67-69` — "The two differ" and
   "dev-only" read ambiguously now that §1 lists three envs and the profiling
   env also builds canopy `+profiling` (`## T2 review`, finding 2).

**Affects:** none.
