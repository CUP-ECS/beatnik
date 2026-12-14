# FMM phase profiling under the optimized Canopy — progress log

Session record for steve-profiling2. Companion to `steve-profiling2.md`, which
holds the design, the task sequence and the risks; this file holds what
actually happened, in order.

**Read this when** you need the reasoning behind a decision the design states
flatly, the measured numbers behind a claim, or the history of a file you are
about to change. The design says *what is true now*; the log says *how it got
that way and what was tried on the route*.

**Append to it** at the end of any task that makes a decision, changes a
signature, measures something, or finds a bug. Add a new `## <task ID>` section
at the bottom, named for the task it records, so `steve-profiling2.md` can cite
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

## Env setup

**Commits:** none (no tree change).

Before T1, the profiling env `~/spack_envs/tuolumne_beatnik_profiling` was
moved onto the optimized Canopy:

- `flux jobs` showed no active job (only completed `canopy-*` jobs).
- The `canopy` clone fetched `origin/develop` and was checked out as branch
  `develop` at `d6df8a2` (it was `profiling-canopy` at `9cb0682`).
- `tessera` (`308885b`) and `cabana` (`a62b012`, detached, the same 3 local
  build artifacts as before) were left as they were. They equal the dev env's
  commits.
- `beatnik` was left at `fe26605`.
- `spack.yaml` is unchanged.

Install, with the HIPCC flags cleared:
`spack -e … concretize -f && spack -e … install`. Log:
`/p/lustre5/stewartj/beatnik/sp2/logs/install_profiling_env.canopy-d6df8a2.log`.

Outcome: rc 0. Canopy rebuilt in about 15 min, Tessera in 26 s, Beatnik in
16m46s. Cabana, Kokkos and Trilinos were already installed. Both develop specs
kept their hashes and were reinstalled **in place** over steve-profiling's
prefixes:

- `canopy@develop+profiling profiling_level=2` at
  `/usr/WS2/stewartj/spack/opt/spack/linux-zen4/canopy-develop-tmlhwf3afbkdxmzoykcb6prireiju6zy`;
- `beatnik@develop … profiling_level=2` at
  `/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj`.

The new `bin/profile_bubble` md5 is `0a75721854b81c664c838ff493382756`,
against the baseline's `4d453207…`, which stays staged in
`sp/stage/bin/`. The build log has 86 `warning:` lines. None is in a
`Beatnik_*`, `profile_bubble` or `InputFile` file outside Kokkos'
`Kokkos_HIP_KernelLaunch.hpp` occupancy warnings. So Beatnik `fe26605`
compiles against Canopy `d6df8a2` with no source change.

This binary has none of T1's options. It is not staged and no job uses it.

**Affects:** T1 — R1 is unlikely, since `fe26605` already builds against
`d6df8a2`. T2 — only the Beatnik clone moves, so the reinstall rebuilds
Beatnik alone, into the same prefix `beatnik-develop-4425v4b…`.

## T1

**Commits:** `d23dd63` (code, README, `sp_run.flux`), and the commit that
adds this section and marks T1 DONE. No job ran; no binary was executed.

What landed:

- `src/Beatnik_Types.hpp`: `FmmMaintainPolicy { ExactTopology,
  AdmissibleTopology }` and `FmmEmptyLeafPairs { All, NearOccupied }` after
  `FarFieldBasis`, each documented as mirroring `Canopy::MaintainPolicy` /
  `Canopy::EmptyLeafPairs` in comments only.
- `src/Beatnik_Params.hpp`: `FmmParams::maintain_policy`
  (`ExactTopology`), `complete_octants` (`false`), `empty_leaf_pairs`
  (`All`) after `quantize_root_half_width`, each naming its `FmmConfig`
  member, its default (Canopy's) and the `complete_octants` requirement.
- `src/Beatnik_FarFieldInterface.hpp` `buildConfig`: two exhaustive
  `switch`es, no `default:`, in `autoMaintain`'s style, plus a plain copy of
  `complete_octants`.
- `examples/02_adaptive_mesh_bubble/InputFile.hpp`: the three options after
  `--br-fmm-m2l-op-count-cap`, their `printSchema` lines, and the rewritten
  comment naming the knobs that still have no option (including Canopy's
  `max_leaf_occupancy_factor` and `rebalance_imbalance_tolerance`).
- `profile_bubble.cpp`: `maintain_policy=<exact|admissible>
  complete_octants=<0|1> empty_leaf_pairs=<all|near_occupied>` after
  `m2l_op_count_cap` in the `config` `printf`, the grammar comment and the
  `--help` grammar. The enum names are printed by inline ternaries in the
  `printf` arguments, so no helper was added.
- `README.md`: the `config` grammar line, the FMM-tunables sentence and three
  option rows, the "FMM-only members" sentence (it said only
  `m2l_op_count_cap` had an option) and three `FmmParams` rows before
  `quantize_root_half_width`.
- `scripts/tuolumne/sp_run.flux:207`:
  `grep -qE '^[0-9.]+ ### BEATNIK_PROFILE done np=[0-9]'`.

Decisions (made before the session, recorded as given):

- Option spellings are Canopy `maintain_replay`'s with the `br-fmm-` prefix:
  `exact|admissible`, `0|1`, `all|near-occupied`. The `config` record spells
  `empty_leaf_pairs` `all|near_occupied`, with an underscore.
- `--br-fmm-complete-octants` takes exactly `0` or `1`, through
  `parseEnumValue<bool>` with `{"0", false}, {"1", true}`; anything else
  throws naming the option. Canopy's `atoi != 0` is not copied.
- Beatnik does not re-check `AdmissibleTopology`/`NearOccupied` without
  `complete_octants`; Canopy's `Solver` constructor does.
- `max_leaf_occupancy_factor` and `rebalance_imbalance_tolerance` get no
  field and no option; the `InputFile.hpp` comment and README sentence list
  them among the knobs without one.

Session decisions:

- Design doc Conventions row corrected: `parseEnumValue` throws
  `std::runtime_error`, not `std::invalid_argument` (`InputFile.hpp:133`).
  T2's `bad_policy` check still holds, since `profile_bubble` catches
  `std::exception`.
- The README "FMM-only members" sentence (`:490` before the change) was not
  cited by the task but stated that only `m2l_op_count_cap` had an option;
  rewritten in the same commit as README-sync.
- `adaptive_mesh_bubble.cpp` was `touch`ed before the install (header-only
  caveat); all three example drivers recompiled.

Build. Mode confirmed `spack (from profile.local.sh)`. HIPCC flags cleared;
`concretize -f` then `install`, both into
`/p/lustre5/stewartj/beatnik/sp2/logs/install_dev_env.T1.log`: rc 0. Cabana,
Tessera and Canopy (`canopy-develop-hdvkqdz…`) reinstalled in 17–40 s each;
Beatnik built in 16m50s into
`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-ckhvawfcsuwhhgyltu2jhd3w7qh5zqfg`.
No R1 failure: no Canopy call site needed a change.
New dev `bin/profile_bubble` md5: `61465d3f2a9dc3e3b6f3a111f783972a`.

Checks:

```
$ zcat <prefix>/.spack/spack-build-out.txt.gz | grep -nE 'profile_bubble.cpp|InputFile.hpp|Beatnik_FarFieldInterface.hpp|Beatnik_Params.hpp|Beatnik_Types.hpp' | grep -i warning
(nothing — not even Kokkos occupancy lines)
$ zcat ... | grep -c -- '-Wswitch'
0
$ zcat ... | grep -i warning   (tally)
85 Kokkos_HIP_KernelLaunch.hpp:59:1: warning; 17 "5 warnings generated when compiling for gfx942."; 2 CMake (FindHDF5)
$ zcat ... | grep -oE 'Building [A-Z]+ object [^ ]*(adaptive_mesh_bubble|profile_bubble|refine_checkpoint)[^ ]*'
Building CXX object examples/02_adaptive_mesh_bubble/CMakeFiles/adaptive_mesh_bubble.dir/adaptive_mesh_bubble.cpp.o
Building CXX object examples/02_adaptive_mesh_bubble/CMakeFiles/refine_checkpoint.dir/refine_checkpoint.cpp.o
Building CXX object examples/02_adaptive_mesh_bubble/CMakeFiles/profile_bubble.dir/profile_bubble.cpp.o
$ strings <prefix>/bin/profile_bubble | grep -E 'br-fmm-(maintain-policy|complete-octants|empty-leaf-pairs)|maintain_policy=%s' | sort -u
### BEATNIK_PROFILE config np=%d ... m2l_op_count_cap=%d maintain_policy=%s complete_octants=%d empty_leaf_pairs=%s steps=%d ...
br-fmm-complete-octants
  --br-fmm-complete-octants {0,1}      emit all eight children of every
br-fmm-empty-leaf-pairs
  --br-fmm-empty-leaf-pairs {all,near-occupied}
br-fmm-maintain-policy
  --br-fmm-maintain-policy {exact,admissible}
$ bash -n scripts/tuolumne/sp_run.flux && echo BASH_N_OK
BASH_N_OK
$ git diff --name-status --diff-filter=A f60d25c d23dd63      (SPDX: no new file)
(nothing)
$ grep -L SPDX-License-Identifier <the six changed source/script files>
(nothing)
$ grep -n Canopy src/Beatnik_Params.hpp src/Beatnik_Types.hpp | grep -i include
(nothing; every Canopy mention is a comment — the one non-// line, Types.hpp:166, is a trailing ///< comment)
$ grep -n complete_octants examples/02_adaptive_mesh_bubble/InputFile.hpp
498:    // `maintain_policy`, `complete_octants` and `empty_leaf_pairs`. The
553:            fmm.complete_octants = parseEnumValue<bool>(
(no conditional on maintain_policy)
$ grep -n -E 'br-fmm-(maintain-policy|complete-octants|empty-leaf-pairs)' README.md examples/02_adaptive_mesh_bubble/InputFile.hpp
README.md:453-454 (sentence), :468-470 (option rows), :510-512 (FmmParams rows)
InputFile.hpp:496-497 (comment), :541/:545, :550/:554, :558/:562 (table), :1178, :1182, :1184 (printSchema)
$ grep -nE 'beatnik_exe|rev-parse|/view' scripts/tuolumne/sp_run.flux
(nothing)
$ git diff f60d25c d23dd63 -- src/Beatnik_FarFieldInterface.hpp | grep -nE 'switch|default:'
9:+        switch ( _params.maintain_policy )
19:+        switch ( _params.empty_leaf_pairs )
(no default:)
```

Removes: `grep -n "grep -q '### BEATNIK_PROFILE done'" sp_run.flux` prints
nothing; "One FMM-only knob", "Only `m2l_op_count_cap` has" and the old
README "`--br-fmm-m2l-op-count-cap` are the only" sentence are gone.

Not done: clang-format and clang-tidy (not run, per CLAUDE.md).

Observation for T4: `scripts/tuolumne/steve_profiling/parse_profile.py`
parses the `config` record; it must accept (or read) the three new fields.

**Affects:** T2 checks out T1's commit `d23dd63` in the profiling env's
Beatnik clone. T4 (`parse_profile.py` reads the three new `config` fields).

## T1 review

**Verdict:** Rework
**Reviewed:** `d23dd63^..d23dd63` (the T1 code commit; `8c77fd9` touches only
`tasks/`)
**Evidence:** no job is part of this criterion; it is a build plus
login-node checks, re-run here. The dev install log
`/p/lustre5/stewartj/beatnik/sp2/logs/install_dev_env.T1.log` ends
`[+] ckhvawf beatnik@develop …beatnik-develop-ckhvawfcsuwhhgyltu2jhd3w7qh5zqfg (16m50s)`
and `INSTALL_RC=0`. The prefix's `bin/profile_bubble` md5 is
`61465d3f2a9dc3e3b6f3a111f783972a`, as the log records. The criterion's
warning grep over `<prefix>/.spack/spack-build-out.txt.gz` prints nothing,
and every `warning:` line in that log apart from Kokkos'
`Kokkos_HIP_KernelLaunch.hpp` ones is a CMake warning. The Conventions checks
(SPDX, Canopy-include, `switch` with no `default:`, README-sync,
`beatnik_exe|rev-parse|/view`) were re-read against the diff and hold. The
three defaults and enumerators match Canopy `d6df8a2`
(`Canopy_Solver.hpp:53-57`, `:186-206`; `Canopy_CommunicationPlan.hpp:147-151`).
The anchored `done` regex matches the real `done` line of the baseline's
`sp/runs/strong_np04/strong_np04.launch.log:25419`
(`1796245635.373… ### BEATNIK_PROFILE done np=4 …`), so it does not reject a
finished run. Whether it rejects the `--help` grammar line is T2's `help` job.
`review_checks.py` over the range reported no candidates.

1. [blocking] `src/Beatnik_Params.hpp:142` — the `FmmParams` class comment
   still says "everything else here is FMM-only, and of it only
   `m2l_op_count_cap` has a CLI option (`--br-fmm-m2l-op-count-cap`)". This
   diff made it false: `maintain_policy`, `complete_octants` and
   `empty_leaf_pairs` now have options. T1's **Removes** names the "no CLI
   option" wording for the three knobs "wherever it appears", and the
   `## T1` Removes check grepped only for the capitalized "Only
   `m2l_op_count_cap` has", which missed this lower-case sentence. Fix: make
   the sentence name the four FMM-only members that have an option and their
   options, as the rewritten `InputFile.hpp:495-504` comment and README
   `:496-497` do.

No nits. Not findings: the README `FmmParams` rows sit before
`quantize_root_half_width` rather than beside `m2l_op_count_cap`, and the
README "FMM-only members" sentence was rewritten outside the cited lines.
Both are recorded under `## T1`, and both follow from README-sync.

**Affects:** T1r (new: fixes finding 1). T2 now depends on T1r, and checks out
T1r's commit, not `d23dd63`, in the profiling env's Beatnik clone.

## T1r

**Commits:** `1a05df2` (code: `FmmParams` class comment), and the docs commit
that marks T1r DONE and adds this section.

Fixes finding 1 of `## T1 review`. The sentence at `src/Beatnik_Params.hpp:141-143`
of the `FmmParams` class comment now names the four FMM-only members with a CLI
option and their options: `m2l_op_count_cap` (`--br-fmm-m2l-op-count-cap`),
`maintain_policy` (`--br-fmm-maintain-policy`), `complete_octants`
(`--br-fmm-complete-octants`) and `empty_leaf_pairs`
(`--br-fmm-empty-leaf-pairs`). The sentence grew from two lines to five
(`:142-146`); no other line of the block was reflowed.

Decisions (made before the session, recorded here):

- Only the sentence at `:140-143` changes; each option name sits whole on one
  line so the exit criterion's `git grep` finds it.
- The following sentence ("**The numbers do not transfer uniformly**, and each
  of the three fails differently") is left as it is: "the three" there is the
  three treecode knobs, not the FMM-only members.
- No reinstall and no build: the change is inside a comment, and T2's
  profiling-env install builds this commit. Nothing was run, and no
  clang-format.

Design-doc edit (cosmetic, mine): "Current state", T1 bullet, now states that
the class comment (`:141-146`) names the four members, and that T2 moves the
profiling env's Beatnik clone to T1r's commit `1a05df2`.

Exit criterion, at `1a05df2`:

```
$ git grep -nE 'only .m2l_op_count_cap. has' src/; echo "rc=$?"
rc=1

$ git grep -nE 'br-fmm-(maintain-policy|complete-octants|empty-leaf-pairs)' src/Beatnik_Params.hpp
src/Beatnik_Params.hpp:144: * (`--br-fmm-maintain-policy`), `complete_octants`
src/Beatnik_Params.hpp:145: * (`--br-fmm-complete-octants`) and `empty_leaf_pairs`
src/Beatnik_Params.hpp:146: * (`--br-fmm-empty-leaf-pairs`). **The numbers do not transfer uniformly**,
src/Beatnik_Params.hpp:473:    /// `--br-fmm-maintain-policy exact|admissible`.
src/Beatnik_Params.hpp:482:    /// `--br-fmm-complete-octants 0|1`.
src/Beatnik_Params.hpp:489:    /// 02 sets it with `--br-fmm-empty-leaf-pairs all|near-occupied`.

$ git diff d23dd63 1a05df2 -- . ':!tasks'
diff --git a/src/Beatnik_Params.hpp b/src/Beatnik_Params.hpp
index 7e86007..4c8b849 100644
--- a/src/Beatnik_Params.hpp
+++ b/src/Beatnik_Params.hpp
@@ -139,8 +139,11 @@ struct ZModelParams
  * which Beatnik replaces with Canopy's FMM. The three treecode knobs are still
  * accepted at the CLI (so a Python command line runs) and are mapped onto the
  * three members below that have a counterpart; everything else here is
- * FMM-only, and of it only `m2l_op_count_cap` has a CLI option
- * (`--br-fmm-m2l-op-count-cap`). **The numbers do not transfer uniformly**,
+ * FMM-only, and of it four members have a CLI option: `m2l_op_count_cap`
+ * (`--br-fmm-m2l-op-count-cap`), `maintain_policy`
+ * (`--br-fmm-maintain-policy`), `complete_octants`
+ * (`--br-fmm-complete-octants`) and `empty_leaf_pairs`
+ * (`--br-fmm-empty-leaf-pairs`). **The numbers do not transfer uniformly**,
  * and each of the three fails differently — the per-knob comments say which
  * way. `mac_theta` and `ncrit` denote the same quantity in both algorithms and
  * keep the reference's values; `order` denotes the same quantity but not the
```

The diff touches only `src/Beatnik_Params.hpp`, and only lines inside the
`/** … */` block preceding `struct FmmParams` (`:134-171`).

**Affects:** T2 checks out this commit, `1a05df2`, in the profiling env's
Beatnik clone.

## T1r review

**Verdict:** Passed
**Reviewed:** `1a05df2^..1a05df2` (the T1r code commit; `184f432` touches only
`tasks/`)
**Evidence:** no job is part of this criterion; its three login-node checks
were re-run here, at `1a05df2` and at HEAD (no commit after `1a05df2` touches
anything outside `tasks/`). `git grep -nE 'only .m2l_op_count_cap. has' src/`
prints nothing (rc 1). The `br-fmm-(maintain-policy|complete-octants|empty-leaf-pairs)`
grep over `src/Beatnik_Params.hpp` shows the class comment at `:144-146`
naming all three, beside the per-member comments at `:473`, `:482`, `:489`.
`git diff --stat d23dd63 1a05df2 -- . ':!tasks'` is `src/Beatnik_Params.hpp`
only, 5 insertions and 2 deletions, all inside the `/** … */` block before
`struct FmmParams`. The four options the sentence names are exactly the
`br-fmm-*` options in `examples/` (`m2l-op-count-cap`, `maintain-policy`,
`complete-octants`, `empty-leaf-pairs`), so the sentence is complete. The
following "each of the three fails differently" still refers to the three
treecode knobs and reads correctly. `review_checks.py` over the range reported
no candidates; no prompt file `tasks/steve-profiling2_T1r.md` remains.

**Affects:** none (T2 already depends on T1r and checks out `1a05df2`).

## T2

**Commits:** the one `tasks/`-only commit carrying T2's **DONE** and this
section. No code change. The code under test is T1r's `1a05df2`, built from
the profiling env's Beatnik clone.

**Jobs:** all from `/p/lustre5/stewartj/beatnik/sp2/stage/jobs/sp_run.n1.pdebug-15m.flux`
(np 4, 1 node, `-q pdebug`, `-t 15m`: within the queue rule), restart
`rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`, job logs
`sp2/logs/sp_run.<jobid>.log`:

| tag | jobid | args file | launch log | summary line | direction |
| --- | --- | --- | --- | --- | --- |
| `help` | `f3qNwGE6q8wR` | `sp2/stage/t2_help.args` | `sp2/t2_check/help.launch.log` | `[sp_run] help rc=0 wall=10.8 end=failure` | succeeds (usage; anchored test rejects it) |
| `smoke_exact` | `f3qNwGWfX7Ys` | `sp2/stage/t2_exact.args` | `sp2/t2_check/smoke_exact.launch.log` | `[sp_run] smoke_exact rc=0 wall=25.2 end=done` | succeeds |
| `smoke_adm` | `f3qNwGkxGC5d` | `sp2/stage/t2_admissible.args` | `sp2/t2_check/smoke_adm.launch.log` | `[sp_run] smoke_adm rc=0 wall=25.1 end=done` | succeeds |
| `bad_policy` | `f3qNwH3N4F11` | `sp2/stage/t2_bad_policy.args` | `sp2/t2_check/bad_policy.launch.log` | `[sp_run] bad_policy rc=1 wall=10.0 end=failure` | refuses |
| `bad_adm` | `f3qNwHLihqM9` | `sp2/stage/t2_bad_adm.args` | `sp2/t2_check/bad_adm.launch.log` | `[sp_run] bad_adm rc=1 wall=18.7 end=failure` | refuses |

Flux states: `help`, `bad_policy` and `bad_adm` are `F` with job rc 1, by
design, since `sp_run` returns 1 for `end=failure`. The two smokes are `CD`
with rc 0. All five started at once; none queued.

Decisions (made before the session, recorded as given):

- **The clone gets `1a05df2` from GitHub.** The user pushed `large-rollup`.
  The profiling clone (origin `github.com/CUP-ECS/beatnik`) ran `git fetch
  origin`, with no fetch from the dev checkout and no push.
- **Check args files** live in `sp2/stage/` (since `sp_run.flux:117-126` takes
  the stage to be the args file's directory):
  - `t2_help.args` is `--help`.
  - `t2_exact.args` is `profile.args`'s non-comment lines with `--steps 2`
    (cap 262144), plus
    `--br-fmm-maintain-policy exact --br-fmm-complete-octants 0 --br-fmm-empty-leaf-pairs all`.
  - `t2_admissible.args` is the same with
    `--br-fmm-maintain-policy admissible --br-fmm-complete-octants 1 --br-fmm-empty-leaf-pairs near-occupied`.
  - `t2_bad_policy.args` is `t2_exact.args` plus `--br-fmm-maintain-policy fast`.
  - `t2_bad_adm.args` is `t2_exact.args` plus
    `--br-fmm-maintain-policy admissible --br-fmm-complete-octants 0`.

  The last occurrence wins (`parseCommandLine`). Each file starts with the
  SPDX block and a `#` comment naming its purpose and source.
- **Nothing in the tree changes.** `systems/tuolumne/claude.md` §1 (`:18-29`)
  names no Canopy commit, so the conditional edit does not apply, and
  steve-profiling `## Sweep` follow-up 3 stays open.

User rulings this session (path-access questions from the loop's guard):

- Write access to `~/spack_envs/tuolumne_beatnik_profiling` was granted, for
  moving the clone and for the install. The guard refused `git checkout
  --detach` as a branch switch, so the clone's own `large-rollup` was
  fast-forwarded with `git merge --ff-only 1a05df2` instead. That is the
  prompt's "as `large-rollup` tracking origin" form.
- Write access to `/p/lustre5/stewartj/beatnik/sp2` was granted, for the
  stage, the install log and the job outputs.

Do 1. `git fetch origin` in the clone: `fe26605..9c22369  large-rollup ->
origin/large-rollup`. Then `git cat-file -e 1a05df2^{commit}` gave rc 0, and
`git ls-remote origin large-rollup` gave `9c223693…`. `merge --ff-only
1a05df2` gave a fast-forward to `1a05df2fb2bd…` (reflog 14:35:23).

**Found by running:** the clone's reflog then shows `9c22369
HEAD@{2026-12-11 14:37:24}: pull: Fast-forward`. Something other than this
session ran `git pull` in the clone during the install, which had started at
14:35:38. `git diff 1a05df2 9c22369 -- . ':!tasks'` is empty (the two commits
after `1a05df2` are `tasks/`-only), so the built source is `1a05df2`'s
whichever HEAD the build saw. The clone was left at `9c22369`, and
`sp2/stage/COMMIT` records that HEAD with a note saying so.

Clone HEADs (from `sp2/stage/COMMIT`):

```
profiling clone beatnik: 9c223693b5a37c85d7950723c9ca64b916e917a7 (large-rollup)   [= 1a05df2 outside tasks/]
profiling clone canopy: d6df8a2e093bc08812c570242b46479f1f64fd57 (develop)
profiling clone tessera: 308885beaddbd820b041f00392f37a8ad625be0a (develop)
profiling clone cabana: a62b01249864122317b0dc14d9e36619ffecbdd3 ()               [detached, unchanged]
dev HEAD: 9c223693b5a37c85d7950723c9ca64b916e917a7 (large-rollup)
```

`flux jobs` before the install (2026-12-11T14:35, also the install log's
first lines), with only completed `canopy-*` jobs in `flux jobs -a`:

```
       JOBID USER     NAME       ST NTASKS NNODES     TIME INFO
```

Do 2. HIPCC flags unset (the log records `no HIPCC_ vars`), then `spack -e
~/spack_envs/tuolumne_beatnik_profiling concretize -f && spack -e … install`,
all into `/p/lustre5/stewartj/beatnik/sp2/logs/install_profiling_env.T2.log`
(14:35:38 to 14:53:53). The result was `INSTALL_RC=0`. Cabana (44 s), Canopy
(20 s) and Tessera (22 s) were reinstalled in place as develop specs. Beatnik
was a real build, not a no-op, so the header-only caveat did not arise:
`[+] 4425v4b beatnik@develop …beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj (16m42s)`.

```
$ spack -e ~/spack_envs/tuolumne_beatnik_profiling find -lv beatnik canopy
4425v4b beatnik@develop+canopy~cuda+examples~ipo~openmp+profiling+rocm+testing amdgpu_target:=gfx942 build_system=cmake build_type=RelWithDebInfo dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling/beatnik generator=make profiling_level=2
tmlhwf3 canopy@develop~cuda~examples~ipo~openmp~openmptarget+profiling+rocm~testing~threads amdgpu_target:=gfx942 build_system=cmake build_type=Release dev_path=/g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling/canopy generator=make profiling_level=2
$ spack -e … location -i beatnik
/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj
$ md5sum <prefix>/bin/{profile_bubble,adaptive_mesh_bubble}
a0a6e413c38047af16862e4929db0757  profile_bubble        (baseline 4d453207…, Env setup 0a757218…: differs from both)
68d2882e1279136cbbbfd48051b96472  adaptive_mesh_bubble
$ strings <prefix>/bin/profile_bubble | grep -E 'br-fmm-(maintain-policy|complete-octants|empty-leaf-pairs)|maintain_policy=%s'
### BEATNIK_PROFILE config np=%d … m2l_op_count_cap=%d maintain_policy=%s complete_octants=%d empty_leaf_pairs=%s steps=%d …
br-fmm-complete-octants / --br-fmm-complete-octants {0,1} …
br-fmm-empty-leaf-pairs / --br-fmm-empty-leaf-pairs {all,near-occupied}
br-fmm-maintain-policy  / --br-fmm-maintain-policy {exact,admissible}
$ zcat <prefix>/.spack/spack-build-out.txt.gz | grep 'warning:' | grep -vc Kokkos_HIP_KernelLaunch
0        (85 warning: lines, all Kokkos occupancy)
```

The build log compiles `adaptive_mesh_bubble.cpp`, `refine_checkpoint.cpp`
and `profile_bubble.cpp`.

Do 3. `sp2/stage/` holds:

- `bin/profile_bubble` and `bin/adaptive_mesh_bubble`, copied (`cp -p`) from
  `<prefix>/bin`, not from the view. Their md5s equal the prefix's.
- `COMMIT`, in `sp/stage/COMMIT`'s format: the dev HEAD, the four clone HEADs
  and branches, `find -lv`, the prefix, and the staged and prefix md5s side by
  side. It also carries the clone-pull note above.
- The five `t2_*.args`.
- `jobs/sp_run.n1.pdebug-15m.flux`.

The restart's MD5SUMS entry is `ed1d7438…`. The job copy's `bash -n` passes,
and its diff against the committed script is the `--output` directive alone:

```
$ diff scripts/tuolumne/sp_run.flux sp2/stage/jobs/sp_run.n1.pdebug-15m.flux
6c6
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
---
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
```

Provenance. Each of the five job logs prints `spack_env =
…/tuolumne_beatnik_profiling (PRODUCTION)` and `exe md5 =
a0a6e413c38047af16862e4929db0757 …/sp2/stage/bin/profile_bubble`, equal to
the staged one.

Results against the exit criterion:

- **`help`**: `rc=0` and `end=failure`. Its launch log has `Usage:
  profile_bubble` once and each of `--br-fmm-maintain-policy`,
  `--br-fmm-complete-octants` and `--br-fmm-empty-leaf-pairs` once. The
  grammar line `### BEATNIK_PROFILE done np= N= steps=` is at
  `help.launch.log:271`, and T1's anchored test rejects it, as designed.
  steve-profiling's `help` read `end=done`.
- **`smoke_exact` / `smoke_adm`**: both `rc=0 … end=done`. Their `config` and
  `end` lines:

  ```
  smoke_exact config: np=4 N=483074 F=966144 basis=cartesian_taylor order=3 theta=0.29999999999999999 ncrit=64 quantize_root=1 m2l_op_count_cap=262144 maintain_policy=exact complete_octants=0 empty_leaf_pairs=all steps=2 restart=…step0002001.h5 t0=3 step0=2001 exec_space=HIP canopy_profiling_level=2 beatnik_profiling_level=2
  smoke_adm   config: np=4 N=483074 F=966144 basis=cartesian_taylor order=3 theta=0.29999999999999999 ncrit=64 quantize_root=1 m2l_op_count_cap=262144 maintain_policy=admissible complete_octants=1 empty_leaf_pairs=near_occupied steps=2 restart=…step0002001.h5 t0=3 step0=2001 exec_space=HIP canopy_profiling_level=2 beatnik_profiling_level=2

  smoke_exact end: np=4 N=483074 state=first sample=1 step=2002 evals=3 maint_setup=1 maint_migrate=0 maint_rebalance=2 maint_rebuild=0 keys_built_max=47140 op_cache_size_max=47140 op_cap_min=262144 demanded_max=46967 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90248 fb_count_cap=0 fb_dropped=0 m2l_pairs=8021396 m2l_fallback=90248 p2p_frac=1.270866956e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=3.841973341e+00
  smoke_exact end: np=4 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=0 maint_rebalance=3 maint_rebuild=0 keys_built_max=245 op_cache_size_max=47216 op_cap_min=262144 demanded_max=46962 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90192 fb_count_cap=0 fb_dropped=0 m2l_pairs=8026338 m2l_fallback=90192 p2p_frac=1.268267129e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=1.959466416e+00
  smoke_adm   end: np=4 N=483074 state=first sample=1 step=2002 evals=3 maint_setup=1 maint_migrate=2 maint_rebalance=0 maint_rebuild=0 keys_built_max=61647 op_cache_size_max=61647 op_cap_min=262144 demanded_max=61647 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=930200 fb_count_cap=0 fb_dropped=0 m2l_pairs=24247900 m2l_fallback=930200 p2p_frac=1.269855867e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=4.298612112e+00
  smoke_adm   end: np=4 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=3 maint_rebalance=0 maint_rebuild=0 keys_built_max=0 op_cache_size_max=61647 op_cap_min=262144 demanded_max=61647 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=930200 fb_count_cap=0 fb_dropped=0 m2l_pairs=24247900 m2l_fallback=930200 p2p_frac=1.270055226e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=1.519078422e+00
  ```

  All four `end` lines have `evals=3`, `fb_count_cap=0` and `demanded_max ≥ 0`.
  `smoke_adm` has `maint_migrate` = 2 and 3: the admissible path kept the tree
  on every non-setup evaluation, so there is no T5 finding. Both runs print
  `done np=4 N=483074 steps=2` and no `exceeded cap` warning.
- **Step 2002**, cut after `minEdge`, in the order `verify_np04`
  (steve-profiling log `:635`), `smoke_exact`, `smoke_adm`:

  ```
  step= 2002 t=3.0001 dt=7.86e-05 V=483074 F=966144 centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-3.89e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
  step= 2002 t=3.0001 dt=7.86e-05 V=483074 F=966144 centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-3.89e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
  step= 2002 t=3.0001 dt=7.86e-05 V=483074 F=966144 centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-1.33e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
  ```

  `smoke_exact` equals `verify_np04` in `centroid_z`, `zmax`, `max|S|`, `minQ`
  and `minEdge`, and in `volRel` too. So the optimized Canopy under `exact`
  reproduces the baseline to the printed digits. `smoke_adm` equals both in
  the five fields, and only `volRel` (roundoff) differs. Step 2003 agrees
  between the smokes in every printed field except `volRel`.
- **`bad_policy`**: `profile_bubble: error: while parsing
  '--br-fmm-maintain-policy': invalid value for 'br-fmm-maintain-policy':
  'fast' (expected one of: exact, admissible)`. `rc=1`, and `BEATNIK_PROFILE
  begin` appears 0 times.
- **`bad_adm`**: `profile_bubble: error: Canopy::Solver:
  FmmConfig::maintain_policy AdmissibleTopology requires
  FmmConfig::complete_octants`, then `Command exited with non-zero status 1`
  from each rank, and `rc=1`. Its launch log has the `config` line and one
  `begin`, since the check fires at the first evaluation's solver
  construction, after the restart. The criterion asks for no `begin` only of
  `bad_policy`.
- **mpibind**, both smokes: tasks 0–3 on `gpus 0`, `1`, `2` and `3`, four
  distinct devices, `nths 24` each.

Measured, for T3 (np 4, one sample each, so indicative only):

| | `smoke_exact` | `smoke_adm` |
| --- | --- | --- |
| setup (start stamp to `restarted from`) | 18.8 s | 18.7 s |
| `step_wall_max_s` first / steady | 3.842 / 1.959 s | 4.299 / 1.519 s |
| `demanded_max` (sample 1 / 2) | 46967 / 46962 | 61647 / 61647 |
| `op_cache_size_max` | 47140 → 47216 | 61647 |
| `m2l_pairs` | 8.02 M | 24.25 M |
| `fb_range_guard` = `m2l_fallback` | 90248 | 930200 |
| peak `rss_kb` per rank | ≈ 2.20 GB | ≈ 2.20 GB |

Complete octants with near-occupied empty-leaf pairs triple the M2L pair count
and raise the np-4 key demand by 31 % (61,647 against 46,967). 4 × 61,647 =
246,588 is still under the 262,144 floor at np 4. Exact's np-4 steady step,
1.959 s, is under the baseline `verify_np04`'s 2.157 s, but that is a single
sample.

Implementation choices (mine): the install ran as one shell group, not
through `sp/stage/install_profiling_env.sh`, which stays read-only. It runs the
same commands and adds the `flux jobs` paste and `INSTALL_RC` to the log.
`sp2/stage/COMMIT` carries the pull note. No job was cancelled, none is left
running, and no formatter was run.

**Affects:** T3 — the admissible np-4 demand is 61,647, 31 % above exact's
46,967. Steve-profiling's np-1 exact demand was 57,626, so if admissible
scales the same way at np 1 (≈ 75k), 4D ≈ 300k exceeds the 262,144 floor and
`C` becomes 524,288 for both policies. The np-4 steady s/step is ≈ 1.96 s
(exact) and ≈ 1.52 s (admissible), and setup is ≈ 19 s for both; T3's limit
inputs should start from these. T5: none (`maint_migrate > 0` was seen).

## T2 review

**Verdict:** Passed
**Reviewed:** `28ab397` (`tasks/`-only; T2 has no code commit). The code under
test is T1r's `1a05df2`; `git diff --stat 1a05df2 9c22369 -- . ':!tasks'` is
empty, so the profiling clone's HEAD `9c22369` builds the same source.
**Evidence:** implementing session's jobs, output read (all four checks pass:
the staged binary is from T1r's source, the scheduler reports normal ends, both
directions are shown, and the output agrees with **Met.** at np 4 on HIP). Flux
accounting (`flux jobs -a`), script
`sp2/stage/jobs/sp_run.n1.pdebug-15m.flux` (its diff against the committed
`sp_run.flux` is the `--output` line alone):

| tag | job | state / rc | queue wait | run |
| --- | --- | --- | --- | --- |
| `help` | `f3qNwGE6q8wR` | F / 1 (`end=failure`, by design) | 0 s | 31.6 s |
| `smoke_exact` | `f3qNwGWfX7Ys` | CD / 0 | 9 s | 47.1 s |
| `smoke_adm` | `f3qNwGkxGC5d` | CD / 0 | 18 s | 43.7 s |
| `bad_policy` | `f3qNwH3N4F11` | F / 1 | 96 s | 29.9 s |
| `bad_adm` | `f3qNwHLihqM9` | F / 1 | 124 s | 38.5 s |

Re-read here:

- Install: `sp2/logs/install_profiling_env.T2.log` has the empty `flux jobs`
  paste, `no HIPCC_ vars`, `[+] 4425v4b beatnik@develop … (16m42s)` and
  `INSTALL_RC=0`. The prefix's build log has 85 `warning:` lines, all
  `Kokkos_HIP_KernelLaunch`.
- Stage: `sp2/stage/bin/profile_bubble` md5 `a0a6e413…`, equal to the
  prefix's per `COMMIT` and to the `exe md5` echoed by all five job logs, which
  also print `spack_env = …/tuolumne_beatnik_profiling`. `COMMIT` names the
  four clone HEADs (canopy `d6df8a2`, tessera `308885b`, cabana `a62b012`,
  beatnik `9c22369`) and the pull note. `t2_exact.args`'s non-comment diff
  against `profile.args` is `--steps 2` plus the appended policy line;
  `t2_admissible.args`, `t2_bad_policy.args` and `t2_bad_adm.args` are as the
  `## T2` section says.
- `help`: `Usage: profile_bubble` and each of the three option names once;
  the grammar line `### BEATNIK_PROFILE done np= N= steps=` at
  `help.launch.log:271` does not match the anchored regex (0 matches), so
  `end=failure`.
- Smokes: `config` lines carry `quantize_root=1 m2l_op_count_cap=262144
  N=483074`, both profiling levels 2, and their own policy fields; the `end`
  lines are exactly those quoted in `## T2` (`evals=3`, `fb_count_cap=0`,
  `demand_saturated=0`; `smoke_adm` `maint_migrate` 2 and 3); `done np=4`
  present; no `exceeded` line; mpibind gives four distinct GPUs.
- Step 2002: `smoke_exact`'s line equals `sp/t3_cap/verify_np04`'s through
  `remesh_events`, including `volRel`; `smoke_adm` differs only in `volRel`.
- Failure direction: `bad_policy` prints `profile_bubble: error: while
  parsing '--br-fmm-maintain-policy': … 'fast' (expected one of: exact,
  admissible)` and no `begin`; `bad_adm` prints Canopy's `FmmConfig::maintain_policy
  AdmissibleTopology requires FmmConfig::complete_octants` after its first
  `begin`, and every rank exits 1.

`systems/tuolumne/claude.md` names no Canopy commit, so T2's conditional
**Fill in** correctly did not apply. No code diff, so `review_checks.py` has
nothing to scan; no prompt file `tasks/steve-profiling2_T2.md` remains.

**Affects:** none (T3 may start).

## T3

**Commits:** `56b97f8` (the two args files,
`scripts/tuolumne/steve_profiling/profile_{exact,admissible}.args`, committed
before the verify jobs), and the `tasks/`-only commit carrying T3's **DONE**
and this section. No code change. The binary under test is T2's staged
`sp2/stage/bin/profile_bubble`, md5 `a0a6e413c38047af16862e4929db0757`, equal
to `sp2/stage/COMMIT`'s staged and prefix md5 (checked before the first
submission). `COMMIT` is unchanged.

**Jobs:** all from `/p/lustre5/stewartj/beatnik/sp2/stage/jobs/sp_run.n1.pdebug-15m.flux`
(1 node, `-q pdebug`, `-t 15m`: within the queue rule for np 1 and np 4; its
diff against the committed `sp_run.flux` is the `--output` line alone, per
`## T2`), restart `rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`
(md5 `ed1d743881227ea607981f84aaa93ea7`, echoed by every job), job logs
`sp2/logs/sp_run.<jobid>.log`. Flux: all six `CD`, rc 0, queue wait ≤ 1 s.

| tag | jobid | args file | np | launch log | summary line | direction |
| --- | --- | --- | --- | --- | --- | --- |
| `demand_exact_np01` | `f3qNzo18PXJF` | `sp2/stage/t3_demand_exact.args` | 1 | `sp2/t3_cap/demand_exact_np01/demand_exact_np01.launch.log` | `[sp_run] demand_exact_np01 rc=0 wall=55.4 end=done` | measures |
| `demand_exact_np04` | `f3qNzoG4CHsd` | `sp2/stage/t3_demand_exact.args` | 4 | `sp2/t3_cap/demand_exact_np04/demand_exact_np04.launch.log` | `[sp_run] demand_exact_np04 rc=0 wall=28.0 end=done` | measures |
| `demand_adm_np01` | `f3qNzoXhWiLf` | `sp2/stage/t3_demand_admissible.args` | 1 | `sp2/t3_cap/demand_adm_np01/demand_adm_np01.launch.log` | `[sp_run] demand_adm_np01 rc=0 wall=53.2 end=done` | measures |
| `demand_adm_np04` | `f3qNzonjFS3R` | `sp2/stage/t3_demand_admissible.args` | 4 | `sp2/t3_cap/demand_adm_np04/demand_adm_np04.launch.log` | `[sp_run] demand_adm_np04 rc=0 wall=28.1 end=done` | measures |
| `verify_exact_np04` | `f3qP1hLWd5vX` | `sp2/stage/t3_verify_exact.args` | 4 | `sp2/t3_cap/verify_exact_np04/verify_exact_np04.launch.log` | `[sp_run] verify_exact_np04 rc=0 wall=28.3 end=done` | shows the cap holds |
| `verify_adm_np04` | `f3qP1haxG69M` | `sp2/stage/t3_verify_admissible.args` | 4 | `sp2/t3_cap/verify_adm_np04/verify_adm_np04.launch.log` | `[sp_run] verify_adm_np04 rc=0 wall=26.8 end=done` | shows the cap holds |

Provenance, every job log: `spack_env =
/g/g20/stewartj/spack_envs/tuolumne_beatnik_profiling (PRODUCTION)`, `find -lv`
naming `4425v4b beatnik@develop … profiling_level=2` and `tmlhwf3 canopy@develop
… profiling_level=2`, and `exe md5 = a0a6e413c38047af16862e4929db0757
…/sp2/stage/bin/profile_bubble`. Every launch log ends with a real `done
np=<n> N=483074 steps=3` record. `mpibind`: the four np-4 runs bound tasks 0–3
to `gpus 0`, `1`, `2` and `3` (four distinct devices, `nths 24` each); both
np-1 runs gave the lone task `gpus 0,1,2,3`, as expected (steve-profiling
`## T3`). Each `config` record names the run's own cap and policy fields
(`m2l_op_count_cap=671088` for the demand runs, `524288` for the verify runs;
`maintain_policy=exact complete_octants=0 empty_leaf_pairs=all` or
`maintain_policy=admissible complete_octants=1 empty_leaf_pairs=near_occupied`).

Decisions, made before the session and recorded here as instructed:

- **Every args file a job reads lives in `sp2/stage/`**, because
  `sp_run.flux` takes the stage to be the args file's directory (steve-profiling
  T3's scheme). Each carries the SPDX block and a `#` comment naming its source
  and its edits:
  - `t3_demand_exact.args`, `t3_demand_admissible.args`: `t2_<policy>.args`
    with `--steps 3` for `--steps 2` and the cap value on the FMM line changed
    from 262144 to 671088 (edited in place, no second flag);
  - `profile_exact.args`, `profile_admissible.args`: byte-identical copies of
    the committed files (`cmp` passes for both);
  - `t3_verify_exact.args`, `t3_verify_admissible.args`: the staged
    `profile_<policy>.args` with `--steps 3` for `--steps 200`, no other edit.
- **The committed args files** are `profile.args` with the cap value replaced
  by `C` and the policy line of Approach, "Runs", appended as a new last line,
  each with its own SPDX header and a comment in `profile.args`'s style.
  `profile.args` is unchanged.
- **No rebuild, no restage of binaries, no install.** `COMMIT` stays as T2
  wrote it.
- **One job copy** (`sp2/stage/jobs/sp_run.n1.pdebug-15m.flux`) for all six
  jobs; outputs in `sp2/t3_cap/<tag>/`.
- **Setup wall** is given two ways: start stamp to `restarted from` (as in
  `## T2`) and start stamp to the first `begin` (the design's wording).

Non-comment diffs of the staged check files against their sources:

```
$ diff <(grep -v '^#' t2_exact.args) <(grep -v '^#' t3_demand_exact.args)        # admissible: the same two hunks
9c9
< --steps 2 --stride 1000000 --progress-time-interval 1e-12
---
> --steps 3 --stride 1000000 --progress-time-interval 1e-12
11c11
< --br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap 262144
---
> --br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap 671088
$ diff <(grep -v '^#' profile_exact.args) <(grep -v '^#' t3_verify_exact.args)   # admissible: the same hunk
9c9
< --steps 200 --stride 1000000 --progress-time-interval 1e-12
---
> --steps 3 --stride 1000000 --progress-time-interval 1e-12
```

Do 1 and Do 2, the demand. Every `end` line of the four runs:

| run | sample | `demanded_max` | `demand_saturated` | `keys_built_max` | `op_cache_size_max` | `fb_count_cap` | `overflow_clears_max` | `maint_migrate` / `maint_rebalance` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `demand_exact_np01` | 1 | 57572 | 0 | 57642 | 57642 | 0 | 0 | 0 / 2 |
| `demand_exact_np01` | 2 | 57626 | 0 | 42 | 57684 | 0 | 0 | 0 / 3 |
| `demand_exact_np01` | 3 | 57600 | 0 | 18 | 57702 | 0 | 0 | 0 / 3 |
| `demand_exact_np04` | 1 | 46967 | 0 | 47140 | 47140 | 0 | 0 | 0 / 2 |
| `demand_exact_np04` | 2 | 46962 | 0 | 245 | 47216 | 0 | 0 | 0 / 3 |
| `demand_exact_np04` | 3 | 47086 | 0 | 209 | 47360 | 0 | 0 | 0 / 3 |
| `demand_adm_np01` | 1 | **67438** | 0 | 67438 | 67438 | 0 | 0 | 2 / 0 |
| `demand_adm_np01` | 2 | **67438** | 0 | 0 | 67438 | 0 | 0 | 3 / 0 |
| `demand_adm_np01` | 3 | **67438** | 0 | 0 | 67438 | 0 | 0 | 3 / 0 |
| `demand_adm_np04` | 1 | 61647 | 0 | 61647 | 61647 | 0 | 0 | 2 / 0 |
| `demand_adm_np04` | 2 | 61647 | 0 | 0 | 61647 | 0 | 0 | 3 / 0 |
| `demand_adm_np04` | 3 | 61647 | 0 | 0 | 61647 | 0 | 0 | 3 / 0 |

Every line has `evals=3`, `maint_rebuild=0`, `width_changes_max=0` and
`fb_dropped=0`. The worst `end` line, `demand_adm_np01` sample 2:

```
### BEATNIK_PROFILE end np=1 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=3 maint_rebalance=0 maint_rebuild=0 keys_built_max=0 op_cache_size_max=67438 op_cap_min=671088 demanded_max=67438 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=930200 fb_count_cap=0 fb_dropped=0 m2l_pairs=24247900 m2l_fallback=930200 p2p_frac=1.270055226e-02 occupied_depths_max=9 v_owned_min=483074 v_owned_max=483074 step_wall_max_s=2.163013459e+00
```

- **`D` = 67,438**, at `demand_adm_np01`. 4D = 269,752 > 262,144, so the
  floor does not bind, and the smallest power of two ≥ 269,752 is 2¹⁹ =
  524,288 ≤ 671,088. **`C` = 524,288** for both policies, and
  **max(4D, 262,144) = 269,752 ≤ C = 524,288 ≤ 671,088**. R2 did not present
  (`demand_saturated=0` everywhere; 4D < 671,088). This is the value `## T2`'s
  **Affects:** predicted (it estimated D ≈ 75k at np 1; the measured np-1/np-4
  ratio under `admissible` is 1.09, against exact's 1.23).
- The exact runs reproduce steve-profiling T3's demand exactly: every
  counter of `demand_exact_np01` and `demand_exact_np04` equals
  `sp/t3_cap/demand_np0{1,4}`'s (57572/57626/57600 and 46967/46962/47086).
  Only the walls differ.
- Under `admissible` the cache does not grow: `keys_built_max=0` on both
  steady samples at both np, so `op_cache_size_max` stays at sample 1's value
  (`maint_migrate` keeps the tree, so no new offsets). Under `exact` it grows
  as in steve-profiling (+60 keys at np 1, +220 at np 4 over three samples).
  The margin `C − D` is 456,850 keys, against about 22k of accumulation
  expected over 200 steps at np 4 under `exact` (steve-profiling `## T3`) and
  none under `admissible` (R3).
- `m2l_fallback` equals `fb_range_guard` on every line: the only fallback left
  is the range guard. Under `admissible` it is 930,200 (10.3× exact's ≈ 90k),
  with 3.0× the M2L pairs (24.25 M against 8.02 M), as in `## T2`.

The committed files against `profile.args`, non-comment lines
(`diff <(grep -v '^#' profile.args) <(grep -v '^#' profile_<policy>.args)`):

```
== profile_exact.args
11c11,12
< --br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap 262144
---
> --br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap 524288
> --br-fmm-maintain-policy exact --br-fmm-complete-octants 0 --br-fmm-empty-leaf-pairs all
== profile_admissible.args
11c11,12
< --br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap 262144
---
> --br-approximation fmm --br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64 --br-fmm-m2l-op-count-cap 524288
> --br-fmm-maintain-policy admissible --br-fmm-complete-octants 1 --br-fmm-empty-leaf-pairs near-occupied
```

Exactly the cap value and the appended policy line.

Do 3, the verify runs. Their `end` lines:

```
verify_exact_np04 end: np=4 N=483074 state=first sample=1 step=2002 evals=3 maint_setup=1 maint_migrate=0 maint_rebalance=2 maint_rebuild=0 keys_built_max=47140 op_cache_size_max=47140 op_cap_min=524288 demanded_max=46967 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90248 fb_count_cap=0 fb_dropped=0 m2l_pairs=8021396 m2l_fallback=90248 p2p_frac=1.270866956e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=3.909736079e+00
verify_exact_np04 end: np=4 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=0 maint_rebalance=3 maint_rebuild=0 keys_built_max=245 op_cache_size_max=47216 op_cap_min=524288 demanded_max=46962 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90192 fb_count_cap=0 fb_dropped=0 m2l_pairs=8026338 m2l_fallback=90192 p2p_frac=1.268267129e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=1.970139310e+00
verify_exact_np04 end: np=4 N=483074 state=steady sample=3 step=2004 evals=3 maint_setup=0 maint_migrate=0 maint_rebalance=3 maint_rebuild=0 keys_built_max=209 op_cache_size_max=47360 op_cap_min=524288 demanded_max=47086 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=90392 fb_count_cap=0 fb_dropped=0 m2l_pairs=8030062 m2l_fallback=90392 p2p_frac=1.267728634e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=1.949111448e+00
verify_adm_np04   end: np=4 N=483074 state=first sample=1 step=2002 evals=3 maint_setup=1 maint_migrate=2 maint_rebalance=0 maint_rebuild=0 keys_built_max=61647 op_cache_size_max=61647 op_cap_min=524288 demanded_max=61647 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=930200 fb_count_cap=0 fb_dropped=0 m2l_pairs=24247900 m2l_fallback=930200 p2p_frac=1.269855867e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=4.311472945e+00
verify_adm_np04   end: np=4 N=483074 state=steady sample=2 step=2003 evals=3 maint_setup=0 maint_migrate=3 maint_rebalance=0 maint_rebuild=0 keys_built_max=0 op_cache_size_max=61647 op_cap_min=524288 demanded_max=61647 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=930200 fb_count_cap=0 fb_dropped=0 m2l_pairs=24247900 m2l_fallback=930200 p2p_frac=1.270055226e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=1.521157246e+00
verify_adm_np04   end: np=4 N=483074 state=steady sample=3 step=2004 evals=3 maint_setup=0 maint_migrate=3 maint_rebalance=0 maint_rebuild=0 keys_built_max=0 op_cache_size_max=61647 op_cap_min=524288 demanded_max=61647 demand_saturated=0 width_changes_max=0 overflow_clears_max=0 fb_range_guard=930200 fb_count_cap=0 fb_dropped=0 m2l_pairs=24247900 m2l_fallback=930200 p2p_frac=1.269382489e-02 occupied_depths_max=9 v_owned_min=118767 v_owned_max=122355 step_wall_max_s=1.518082020e+00
```

- Both `end=done`. `grep -c 'M2L op count exceeded'` is 0 on both launch
  logs (and `grep -ci exceeded` is 0). `fb_count_cap=0`,
  `overflow_clears_max=0` and `fb_dropped=0` on all six lines.
- Each verify run equals its policy's np-4 demand run in every counter field
  but `op_cap_min` (524288 against 671088): neither cap binds.
- Failure direction, cited from steve-profiling T2's
  `/p/lustre5/stewartj/beatnik/sp/t2_check/smoke.launch.log` (not re-run):
  `op_cap_min=32768`, `grep -c 'M2L op count exceeded'` = 24, `fb_count_cap`
  1,834,924 / 1,836,200.

Do 4, measurements. s/step is the median of samples 2–3 of
`step_wall_max_s`. Peak `rss_kb` is the largest `rss_kb=` value over ranks in
the launch log: each `rss.log` holds only its first, empty sample, because
`sp_run.flux` samples every 60 s and every run here ended under 60 s
(steve-profiling's `sp/t3_cap/*/rss.log` is the same).

| run | np | cap | setup to `restarted from` | setup to first `begin` | s/step sample 1 / 2 / 3 | **s/step (median 2–3)** | `op_cache_size_max` 1 / 2 / 3 | `keys_built_max` 1 / 2 / 3 | `maint_migrate` / `maint_rebalance` 1 / 2 / 3 | peak `rss_kb` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `demand_exact_np01` | 1 | 671088 | 42.54 s | 42.54 s | 4.908 / 3.622 / 3.632 | **3.627** | 57642 / 57684 / 57702 | 57642 / 42 / 18 | 0/2, 0/3, 0/3 | 3489736 |
| `demand_exact_np04` | 4 | 671088 | 19.69 s | 19.70 s | 3.774 / 1.960 / 1.936 | 1.948 | 47140 / 47216 / 47360 | 47140 / 245 / 209 | 0/2, 0/3, 0/3 | 2209196 |
| `demand_adm_np01` | 1 | 671088 | 42.08 s | 42.09 s | 6.038 / 2.163 / 2.165 | **2.164** | 67438 / 67438 / 67438 | 67438 / 0 / 0 | 2/0, 3/0, 3/0 | 3489476 |
| `demand_adm_np04` | 4 | 671088 | 20.09 s | 20.10 s | 4.280 / 1.531 / 1.531 | 1.531 | 61647 / 61647 / 61647 | 61647 / 0 / 0 | 2/0, 3/0, 3/0 | 2201396 |
| `verify_exact_np04` | 4 | 524288 | 19.78 s | 19.79 s | 3.910 / 1.970 / 1.949 | **1.960** | 47140 / 47216 / 47360 | 47140 / 245 / 209 | 0/2, 0/3, 0/3 | 2210436 |
| `verify_adm_np04` | 4 | 524288 | 18.83 s | 18.83 s | 4.311 / 1.521 / 1.518 | **1.520** | 61647 / 61647 / 61647 | 61647 / 0 / 0 | 2/0, 3/0, 3/0 | 2202952 |

Stamps (start → `restarted from` → first `begin`): `demand_exact_np01`
`1797030155.828` → `.198.366` → `.198.372`; `demand_exact_np04`
`1797030152.859` → `.172.552` → `.172.562`; `demand_adm_np01`
`1797030156.013` → `.198.089` → `.198.100`; `demand_adm_np04`
`1797030154.706` → `.174.798` → `.174.804`; `verify_exact_np04`
`1797030273.120` → `.292.903` → `.292.910`; `verify_adm_np04`
`1797030274.179` → `.293.006` → `.293.012`. The two setup definitions differ by
≤ 11 ms.

- **`verify_exact_np04`'s 1.960 s/step is 9.1 % under steve-profiling's
  2.157 s** (`sp/t3_cap/verify_np04`, same counters, cap 262144), beyond R7's
  3 % tie band. It is two samples, so T5 decides. `demand_exact_np04` gives
  1.948 s, so the two np-4 exact runs agree within 0.6 %.
- **Exact at np 1 is 3.627 s against steve-profiling's 4.585 s** (21 % less),
  with identical counters: the optimized Canopy's gain is larger at np 1.
- **Admissible is faster than exact in the steady state**: 1.520 against
  1.960 s at np 4 (1.29×), and 2.164 against 3.627 s at np 1 (1.68×), despite
  3× the M2L pairs and 10× the range-guard fallbacks. Its first step is slower
  (4.31 against 3.91 s at np 4; 6.04 against 4.91 s at np 1): the complete-
  octant tree costs more to set up. Its np-1 / np-4 steady ratio is 1.42,
  against exact's 1.85. These are three-step indications; T5 measures them.
- R4 did not present in three steps: `admissible` migrated on every non-setup
  evaluation (`maint_rebalance=0`), and `exact` rebalanced on every one, as in
  `## T2`.

Step 2002, cut after `minEdge`, all six runs:

```
demand_exact_np01: centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-3.89e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
demand_exact_np04: centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-3.89e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
demand_adm_np01:   centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-1.44e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
demand_adm_np04:   centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-1.33e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
verify_exact_np04: centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-3.66e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
verify_adm_np04:   centroid_z=+8.28938e-01 zmax=+1.07104e+00 volRel=-1.33e-15 max|S|=7.01937e-01 minQ=0.692 minEdge=0.000718
```

All six agree in `centroid_z`, `zmax`, `max|S|`, `minQ` and `minEdge`.
**Found by running:** `volRel` (roundoff, not compared) differs between
`verify_exact_np04` (−3.66e-15) and `demand_exact_np04` (−3.89e-15), though
the two have identical counters and neither cap binds. So `volRel`'s last
digits are not run-to-run reproducible on this binary at np 4, and T2's
`smoke_exact` = baseline `volRel` match was not guaranteed. This is
roundoff-level and changes no conclusion.

Limit inputs for T5j, per Approach, "Runs" (`-t = ceil((1.5 × (setup +
200 × s/step) + 600 s) / 60)` minutes, at least 15), setup to the first
`begin`; np 1 from the demand runs, np 4 from the verify runs (cap `C`):

| policy | np | setup | steady s/step | `-t` |
| --- | --- | --- | --- | --- |
| `exact` | 1 | 42.5 s | 3.627 s | ceil((1.5 × 767.9 + 600) / 60) = ceil(29.2) = **30 min** |
| `exact` | 4 (and 16) | 19.8 s | 1.960 s | ceil((1.5 × 411.8 + 600) / 60) = ceil(20.3) = **21 min** |
| `admissible` | 1 | 42.1 s | 2.164 s | ceil((1.5 × 474.9 + 600) / 60) = ceil(21.9) = **22 min** |
| `admissible` | 4 (and 16) | 18.8 s | 1.520 s | ceil((1.5 × 322.8 + 600) / 60) = ceil(18.1) = **19 min** |

All are ≤ 45 min, so np 1, 4 and 16 go to `pdebug` under the queue rule. The
formula's 200 × steady s/step leaves out the slower first step (+2–4 s), which
the 1.5× factor covers.

Cosmetic corrections to `tasks/steve-profiling2.md` (my authority, as the
prompt listed): `**Status:**` set to `IN PROGRESS`; the last "Current state"
bullet split, with a new bullet saying the args files exist (`56b97f8`), are
staged with the `t3_*.args` files, and that `sp2/t3_cap/` holds the six
launch logs; T3 **Do** 3 reworded to name `t3_verify_<policy>.args`.

Implementation choices (mine): the staged check files were written in full
with the Write tool and checked with non-comment `diff`s; the committed files
were generated from `profile.args` and checked the same way; the stage copies
were made with `cp` and checked with `cmp`. T3 compiles nothing, so the
clean-rebuild and clang-tidy steps do not apply. **Removes:** empty. No job was
cancelled or left running (`flux jobs` shows none active). No formatter was
run.

**Affects:** T5j — use `profile_exact.args` and `profile_admissible.args`
(cap 524288) and the `-t` table above: `exact` 30 min at np 1 and 21 min at np
4 and 16; `admissible` 22 min at np 1 and 19 min at np 4 and 16; np 32 and 64
at `-t 45m` in `pbatch` as the design says. T4 — its test inputs are in
`sp2/t3_cap/<tag>/`; each run has 3 samples (one `first`, two `steady`), every
counter non-negative, `v_owned_min = v_owned_max` at np 1, and the
`admissible` runs have `keys_built_max=0` and `maint_rebalance=0` on their
steady samples (so the per-np action fractions there are migrate 1.0,
rebalance 0.0). Each `rss.log` is empty, so `rss_kb` comes from the launch
log. T5 — R3 margin: `C − D` = 456,850 keys.

## T3 review

**Verdict:** Passed
**Reviewed:** `56b97f8^..a687622` (code-side: `56b97f8`, the two args files;
`a687622` is `tasks/`-only). No commit after `56b97f8` touches anything outside
`tasks/`.
**Evidence:** implementing session's jobs, output read (all four checks pass).
Flux accounting (`flux jobs -a`), script
`sp2/stage/jobs/sp_run.n1.pdebug-15m.flux` (its diff against the committed
`sp_run.flux` is the `--output` line alone):

| tag | job | state / rc | queue wait | run |
| --- | --- | --- | --- | --- |
| `demand_exact_np01` | `f3qNzo18PXJF` | CD / 0 | 0 s | 77.0 s |
| `demand_exact_np04` | `f3qNzoG4CHsd` | CD / 0 | 0 s | 45.9 s |
| `demand_adm_np01` | `f3qNzoXhWiLf` | CD / 0 | 0 s | 73.6 s |
| `demand_adm_np04` | `f3qNzonjFS3R` | CD / 0 | 1 s | 46.6 s |
| `verify_exact_np04` | `f3qP1hLWd5vX` | CD / 0 | 1 s | 47.6 s |
| `verify_adm_np04` | `f3qP1haxG69M` | CD / 0 | 1 s | 47.0 s |

Re-read here:

- Provenance: every job log echoes `spack_env = …/tuolumne_beatnik_profiling`,
  `4425v4b beatnik@develop`, and `exe md5 = a0a6e413…` for
  `sp2/stage/bin/profile_bubble`, whose md5 is still that value. The binary is
  T2's (reviewed); T3 changes no code. The verify jobs were submitted at
  15:04:13–14, after `56b97f8` (15:03:52).
- Completion: all six `[sp_run] <tag> rc=0 … end=done`, and each launch log
  carries a timestamped `### BEATNIK_PROFILE done np=<n> N=483074 steps=3`
  record matching the anchored test.
- Demand: each of the four demand logs has three `end` lines, all
  `demand_saturated=0`; `demanded_max` values are exactly the log's table
  (57572/57626/57600, 46967/46962/47086, 67438 ×3, 61647 ×3). `D` = 67,438;
  4D = 269,752; `C` = 2¹⁹ = 524,288 satisfies
  max(4D, 262,144) ≤ C ≤ 671,088. Config records show cap 671088 for the
  demand runs and 524288 for the verify runs, each with its own policy fields.
- Verify (passing direction): `grep -ci exceeded` = 0 on both launch logs;
  `fb_count_cap=0`, `overflow_clears_max=0`, `fb_dropped=0` on all three `end`
  lines of each.
- Failure direction: cited, as the criterion states, from
  `sp/t2_check/smoke.launch.log`: `op_cap_min=32768`, 24 `M2L op count
  exceeded` lines, `fb_count_cap` 1834924 / 1836200. Confirmed.
- Args files: `diff <(grep -v '^#' profile.args) <(grep -v '^#' profile_<policy>.args)`
  shows only the cap value (262144 → 524288) and the appended policy line, for
  both; each carries the SPDX block; each `cmp`s equal to its `sp2/stage/`
  copy. The staged `t3_demand_*` differ from `t2_*` only in `--steps` and the
  cap; `t3_verify_*` differ from the staged `profile_*` only in `--steps`.
- Do 4 numbers: peak `rss_kb` per launch log and the `-t` table's arithmetic
  (30, 21, 22, 19 min) reproduce.

`review_checks.py` over `56b97f8^..56b97f8`: no candidates. Scope is the
**Fill in** exactly. The **Do** 3 rewording in the design (verify args named
`t3_verify_<policy>.args`) is recorded in `## T3` and is a clarification, not a
departure. No prompt file `tasks/steve-profiling2_T3.md` remains. **Removes:**
nothing.

**Affects:** none (T4 and T5j may start).

## T4

**Commits:** `39aa83a` (the scripts: `parse_profile.py`, `plot_profile.py`,
`make_figures.sh`, `check_profile.py` changed; `phases_maintain_exact.json`,
`phases_maintain_admissible.json`, `compare_profile.py`, `make_compare.sh`
new), and the `tasks/`-only commit carrying T4's **DONE** and this section.
No job: every step is login-node post-processing of T3's and the baseline's
launch logs with `/usr/tce/bin/python3 -I`. Outputs in
`/p/lustre5/stewartj/beatnik/sp2/t4_check/`; nothing written under `sp/`.

Decisions, made before the session and recorded here as instructed:

- **Absent timer keys in the `maintain` set count as 0.** Canopy prints a key
  only once a run has hit it. `plot_profile.py` has an opt-in
  `--absent-as-zero`; `make_figures.sh` passes it for `maintain` only, and
  `compare_profile.py` applies the same rule to `maintain` only (by passing
  `absent_as_zero=True` to the shared `phase_row`). Every other set keeps the
  absent-key error. Both JSONs keep every row of the Approach table with
  identical labels. Measured presence (samples holding the key): the exact
  runs and the baseline never record `redistribute` or the admissible-only
  keys; the admissible runs never record `repartition`, `maint_key_snapshot`,
  `maint_compare_build` or `maint_key_diff`. Without the flag the maintain set
  fails as before: `error: timer key redistribute absent at np=1 state=first
  sample=1` (exact), `error: timer key repartition absent at np=1 state=first
  sample=1` (admissible), both rc 1.
- **`parse_profile.py` adds five columns:** `theta`, `ncrit`,
  `maintain_policy`, `complete_octants`, `empty_leaf_pairs`, read from the
  `config` record as `order` is, `unrecorded` where it lacks the field. They
  go into `profile_steps.csv` only (after `complete`); the timers and ranks
  CSVs are unchanged. `compare_profile.py`'s `theta`/`ncrit` refusal reads
  them.

Implementation choices (mine):

- `plot_profile.py`'s per-(np, state) bar loop moved, unchanged in
  arithmetic, into `phase_row(phases, total_keys, timers, ranks, evals,
  scaling, np, state, stat, absent_as_zero)`, which `plot_profile.main` and
  `compare_profile.py` both call: one definition of a bar. `phase_stats` takes
  `absent_as_zero`; when every key of a merged phase is absent it takes the
  sample's rank count from the keys it does hold.
- `make_figures.sh` checks the policy with an inline `python3 -I` reading
  `profile_steps.csv`: allowed is `{policy}`, plus `unrecorded` when the
  argument is `exact`. A bad third argument is a usage error (rc 2).
- `compare_profile.py` accepts the labels `baseline`, `exact`, `admissible`,
  each at most once and in that order, and maps them to the maintain JSON
  `exact`, `exact`, `admissible`; it also refuses a label whose
  `maintain_policy` column disagrees (baseline may be `unrecorded`). It refuses
  a field that is not one value within a dir, as well as one that differs
  between dirs. The cap note in every title is `m2l_op_count_cap differs:
  baseline 262144; exact np1 671088, np4 524288; admissible np1 671088, np4
  524288` on T4's inputs. `make_compare.sh` is one `compare_profile.py` call,
  which writes every figure. `step_wall.csv` gives steady and `first`
  speed-ups against baseline for every label and of admissible against exact.
- `check_profile.py` marks a `maintain` steady share outside [−1 %, +5 %] as
  `(outside band)` and still exits 0 (the docstring's "reported, not
  bounded"). The missing-series error is a `SystemExit` naming the key, np and
  results dir.
- The compare figures' minimum width is 10.5 in, after the first render
  clipped the cap note at 8 in.

### Do 1 — timer nesting, Canopy `d6df8a2`

Every key's enclosing key (`Canopy_Solver.hpp` unless named; `-` = no Canopy
enclosing key, so its parent is Beatnik's `ff_maintain`,
`src/Beatnik_FarFieldInterface.hpp:1592`, `:1643`, `:1663`):

| key | site | enclosed by |
| --- | --- | --- |
| `maint_rebuild_check` | `auto_maintain` `:646` | - |
| `setup_total` | `_full_setup` `:957` (escape ⇒ Rebuild `:656`; first evaluation via `setup`) | - |
| `builder_build` | `_full_setup` `:961`, `:976` | `setup_total` |
| `partition` | `_full_setup` `:968` (`TreePartitioner::partition`, `Canopy_TreePartitioner.hpp:1115-1126`), `:1006` (`refresh_ownership_for_current_tree`) | `setup_total` |
| `sort_by_leaf` | `_full_setup` `:985` | `setup_total` |
| `comm_plan_build` | `_full_setup` `:1019` | `setup_total` |
| `maint_key_snapshot` | `auto_maintain` `:684` | - |
| `maint_compare_build` | `auto_maintain` `:691` (`_builder.build` directly, not `builder_build`) | - |
| `maint_key_diff` | `auto_maintain` `:700` | - |
| `redistribute` | exact Migrate `:745` | - |
| `redistribute` | `_auto_maintain_admissible` `:900` | `maint_admissibility` |
| `maint_admissibility` | `_auto_maintain_admissible` `:888-911` | - |
| `maint_rebin` | `_rebin` `:869`, called at `:889` and `:906` | `maint_admissibility` |
| `builder_build` | admissible Rebalance `:920` | - |
| `repartition` | `_finish_topology_change` `:1049` (`TreePartitioner::repartition`, `Canopy_TreePartitioner.hpp:1151-1164`), `:1063` (refresh) | - |
| `builder_build` | `_finish_topology_change` `:1053`, `_finish_topology_stable` `:1094` (`_rekey_migrated`, which calls `_builder.rebin` directly, not `_rebin`, so no `maint_rebin` inside) | - |
| `sort_by_leaf` | `_finish_topology_change` `:1058`, `_sort_and_setup_kept` `:1154`, `_sort_and_refresh_kept` `:1180` | - |
| `comm_plan_build` | `_finish_topology_change` `:1067` | - |
| `maint_sweep_setup` | `_finish_topology_change` `:1074`, `_sort_and_setup_kept` `:1159`, `_sort_and_refresh_kept` `:1184` | - |
| `partition_graph` | `partition_cells`, `Canopy_TreePartitioner.hpp:429` (level-2 `_DETAILED`) | `partition` or `repartition` (both call `partition_cells`, `:1121`, `:1160`) |
| `partition_parmetis` | `partition_cells`, `Canopy_TreePartitioner.hpp:611` | `partition` or `repartition` |

`grep -rn` of each key over `../canopy/src` finds no other site: the sweep,
P2P and comm-plan setups inside `maint_sweep_setup` use none of the set's
keys, and `redistribute`, `partition`, `repartition` and
`refresh_ownership_for_current_tree` hold no set key (only
`partition_graph`/`partition_parmetis`, not in the set). `migrate_total` and
`rebalance_total` (`:508`, `:574`) are in the public `migrate()`/`rebalance()`
only, which `auto_maintain` does not call. So the Approach table is right: no
set lists an enclosing key beside its children (`setup_total` is not listed;
the admissible "Policy decision" is `maint_admissibility` less
`redistribute`). No JSON or table correction.

Two facts checked on the way: `_full_setup` calls `CANOPY_RESET_TIMERS()`
(`:955`), which clears `timer_registry()` only; `profile_bubble` reads
`Canopy::Profiling::timer_totals()` (`profile_bubble.cpp:137`), which
`reset_timers` leaves alone (`Canopy_Profiling.hpp:214-232`), so a mid-step
Rebuild does not drop the step's earlier Canopy time. And
`print_timing_table` returns at once with reporting off
(`Canopy_Profiling.hpp:475`; `profile_bubble.cpp:537` turns it off), so the
`CANOPY_PRINT_*` calls inside `ff_maintain` cost nothing.

### Do 2 — baseline re-parse

```
$ /usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/parse_profile.py --ranks \
    --out-dir /p/lustre5/stewartj/beatnik/sp2/t4_check/baseline \
    sp/runs/strong_np01 sp/runs/strong_np04 sp/runs/strong_np16 sp/runs/strong_np32_r2 sp/runs/strong_np64_r2
… 200/200 samples complete, 12400 timer rows, m2l_op_count_cap=262144   (each of the five)
real 0m6.3s
```

Run in one invocation (6.3 s; no splitting needed). The five sources are
those of `sp/results/profile_steps.csv` (200 rows each). Each CSV was
projected onto `sp/results/<csv>`'s own header (by name) into
`t4_check/shared/`, then compared:

```
$ cmp shared/profile_steps.csv  /p/lustre5/stewartj/beatnik/sp/results/profile_steps.csv
$ diff shared/profile_steps.csv /p/lustre5/stewartj/beatnik/sp/results/profile_steps.csv
$ cmp shared/profile_timers.csv  …/sp/results/profile_timers.csv
$ diff shared/profile_timers.csv …/sp/results/profile_timers.csv
$ cmp shared/profile_ranks.csv   …/sp/results/profile_ranks.csv
$ diff shared/profile_ranks.csv  …/sp/results/profile_ranks.csv
$ cmp baseline/profile_timers.csv …/sp/results/profile_timers.csv && echo timers-identical
timers-identical
$ cmp baseline/profile_ranks.csv  …/sp/results/profile_ranks.csv  && echo ranks-identical
ranks-identical
```

All six `cmp`/`diff` print nothing. New columns on all 1000 rows:
`theta=0.29999999999999999 ncrit=64 maintain_policy=unrecorded
complete_octants=unrecorded empty_leaf_pairs=unrecorded`.

### Do 3 — T3's runs, figures, checks, comparison

`parse_profile.py --ranks` of `t3_cap/demand_exact_np01` + `verify_exact_np04`
into `t4_check/exact/`, and `demand_adm_np01` + `verify_adm_np04` into
`t4_check/admissible/`: rc 0, 3/3 samples each, 198 (np 1) and 201 (np 4)
timer rows; config columns `exact 0 all` and `admissible 1 near_occupied`,
caps 671088 (np 1) and 524288 (np 4).

`make_figures.sh <dir> t4_check/figs/<config> <policy>` for exact (`exact`),
admissible (`admissible`) and the full baseline (`exact`, 31.8 s): rc 0 for
all three; `ls figs/<config>/*/fmm_strong_{first,steady}.{pdf,png,csv} | wc -l`
= 30 for each. `check_profile.py` rc 0 for all three, output in
`t4_check/check_profile_<config>.txt`.

`maintain` `other` / `ff_maintain`, from `check_profile.py`:

| config | state | np 1 | np 4 | np 16 | np 32 | np 64 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | first | 3.8 % | 4.1 % | 3.8 % | 2.6 % | 1.8 % |
| baseline | steady | 0.9 % | 1.1 % | 2.0 % | 2.3 % | 1.0 % |
| exact | first | 5.8 % | 8.9 % | | | |
| exact | steady | 0.1 % | **5.3 % (outside band)** | | | |
| admissible | first | 24.5 % | 24.4 % | | | |
| admissible | steady | 0.9 % | 3.2 % | | | |

Steady action fractions (migrate / rebalance / rebuild of steady
evaluations): exact 0.000 / 1.000 / 0.000 at np 1 and 4 (6 evaluations
each); admissible 1.000 / 0.000 / 0.000 at np 1 and 4; baseline 0.000 / 1.000
/ 0.000 at all five np (597 each). As T3 predicted.

**The exact np-4 steady excess (5.3 %) is a named untimed region.** Per rank,
sample 2 (sample 3 alike): `ff_maintain` is 0.7067, 0.7069, 0.7064, 0.7066 s
on ranks 0–3, equal to 0.3 ms, while the timed children sum to 0.6744,
0.7049, 0.6793, 0.6122 s. Rank 1, the slowest through `comm_plan_build` and
`maint_sweep_setup`, has `other` 2.0 ms (0.3 %); rank 3 waits 94 ms (13.4 %).
The first collective after the last timed child is `_fill_report`'s
`_rank_imbalance()` `MPI_Allreduce` (`Canopy_Solver.hpp:860` → `:828`),
untimed: the excess is the other ranks' wait there for rank 1, i.e. load
imbalance of `comm_plan_build` (min–max 126–153 ms per evaluation) surfacing
as `other`. At np 1 the same path gives 0.1 %. The `first` shares are not
bounded; their size under admissible (24 %) is `setup()`'s untimed tail inside
`setup_total` (sweep, P2P setups and `_init_auto_softening`, `:1015-1033`,
"not individually timed") plus solver construction (Beatnik `:1592-1593`),
heavier for the complete-octant tree.

Comparison: `t4_check/baseline_np01_04/` is `baseline/`'s three CSVs filtered
to np ∈ {1, 4} (400 / 24800 / 62000 data rows).

```
$ bash scripts/tuolumne/steve_profiling/make_compare.sh t4_check/baseline_np01_04 t4_check/exact t4_check/admissible t4_check/figures
wrote …/compare/step_wall.{pdf,png,csv}
wrote …/compare/beatnik_first.{pdf,png,csv}   … beatnik_steady, extended_first, extended_steady, maintain_first, maintain_steady
wrote …/compare/maintain_actions.{pdf,png,csv}
rc=0
```

24 files; every CSV holds np 1 and 4. `step_wall.csv`:

| np | label | first s | steady median s | steady speed-up vs baseline | admissible vs exact (steady / first) |
| --- | --- | --- | --- | --- | --- |
| 1 | baseline | 5.374 | 4.306 | 1.000 | |
| 1 | exact | 4.908 | 3.627 | 1.187 | |
| 1 | admissible | 6.038 | 2.164 | 1.990 | 1.676 / 0.813 |
| 4 | baseline | 3.934 | 2.139 | 1.000 | |
| 4 | exact | 3.910 | 1.960 | 1.092 | |
| 4 | admissible | 4.311 | 1.520 | 1.408 | 1.290 / 0.907 |

Steady `maintain` bars (ms per evaluation), np 4: comm-plan build 150.3
(baseline), 143.5 (exact), 0 (admissible); sweep setup 38.7 / 36.7 / 0.06;
repartition 28.7 / 25.7 / 0; policy decision 14.7 / 15.4 / 2.2; tree build /
re-key 11.2 / 0.73 / 0; redistribute 0 / 0 / 2.3.

### Do 4 — failure directions

```
$ bash scripts/tuolumne/steve_profiling/make_figures.sh t4_check/exact t4_check/fail_figs admissible
error: maintain policy mismatch: /p/lustre5/stewartj/beatnik/sp2/t4_check/exact/profile_steps.csv has maintain_policy ['exact'], but the argument is 'admissible' (allowed: ['admissible'])
rc=1          (fail_figs not created)
$ /usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/compare_profile.py --run baseline=t4_check/baseline_np01_04 \
    --run exact=t4_check/exact_ncrit32 --run admissible=t4_check/admissible --out-dir t4_check/fail_compare
error: inputs differ in ncrit: baseline=64, exact=32, admissible=64
rc=1          (fail_compare not created)
```

`exact_ncrit32/` is `exact/` with `profile_steps.csv`'s `ncrit` set to 32 on
all six rows (timers and ranks CSVs `cmp`-equal).

Prompt checks: `bash -n` passes on `make_figures.sh` and `make_compare.sh`;
`python3 -I -m py_compile` passes on all four `.py` files. `grep -n '\[0\])'
check_profile.py` prints nothing (the `[0]` defaults at the old `:131-132` are
gone). A results dir with the steady `ilist_s4_op_table_build` rows removed
gives `error: no steady sample of ilist_s4_op_table_build at np 1 in …`, rc 1
(dir deleted after). `grep -L SPDX-License-Identifier compare_profile.py
make_compare.sh` prints nothing. `grep -n 'import plot_profile\|from
plot_profile' compare_profile.py` → `:56`, `:57`. No other caller of
`make_figures.sh` in the repository outside `tasks/` and `reports/`. Formatter
not run.

**Found by running:**

- Under the optimized Canopy, "Tree build / re-key" in a steady exact
  evaluation is 0.41 ms at np 1 against the baseline's 19.5 ms (`_rekey_migrated`
  rebins rather than rebuilds), but comm-plan build (481 against 483 ms at np 1)
  and sweep setup are unchanged or larger: exact's `maintain` still spends
  ≈ 75 % of `ff_maintain` in `comm_plan_build`. Admissible skips both entirely
  on Migrate steps (`maintain` 5–8 ms per evaluation against ≈ 640 ms at np 1).
- Admissible's `ff_diagnostics` (phase set `beatnik`) is 212 ms per evaluation
  at np 1 against exact's 65 ms (np 4: 92 against 17 ms). Three-step data;
  T5 should name it in the phases that moved.

**Removes:** `check_profile.py`'s 0-for-missing defaults — done. No job
submitted or running.

**Affects:** T5 — `make_figures.sh` now takes a third argument: `exact` for
the baseline and exact labels, `admissible` for admissible (T5 Do 3). The
baseline re-parse T5 Do 2 asks for already exists, equal on every shared
column, in `sp2/t4_check/baseline/`. In the steady `maintain` figures, `other`
under exact at np ≥ 4 includes the ranks' wait at `_fill_report`'s untimed
`MPI_Allreduce`, so it grows with `comm_plan_build` imbalance; read it as
imbalance, not as an untimed phase. Admissible's `ff_diagnostics` cost
(above) belongs in the comparison's "phases that moved". No nesting
correction, so the `maintain` figures mean what the Approach table says.

## T4 review

**Verdict:** Passed
**Reviewed:** `39aa83a^..7c13fa5` (code: `39aa83a`, the eight files under
`scripts/tuolumne/steve_profiling/`; `7c13fa5` is `tasks/`-only).
**Evidence:** no job exists or is needed: the criterion is login-node
post-processing of T3's launch logs (`sp2/t3_cap/`) and the baseline's
(`sp/runs/`). The review re-ran every step at `7c13fa5` with
`/usr/tce/bin/python3 -I` into a scratch directory, independent of
`sp2/t4_check/`:

- Step 2: `parse_profile.py --ranks` over the five baseline run dirs (absolute
  paths, as `sp/results/` records `source`), each CSV projected by name onto
  `sp/results/<csv>`'s header: `cmp` prints nothing for `profile_steps`,
  `profile_timers` and `profile_ranks`; the timers CSV is byte-identical
  unprojected. The five new columns read
  `0.29999999999999999,64,unrecorded,unrecorded,unrecorded` on all 1000 rows.
- Step 3: the re-parsed `exact/` and `admissible/` `profile_steps.csv` `cmp`
  equal to `t4_check/`'s. `make_figures.sh` rc 0 for exact (`exact`),
  admissible (`admissible`) and the full baseline (`exact`, 32 s), 30 files
  each. `check_profile.py` rc 0 on all three; the `maintain` `other` shares
  and action fractions are exactly the log's `## T4` table (exact steady np 4
  5.3 % `(outside band)`, the only one outside). The np-1/4 baseline filter
  `cmp`s equal to `t4_check/baseline_np01_04/`. `make_compare.sh` rc 0, 24
  files, every CSV holding np 1 and 4; `step_wall.csv` and
  `maintain_actions.csv` match the log's numbers; `maintain_steady.png`
  inspected (three bars per phase, cap note in the title).
- The 5.3 % excess: per-rank `ff_maintain` against the summed JSON keys at
  exact np 4, steady samples 2 and 3, reproduces the log (rank 1 `other`
  0.3 %, rank 3 13.3–13.4 %, `ff_maintain` equal across ranks to 0.3 ms).
  `Canopy_Solver.hpp:860` calls `_rank_imbalance()`, whose `MPI_Allreduce` is
  at `:828`, outside any timer: the named untimed region holds.
- Step 4 (failure direction): `make_figures.sh <exact> … admissible` rc 1,
  `error: maintain policy mismatch: …`, output dir not created;
  `compare_profile.py` with `ncrit` set to 32 rc 1, `error: inputs differ in
  ncrit: baseline=64, exact=32, admissible=64`, output dir not created. Also
  checked: an admissible dir passed as `exact=` is refused naming
  `maintain_policy` (rc 1); a bad policy argument is a usage error (rc 2); a
  results dir without steady `ilist_s4_op_table_build` gives `error: no steady
  sample of ilist_s4_op_table_build at np 1 in …` (rc 1).
- Nesting record: the cited `Canopy_Solver.hpp` sites spot-checked at
  `d6df8a2` (`:646` escape check, `:888-911` `maint_admissibility` enclosing
  `_rebin` and `redistribute` at `:900`, `:828`/`:860`) agree.

`review_checks.py` over the range: no candidates. Scope is the **Fill in**
exactly. Conventions: SPDX on both new `.py`/`.sh` files (JSONs exempt);
`compare_profile.py` imports `plot_profile` (`:56-58`) and computes every bar
through the shared `phase_row`; Python runs as `python3 -I`, adding only its
own directory; `--absent-as-zero` is opt-in and passed for `maintain` only;
`bash -n` passes on both shell scripts. **Removes:** `check_profile.py`'s
`[0]` defaults are gone (`git grep '\[0\])'` empty), replaced by a
`SystemExit` naming the series. Nothing made dead: `phase_stats` is still
called (now from `phase_row`), and no other caller of `make_figures.sh`
exists outside `tasks/`. The departures from **Do** (`phase_row` extraction,
label order, `(outside band)` marking) are recorded under `## T4`
"Implementation choices". No prompt file `tasks/steve-profiling2_T4.md`
remains.

**Affects:** none (T5 may start once T5j's runs end; T4's own **Affects**
on T5 stands).

## T5j

**Commits:** the one `tasks/`-only commit carrying this section and T5j's
**DONE** in `tasks/steve-profiling2.md`. No code changed. The binary under
test is T2's staged `bin/profile_bubble` (md5
`a0a6e413c38047af16862e4929db0757`, built from `1a05df2`). Nothing was
compiled and **Removes:** is empty, so the clean-rebuild and clang-tidy steps
do not apply.

**Jobs:** submitted 2026-12-11 15:27 PT from the repository root through
`$TASKLOOP_SUBMIT`. Stage `/p/lustre5/stewartj/beatnik/sp2/stage/`; args
`sp2/stage/profile_exact.args` (`exact_*`) and
`sp2/stage/profile_admissible.args` (`adm_*`), both cap 524288 and
`--steps 200`; restart
`/p/lustre5/stewartj/beatnik/rb/restart/split4/checkpoint_t00003p000000_step0002001.h5`.
Paths below are under `/p/lustre5/stewartj/beatnik/`; job copies are in
`sp2/stage/jobs/`.

| job ID | tag | np | job copy | nodes | queue | `-t` | output | job log | staged dir | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f3qPCLuK7JbR` | `exact_np01` | 1 | `sp_run.n1.pdebug-30m.flux` | 1 | pdebug | 30m | `sp2/runs/exact_np01/exact_np01.launch.log` | `sp2/logs/sp_run.f3qPCLuK7JbR.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCMAXDwGb` | `exact_np04` | 4 | `sp_run.n1.pdebug-21m.flux` | 1 | pdebug | 21m | `sp2/runs/exact_np04/exact_np04.launch.log` | `sp2/logs/sp_run.f3qPCMAXDwGb.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCMSSrDqR` | `exact_np16` | 16 | `sp_run.n4.pdebug-21m.flux` | 4 | pdebug | 21m | `sp2/runs/exact_np16/exact_np16.launch.log` | `sp2/logs/sp_run.f3qPCMSSrDqR.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCNW6kMZ9` | `exact_np32` | 32 | `sp_run.n8.pbatch-45m.flux` | 8 | pbatch | 45m | `sp2/runs/exact_np32/exact_np32.launch.log` | `sp2/logs/sp_run.f3qPCNW6kMZ9.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCNkVRPDH` | `exact_np64` | 64 | `sp_run.n16.pbatch-45m.flux` | 16 | pbatch | 45m | `sp2/runs/exact_np64/exact_np64.launch.log` | `sp2/logs/sp_run.f3qPCNkVRPDH.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCMhT6xFq` | `adm_np01` | 1 | `sp_run.n1.pdebug-22m.flux` | 1 | pdebug | 22m | `sp2/runs/adm_np01/adm_np01.launch.log` | `sp2/logs/sp_run.f3qPCMhT6xFq.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCMyi15V9` | `adm_np04` | 4 | `sp_run.n1.pdebug-19m.flux` | 1 | pdebug | 19m | `sp2/runs/adm_np04/adm_np04.launch.log` | `sp2/logs/sp_run.f3qPCMyi15V9.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCNE6g79H` | `adm_np16` | 16 | `sp_run.n4.pdebug-19m.flux` | 4 | pdebug | 19m | `sp2/runs/adm_np16/adm_np16.launch.log` | `sp2/logs/sp_run.f3qPCNE6g79H.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCP2R3fn7` | `adm_np32` | 32 | `sp_run.n8.pbatch-45m.flux` | 8 | pbatch | 45m | `sp2/runs/adm_np32/adm_np32.launch.log` | `sp2/logs/sp_run.f3qPCP2R3fn7.log` | `sp2/stage/` | pending: read by T5 |
| `f3qPCPJiuma7` | `adm_np64` | 64 | `sp_run.n16.pbatch-45m.flux` | 16 | pbatch | 45m | `sp2/runs/adm_np64/adm_np64.launch.log` | `sp2/logs/sp_run.f3qPCPJiuma7.log` | `sp2/stage/` | pending: read by T5 |

Submission order: the six pdebug jobs, then the four pbatch. Each `--purpose`
was `steve-profiling2 T5j: 200-step <policy> profile at np <n> (<tag>)`. All
ten returned rc 0 on the first try; no cancellation.

Acceptance, `flux jobs --no-header -o "{id.f58} {name} {status} {nnodes} {queue} {duration}" <ids…>`:

```
f3qPCLuK7JbR sp_run SCHED 1 pdebug 1800.0
f3qPCMAXDwGb sp_run SCHED 1 pdebug 1260.0
f3qPCMSSrDqR sp_run SCHED 4 pdebug 1260.0
f3qPCNW6kMZ9 sp_run SCHED 8 pbatch 2700.0
f3qPCNkVRPDH sp_run SCHED 16 pbatch 2700.0
f3qPCMhT6xFq sp_run SCHED 1 pdebug 1320.0
f3qPCMyi15V9 sp_run SCHED 1 pdebug 1140.0
f3qPCNE6g79H sp_run SCHED 4 pdebug 1140.0
f3qPCP2R3fn7 sp_run SCHED 8 pbatch 2700.0
f3qPCPJiuma7 sp_run SCHED 16 pbatch 2700.0
```

Each matches its row: nodes, queue, and limit (30m = 1800 s, 21m = 1260 s,
22m = 1320 s, 19m = 1140 s, 45m = 2700 s).

**Decisions** (made before this session; recorded as instructed):

- Limits and queues are `## T3`'s table, unchanged: pdebug for every run with
  `-t` ≤ 45m and np ≤ 16 (np 16 on 4 nodes in pdebug, as steve-profiling's
  np-16 run), pbatch at 45m for np 32 and 64. Eight job copies, since both
  policies share the two pbatch copies.
- Args `sp2/stage/profile_exact.args` for `exact_*`,
  `sp2/stage/profile_admissible.args` for `adm_*`; nothing edited, restaged or
  rebuilt; no code change; no `spack install` in any env.
- Restart is the split4 checkpoint above; outputs `sp2/runs/<tag>/`.
  `sp2/runs/` did not exist before submission, so no tag directory was
  overwritten.
- The jobs are not waited on; T5 reads their output.

**Pre-submit checks** (all passed):

1. Staged binaries against `COMMIT` and the profiling prefix
   (`/usr/WS2/stewartj/spack/opt/spack/linux-zen4/beatnik-develop-4425v4bigozj2xlxcx7tsu4oyl72zjmj/bin/`):
   ```
   a0a6e413c38047af16862e4929db0757  /p/lustre5/stewartj/beatnik/sp2/stage/bin/profile_bubble
   68d2882e1279136cbbbfd48051b96472  /p/lustre5/stewartj/beatnik/sp2/stage/bin/adaptive_mesh_bubble
   a0a6e413c38047af16862e4929db0757  <prefix>/bin/profile_bubble
   68d2882e1279136cbbbfd48051b96472  <prefix>/bin/adaptive_mesh_bubble
   ```
   Both pairs equal the md5s `sp2/stage/COMMIT` records.
2. Restart md5, run in `rb/restart/` (`grep` of the file's line in `MD5SUMS`
   piped to `md5sum -c -`):
   ```
   split4/checkpoint_t00003p000000_step0002001.h5: OK
   ```
3. `cmp sp2/stage/profile_<policy>.args scripts/tuolumne/steve_profiling/profile_<policy>.args`
   for `exact` and `admissible`: no output, rc 0 for both.
4. `flux jobs` (active jobs): header only, so no install and no other job of
   this design was active.

**Job copies.** Each was `cp`'d from the committed `scripts/tuolumne/sp_run.flux`
into `sp2/stage/jobs/` and its directive lines changed with the editor tool
(the guard rejects `sed -i` on lustre files). `diff scripts/tuolumne/sp_run.flux <copy>`:

```
=== n1.pdebug-30m
5,6c5,6
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
---
> # flux: -t 30m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
=== n1.pdebug-21m
5,6c5,6
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
---
> # flux: -t 21m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
=== n4.pdebug-21m
3c3
< # flux: --nodes=1
---
> # flux: --nodes=4
5,6c5,6
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
---
> # flux: -t 21m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
=== n8.pbatch-45m
3c3
< # flux: --nodes=1
---
> # flux: --nodes=8
5,7c5,7
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
< # flux: -q pdebug
---
> # flux: -t 45m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
> # flux: -q pbatch
=== n16.pbatch-45m
3c3
< # flux: --nodes=1
---
> # flux: --nodes=16
5,7c5,7
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
< # flux: -q pdebug
---
> # flux: -t 45m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
> # flux: -q pbatch
=== n1.pdebug-22m
5,6c5,6
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
---
> # flux: -t 22m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
=== n1.pdebug-19m
5,6c5,6
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
---
> # flux: -t 19m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
=== n4.pdebug-19m
3c3
< # flux: --nodes=1
---
> # flux: --nodes=4
5,6c5,6
< # flux: -t 15m
< # flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
---
> # flux: -t 19m
> # flux: --output=/p/lustre5/stewartj/beatnik/sp2/logs/{{name}}.{{jobid}}.log
```

`bash -n` passed on all eight. T2's `sp_run.n1.pdebug-15m.flux` is left in
place.

**Wait estimate: 610 min.** The pbatch pair dominates. At submission pbatch
had 1000+ pending jobs (the listing cap) and 226 running; the 19 running
pbatch jobs of 8 or more nodes had waited a mean of 560 min from submit to
start (median 24 min, so the mean is driven by a few long waits). The user's
own pbatch history is steve-profiling's: its T5j np-32/np-64 pair waited
about 37.4 h (2026-12-02 12:50 → 2026-12-04 02:12/02:23), and two 8/16-node
jobs on 2026-12-04 waited 2.7 h and 7.9 h. pdebug had 17 pending and recent
pdebug jobs started within about 1 s. Estimate: 560 min mean queue + 45 min
limit = 605 min, rounded up to 610 min. A repeat of steve-profiling's
37.4 h is possible (R5).

**Affects:** T5 starts when all ten jobs end; the pdebug six should finish
within the hour, the pbatch four may queue for many hours (R5).

## T5j review

**Verdict:** Passed
**Reviewed:** `c1a96d3` (`tasks/`-only; T5j is a submit task with no code
commit). The binary under test is T2's staged `profile_bubble` (md5
`a0a6e413…`, T1r's source `1a05df2`).
**Evidence:** submit task, verified without a verification job (review-task
§4). The scheduler knows all ten IDs on the `**Jobs:**` table. `flux jobs -a`
at review time, all submitted 2026-12-11 15:27:35–15:27:40:

| tag | job | state / rc | nodes | queue | limit | queue wait | run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `exact_np01` | `f3qPCLuK7JbR` | CD / 0 | 1 | pdebug | 1800 s | 106 s | 13.0 min |
| `exact_np04` | `f3qPCMAXDwGb` | F / 1 | 1 | pdebug | 1260 s | 106 s | 3.1 min |
| `exact_np16` | `f3qPCMSSrDqR` | CD / 0 | 4 | pdebug | 1260 s | 105 s | 5.4 min |
| `exact_np32` | `f3qPCNW6kMZ9` | CD / 0 | 8 | pbatch | 2700 s | 31 s | 5.0 min |
| `exact_np64` | `f3qPCNkVRPDH` | CD / 0 | 16 | pbatch | 2700 s | 30 s | 5.8 min |
| `adm_np01` | `f3qPCMhT6xFq` | CD / 0 | 1 | pdebug | 1320 s | 105 s | 9.9 min |
| `adm_np04` | `f3qPCMyi15V9` | F / 1 | 1 | pdebug | 1140 s | 104 s | 3.6 min |
| `adm_np16` | `f3qPCNE6g79H` | CD / 0 | 4 | pdebug | 1140 s | 103 s | 4.8 min |
| `adm_np32` | `f3qPCP2R3fn7` | CD / 0 | 8 | pbatch | 2700 s | 30 s | 4.4 min |
| `adm_np64` | `f3qPCPJiuma7` | F / 1 | 16 | pbatch | 2700 s | 29 s | 35.4 min |

Each row's nodes, queue and limit equal the log's `## T5j` table, and the
limits equal `## T3`'s "Limit inputs for T5j" (30, 21, 22, 19 min; np 16 takes
np 4's figure; np 32/64 at 45 min in pbatch). The queue rule holds (pdebug only
for `-t` ≤ 45m and np ≤ 16). `sp2/stage/COMMIT` names the profiling clone at
`9c22369` (= `1a05df2` outside `tasks/`, as T2's review established) and the
staged md5s `a0a6e413…`/`68d2882e…`; every job log echoes those md5s and the
restart md5. `diff` of each of the eight new copies in `sp2/stage/jobs/`
against `scripts/tuolumne/sp_run.flux` shows only `--nodes`, `-t`,
`--output` (`sp2/logs/`) and `-q`, re-run here and equal to the log's paste.
`grep -nE 'beatnik_exe|rev-parse|/view' scripts/tuolumne/sp_run.flux` prints
nothing. Nothing was built, so there is no build to be clean.

`review_checks.py` was not run: the range is `tasks/`-only. Scope: no file
outside `tasks/` changed, matching **Fill in** ("nothing in the tree").
**Removes** is empty. No prompt file `tasks/steve-profiling2_T5j.md` remains.

Whether the jobs pass is T5's question, not this review's. Their outcomes, read
from the job and launch logs, are recorded for T5:

1. [follow-up] Seven runs ended `end=done`: `exact_np{01,16,32,64}` and
   `adm_np{01,16,32}`.
2. [follow-up] **Both np-4 runs crashed with a GPU memory access fault**, not a
   cap. `exact_np04`: `Memory access fault by GPU node-4 … Reason: Unknown.`
   right after `begin … sample=56 step=2057`, then `Command terminated by signal
   6` (rank 0, Exit 134), at wall 162 s of a 577 s cap; 55 `end` records.
   `adm_np04`: the same fault (`GPU node-5`) after `begin … sample=89
   step=2090` (rank 1, Exit 134), wall 190 s of 456 s; 88 `end` records. The
   two core files in the repository root, `tuolumne1043-profile_bubble-*.core`
   and `tuolumne1031-profile_bubble-*.core`, are from these hosts. Neither
   T2's nor T3's np-4 runs (3 steps) reached these steps. This is a defect for
   T5 to diagnose (T5 Do 1, "a run that ended `failure`"), not a limit to
   raise.
3. [follow-up] **`adm_np64` hung before its first record** and was killed at
   its 45-min limit (`type=timeout … resource allocation expired`, rc 255). The
   launch log ends at the `mpibind` lines: no `restarted from`, no `config`,
   0 `end` records. Raising `-t` will not help a hang.
4. [follow-up] **`sp_run.flux` labels the two crashes `end=cap`.** Its cap test
   (`scripts/tuolumne/sp_run.flux:203`, `grep -qE 'type=timeout|expired'`)
   matches flux-shell's crash line `exited (Exit 134) and exit-timeout=30s has
   expired`, so any task crash that waits out `exit-timeout` reads as a cap
   kill. T5 Do 1 resubmits `cap` runs with `-t` raised by half; applied
   literally, it would rerun `exact_np04` and `adm_np04` unchanged. T5 should
   classify by the launch log (fault and signal 6 → failure). The test predates
   T5j (T1 changed only `:207`).

**Affects:** T5 — follow-ups 2–4: three of ten runs have no complete data; the
np-4 crashes and the np-64 hang are defects for T5 Do 1, and the `end=cap`
labels on the np-4 jobs are misclassified crashes.

## T5

**Commits:** `1410753` (`sp_run.flux`: cap test and diagnostics), and the
`tasks/`-only commit carrying this section, T5's **DONE** and the amended T5
entry in `tasks/steve-profiling2.md`. `reports/steve_profiling2/` is
untracked. T5 was finished on 2026-12-14 by a second session, from the
handoff `tasks/complete-steve-profiling2-T4.md`, after `adm_np64_r2` ended.

**Jobs:** submitted 2026-12-14 09:43 PT through `$TASKLOOP_SUBMIT`. Job copies
are in `sp2/stage/jobs/`, new copies of `sp_run.flux` at `1410753`; T5j's
copies are untouched. Output goes to `sp2/runs/<tag>/` and job logs to
`sp2/logs/sp_run.<jobid>.log`, all under `/p/lustre5/stewartj/beatnik/`.

- `exact_np04_r2`: `f3qvT9uFoECX`, `sp_run.n1.pdebug-21m.r2.flux`,
  `sp2/runs/exact_np04_r2/`. COMPLETED, rc 0, `end=done`, wall 406.8 s,
  tuolumne1027.
- `adm_np04_r2`: `f3qvTAAu7efZ`, `sp_run.n1.pdebug-19m.r2.flux`,
  `sp2/runs/adm_np04_r2/`. COMPLETED, rc 0, `end=done`, wall 309.7 s,
  tuolumne1023.
- `adm_np64_r2`: `f3qvTASshuo5`, `sp_run.n16.pbatch-45m.r2.flux`,
  `sp2/runs/adm_np64_r2/`. COMPLETED, rc 0, `end=done`, wall 241.1 s,
  16 nodes from tuolumne1337. It queued in pbatch until 13:06:36 PT and ran
  4.4 min.

Decisions (from the T5 prompt, recorded as settled):

- **The cap test was fixed before any rerun.** Only the scheduler's own
  `type=timeout`, or `wall ≥ CAP_DETECT`, counts as a cap, so a task crash
  reads `end=failure`. Committed with `bash -n` passing; every rerun's job copy
  is a new copy of the fixed script.
- **Each incomplete run is rerun exactly once, unchanged.** Same staged binary,
  args file, restart, nodes, queue and `-t` as T5j's row. The np-4 faults are a
  defect, not a cap, so `-t` was not raised.
- **Diagnostics live in `sp_run.flux` itself and change no computation and no
  timed wall.** No `AMD_SERIALIZE_*` and no extra synchronization in the step.
- **A rerun that completes replaces the original at that point.** If one fails
  the same way again:
  - np 4 uses the partial samples, from whichever run has more;
  - a repeated np-64 hang leaves `admissible` without np 64;
  - either way, the failure gets a `Known_issues.md` entry and a
    `tasks/sp2-*.md` design doc.
- **The baseline is re-parsed into `sp2/results/baseline/`.**
- **`make_figures.sh` policy argument:** `exact` for `baseline` and `exact`,
  `admissible` for `admissible`.

**Cap-test check (exit criterion).** I extracted `sp_classify` from
`sp_run.flux` at `1410753` and ran it on the T5j launch logs with their logged
walls and bounds. `exact_np04` (wall 162.1 s, `CAP_DETECT` 577 s; the log has
two `expired` lines) gives `failure 0`. `adm_np64` (wall 2101.0 s, bound
2016 s; carries `job.exception f7u7HB8b type=timeout`) gives `cap 1`, and still
gives `cap 1` with wall 0, so the timeout line alone suffices.
`exact_np04_r2` gives `done 0`. `bash -n scripts/tuolumne/sp_run.flux` passes,
and `grep -c expired scripts/tuolumne/sp_run.flux` is 0 (**Removes:**).

**Diagnostics added (`1410753`) and what they showed so far.**

- **Core dumps:** the core limit is raised to the hard limit, and the launch
  runs from `<out>`, so the relative `core_pattern` `%h-%e-%p.core` writes
  cores there.
- **Fault reporting:** `HSA_ENABLE_VM_FAULT_MESSAGE=1` and
  `HSA_ENABLE_QUEUE_FAULT_MESSAGE=1`, and HIP error-only logging
  (`AMD_LOG_LEVEL=1`).
- **Start-up marks:** `flux run -vvv` and `MPICH_VERSION_DISPLAY=1`.
- **Start-up watchdog:** 300 s. If no `restarted from` line appears in time,
  it writes `eu-stack` snapshots per node to `<out>/stacks.<n>.<host>.txt`.
- **What the np-4 reruns showed:**
  - nothing to diagnose: no fault, no core, and the watchdog did not fire;
  - `restarted from` came 14.3 s (`exact`) and 13.5 s (`adm`) after the MPI
    version line, and about 19 s after launch;
  - the `-vvv` event marks are in each launch log.
- **What the np-64 rerun showed:** the hang did not recur.
  - `restarted from` came 13.2 s after the run's start stamp, so the 300 s
    watchdog never fired and wrote no `stacks.*` file. There is no core and
    no fault line.
  - The `-vvv` marks show an immediate allocation (`selection_type
    immediate`), `exec.shell.init` on 16 shells, `MPI VERSION` (Cray MPICH
    9.0.1.498) at 7.3 s, and `BEATNIK_PROFILE config` right after
    `restarted from`.
  - The HIP error-only logging prints one `hip_fatbin.cpp:566 … No
    compatible code objects found for: gfx942:sramecc+:xnack+` line per rank
    (64). `adm_np04_r2` has the same line, one per rank (4), and the run
    completes, so it is benign. T5j's runs do not show it because they ran
    without `AMD_LOG_LEVEL=1`. Every rank also prints two `libz.so.1: no
    version information` loader warnings (128 here, 8 at np 4).
  - T5j's `adm_np64` hang (`f3qPCPJiuma7`, no `restarted from` line in
    2101 s) is therefore one occurrence with no stacks. Nothing in this rerun
    explains it. No `Known_issues.md` entry and no
    `tasks/sp2-np64-hang.md` are written, per the decision for a rerun that
    completes.

**Run table.** The T5j rows come from `reports/steve_profiling2/audit_t5j.md`
and the rerun rows from `audit_r2_np04.md` and `audit_r2_np64.md`, all
written by `reports/steve_profiling2/audit_runs.py`.

| tag | job | rc | end | samples (last step) | setup s | steady s/step | peak rss_kb | max op_cache_size_max | fb_count_cap | exceeded | GPUs distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exact_np01` | `f3qPCLuK7JbR` | 0 | done | 200 (2201) | 40.4 | 3.559 | 3489736 | 58302 | 0 | 0 | yes |
| `exact_np04` | `f3qPCMAXDwGb` | 134 | failure (fault, signal 6; logged cap) | 55 (2056) | 19.4 | 2.006 (partial) | 2204188 | 48761 | 0 | 0 | yes |
| `exact_np04_r2` | `f3qvT9uFoECX` | 0 | done | 200 (2201) | 19.5 | 1.876 | 2209760 | 50153 | 0 | 0 | yes |
| `exact_np16` | `f3qPCMSSrDqR` | 0 | done | 200 (2201) | 15.4 | 1.353 | 2503032 | 49082 | 0 | 0 | yes |
| `exact_np32` | `f3qPCNW6kMZ9` | 0 | done | 200 (2201) | 13.8 | 1.254 | 2085496 | 56248 | 0 | 0 | yes |
| `exact_np64` | `f3qPCNkVRPDH` | 0 | done | 200 (2201) | 13.0 | 1.373 | 1868556 | 57933 | 0 | 0 | yes |
| `adm_np01` | `f3qPCMhT6xFq` | 0 | done | 200 (2201) | 44.1 | 2.552 | 3489736 | 67652 | 0 | 0 | yes |
| `adm_np04` | `f3qPCMyi15V9` | 134 | failure (fault, signal 6; logged cap) | 88 (2089) | 19.5 | 1.549 (partial) | 2157860 | 61647 | 0 | 0 | yes |
| `adm_np04_r2` | `f3qvTAAu7efZ` | 0 | done | 200 (2201) | 19.4 | 1.449 | 2666632 | 62605 | 0 | 0 | yes |
| `adm_np16` | `f3qPCNE6g79H` | 0 | done | 200 (2201) | 16.3 | 1.231 | 2422652 | 60920 | 0 | 0 | yes |
| `adm_np32` | `f3qPCP2R3fn7` | 0 | done | 200 (2201) | 13.0 | 1.213 | 2511924 | 60619 | 0 | 0 | yes |
| `adm_np64` | `f3qPCPJiuma7` | 255 | cap (start-up hang, 0 records) | 0 | — | — | — | — | — | 0 | yes |
| `adm_np64_r2` | `f3qvTASshuo5` | 0 | done | 200 (2201) | 13.2 | 1.104 | 2937724 | 60028 | 0 | 0 | yes (16 nodes) |

The `width_changes` and `overflow_clears` totals are 0 in every run.
`adm_np04_r2`'s job log interleaves two ranks' `rss_kb` lines
(`rss_kb=rss_kb=2301348`), so one rank's `/usr/bin/time` peak is lost.
`rss.log` peaks at 2577952. `adm_np64_r2`'s job log interleaves two pairs of
lines the same way, but its launch log holds all 64 values, so its peak is
complete.

**The np-64 hang did not recur.** `adm_np64_r2` ran all 200 steps
(2002–2201). Its job log echoes exe md5 `a0a6e413c38047af16862e4929db0757`,
COMMIT `9c22369` and restart md5 `ed1d743881227ea607981f84aaa93ea7`. Its 16
shells each give tasks 0–3 GPUs 0, 1, 2 and 3, and the task exit shows
`"signaled":0,"exitcode":0`. It replaces `adm_np64` at np 64.

**The np-4 GPU fault did not recur.** Both np-4 reruns ran all 200 steps
(2002–2201) on GPUs 0–3, with no `Memory access fault` line and task exit
`"signaled":0,"exitcode":0`. Their provenance matches: exe md5
`a0a6e413c38047af16862e4929db0757`, COMMIT `9c22369`, restart md5
`ed1d743881227ea607981f84aaa93ea7`. They replace the originals at np 4, so
neither a `Known_issues.md` entry nor `tasks/sp2-np4-gpu-fault.md` is written
for np 4.

**Parse and figures.**

- `sp2/results/baseline/`: its three CSVs `cmp` equal to `sp2/t4_check/baseline/`.
- `sp2/results/exact/`: `exact_np{01,16,32,64}` and `exact_np04_r2`, 200
  samples each.
- `sp2/results/admissible/`: `adm_np{01,16,32}`, `adm_np04_r2` and
  `adm_np64_r2`, 200/200 each, `parse_profile.py --ranks` rc 0 (re-parsed
  once `adm_np64_r2` ended).
- **The analysis scripts are those at `39aa83a` (T4).** Commit `a98f7bd`
  (ff-adapter-comm T1, 2026-12-14 12:50) added `ff_fwd_wait` and
  `ff_rev_wait` to `phases_beatnik.json` and `check_profile.py`'s
  `SPREAD_KEYS`. The staged binary predates those timers, so the checked-out
  `make_figures.sh … admissible` wrote three sets, then exited 1 with
  `error: timer key ff_fwd_wait absent at np=1 state=first sample=1` at the
  `beatnik` set. Rather than edit `scripts/tuolumne/steve_profiling/`, which
  the T5 prompt forbids, I exported that directory at `39aa83a` with
  `git archive` to a scratch directory and ran it from there. `git diff
  39aa83a HEAD -- scripts/tuolumne/steve_profiling/` touches only those two
  files, and `parse_profile.py` is unchanged. The `baseline` and `exact`
  figures and `check_profile` files were made at 09:48–09:52, before
  `a98f7bd`, with the same version, so all three labels and `compare/` share
  one script version. The README's command block says how to reproduce
  this.
- `make_figures.sh` rc 0 for all three labels (`baseline`/`exact` with
  `exact`, `admissible` with `admissible`). All 30 label × set × state CSVs,
  each with its `.pdf` and `.png`, carry np 1, 4, 16, 32 and 64.
- `check_profile.py` rc 0 for all three.
- `make_compare.sh $B/sp2/results/{baseline,exact,admissible}
  reports/steve_profiling2` rc 0 (`make_compare.out`). It wrote all 24
  `compare/` files, and all 8 CSVs carry np 1–64. With the np-64 rows
  removed, each of the 8 CSVs is byte-equal to the provisional np 1–32 run's
  (`sp2/t5_provisional/`), so every np 1–32 number in the draft stands.
  `sp2/t5_provisional/` was then deleted.

**Comparison** (steady median s/step; speed-ups against `baseline`, then
`admissible` against `exact`):

| np | baseline | exact | admissible | exact× | admissible× | adm vs exact | exact, no diag | adm, no diag | adm vs exact, no diag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4.306 | 3.559 | 2.552 | 1.21 | 1.69 | 1.39 | 3.361 | 1.405 | 2.39 |
| 4 | 2.139 | 1.876 | 1.449 | 1.14 | 1.48 | 1.29 | 1.810 | 1.142 | 1.59 |
| 16 | 1.445 | 1.353 | 1.231 | 1.07 | 1.17 | 1.10 | 1.323 | 1.140 | 1.16 |
| 32 | 1.355 | 1.254 | 1.213 | 1.08 | 1.12 | 1.03 | 1.243 | 1.187 | 1.05 |
| 64 | 1.385 | 1.373 | 1.104 | 1.01 (tie) | 1.25 | 1.24 | 1.358 | 1.088 | 1.25 |

The "no diag" columns (user's request) subtract each steady sample's
`ff_diagnostics` (rank mean, summed over the step's three evaluations) from
`step_wall_max_s` before taking the median; the rank maximum gives the same
values to 1 ms. They are a what-if, not a measured configuration:
`ff_diagnostics` runs on every evaluation in every build
(`src/Beatnik_FarFieldInterface.hpp:1813-1911`), and making it optional is the
open `Optimizations.md` entry. Steady `ff_diagnostics` per step: `exact`
0.199/0.066/0.031/0.012/0.012 s and `admissible` 1.152/0.291/0.093/0.029/0.019 s
at np 1/4/16/32/64. The baseline without it is 4.106, 2.070, 1.412, 1.331 and
1.374 s/step at np 1–64. The same computation, rerun on the final CSVs,
reproduces every np 1–32 entry of the draft.

`first` (cold), `admissible` against `exact`: 0.69, 0.90, 0.83, 0.93 and 1.03
at np 1–64.

**Verdict: `admissible` is faster in steady state at every np**: 1.39×,
1.29×, 1.10×, 1.03× and 1.24× at np 1, 4, 16, 32 and 64. Only np 32 comes
near R7's 3 % tie (3.3 %).

- **The gain.** `maintain` falls from 658 to 8.6 ms per evaluation at np 1,
  from 83 to 4.7 at np 32 and from 133 to 6.2 at np 64, because `admissible`
  migrates on 99.2–99.7 % of evaluations where `exact` rebalances on 100 %.
  Comm plan build and sweep setup go to about 0, and policy decision falls
  27 → 2 ms at np 1 and 16 → 4.5 at np 64.
- **np 64 reverses the shrinking margin.** `exact`'s Repartition grows from
  22.7 ms per evaluation at np 32 to 85.3 at np 64 (`baseline`: 26.6 → 85.6),
  so `admissible`'s `maintain` saving grows from 79 to 127 ms. `exact` and
  `baseline` are slower at np 64 than at np 32; `admissible` is faster
  (1.213 → 1.104 s/step).
- **What offsets it.**
  - `ff_diagnostics`: +317, +75, +21, +6 and +2 ms at np 1, 4, 16, 32 and 64.
  - P2P ghost comm: +17–25 ms at np ≥ 4.
  - M2L shared-locals Allreduce: +2–11 ms (+5 at np 64); M2M Allreduce +3 at
    np 64.
  - Reverse distribute: +50 ms at np 32, +10 at np 64.
- **np-64 sum:** −127 (`maintain`) +31 (Solve) +10 (Reverse distribute) +2
  (Diagnostics) = −83 ms per evaluation, about −0.25 s/step, against a
  measured 0.27 s/step.
- **Complete-octant empty-cell work is small:** M2L kernel +8.5 ms at np 1 and
  under 1 % elsewhere; P2P within ±5 %; ilist build lower.
- `check_profile_admissible.txt` flags `maintain` `other` outside
  [−1 %, +5 %] at np 16, 32 and 64 (7.3, 9.5, 6.7 %), under 0.5 ms per
  evaluation.

The README has the phase tables.

**Affects:**

- No new design doc and no `Known_issues.md` entry: neither the np-4 GPU fault
  nor the np-64 start-up hang recurred. Each is one T5j occurrence
  (`f3qPCMAXDwGb`, `f3qPCMyi15V9`; `f3qPCPJiuma7`), with no stacks or cores
  to diagnose. If either shows up again, `sp_run.flux`'s diagnostics are in
  place to capture it.
- **ff-adapter-comm / anyone plotting steve-profiling2 data.** From
  `a98f7bd` on, `scripts/tuolumne/steve_profiling/` can no longer plot the
  `beatnik` set, or run `check_profile.py`'s spread check, on data from a
  binary without the `ff_fwd_wait`/`ff_rev_wait` timers. That covers
  steve-profiling, steve-profiling2 and the baseline. Use the scripts at
  `39aa83a` for those, or make the two keys absent-as-zero.
- **Canopy `ExactTopology` at 64 ranks.** Repartition costs 85 ms per
  evaluation at np 64 against 23–29 at np 16–32, under both `exact` and
  `baseline`. This is the main reason `exact` slows from np 32 to np 64.
