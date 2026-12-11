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
