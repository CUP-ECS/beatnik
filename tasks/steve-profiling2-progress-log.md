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
