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
