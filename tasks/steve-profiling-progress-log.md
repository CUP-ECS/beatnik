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
