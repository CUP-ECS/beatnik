# Far-field adapter communication: persistent plans and buffers

**Status:** IN PROGRESS

## Problem

Every `FarFieldSolver::evaluate` (`src/Beatnik_FarFieldInterface.hpp:1571`)
moves the source tuples from Tessera's decomposition into Canopy's and the
results back, through `Cabana::Distributor` and `Cabana::migrate`. Two entries
of `Optimizations.md`, "Far-field (FMM) evaluation", measure what that costs:

- **"SERIAL FMM runs are slower at 4 ranks than at 1"** (this design carries
  canopy_profiling O7, `tasks/canopy_profiling.md`, "### O7"). Level 4 SERIAL
  runs 3.78 s/step at np 4 against 1.72 s at np 1. After canopy_profiling O6
  the adapter phases are 70.8 % of the SERIAL np 1 step and 91.5 % of the
  SERIAL np 4 step; at np 4 `ff_rev_distribute` is 49.3 % and
  `ff_fwd_distribute` 42.1 % (`tasks/canopy_profiling-progress-log.md`,
  `## O6`, "Post-O6 shares"). At 2562 tuples that is several hundred
  milliseconds per evaluation, which no data volume explains.
- **"Forward and reverse migrates are latency-bound."** `ff_fwd_migrate` and
  `ff_rev_migrate` are 3.17 % and 3.22 % of the HIP level-4 np 4 step for 2562
  tuples of 80 bytes (same table).

End state: the adapter routes tuples with a Beatnik communication plan that
keeps its communicator, its buffers and its kernels across evaluations, runs
its kernels on Beatnik's execution space, and exchanges counts with one
deterministic collective; the four distribute/migrate phases are measured
against the Cabana route in the same job; and `Optimizations.md` is settled by
that measurement.

**Out of scope:**
- Changing Cabana. Every cost below is avoidable from Beatnik through
  Cabana's public `CommunicationPlan` accessors; Known risks R6 says what to do
  if a Cabana change turns out to be the only route.
- The claims handshake of `claimedForwardDestinations`
  (`src/Beatnik_FarFieldInterface.hpp:1290-1363`), which runs only under
  `FmmParams::forward_route_from_reverse = false` (not the default). Its claims
  migrate stays on Cabana.
- Load imbalance between ranks in `ff_solve` or `ff_maintain`. T1 measures how
  much of the distribute phases is waiting on it; reducing it is the
  "Balance near-field work" entry of `Optimizations.md`, not this design.
- `ff_diagnostics` and `m2l_op_count_cap` (other entries of the same section).

## Approach

### What a Cabana distributor and migrate cost

Read in the env's develop clone of Cabana, `../cabana` (`cabana@master`,
`a62b012`):

| Cost | Where | Per evaluation (default route) |
|---|---|---|
| `MPI_Comm_dup` on construction, `MPI_Comm_free` on destruction, both collective | `../cabana/core/src/Cabana_CommunicationPlanBase.hpp:443-460` | 2 of each (forward and reverse distributors) |
| Count/steering kernels on `memory_space::execution_space`, not Beatnik's `ExecutionSpace` | `Cabana_CommunicationPlanBase.hpp:431` (typedef), `:225-300` (duplicated count) | On SERIAL, `MemorySpace` is `Kokkos::HostSpace`, whose execution space is `Kokkos::OpenMP` in this env (`kokkos@5 +rocm +openmp +serial`, `../spack.yaml:4`), so Cabana's kernels run on 24 OpenMP threads (`scripts/tuolumne/runtime_env.sh:46-49`) with a `UniqueToken`-sized duplicate of the steering array, inside a `Kokkos::Serial` program |
| `MPI_Reduce_scatter`, blocking count sends, wildcard receives, `MPI_Barrier` | `impl/Cabana_CommunicationPlan_Mpi.hpp:360-498` | 2 of each |
| Fresh send and receive buffers (`ViewAllocateWithoutInitializing`) | `impl/Cabana_Migrate_Mpi.hpp:70-83` | 4 allocations; on HIP each is a new device allocation that GPU-aware MPI has not registered |
| `MPI_Barrier` after every migrate | `impl/Cabana_Migrate_Mpi.hpp:166-167` | 2 |

Every barrier and collective also absorbs whatever load imbalance precedes
it, so a distribute phase at np > 1 reads as slow when the ranks are waiting on
the slowest `ff_solve` (the reverse distribute) or the slowest mesh-side step
(the forward distribute). T1 separates the two before anything is changed.

### The Beatnik plan

A new header, `src/Beatnik_FarFieldCommPlan.hpp`, defines
`Beatnik::FarFieldCommPlan<ExecutionSpace, MemorySpace>`. It names no Canopy
type, so the unit test that compiles it does not instantiate the six Canopy
arms (`Optimizations.md`, "Instantiate the six Canopy basis/order arms once").

- **Lifetime.** One object per route, held by `FarFieldSolver` for the
  solver's life: `_forward_plan` and `_reverse_plan`. The constructor
  duplicates the communicator once; the destructor frees it.
  `FarFieldSolver` already holds Kokkos Views, so it is destroyed before
  `Kokkos::finalize` and therefore before `MPI_Finalize`.
- **`build( export_ranks )`** — `export_ranks` is a
  `Kokkos::View<const int*, MemorySpace>`, one destination per local element,
  `-1` for "not exported", exactly Cabana's convention. Steps:
  1. one kernel on `ExecutionSpace` validates every rank in `[-1, comm_size)`
     and counts exports per destination into a length-`comm_size` View;
  2. **one `MPI_Alltoall`** of those counts gives the import count from every
     rank. A rank holding an invalid destination sends `-1` in every slot, so
     every rank sees it in the same collective and every rank throws
     `std::invalid_argument` naming the offending rank; no rank reaches a
     later collective alone;
  3. neighbours are the ranks with a non-zero export or import count, **this
     rank first if present, the rest in ascending rank order**;
  4. the export steering is **stable**: within each destination block the
     elements are in ascending local index (an exclusive scan per destination,
     not an atomic counter).
- **`migrate( src, dst )`** — a member template over the AoSoA type. It
  resizes `dst` to `totalNumImport()`, gathers into a persistent send buffer,
  copies self-bound tuples straight into the receive buffer, posts
  `MPI_Irecv` per import neighbour with an exact source and `MPI_Isend` per
  export neighbour, `MPI_Waitall`s, and scatters into `dst`. Imports land in
  contiguous blocks in neighbour order, the same layout `Cabana::migrate`
  produces (`impl/Cabana_Migrate_Mpi.hpp:109-160`). The send and receive
  buffers are members, grown when a migrate needs more and never shrunk. No
  barrier: every receive names its source and completes before the next
  migrate posts, and MPI's non-overtaking rule on one (source, tag,
  communicator) keeps successive migrates apart.
- **Accessors** use Cabana's names — `numNeighbor()`, `neighborRank( n )`,
  `numExport( n )`, `numImport( n )`, `totalNumExport()`,
  `totalNumImport()` — so `recordForwardRoute` reads either type through one
  template.

### Ordering and accuracy

Cabana's own import order is not deterministic in general: wildcard receives
order import-only neighbours by arrival
(`impl/Cabana_CommunicationPlan_Mpi.hpp:435-489`), and on HIP the
within-block steering comes from `atomic_fetch_add`
(`Cabana_CommunicationPlanBase.hpp:209-220`). The Beatnik plan is
deterministic by construction (neighbour rule 3, stable steering 4). The order
of the reverse migrate's output does not matter — the scatter writes by tag
and `recordForwardRoute` reads the neighbour blocks by rank. The forward
migrate's order is Canopy's input order, which can reach Canopy's floating-
point summation order. So the requirement is the one canopy_profiling applies
to every optimization (`tasks/canopy_profiling.md`, "Accuracy bound"): the
probe's `[acc]` value is identical, as printed, between the plan arm and the
Cabana arm at every sampled state.

### The switch

`FmmParams::persistent_comm_plan` (`bool`, default `true`) selects the plan
route for the forward migrate (from either forward-route builder) and the
reverse distribute and migrate; `false` keeps the Cabana route that exists
now. It follows `forward_route_from_reverse` (`src/Beatnik_Params.hpp:560-575`)
and sits after it (`:577-593`):
Beatnik's adapter only, no CLI option, no Python counterpart, a probe knob
`persistent_comm_plan=<0|1>`, and a README "FMM tunables" row. It exists for
the same-job comparison that every measurement in this design rests on.

### Wait timers

T1 adds two level-2 phases, `ff_fwd_wait` and `ff_rev_wait`: an
`MPI_Barrier` on the adapter's communicator inside a
`BEATNIK_SCOPED_TIMER_DETAILED` scope, placed immediately before the forward
distribute block and immediately before the reverse distribute. They compile
to nothing below profiling level 2 (`src/Profiling.hpp:308-327`), so
production carries no extra barrier. The probe reports each phase's mean and
max over ranks (`tests/regression_tests/Beatnik_Probe_FmmCost.cpp:660-673`), so
a wait's max-minus-mean is the imbalance and the distribute phase after it is
the distributor's own cost.

### Build budget

Compiling is the bottleneck. In spack mode every `spack install` rebuilds every
consumer of `Beatnik_FarFieldInterface.hpp`, 10–11 min wall and 90–100
CPU-min (`Optimizations.md`, "Instantiate the six Canopy basis/order arms
once"), and the header change is invisible to `make` unless a consumer `.cpp`
is touched first (`systems/tuolumne/claude.md` §3, "Header-only rebuild
caveat"). So the design counts installs, not targets:

| Task | Installs | What runs from them |
|---|---|---|
| T1 | 1 | one profiling job (wait timers, OpenMP-thread arm) |
| T2 | 1 (+1 per fix) | the new unit test and FmmVsDirect at ranks 1–6; one HIP and one SERIAL probe job, plan against Cabana |
| T3 | 1 | the same three jobs as T2 |
| V1j / V1 | 0 | the SMS rows, plan against Cabana, from T3's install |

Rules:
- A task's exit run uses binaries from its last code commit. A fix rebuilds
  once and reruns only the jobs whose binaries the fix changed.
- **No regression-gate run.** The five `regression` members use
  `--br-approximation direct` (`tests/regression_tests/Beatnik_Test_InitialConditions.cpp:205`,
  `Beatnik_Test_DirectSolve10Steps.cpp:341`) and never construct a
  `FarFieldSolver`; no task here touches the direct path, the mesh, the
  checkpoint or the time integrator.
- **No milestone-tier run.** Its FMM members are deferred to
  canopy_profiling V1 by ruling (CLAUDE.md, "The FMM members may now FAIL"),
  and the probe's `[acc]` at every SMS state is the stronger same-job check.
- **A reviewing session does not rebuild** when no source, test or CMake file
  changed since the implementing session's commits (Conventions, last row).

### Order with ff-evaluate-overheads and the Canopy designs

This design and [ff-evaluate-overheads.md](ff-evaluate-overheads.md) edit the
same file (`src/Beatnik_FarFieldInterface.hpp`), add `ff_*` keys to the same
probe (`Beatnik_Probe_FmmCost`) and install into the same dev env prefix, so
the two run one task at a time, in the order that design's "Order with
ff-adapter-comm and the Canopy designs" section gives. Two dependencies here
encode it:
- **T1 depends on ff-evaluate-overheads T1.** That task raises the default
  `m2l_op_count_cap`, which stops the overflow on every evaluation at np 4 on
  the 483k bubble (3.981 → 2.157 s/step) and on the level-4 icosphere rows.
  T1's phase shares and its OpenMP verdict are read against the step after
  that change.
- **T2 depends on ff-evaluate-overheads T3 and T4, each DONE or NOT TAKEN.**
  Those tasks edit the diagnostics phase of `evaluate`. Keeping them small and
  finished first means T2's larger edit starts from the final adapter.

T1 may share one `spack install` with ff-evaluate-overheads T1 and T2, with
separate commits per task. A session doing that writes the install's commit
and job IDs into both progress logs.

**Canopy develop is held fixed while this design runs**, and no task here
depends on a Canopy change. Two Canopy designs touch this design when they
merge:
- `../canopy/tasks/solve-work-trim.md` T2 and
  `../canopy/tasks/near-field-balance.md` T3 edit
  `Beatnik_FarFieldInterface.hpp` and `FmmParams`. T2 here finishing before
  they merge keeps those merges small; if one lands first, T2 rebases onto it
  and its unit test and FmmVsDirect sweep run on the merged code.
- `../canopy/tasks/near-field-balance.md`, if kept, changes the partition and
  so the wait part of `ff_rev_distribute` (T1's `ff_rev_wait`). Every plan
  vs. Cabana comparison here is a same-job pair, so it stays valid across that
  merge; comparisons against T1's job do not. Run V1j before that merge.
  If the merge lands first, V1 judges only the same-job pairs and records the
  Canopy commit the install carried.

### Conventions

| Convention | Why | Check |
|---|---|---|
| The plan lives in `src/Beatnik_FarFieldCommPlan.hpp`, namespace `Beatnik`, and includes no Canopy header | Its unit test must compile without instantiating Canopy's six arms | `grep -n "Canopy" src/Beatnik_FarFieldCommPlan.hpp` is empty |
| Every kernel in the plan runs on `Kokkos::RangePolicy<ExecutionSpace>`, never on `MemorySpace::execution_space` or a default space | The SERIAL slowdown is Cabana running 24-thread OpenMP kernels inside a Serial program | `grep -n "RangePolicy<" src/Beatnik_FarFieldCommPlan.hpp`: every hit names `ExecutionSpace` |
| Kernels capture by value (`KOKKOS_LAMBDA`); members are copied to locals first | A captured `this` faults on HIP and passes on SERIAL | By reading: no member access inside a lambda body |
| Every View in the plan is labelled `beatnik_ff_comm_plan_*` and allocated only in the constructor, in `build()`, or on growth in `migrate()` | No allocation in the per-evaluation hot path except on growth | `grep -n "View<" src/Beatnik_FarFieldCommPlan.hpp` and read each allocation site |
| `ExecutionSpace().fence()` precedes every hand-off of a send or receive buffer to MPI, and every host read of a device count | GPU-aware MPI reads device memory the kernel may not have finished | By reading each `MPI_Isend`/`MPI_Irecv`/`create_mirror_view_and_copy` site |
| MPI receives device pointers on HIP and host pointers on SERIAL; there is no host-staging path | The env's MPI is GPU-aware (`MPICH_GPU_SUPPORT_ENABLED`, `scripts/tuolumne/runtime_env.sh`) and the Cabana route already passes device pointers | By reading |
| The plan's only collective in `build()` is the `MPI_Alltoall`; `migrate()` has none; neither has `MPI_ANY_SOURCE` or `MPI_Barrier` | Determinism, and no barrier absorbing imbalance | `grep -n "MPI_" src/Beatnik_FarFieldCommPlan.hpp` |
| Every rank calls every collective in the same order; an invalid destination is reported through the `-1` counts of the one `MPI_Alltoall` and makes every rank throw | A throw on one rank deadlocks the rest | Unit test case "invalid destination" passes at ranks 2–6 |
| Every `MPI_Request` posted in `migrate()` is completed by one `MPI_Waitall` before `migrate()` returns or throws | A buffer reallocated under a live request corrupts memory | By reading |
| Imports land in contiguous per-neighbour blocks in neighbour order; neighbours are self first, then ascending rank; within a block, ascending source index | `recordForwardRoute` reads the blocks by position; determinism | Unit test checks every block's source ranks and indices |
| Accessor names match Cabana's (`numNeighbor`, `neighborRank`, `numExport`, `numImport`, `totalNumExport`, `totalNumImport`); `recordForwardRoute` is one template over the plan type | One routine for both routes | `grep -n "recordForwardRoute" src/Beatnik_FarFieldInterface.hpp` shows one definition |
| `FmmParams::persistent_comm_plan` is documented in `Beatnik_Params.hpp`, the probe's option comment and parser, and the README "FMM tunables" table, in the same commit | CLAUDE.md "Keep README.md in sync" | `grep -rn "persistent_comm_plan" src tests README.md` hits all four |
| New timer keys are constants in `src/Profiling.hpp`, rows in `fmm_phase_entries()`, entries in the probe's `kFfPhases`, `fmm_profile_reduce.py`, `scripts/tuolumne/steve_profiling/check_profile.py` and `phases_beatnik.json`; the readers accept a log without them | The O6 baseline logs predate them | `grep -rn "ff_fwd_wait" src tests scripts` |
| Every new source and script file carries the BSD-3-Clause header with `SPDX-License-Identifier: BSD-3-Clause` in that file type's comment style | CLAUDE.md | `grep -L SPDX` over the new files is empty |
| Comments state the present behaviour; no history, no "previously" | CLAUDE.md | `grep -n "previously\|used to\|no longer" ` over the diff is empty |
| The formatter is never run; new code matches the surrounding style by hand | CLAUDE.md, user memory | The diff touches no line the task did not need to change |
| Build with `spack install` in the dev env after `touch`ing every `.cpp` under `src tests examples` and `unset HIPCC_LINK_FLAGS_APPEND HIPCC_COMPILE_FLAGS_APPEND`, and only when `flux jobs` shows none of this user's jobs reading the dev env | Spack mode; the header caveat; a reinstall under a live job SIGBUSes it (CLAUDE.md) | The log's install line records all three |
| Measurement jobs use `scripts/tuolumne/canopy_profiling_baseline.flux` with a `BEATNIK_CPS_SWEEP` override; every row passes `quantize_root_half_width=1,device_op_table_assembly=1,indexed_comm_plan=1,dense_key_classify=1,forward_route_from_reverse=1,p2p_pair_count=1` plus the task's arm knob; every SERIAL row, in both arms, carries `launch_env` `OMP_NUM_THREADS=1` | Same-job A/B against the current defaults; the probe's own default for an unnamed knob can change under another design. At the default 24 threads Cabana's host kernels run on `Kokkos::OpenMP` and cost about 800x more than at one (T1), so a 24-thread Cabana arm would credit the plan with a thread-count effect | Read the `[cpb] submit` and `[fmmcost] header` lines; every SERIAL launch's `mpibind: task … nths  1` line |
| A gain is claimed only from a same-job pair, and only above T3's run-level spread (0.6 % of step wall at HIP L4, 1.7 % at HIP L5; `tasks/canopy_profiling.md`, "SMS definition") | Cross-job SERIAL varies ±25 % per state | By reading the log's tables |
| **A reviewing session does not recompile.** It runs `git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake scripts/tuolumne` (commit from the log's `**Commits:**` line). If it is empty, the reviewer reuses the installed binaries and the job outputs on the log's `**Jobs:**` line and re-reads those outputs instead of re-running them. It installs and re-runs only when that diff is non-empty, and then only the jobs whose binaries changed | Builds are the bottleneck; an untouched tree reproduces the same binary | The review section quotes the diff command and its (empty) output |

### Deliberate deviations

- **The Cabana route stays, as `persistent_comm_plan = false`.** It is the
  same-job baseline for T2, T3 and V1, as `forward_route_from_reverse`'s off
  arm is for canopy_profiling O6. A later design may delete it once V1 has
  settled; deleting it here would leave V1 without a same-job comparison.
- **The plan reimplements Cabana's distributor instead of calling it.**
  `Cabana::Distributor` cannot reuse a communicator, buffers or an execution
  space: its constructors take only `(comm, ranks[, neighbors])`, always
  duplicate the communicator, and use `memory_space::execution_space`
  (`Cabana_Distributor.hpp:103-147`); `Cabana::migrate` allocates its buffers
  on every call. The plan follows Cabana's element-rank convention and import
  layout, and its header comment cites `Cabana_CommunicationPlan_Mpi.hpp` and
  `Cabana_Migrate_Mpi.hpp` at `a62b012` as provenance.
- **Neighbour order is self first, then ascending rank, not Cabana's.**
  Cabana swaps self to the front (moving rank 0 to self's old slot) and
  appends import-only neighbours by arrival. A deterministic rule is worth a
  forward order that differs from the Cabana arm's; the `[acc]` requirement
  above is what guards it.
- **The claims handshake keeps Cabana** (out of scope above): it runs only
  with `forward_route_from_reverse = false`.

## Current state

- `evaluate` (`src/Beatnik_FarFieldInterface.hpp:1572-2018`) times twelve
  level-2 phases, ten work phases and two waits (`src/Profiling.hpp:76-88`,
  `:182-201`). `FmmParams::persistent_comm_plan` (`src/Beatnik_Params.hpp:577-595`,
  default `true`) selects the route as `use_plan` (`:1639`). Step 3 takes the
  forward destination View from `routedForwardDestinations` (`:1392-1407`) by
  default or `claimedForwardDestinations` (`:1290-1363`) inside
  `ff_fwd_distribute` (`:1646-1665`). On the route path under the plan it
  builds `_forward_plan` with `buildTransposed( _reverse_plan, dests )`, no
  collective, and a `false` zeroes `valid_local`; on the claims path it calls
  `_forward_plan.build`; otherwise it builds a `Cabana::Distributor`; then it
  `MPI_LAND`-reduces validity in the same scope. `ff_fwd_migrate`
  (`:1668-1684`) runs `_forward_plan.migrate` straight into `_canopy_particles`
  (whose storage Canopy keeps no copy of) or `Cabana::migrate` into a fresh
  AoSoA. The `!reuse` branch copies locally and calls `setup()`
  (`:1698-1709`). Step 6 fills the origin-rank View — the grow-only member
  `_origin_ranks` under the plan, a fresh View otherwise — and builds
  `_reverse_plan` or a `Cabana::Distributor` in `ff_rev_distribute`
  (`:1785-1818`), then migrates in `ff_rev_migrate` (`:1820-1831`) into the
  member `_returned_particles` or a fresh AoSoA. `recordForwardRoute`
  (`:1426-1488`) is a template over the reverse plan type and records, per
  owned row, the neighbour block its tuple came back in; its only caller is
  `:1878-1881`, and `evaluate` keeps the record only if the evaluation
  completes (`:2016`).
- `src/Beatnik_FarFieldCommPlan.hpp` defines
  `FarFieldCommPlan<ExecutionSpace, MemorySpace>` as "The Beatnik plan" above:
  `build()` (`:173-200`) with one `MPI_Alltoall`; `buildTransposed( reverse,
  export_ranks )` (`:231-261`), which takes the counts from a built reverse
  plan with no MPI call and returns `false` without throwing, leaving the plan
  unbuilt, if any per-rank export count differs from `reverse`'s import count;
  both share the private `countExports()` (`:411-432`) and `finishBuild()`
  (`:437-537`): neighbours self first then ascending rank, block-count-and-scan
  stable steering (blocks of 32 elements). `migrate()` uses exact-source
  `MPI_Irecv`/`MPI_Isend` and one `MPI_Waitall`, with grow-only byte buffers.
  `FarFieldSolver` holds `_forward_plan`, `_reverse_plan`,
  `_returned_particles` and `_origin_ranks` (`:2053-2062`); both plans are
  constructed from the solver's communicator in the constructor (`:538-553`). The claims handshake's own migrate stays a
  `Cabana::Distributor` (`:1320`).
- The probe takes `persistent_comm_plan=<0|1>`
  (`tests/regression_tests/Beatnik_Probe_FmmCost.cpp:67-70`, `:472-480`, `:563`,
  header `:793-818`); README "FMM tunables" has its row (`README.md:518`).
  `tests/unit_tests/Beatnik_Test_FarFieldCommPlan.cpp` (cases 1–7; 6 and 7
  cover `buildTransposed`) is in the unit tier and
  `scripts/tuolumne/ff_adapter_comm_check.flux` sweeps it and
  `Beatnik_Test_FmmVsDirect` over ranks 1–6 with a per-launch `flux run -t`.
- `canopy_profiling_baseline.flux`'s rows have eight columns
  (`label level ranks steps sample_every space knob estimate`) and an optional
  ninth, `launch_env` (`-` or `NAME=VALUE[,NAME=VALUE]`), passed to `flux run` as
  `--env=` pairs; `launch()` binds 24 cores per task. `runtime_env.sh:46`
  exports `OMP_NUM_THREADS=24`; a row's `launch_env` `OMP_NUM_THREADS=1`
  overrides it for that launch, and mpibind then binds one thread per task
  (T1). With `BEATNIK_CPS_EXE_DIR` set, every row runs
  `${BEATNIK_CPS_EXE_DIR}/Beatnik_Probe_FmmCost_MPI_<space>` instead of
  `beatnik_exe`'s, and the provenance block echoes that directory's `COMMIT`
  and `CANOPY_COMMIT` files (setting `BEATNIK_CANOPY_HASH` from the latter) in
  place of the checkouts' HEADs; a missing file fails the job.
- At one OpenMP thread the Cabana route's SERIAL L4 step is 450.3 ms at np 1
  and 172.7 ms at np 4, with the four distribute/migrate phases at 0.41 and
  0.93 ms per evaluation (`tasks/ff-adapter-comm-progress-log.md`, `## T1`).
  V1's SMS pairs (one job per backend and rank count, from the T3 install)
  put the plan route's four phases at 0.264 / 0.218 ms per evaluation on
  SERIAL L4 np 1 / np 4 (one thread), 0.391 / 0.877 ms on HIP L4 and
  0.597 / 0.957 ms on HIP L5, against the Cabana route's 0.475 / 0.966,
  0.554 / 3.910 and 0.518 / 3.757 ms; at HIP np 4 that is 2.74 % against
  10.15 % of the step at L4 and 1.53 % against 5.55 % at L5 (`## V1`; T2's
  and T3's shorter pairs are in `## T2` and `## T3`).
- The baseline: canopy_profiling O6's SERIAL `o1` rows (jobs `f3gpoMCibuNo`
  np 1, `f3gpoMgdYP7M` np 4; logs `beatnik_o6_*.f3gpo*.log` at the repo root)
  and HIP shares (`tasks/canopy_profiling-progress-log.md`, `## O6`). Every
  claim in this design is nonetheless a same-job pair, so a later Canopy
  change between O6 and these tasks does not invalidate a result.
- Unit-tier tests compile on `Kokkos::DefaultExecutionSpace` only and register
  at one rank (`tests/unit_tests/CMakeLists.txt:105-136`);
  `Beatnik_Test_FarFieldCommPlan` also instantiates `Kokkos::Serial` /
  `Kokkos::HostSpace` inside that one binary. Multi-rank sweeps are batch
  scripts, e.g. `scripts/tuolumne/t4_fmm_vs_direct.flux` (two nodes, ranks
  1–6, HIP) and `ff_adapter_comm_check.flux`.

## Progress log

Consult [ff-adapter-comm-progress-log.md](ff-adapter-comm-progress-log.md)
before implementing a task, changing a signature, or reopening a question this
design treats as settled.

> Each task is reviewed with `review-task` before any task that depends on it
> starts. A task is ready to build on when it is marked **DONE** and the log has
> a `## <ID> review` section whose verdict is `Passed`. The document's status
> becomes COMPLETE only when a `review-task` sweep of the whole feature passes.

**Reviews do not recompile untouched code.** A reviewing session runs
`git diff <last implementing commit>..HEAD -- src tests examples CMakeLists.txt cmake scripts/tuolumne`.
If it is empty, it reuses the installed binaries and the job outputs named on
the task's `**Commits:**` and `**Jobs:**` lines and re-reads those outputs; it
runs `spack install` and re-submits jobs only when that diff is non-empty, and
then only the jobs whose binaries changed.

## Task sequence

### T1 — Split each distribute phase into wait and work, and test the OpenMP hypothesis — **DONE**

**Depends on:** [ff-evaluate-overheads](ff-evaluate-overheads.md) T1 (the cap default sets
the baseline step; see "Order with ff-evaluate-overheads and the Canopy designs").

**Fill in:**
- `src/Profiling.hpp`: constants `TIMER_FF_FWD_WAIT = "ff_fwd_wait"` and
  `TIMER_FF_REV_WAIT = "ff_rev_wait"` beside `:73-92`; their rows in
  `fmm_phase_entries()` (`:176-195`) before "Forward distribute" and "Reverse
  distribute"; a macro `BEATNIK_PROFILING_WAIT( key, comm )` beside
  `BEATNIK_SCOPED_TIMER_DETAILED` (`:295-311`) that at level ≥ 2 opens a
  scoped timer around `MPI_Barrier( comm )` and below level 2 expands to
  `do { (void)( comm ); } while ( 0 )`. Update the "ten phases" comment
  (`:160-163`) to twelve.
- `src/Beatnik_FarFieldInterface.hpp`: `BEATNIK_PROFILING_WAIT(
  Profiling::TIMER_FF_FWD_WAIT, _comm )` after the `ff_pack` scope and before
  `int reuse` (`:1611-1617`), unconditionally (every rank takes the same
  branch); `BEATNIK_PROFILING_WAIT( Profiling::TIMER_FF_REV_WAIT, _comm )`
  immediately before the reverse-distributor lambda (`:1736`).
- `tests/regression_tests/Beatnik_Probe_FmmCost.cpp`: the two keys in
  `kFfPhases` (`:191-195`) and its comment.
- `tests/regression_tests/fmm_profile_reduce.py`: a `WAIT = ("ff_fwd_wait",
  "ff_rev_wait")` tuple beside `ADAPTER` (`:605-608`), printed as its own
  column; a log without the keys reads them as absent, not as an error.
- `scripts/tuolumne/steve_profiling/check_profile.py` (`:57-60`) and
  `phases_beatnik.json`: the two keys, so steve-profiling's checks still tile.
- `scripts/tuolumne/canopy_profiling_baseline.flux`: an optional ninth row
  column `launch_env` (`-`, or `NAME=VALUE[,NAME=VALUE]`), each pair passed to
  `flux run` as `--env=NAME=VALUE` and echoed in the `[cpb] command:` line.
  Eight-column rows behave exactly as now.

**Removes:** nothing.

**Reference:** `src/Profiling.hpp:117-145` (the scoped timer fences on exit);
canopy_profiling O6's SERIAL rows for the order of magnitude to expect.

**Do:**
1. Make the edits, one install (Conventions), then submit **one** job, all
   rows with the common knob string (Conventions) and `sample_every 25`:
   - `t1ser24` L4 SERIAL np 1 and np 4, 100 steps, `launch_env -`;
   - `t1ser1` the same two, `launch_env OMP_NUM_THREADS=1`;
   - `t1hip` L4 HIP np 1 and np 4, 200 steps, `launch_env -`.

   Estimate: SERIAL 1.7 s/step at np 1 and 2.6 s/step at np 4 (O6 walls
   847 s and 1277 s for 500 steps) gives about 850 s for the four SERIAL
   launches; HIP about 30 s each (O6, 168–193 s per 1200 steps). About 16 min
   in all, so the task waits on it.
2. Reduce with `fmm_profile_reduce.py --format probe --states`.
3. Record per run, summed and per evaluation: `ff_fwd_wait`,
   `ff_fwd_distribute`, `ff_fwd_migrate`, `ff_rev_wait`, `ff_rev_distribute`,
   `ff_rev_migrate`, each mean and max over ranks, and their share of step
   wall. Then state, with the numbers:
   - **(a) OpenMP.** Whether the four distribute/migrate phases fall in
     `t1ser1` against `t1ser24`, by how much, and whether `ff_solve` moves
     (it should not: Canopy and Beatnik run `Kokkos::Serial` there).
   - **(b) Imbalance.** At np 4, how much of the old distribute time is now
     in the waits (max − mean of the wait = imbalance).
   - **(c)** What remains of SERIAL np 4's excess over np 1 outside the
     adapter phases, which this design does not target.

**Exit criterion:** the job's six launches each print `[cpb] LAUNCH … wall=`
and the job ends `rc=0`; the reducer's count check passes every `[cost]` row
and reports both new keys as non-sentinel in every row; `[acc]` is identical,
as printed, between `t1ser24` and `t1ser1` at every state at each rank count
(an environment variable must not change a velocity — a difference fails the
task and goes to `Known_issues.md`); the log carries the table and statements
(a)–(c). A run built at profiling level < 2 would print `-1` for both keys and
fails the count check.

**Met.** Job `f3qx4UzjR9WF` (`canopy_profiling_baseline.flux`, six-row
`BEATNIK_CPS_SWEEP`, binary from `a98f7bd`) printed `[cpb] LAUNCH … wall=` for
all six launches and ended `rc=0`. `fmm_profile_reduce.py --format probe`
passed the count check on every `[cost]` row of all six runs, with
`ff_fwd_wait` and `ff_rev_wait` present and non-sentinel in every row.
`[acc]` is identical as printed between `t1ser24` and `t1ser1` at all five
states at np 1 and at np 4, and mpibind reported `nths 1` for the `t1ser1`
launches. The log carries the table and statements (a)–(c).

### T2 — The persistent plan, its test, and the adapter's plan route — **DONE**

**Depends on:** T1; [ff-evaluate-overheads](ff-evaluate-overheads.md) T3 and T4, each **DONE**
or NOT TAKEN.

**Fill in:**
- `src/Beatnik_FarFieldCommPlan.hpp` (new), as "The Beatnik plan" above:
  `template <class ExecutionSpace, class MemorySpace> class FarFieldCommPlan`
  with `explicit FarFieldCommPlan( MPI_Comm comm )`, a destructor freeing the
  duplicated communicator, deleted copy operations, `void build(
  Kokkos::View<const int*, MemorySpace> export_ranks )`, `template <class
  AoSoA> void migrate( const AoSoA& src, AoSoA& dst )`, and the six
  accessors. `migrate` throws `std::logic_error` if `src.size()` differs from
  the element count of the last `build()`, and if called before any `build()`.
  The header comment states units (counts are elements, buffers are tuples),
  ownership (the plan owns its communicator and buffers), the neighbour and
  steering rules, and provenance (Cabana `a62b012`, the two files above).
  Add it to `HEADERS_PUBLIC` in `src/CMakeLists.txt`.
- `src/Beatnik_Params.hpp`: `bool persistent_comm_plan = true;` after
  `forward_route_from_reverse` (`:575`), documented in its style.
- `src/Beatnik_FarFieldInterface.hpp`:
  - `buildForwardDistributor` and `routedForwardDistributor` return the
    destination View (`Kokkos::View<int*, MemorySpace>`, one rank per owned
    row, `-1` for none) instead of a `Cabana::Distributor`, and are renamed
    `claimedForwardDestinations` and `routedForwardDestinations`; their one
    caller (`:1640-1653`) builds a `Cabana::Distributor` or calls
    `_forward_plan.build(…)` from the View by `_params.persistent_comm_plan`,
    still inside `ff_fwd_distribute`, before the `MPI_LAND`.
  - The forward and reverse migrates call `_forward_plan.migrate` /
    `_reverse_plan.migrate` under the switch, inside their existing timer
    scopes. The reverse destination View (`origin_ranks`, `:1773-1806`)
    becomes a member grown on demand, so the plan route allocates nothing per
    evaluation.
  - `recordForwardRoute` becomes `template <class Plan> bool
    recordForwardRoute( const Plan& reverse, const aosoa_type& returned, int
    ns )`; its body is unchanged.
  - Members `FarFieldCommPlan<ExecutionSpace, MemorySpace> _forward_plan,
    _reverse_plan`, constructed from `_comm` in the constructor (`:538`).
- `tests/regression_tests/Beatnik_Probe_FmmCost.cpp`: knob
  `persistent_comm_plan=<0|1>` in the option comment (`:40-86`), the parser
  (`:472-480`), `p.fmm` (`:563`) and the header line (`:793-818`).
- `README.md`: a `persistent_comm_plan` row in the "FMM tunables" table
  (`:518`).
- `tests/unit_tests/Beatnik_Test_FarFieldCommPlan.cpp` (new), in
  `BEATNIK_UNIT_TEST_SOURCES` (`tests/unit_tests/CMakeLists.txt:42-91`). It
  runs every case for `<Kokkos::Serial, Kokkos::HostSpace>` and for
  `<Kokkos::DefaultExecutionSpace, Kokkos::DefaultExecutionSpace::memory_space>`
  in one binary, reduces exit codes with `MPI_MAX` as the tier requires, and
  works at any rank count. Each element carries `(source rank, source index,
  payload)`. Cases:
  1. **Against Cabana**: seeded pseudo-random destinations including `-1` and
     self; the plan and a `Cabana::Distributor` + `Cabana::migrate` built from
     the same View agree on the neighbour set, every per-neighbour export and
     import count, and each import block's contents as a set; the plan's
     blocks are in neighbour order (self, then ascending) and ascending source
     index within each block.
  2. **Reuse**: one plan object built and migrated three times with element
     counts that grow, shrink and grow, each result checked as in 1.
  3. **Empty rank**: rank 0 holds zero elements; others export to it.
  4. **Invalid destination** (failure direction): the last rank names
     `comm_size`; every rank must catch `std::invalid_argument` from
     `build()`, and the test fails if any rank does not throw or if the call
     hangs (the sweep script's per-launch timeout catches a hang).
  5. **Size mismatch**: `migrate` with a source of the wrong length throws
     `std::logic_error` on every rank (a local check; all ranks pass the same
     wrong length).
- `scripts/tuolumne/ff_adapter_comm_check.flux` (new), modelled on
  `scripts/tuolumne/t4_fmm_vs_direct.flux`: two nodes, `pdebug`, runs
  `Beatnik_Test_FarFieldCommPlan` and `Beatnik_Test_FmmVsDirect` at ranks
  1–6 with a per-launch timeout, and ends with one `SUMMARY` line per binary.

**Removes:** nothing — the Cabana route stays as the switch's off arm
(Deliberate deviations). The two forward builders' `Cabana::Distributor`
return type and old names are replaced, not kept beside the new ones.

**Reference:** `../cabana/core/src/impl/Cabana_CommunicationPlan_Mpi.hpp:360-498`,
`impl/Cabana_Migrate_Mpi.hpp:40-168`,
`Cabana_CommunicationPlanBase.hpp:461-560` (accessor semantics);
`src/Beatnik_FarFieldInterface.hpp:1409-1487` (how the reverse blocks are read).

**Do:**
1. Write the header and the unit test first; the adapter edits after.
2. One install. Submit together:
   `flux batch scripts/tuolumne/ff_adapter_comm_check.flux` (about 3 min);
   a HIP probe job, rows L4 np 1 and np 4, 200 steps, `sample_every 25`, each
   with `persistent_comm_plan=1` and `=0` (four launches, about 2.5 min);
   a SERIAL probe job, rows L4 np 1 and np 4, 100 steps, `sample_every 25`,
   on and off, every row with `launch_env` `OMP_NUM_THREADS=1` (about 3 min:
   T1 measured 50 s and 25 s per launch at one thread). Alternate which arm
   goes first between rank counts, as canopy_profiling O6 did.
3. Record per run: the four distribute/migrate phases and both waits, summed
   and per evaluation, on against off, and step wall on against off; `[acc]`
   per state for both arms.

**Exit criterion:** `ff_adapter_comm_check.flux` prints `SUMMARY: PASS (6/6)`
for both binaries, which includes case 4 — every rank throwing on the invalid
destination at ranks 1–6 — and case 5; in both probe jobs `[acc]` is identical,
as printed, between the two arms at every state of every run (any difference
fails the task: it is an ordering change reaching Canopy's sums, see R2); and
the sum `ff_fwd_distribute + ff_fwd_migrate + ff_rev_distribute +
ff_rev_migrate` is lower in the `=1` arm than in the `=0` arm in every one of
the four runs (the SERIAL runs at `OMP_NUM_THREADS=1`), by more than 0.6 % of
the `=0` arm's step wall in the HIP L4 np 4 run. If the phases fall only on SERIAL, or only on HIP, the task records
which and still meets the criterion only if the HIP L4 np 4 condition holds.

**Met.** Binaries from `1f90cba` (exe mtime 14:08:49, after the commit),
canopy `c5b448f`. Job `f3r9rnpLDXRh` (`ff_adapter_comm_check.flux`) printed
`Beatnik_Test_FarFieldCommPlan SUMMARY: PASS (6/6)` and
`Beatnik_Test_FmmVsDirect SUMMARY: PASS (6/6)` and exited 0; every rank of
every plan-test launch printed `[PASS] … (96/96 checks)`, covering the
Serial/HostSpace and HIP instances, case 4 (every rank caught
`std::invalid_argument` naming the last rank, then `std::logic_error` from
`migrate`, then rebuilt) and case 5, with `nths 1` on all 21 plan-test tasks.
HIP probe job `f3r9rnxtsNqD` and SERIAL probe job `f3r9ro7TXEEj`
(`OMP_NUM_THREADS=1`, `nths 1` on all 10 tasks) ended rc 0 with every launch
printing `[cpb] LAUNCH … wall=`; `fmm_profile_reduce.py --format probe
--states` passed the count check on every `[cost]` row of all eight runs with
no sentinel. `[acc]` is identical in every printed non-timing field between
the arms at all 9 HIP states and all 5 SERIAL states of every run. The
four-phase sum is lower in the `=1` arm in all four runs: per evaluation
0.420 vs 0.534 ms (HIP np 1), 0.782 vs 3.606 ms (HIP np 4), 0.282 vs 0.480 ms
(SERIAL np 1), 0.229 vs 0.910 ms (SERIAL np 4); at HIP L4 np 4 the summed
difference is 1694 ms, 7.86 % of the `=0` arm's step wall (threshold 0.6 %).

### T3 — Forward plan by transposing the reverse plan — **DONE**

**Depends on:** T2.

**Why.** T3 takes the forward route's only collective off the default path,
so the forward distribute's cost does not grow with rank count. It is not
expected to show a gain at np 4: the plan arm's `ff_fwd_distribute` at HIP L4
is 0.181 ms per evaluation at np 1, where the `MPI_Alltoall` exchanges only
with itself, and 0.197 ms at np 4 (`tasks/ff-adapter-comm-progress-log.md`,
`## T2`), so the collective and everything else rank-dependent is about
0.016 ms per evaluation, about 0.05 % of the np 4 step. The rest is the
build's kernels and syncs (`Optimizations.md`, "`FarFieldCommPlan::build()`
is launch- and sync-bound on HIP"), which T3 keeps.

**Fill in:**
- `src/Beatnik_FarFieldCommPlan.hpp`: `void buildTransposed( const
  FarFieldCommPlan& reverse, Kokkos::View<const int*, MemorySpace>
  export_ranks )`. The forward exports to `neighborRank( n )` of `reverse`
  number `reverse.numImport( n )` and its imports `reverse.numExport( n )`, so
  no collective is needed. One kernel counts `export_ranks` per destination
  and the routine returns `false` — without throwing and without any
  collective — if any count disagrees with `reverse.numImport`, or if a
  destination is not a neighbour of `reverse`; the steering and neighbour
  rules are those of `build()`. Like `build()`, it marks the plan unbuilt on
  entry, and a `false` return leaves it unbuilt, so a `migrate()` after it
  throws `std::logic_error`.
- `src/Beatnik_FarFieldInterface.hpp`: on the route path
  (`forward_route_from_reverse`) with `persistent_comm_plan`, call
  `_forward_plan.buildTransposed( _reverse_plan, dests )` on the View
  `routedForwardDestinations` returns, in place of `_forward_plan.build(…)`
  (`:1640-1653`), and fold its result into `valid_local` before the existing
  `MPI_LAND`. A `false` makes the evaluation take the existing `setup()`
  fallback on every rank, as an invalid record does now. The claims path
  keeps `build()`.
- `tests/unit_tests/Beatnik_Test_FarFieldCommPlan.cpp`: case 6 — migrate
  forward with `build()`, migrate back with a reverse plan, record the route,
  and check `buildTransposed` gives the same counts and neighbour order as
  `build()` from the same destinations. The test records the route itself,
  as `recordForwardRoute` does (per returned tuple, the rank of the
  neighbour block it came back in): `recordForwardRoute` is a private
  `FarFieldSolver` member in a header that names Canopy. Case 7 (failure
  direction) — perturb one destination and call `buildTransposed` on the
  perturbed rank only, the other ranks not calling it, and assert it returns
  `false` there; a collective inside it would hang the launch, which the
  sweep script's per-launch timeout fails.

**Removes:** the forward plan's `MPI_Alltoall` on the route path (the
`build()` call it replaces at that site).

**Reference:** `recordForwardRoute` (`src/Beatnik_FarFieldInterface.hpp:1409-1487`)
for why the route's destinations are exactly the reverse plan's import ranks.

**Do:** one install; the same three jobs as T2 step 2.

**Exit criterion:** T2's exit criterion on the new install — both binaries
`SUMMARY: PASS (6/6)` with cases 6 and 7 included; `[acc]` identical, as
printed, between the arms at every state of every run; the four-phase sum
lower in the `=1` arm in all four runs, and by more than 0.6 % of the `=0`
arm's step wall in the HIP L4 np 4 run — and `grep -n "_forward_plan.build("
src/Beatnik_FarFieldInterface.hpp` shows `build()` only on the claims path
(`forward_route_from_reverse = false`). The log records the `=1` arm's
`ff_fwd_distribute` at HIP L4 np 4 against T2's (0.197 ms per evaluation,
118.0 ms over the run, job `f3r9rnxtsNqD`) as a cross-job number, with no
threshold.

**Met.** On the install from `2ba2eca` (code `265b6cb`, canopy `c5b448f`):
`ff_adapter_comm_check.flux` (job `f3rABeaSN4bh`) printed `SUMMARY: PASS
(6/6)` for `Beatnik_Test_FarFieldCommPlan` and `Beatnik_Test_FmmVsDirect`,
cases 6 and 7 included (106 checks per rank, 114 on each launch's last rank,
which alone runs case 7's four checks per space), every launch under `flux run
-t 3m`, so case 7 at ranks 2–6 shows `buildTransposed` makes no collective.
In the HIP (`f3rABeipe12o`) and SERIAL (`f3rABerya3vo`) probe jobs, `[acc]` is
identical between the arms at all 9 and 5 states of all four runs, and equal
to T2's at every printed digit; the four-phase sum is lower with `=1` in all
four runs, by 8.40 % of the `=0` step wall at HIP L4 np 4 (threshold 0.6 %).
`grep -n "_forward_plan.build(" src/Beatnik_FarFieldInterface.hpp` hits only
`:1660`, the `else if ( use_plan )` branch taken when
`forward_route_from_reverse` is off. The `=1` arm's HIP L4 np 4
`ff_fwd_distribute` is 0.149 ms per evaluation, 89.6 ms over the run, against
T2's 0.197 ms and 118.0 ms (cross-job; the np 1 value also fell, 0.181 →
0.130 ms, so not all of the difference is the collective).

### V1j — Submit the SMS comparison, plan against Cabana — **DONE**

**Depends on:** T3.

**Fill in:** nothing in `src`. A job submission only.

**Submits:**
- Script: `scripts/tuolumne/canopy_profiling_baseline.flux`, three jobs with
  `BEATNIK_CPS_SWEEP` overrides, mirroring canopy_profiling O6's SMS split
  (`tasks/canopy_profiling-progress-log.md`, `## O6`, the submit block):
  `hip_np1` and `hip_np4` (rows `smsl5` L5 300 steps every 25 and `smsl4` L4
  1200 every 50, each `persistent_comm_plan=1` and `=0`), and `serial` (rows
  `smsl4` L4 500 every 25 at np 1 and np 4, each `=1` and `=0`, every row with
  `launch_env` `OMP_NUM_THREADS=1`).
- Nodes × walltime: 1 node each, `pdebug`, the script's `-t 58m`.
- Expected run time: 9.4–11.9 min per HIP job (O6's measured walls for the
  same rows); about 12 min for the SERIAL job (T1's one-thread rates, 450 and
  173 ms/step, over 500 steps per launch, four launches, plus start-up).
- Staged directory: `build-V1j/` in the checkout, holding a copy of the
  installed `Beatnik_Probe_FmmCost_MPI_{HIP,SERIAL}` binaries (paths from
  `beatnik_exe`), the commit SHA in `build-V1j/COMMIT`, and the canopy SHA in
  `build-V1j/CANOPY_COMMIT`. The jobs run with `BEATNIK_CPS_EXE_DIR` pointing
  there; if the runner has no such override, V1j adds it (`_exe` resolution at
  `canopy_profiling_baseline.flux:193`), echoing the staged `COMMIT` file in
  the provenance block instead of `git rev-parse HEAD`.
- Output: `beatnik_ffac_*.<jobid>.log` in the checkout root.

**Removes:** nothing.

**Exit criterion:** the staged directory exists with both commit files, the
script echoes them, and `flux batch` accepted all three jobs, whose IDs are on
the log's `**Jobs:**` line.

**Met.** `build-V1j/` holds copies of the installed
`Beatnik_Probe_FmmCost_MPI_HIP` and `_SERIAL` (mtime 14:50:30, T3's install;
the HIP copy byte-identical to the view's), `COMMIT` = `4878b75…` (HEAD at
staging; `git diff 2ba2eca..HEAD -- src tests examples CMakeLists.txt cmake`
empty, so the binaries are that code) and `CANOPY_COMMIT` = `c5b448f…` (the
install's canopy, clean). `canopy_profiling_baseline.flux` (`4878b75`) echoes
both files in its provenance block when `BEATNIK_CPS_EXE_DIR` is set, and
`bash -n` passes. `flux batch` accepted `f3rALnPXwu4s` (`hip_np1`),
`f3rALnYcFW7H` (`hip_np4`) and `f3rALnhadA2K` (`serial`), all pending in
`pdebug` at submission.

### V1 — Judge the plan on the SMS and settle `Optimizations.md` — **DONE**

**Depends on:** V1j.

**Fill in:** `Optimizations.md`.

**Removes:** the two `Optimizations.md` entries named in Problem, each only if
its criterion below holds; otherwise the entry is rewritten with V1's
residual numbers and this task's ID.

**Do:**
1. Reduce every log with `fmm_profile_reduce.py --format probe --states`.
2. Per run: the four phases, both waits and step wall, `=1` against `=0`,
   summed and per state; `[acc]` per state for both arms.
3. Settle:
   - **"Forward and reverse migrates are latency-bound"**: deleted if
     `ff_fwd_migrate + ff_rev_migrate` in the `=1` arm is below the `=0` arm
     by more than the run-level spread at HIP L4 np 4 and L5 np 4.
   - **"SERIAL FMM runs are slower at 4 ranks than at 1"**: T1 found the
     cause — Cabana's distributor kernels run on `Kokkos::OpenMP` with the
     default 24 threads; at one thread np 4 is 2.6x faster than np 1 on the
     Cabana route. The entry is replaced by that finding and its remedy
     (SERIAL runs set `OMP_NUM_THREADS=1`; the plan route runs its kernels on
     Beatnik's `ExecutionSpace`), with T1's and V1's one-thread numbers: the
     `=1` and `=0` arms' np 4 / np 1 step-wall ratios (summed over the run)
     and adapter shares. If the `=1` arm's np 4 step wall exceeds its np 1
     step wall at one thread, the entry is kept and rewritten with those
     numbers instead.

**Exit criterion:** every launch ended `rc=0` and the reducer's count check
passed; `[acc]` is identical, as printed, between the arms at every SMS state
(a difference fails the task, as in T2); the log tabulates the step 2 numbers;
and `Optimizations.md` reflects the two verdicts by the rules in step 3 —
`grep -n "latency-bound\|slower at 4 ranks than at 1" Optimizations.md` shows
the latency entry gone or carrying V1's numbers, and the SERIAL entry gone
(replaced by the OpenMP finding) or carrying V1's numbers.

**Met.** The three V1j jobs (`f3rALnPXwu4s`, `f3rALnYcFW7H`,
`f3rALnhadA2K`) are `COMPLETED` with rc 0, every one of their 12 launches
printed `[PASS]` on every rank and a `LAUNCH … wall=` line, and each log
echoes `beatnik commit = 4878b75… (staged)` and `canopy commit = c5b448f…
(staged)`, matching `build-V1j/COMMIT` and `CANOPY_COMMIT`; all 10 SERIAL
tasks print `nths  1`. `fmm_profile_reduce.py --format probe --states`
passes the count check on every run (13/13/25/25 `[cost]` rows per HIP job,
21×4 SERIAL, 0 excluded, 0 sentinels). `[acc]` (`time`, `acc_rel`,
`acc_relative`, `acc_max_abs`, `acc_scale`, `acc_nonfinite`) is identical
between the arms at all 25 L4, 13 L5 and 21 SERIAL states of every run.
`ff_fwd_migrate + ff_rev_migrate` with `=1` is below `=0` by 6.17 % of the
`=0` step wall at HIP L4 np 4 (spread 0.6 %) and 3.18 % at L5 np 4 (spread
1.7 %), so the latency entry is deleted. The `=1` arm's SERIAL np 4 step
wall is 0.354 of its np 1 step wall, so the SERIAL entry is replaced by the
OpenMP finding with T1's and V1's one-thread numbers and the 24-thread
plan route left open. `grep -n "latency-bound\|slower at 4 ranks than at 1"
Optimizations.md` is empty; no file outside `tasks/` names either entry.
Tables and the np 1 step-wall finding: `## V1` of the log.

## Known risks

**R1 — The SERIAL adapter cost is near the noise at one thread.** At
`OMP_NUM_THREADS=1` the Cabana route's four distribute/migrate phases are 0.41
and 0.93 ms per evaluation at np 1 and np 4 (T1), so T2's requirement that the
`=1` arm be lower in every run compares small numbers on SERIAL. Presents as:
a SERIAL run where the `=1` arm is higher by less than the run-level spread
while HIP L4 np 4 meets its margin. Distinguish a real loss from noise by
re-running that row pair twice in one job; if the order flips between
repeats it is noise. Either way the criterion is not loosened in the task:
record both repeats and raise it with the user.

**R2 — `[acc]` differs between arms.** The plan's forward order differs from
Cabana's, which can reach Canopy's summation order. Presents as: a last-digit
difference at some states in T2's probe jobs. First check whether the Cabana
arm itself is reproducible: run the `=0` row twice in one job; if two `=0`
runs differ from each other, Cabana's own non-determinism (wildcard and atomic
ordering, see Approach) is the cause and the comparison must be against the
spread, which is a design change to raise with the user — not a tolerance to
loosen in the task. If `=0` is reproducible and `=1` differs, the plan changed
the order Canopy sees; check the unit test's ordering case before anything
else.

**R3 — Deadlock on a rank-dependent path.** A throw or early return inside
`build()` or `migrate()` on one rank leaves the others in a collective or a
`Waitall`. Presents as: a launch that times out instead of failing. The
unit test's cases 4 and 5 at ranks 2–6 are the guard; the sweep script's
per-launch timeout turns a hang into a FAIL.

**R4 — Persistent buffers on HIP and GPU-aware MPI.** A grown buffer is a new
allocation; if MPI caches a registration for the freed address, a later
transfer could read stale memory. Presents as: wrong values only after a
growth, at np > 1 on HIP. Unit case 2 (grow, shrink, grow) at ranks 2–6 on the
device instance is the guard.

**R5 — The shared dev env.** canopy_profiling's O11 and O10 install into the
same dev env under a one-install-per-task rule. An install here while one of
its jobs runs would SIGBUS that job (CLAUDE.md). Presents as: rc 135 in someone
else's job. Check `flux jobs` before every install, and record in the log
which canopy commit the install carried.

**R6 — A Cabana change looks unavoidable.** If the plan cannot reproduce a
property Beatnik needs (for example a Cabana-side buffer pool proves necessary
on HIP), stop and raise it with the user: a Cabana change is a dependency
decision and goes upstream as its own task, not into this design.
