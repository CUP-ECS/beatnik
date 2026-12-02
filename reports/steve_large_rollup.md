# Large roll-up: the FMM on a 483,074-vertex bubble

This note reports the large roll-up benchmark: the rising bubble restarted at
$t = 3.0$ from a uniformly refined copy of its state, and advanced 50 steps
with the direct sum and with Canopy's FMM. The full comparison tables are in
[steve_large_rollup/sl_compare.md](steve_large_rollup/sl_compare.md), with the
data in `sl_compare.json` beside it. The design is
[tasks/steve-large-rollup.md](../tasks/steve-large-rollup.md), and the run
record is its progress log, section `## T4`
([tasks/steve-large-rollup-progress-log.md](../tasks/steve-large-rollup-progress-log.md)).

## Summary

- **FMM error.** The FMM run differs from the direct-sum run by at most
  1.769e-6 in surface position (`dr max`, step 2050). Its area differs by
  2.267e-7 relative, and its peak sheet strength `max|S|` by 2.300e-5 against
  a value of about 0.700. The floor is the direct sum on one GPU against four
  GPUs, which differ only in summation order. That floor sits at round-off,
  6.106e-16 in position at most. So everything in the FMM row is the FMM's
  approximation, and it grows steadily over the 50 steps.
- **Refinement.** At the restart, the refined surface and the coarse one are
  the same shape to round-off: area, volume, rise and position all agree to
  within 3.275e-14. Quantities built from per-vertex fields do change, because
  the refined mesh resolves them differently: total circulation by 1.721e-2
  relative, `max|S|` by 3.062e-2. This is the expected refinement transient,
  not a solver problem. The coarse floor (coarse one GPU against coarse four
  GPUs) is zero in every progress-line quantity.
- **Wall time.** At 483,074 vertices:

  | run | median s/step | wall to step 2051 |
  | --- | --- | --- |
  | direct, 1 GPU | 9.230 s | 512.752 s |
  | direct, 4 GPUs | 2.841 s | 164.310 s |
  | FMM, 4 GPUs | 4.137 s | 230.988 s |

  Four GPUs are **3.248×** faster than one on the direct sum. The FMM costs
  **1.456×** the direct sum per step on four GPUs.
- **Every run finished.** All five runs reached 50 steps with exit code 0.
  None became unstable, ran out of memory or hit its time limit.

## Setup

Everything restarts from one state: the rising-bubble `noflip` run at
$t = 3.0$, step 2001, with 1,889 vertices and 3,774 faces. The refined runs
start from that state with every edge split four times, giving 483,074
vertices and 966,144 faces. Midpoint splitting leaves the piecewise-flat
surface exactly where it was, so the refined and coarse runs start on the same
geometry.

| Run | Mesh at restart | Biot–Savart (BR) velocity sum | Hardware |
| --- | --- | --- | --- |
| `ld4` | refined, 483,074 vertices | direct | 4 MI300A GPUs, 1 node |
| `lf4` | refined | Canopy FMM, θ = 0.3, order 3, `ncrit` 64 | 4 MI300A GPUs, 1 node |
| `ld1` | refined | direct | 1 MI300A GPU |
| `c4` | coarse, 1,889 vertices | direct | 4 MI300A GPUs, 1 node |
| `c1` | coarse | direct | 1 MI300A GPU |

The four pairs compared are:

- `ld4–lf4`, the FMM's error;
- `ld1–ld4`, the rank-count floor for the refined mesh;
- `c4–ld4`, what refinement changes;
- `c1–c4`, the rank-count floor for the coarse mesh.

The FMM settings are Canopy's defaults, written out on the command line. The
comparison script checks from the launch logs that all five runs received
identical solver arguments.

All five runs use one arguments file, `large.args`. It is the small run's
`noflip` file with these changes:

- **`--dt-edge-power 2`.** Viscosity is integrated explicitly, so the time
  step has to shrink with the square of the shortest edge once the mesh is
  refined. With the default power of 1 the refined run would be unstable.
  With power 2 the refined runs take $dt \approx 7.9 \times 10^{-5}$ (7.86e-05
  at step 2002, 7.88e-05 at step 2051), and the coarse ones keep 1.5e-3.
- **`--no-dynamic-remesh --refine-every 0`.** Connectivity stays fixed. With
  the small run's remesh settings, the remesher would collapse the refined
  edges and undo the refinement unevenly, and remeshing would dominate the
  cost.
- **`--steps 50`**, a progress line every step, and a checkpoint every 10
  steps. That gives seven checkpoints per run, at steps 2001, 2010, …, 2050
  and 2051.

Physics (`A = 0.2`, `eps = 0.04`, `mu = 0.002`, vertex quadrature) is
unchanged. In 50 steps the refined runs reach $t = 3.0039$ and the coarse
runs $t = 3.0750$, so pairs are matched by physical time over the time they
share.

## How accurate is the FMM?

### Shape at matched checkpoints, FMM against direct, 4 GPUs each

| step | relative area difference | rise difference | `dr` max | `dr` rms | `max_Smag` |
| --- | --- | --- | --- | --- | --- |
| 2010 | −2.159e-10 | −3.421e-09 | 3.110e-07 | 4.262e-08 | −2.467e-08 |
| 2020 | −2.785e-08 | −2.333e-08 | 6.656e-07 | 9.138e-08 | 9.134e-06 |
| 2030 | −7.540e-08 | −5.537e-08 | 1.027e-06 | 1.437e-07 | 1.155e-05 |
| 2040 | −1.406e-07 | −9.807e-08 | 1.395e-06 | 2.004e-07 | 1.323e-05 |
| 2050 | −2.267e-07 | −1.527e-07 | 1.769e-06 | 2.612e-07 | 1.429e-05 |

`dr` is the distance between the two surfaces along rays from the centroid,
over the rays that hit both. The enclosed volume agrees to round-off at every
step (at most 8.549e-15 relative). At step 2001 the two runs are identical,
since both start from the same file.

For the floor, compare the direct sum on 1 GPU against 4 GPUs over the same
checkpoints. Every entry is at round-off: `dr max` at most 6.106e-16, and
`max_Smag` at most 2.442e-15. The FMM's gap is therefore its own
approximation error, about ten orders of magnitude above summation-order
noise, and it grows close to linearly over the 50 steps.

There is no seventh row for step 2051. The FMM run's last checkpoint is at
$t = 3.003934$ and the direct run's at $t = 3.003935$. The comparison pairs
a checkpoint only inside the other run's time span, so the direct run's last
file has no partner.

### Progress-line quantities

| pair | `centroid_z` | `zmax` | `volRel` | `max\|S\|` | `dt` |
| --- | --- | --- | --- | --- | --- |
| FMM vs direct, 4 GPUs | 1.000e-06 | 0 | 1.210e-14 | 2.300e-05 | 1.000e-07 |
| *direct, 1 GPU vs 4 GPUs* | *0* | *0* | *1.998e-15* | *0* | *0* |

These are the largest gaps over $t = 3.0001$ to $3.0039$. The progress line
prints $t$ to four decimals, but the refined time step is about
$7.9 \times 10^{-5}$, so several steps print the same $t$. The two runs are
matched on those rounded times. The `centroid_z` and `dt` gaps are one unit in
the last printed digit, at the print resolution. The `max|S|` gap of 2.300e-5
is real: at step 2051 the FMM run prints `max|S|=7.00348e-01` and the direct
run `7.00325e-01`.

For context only: the milestone FMM test bounds the relative velocity error at
1.5e-3. This comparison measures positions and sheet strength, not velocity,
so the two numbers do not compare directly.

## What does refinement change?

At the restart (step 2001), the coarse and refined surfaces against each
other:

| measure | coarse − refined |
| --- | --- |
| relative area | −4.441e-16 |
| relative volume | −4.219e-15 |
| rise | −3.275e-14 |
| `dr` max / rms | 2.776e-16 / 8.610e-17 |
| ring radius | −3.700e-04 |
| centre offset | 1.931e-04 |
| relative total circulation | 1.721e-02 |
| `max_Smag` | 3.062e-02 |

The geometry is the same to round-off. The roll-up observables built from
vertex fields (the vortex ring's position, total circulation, peak sheet
strength) differ by 1e-4 to 3e-2. On the refined mesh the new vertices sit on
flat coarse faces, so their discrete normals, curvatures and sheet strength
are not what a smooth surface would give. Over $t = 3.0015$ to $3.0039$, the
progress lines differ by at most 1.485e-3 in `max|S|` and 2.800e-5 in
`centroid_z`. The minimum face quality is equal (0.691) in both.

The coarse floor, `c1` against `c4`, is zero in every progress-line quantity
over all 50 steps and at most 2.442e-15 in the shape rows. Refinement
therefore moves the vertex-field observables well above any floor while the
shape stays put. That is the signature of the refinement transient. A defect
would show up as growth in the rank-floor or FMM pair with nothing
corresponding in the refinement pair, and the rank floor stays at round-off
throughout.

## Wall time

All times come from timestamps on each launch-log line. Setup runs from launch
to the first progress line and includes loading the refined restart file,
writing the startup checkpoint and taking the first step. Seconds per step are
over the 49 step-to-step intervals after that.

| run | setup (s) | median s/step | mean s/step | wall to step 2051 (s) | peak memory per rank (kB) |
| --- | --- | --- | --- | --- | --- |
| direct, 1 GPU (`ld1`) | 51.079 | 9.230 | 9.422 | 512.752 | 3,480,992 |
| direct, 4 GPUs (`ld4`) | 21.353 | 2.841 | 2.917 | 164.310 | 1,594,452 |
| FMM, 4 GPUs (`lf4`) | 24.285 | 4.137 | 4.218 | 230.988 | 2,037,464 |

| ratio | median s/step | wall to step 2051 |
| --- | --- | --- |
| FMM ÷ direct, 4 GPUs | 1.456 | 1.406 |
| 1 GPU ÷ 4 GPUs, direct | 3.248 | 3.121 |

- **At this size, four GPUs pay off.** The direct sum runs 3.248× faster on
  four GPUs than on one. In the smaller rising-bubble comparison
  ([python_vs_beatnik.md](python_vs_beatnik.md)), four GPUs were slower than
  one.
- **The FMM is close to the direct sum here, not far behind it.** Before this
  run, Canopy had been measured only on meshes an order of magnitude
  smaller, where the direct sum is cheap and the FMM was much slower. At 483,074 vertices the FMM
  costs 1.456× the direct sum per step.
- **The FMM is not tuned.** Every FMM step printed Canopy's warning
  `M2L op count exceeded cap 32768 … remaining pairs route to fallback path`,
  12 times per step (600 in all). The fallback computes the same result pair
  by pair, so accuracy is unaffected, but those pairs miss the faster
  table-driven path. A larger table may make the FMM faster than the direct
  sum at this size.
- **The coarse runs are too fast to time this way.** At 1,889 vertices a step
  takes less time than writing a timestamped log line. Their per-step numbers
  in the full report bound the logging, not the solver.

## Open items

- **FMM M2L table size.** The FMM run overflowed Canopy's M2L operator table
  on every step. Measuring the FMM with a larger table would show whether it
  overtakes the direct sum at 483,074 vertices. That is FMM tuning, outside
  this benchmark.
- **The FMM's velocity error at this size.** This comparison gives position
  and sheet-strength differences after 50 steps, not the per-step relative
  velocity error that the milestone test bounds. A direct velocity comparison
  on the refined state would put the FMM's error on that scale.
- **Longer runs.** 50 steps cover only $t = 3.0$ to $3.0039$, so the FMM's gap
  is still growing at the end. Running further would show whether it levels
  off or keeps growing, and whether the refinement transient decays.
