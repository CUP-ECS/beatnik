# Rising bubble: Beatnik against the Python reference

This note answers the questions behind the rising-bubble benchmark comparison
and Steve's follow-up about it. The full comparison tables are in
[rising_bubble_python_beatnik/rb_compare.md](rising_bubble_python_beatnik/rb_compare.md),
with the data in `rb_compare.json` beside it. The design and the run record are
[tasks/rising_bubble_python_beatnik.md](../tasks/rising_bubble_python_beatnik.md)
and its progress log, section `## T3`.

## Summary

- **Accuracy.** Beatnik follows the Python reference closely through the
  roll-up. In the runs without flips, the gap in centroid height is at most
  2.2e-3 against Python direct and 2.9e-3 against the Python treecode. The gap
  in the bubble's top (`zmax`) is at most 2.9e-3. The two Python runs (direct
  and treecode) differ from each other by 1.5e-3 and 2.5e-3 on the same
  measures. The surface area drifts apart late in the run, to 1.7 % at
  `t = 3.45`. Beatnik keeps 100–200 more vertices than Python, because the two
  remeshers pick different edges.
- **Wall time.** One GPU running Beatnik reaches `t = 3.45` in 56 s. One CPU
  core running the Python reference with the direct sum takes 2,638 s, a
  **47× speedup**. With the treecode, Python takes 2,286 s, a **41× speedup**.
  On four GPUs Beatnik takes 64 s. At only about 2,600 vertices, four ranks are
  slower than one.
- **Steve's follow-up.** We kept edge collapse on in both codes, because
  Tessera does collapse edges, so note 1's fallback was not needed. The finer
  sizing floor did not slow the run down. `dt` stayed at 1.5e-3, and `max|S|`
  peaked near 0.8 with no blow-up in the runs without flips.

## Setup

The run uses Steve's benchmark command with note 2 applied:
`--remesh-h-min 0.006`, `--eps 0.04` and `--remesh-max-splits 800`. All runs
use `--source-quadrature vertex` and go to `t = 3.45`. One arguments file per
variant feeds both codes, and the comparison script checks from the launch logs
that every run received identical solver arguments.

| Run | Code | Hardware | Biot–Savart (BR) velocity sum |
| --- | --- | --- | --- |
| `b1` | Beatnik `adaptive_mesh_bubble` | 1 MI300A GPU | direct |
| `b4` | Beatnik `adaptive_mesh_bubble` | 4 MI300A GPUs, 1 node | direct |
| `pd` | Python `run_adaptive_mesh_bubble.py` | 1 CPU core of the same node type | direct |
| `pt` | Python `run_adaptive_mesh_bubble.py` | 1 CPU core of the same node type | treecode, θ = 0.3 |

Each run was made in two variants:

- **`noflip`** is Steve's setting, `--remesh-flip-min-gain 1e9`: splits and
  collapses only.
- **`flip`** also runs the quality-flip pass at its default gain, because
  Tessera performs flips too.

Beatnik always uses the direct sum. The Python treecode run (`pt`) is there as
a yardstick: comparing it with the Python direct-sum run (`pd`) measures the
reference's own treecode error, a scale for judging Beatnik's gap.

Matching is by physical time, not by step. Scalars are interpolated onto
common times, and checkpoints, written every 0.03 of physical time, are paired
by nearest time.

## What should `--remesh-max-splits` be?

**800.** Steve's value at `--remesh-h-min 0.008` is 450. The number of edges
held at the sizing floor scales with vertex density,
(0.008 / 0.006)² ≈ 1.78, and 450 × 1.78 ≈ 800. The cap should never bind. When
it binds, the two codes keep different edge sets: Beatnik keeps every edge
above a global ratio threshold, and the reference sorts the candidates and
keeps the first `max_splits`.

Neither code reports whether the cap bound in any pass, so this is not
verified. The runs are small enough that the cap is unlikely to have mattered:
peak `V` is about 2,660. The vertex counts part early, while Python is still
collapsing down from 1,514 vertices, which points to a difference in which
edges each code collapses rather than to the split cap. Proving it needs
per-pass split and collapse counts from both codes, which is proposed as a
separate instrumentation task.

## How accurate is Beatnik against the Python run?

### Before the first remesh, the two codes agree exactly

At step 1 (`t = 0.0015`), all four runs print identical progress lines
(`V=1514 F=3024 centroid_z=0.25 zmax=0.5`), and the `t = 0` shapes agree to
4e-16. From the first remesh onward the codes run on different meshes: by
`t = 0.03`, Beatnik has about 110 more vertices than Python in `noflip` and
about 67 more in `flip`.

### Largest gap over the run, `noflip`, `t` from 0 to 3.447

| pair | centroid_z | zmax | max\|S\| | V |
| --- | --- | --- | --- | --- |
| Beatnik 1 GPU vs Python direct | 2.18e-3 | 2.89e-3 | 0.125 | 291 |
| Beatnik 4 GPUs vs Python direct | 2.19e-3 | 2.89e-3 | 0.125 | 290 |
| Beatnik 1 GPU vs Python treecode | 2.91e-3 | 2.39e-3 | 0.206 | 446 |
| *Python direct vs Python treecode* | *1.46e-3* | *2.54e-3* | *0.195* | *155* |
| *Beatnik 1 GPU vs 4 GPUs* | *3e-6* | *0* | *1.3e-5* | *2* |

For scale, the centroid rises from 0.25 to 0.93 by `t = 3.45`, and `zmax`
reaches 1.19.
Relative volume (`volRel`) agrees to 5e-11 in every pair. The italic rows are
the two reference floors:

- Python direct against Python treecode is the reference's own approximation
  error.
- Beatnik on one GPU against four GPUs differs only in the order in which
  sums are added up.

Beatnik's gap from Python direct is the same size as the gap between Python's
two velocity sums: within 1.5× for centroid height and about equal for `zmax`.

### Shape at matched checkpoints, `noflip`, Beatnik 1 GPU vs Python direct

| `t` | relative area difference | rise difference |
| --- | --- | --- |
| 1.2 | 3.1e-4 | — |
| 2.1 | −2.7e-3 | — |
| 3.0 | −9.2e-3 | — |
| 3.45 | −1.7e-2 | 2.2e-3 (largest over the run) |

The rise is the centroid's height above its start. Beatnik ends with more
surface area, consistent with its 100–200 more vertices. For comparison:

- The Python direct and treecode runs differ by 7.2e-3 in area and 1.5e-3 in
  rise at `t = 3.45`, so Beatnik's late area gap is about 2–3 times that floor.
- An earlier test (task M1-D3) restarted the reference solver on Beatnik's
  mesh and measured the difference that comes from mesh realization alone: an
  area gap of 1.06e-2 and a rise gap of 2.5e-3 at `t = 1.24`. At `t = 1.2` this
  run's gap is well under that (area 3.1e-4), and it reaches that order only at
  the end.

We read the gap as a mesh-realization gap, not a solver defect. A solver defect
would show while both codes are still on the same mesh, and before the first
remesh they agree exactly.

### `flip` variant

| pair | centroid_z | zmax | max\|S\| | V |
| --- | --- | --- | --- | --- |
| Beatnik 1 GPU vs Python direct (to `t` 2.937) | 4.02e-3 | 3.19e-3 | 0.141 | 67 |
| Beatnik 1 GPU vs Python treecode (to `t` 3.087) | 3.29e-3 | 3.02e-3 | 0.145 | 67 |
| *Python direct vs Python treecode (to `t` 2.937)* | *1.23e-3* | *1.84e-3* | *0.052* | *29* |
| *Beatnik 1 GPU vs 4 GPUs (to `t` 3.447)* | *3e-5* | *3e-5* | *0.94* | *125* |

The area gap stays at or below 3.4e-3, close to the Python floor of 2.7e-3. The
rise gap is 4.0e-3 against Python direct, about 3× the Python floor.

The flip variant is less stable than the noflip variant:

- **Both Python runs stop before `t = 3.45`** on a `nonfinite mesh-RHS state`.
  - The direct-sum run stops at `t = 3.016`. Its `max|S|` jumps from 0.69 to
    96.5 at `t = 2.967`, so the comparison with it ends at `t = 2.937`.
  - The treecode run stops at `t = 3.099` with no spike in `max|S|` beforehand.
    The overflow starts in the treecode kernel.
- **Beatnik's flip runs reach `t = 3.45`, but drift apart late.** After
  `t ≈ 3.1` the 1-GPU and 4-GPU runs diverge to 101 vertices apart. The 4-GPU
  run ends at `max|S|` 1.73, against 0.78 for the 1-GPU run. Flip decisions
  amplify the tiny differences in summation order.

Investigating this late flip instability is proposed as a separate task.

## Wall time

Wall time is measured from launch, so Beatnik's numbers include about 8 s of
start-up.

| variant, at `t` | Beatnik 1 GPU | Beatnik 4 GPUs | Python direct | Python treecode |
| --- | --- | --- | --- | --- |
| noflip, 3.447 | 55.9 s | 64.2 s | 2,637.7 s | 2,285.8 s |
| flip, 2.997 | 38.2 s | 45.3 s | 2,225.2 s | — |
| flip, 3.087 | 40.7 s | 47.8 s | — | 1,866.0 s |

| variant, at `t` | Python treecode ÷ Beatnik 1 GPU | Python treecode ÷ Beatnik 4 GPUs | Python direct ÷ Beatnik 1 GPU | Python direct ÷ Beatnik 4 GPUs |
| --- | --- | --- | --- | --- |
| noflip, 3.447 | **40.9×** | 35.6× | **47.2×** | 41.1× |
| flip, 3.087 | **45.9×** | 39.0× | — | — |
| flip, 2.997 | 46.6× | 39.4× | **58.2×** | 49.1× |

Every run that reached `t = 3.45` took 2,298 steps at a constant
`dt = 1.5e-3`, so these ratios are also per-step ratios:

| run | overall seconds per step |
| --- | --- |
| Beatnik 1 GPU | 0.024 |
| Beatnik 4 GPUs | 0.028 |
| Python direct | 1.15 (noflip), 1.04 (flip) |
| Python treecode | 0.99 (noflip), 0.91 (flip) |

- **The speedup grows as the run proceeds.** It is 10–18× at `t = 0.3`, where
  Beatnik's start-up dominates, and levels off by about `t = 2.1`.
- **Four GPUs are slower than one at this size.** At 2,600 vertices, the
  communication between ranks costs more than the extra GPUs save. Running on
  several GPUs will pay off on larger problems.
- **This is not a like-for-like hardware comparison.** Beatnik runs on GPUs,
  and the Python reference runs on a single CPU core with numpy.

## Steve's follow-up

> Did you also apply note 1? If Tessera does not collapse edges yet, the serial
> Python run needs `--remesh-collapse-factor 0` too.

**No, because it was not needed: Tessera collapses edges.** Both codes ran
with `--remesh-collapse-factor 0.15`, as in Steve's command, so they perform the
same kinds of mesh operations. Tessera also flips edges, which the `flip`
variant exercises. The `noflip` variant is Steve's setting exactly.

The codes still do not end up with identical meshes. They perform the same
kinds of operations, but each picks its own set of edges, which shows as the
early 70–110-vertex offset described under accuracy. For this reason both the
accuracy and timing comparisons pair runs at matched physical time rather than
matched mesh, and both codes take the same 2,298 steps, so the per-step costs
compare directly.

> A smaller `--remesh-h-min` shrinks the time step along with the smallest
> edges, so the serial run may take several times longer. Keep an eye on
> `max|S|`; a jump by an order of magnitude means the run has gone bad.

**At `--remesh-h-min 0.006` the time step does not shrink, and the serial
Python run reaches `t = 3.45` in 44 minutes.**

- **`dt` stayed at 1.5e-3** throughout every noflip run. The run never
  reached the `--max-sheet-dt-product` limit: 0.006 divided by the peak `max|S|`
  of 0.92 is 6.5e-3, well above 1.5e-3.
- **`max|S|` behaved as in Steve's run.** It rose to about 0.79 by `t ≈ 1.8`,
  settled near 0.68–0.75 through the roll-up, and ended at 0.79 in Python and
  0.92 in Beatnik. There was no order-of-magnitude jump before `t = 3.45` in
  any noflip run.

| `t` | Beatnik 1 GPU `max\|S\|` | Python direct `max\|S\|` |
| --- | --- | --- |
| 0.92 | 0.383 | 0.382 |
| 1.83 | 0.786 | 0.776 |
| 2.73 | 0.680 | 0.697 |
| 3.33 | 0.746 | 0.748 |

- **We applied the stopping rule.** The only order-of-magnitude jump was in the
  Python direct-sum flip run, at `t = 2.967`, and its comparison was cut just
  before that time.
- **The meshes stayed far smaller than in Steve's laptop run.** Python peaked
  at 2,544 vertices in noflip, and Beatnik at 2,660. Steve's laptop run at
  `--remesh-h-min 0.008` reached about 6,500 vertices by `t = 3.45`. At this
  size the serial direct run takes 44 minutes on one tuolumne core.

We have not explained why the finer floor produced fewer vertices. The
configurations differ in more than the floor:

- face quadrature in Steve's run, vertex quadrature here;
- treecode against direct sum;
- `--remesh-max-splits` 450 against 800.

A laptop run of the reference with these exact settings, which Steve offered
in note 1, would settle whether the vertex count is expected. It would also
give an independent reference log for this configuration.

## Open items

- **Per-pass remesh counts.** Neither code prints how many splits and collapses
  each remesh pass makes, or whether a cap bound. Adding them to both codes
  would tell whether the early vertex offset comes from edge selection or from
  a cap.
- **The flip variant's late instability.** This covers the Python stops at
  `t ≈ 3.0–3.1` and the late divergence between Beatnik on 1 and 4 GPUs.
- **Vertex count against Steve's laptop run.** We have about 2,600 vertices at
  `--remesh-h-min 0.006` against his 6,500 at 0.008. A reference run with
  these exact settings would resolve it.
