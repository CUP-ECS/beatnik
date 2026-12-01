#!/usr/bin/env python3
############################################################################
# Copyright (c) 2025 by the Beatnik authors                                #
# All rights reserved.                                                     #
#                                                                          #
# This file is part of the Beatnik library. Beatnik is distributed under a #
# BSD 3-clause license. For the licensing terms see the LICENSE file in    #
# the top-level directory.                                                 #
#                                                                          #
# SPDX-License-Identifier: BSD-3-Clause                                    #
############################################################################
"""Rising-bubble comparison, Beatnik against the Python reference
(`tasks/rising_bubble_python_beatnik.md`, "The comparison"). Analysis of
files already written; runs on the login node.

    /usr/tce/bin/python3 -I scripts/tuolumne/rb_compare.py \\
        --stage /p/lustre5/stewartj/beatnik/rb_stage \\
        --run b1:noflip=<dir> --run b4:noflip=<dir> \\
        --run pd:noflip=<dir> --run pt:noflip=<dir> \\
        --run b1:flip=<dir> ... \\
        --out /p/lustre5/stewartj/beatnik/rb_report

Each ``--run TAG:VARIANT=DIR`` names one job's output directory: ``TAG`` is
``b1``/``b4`` (Beatnik ``.h5``) or ``pd``/``pt`` (Python ``.npz``), and
``VARIANT`` is ``noflip`` or ``flip``. ``DIR`` must hold ``<TAG>.launch.log``
(written by ``rb_compare_{beatnik,python}.flux``) and at least one
``checkpoint_t*_step*`` file. Writes ``rb_compare.json`` and ``rb_compare.md``
into ``--out``, which must be empty or absent.

What is checked, loudly (exit 1, naming the run):

- the directory has its launch log and checkpoints;
- the launch log's first line has the form
  ``<epoch> [rb_compare] <tag> start=<epoch> {np=<n>|cores=1} nodes=1 args: ...``
  with the run's tag, its rank count (``b1`` np=1, ``b4`` np=4, Python
  cores=1) and its BR mode (``pt`` treecode, every other run direct);
- every line carries an epoch prefix, and every progress line (body starting
  ``step=``) parses as ``key=value`` tokens holding the compared keys;
- argument parity: the recorded arguments with the job script's appended set
  (BR mode and treecode flags, ``--checkpoint-dir``, ``--output``,
  ``--t-end``, ``--restart-from``) removed are identical across the runs of a
  variant and equal ``<stage>/<variant>.args``; ``noflip`` and ``flip`` differ
  only by ``--remesh-flip-min-gain 1e9``, present in ``noflip``.

What is computed, for each pair ``b1-pd b4-pd b1-pt b4-pt pd-pt b1-b4`` in each
variant and ``noflip-flip`` for each run (a pair with an absent member is
listed as skipped). Everything is matched in physical time, never by index:

- **scalars** from the progress lines (``centroid_z zmax volRel max|S| V F
  minQ minEdge dt``): each run's series is linearly interpolated onto the
  union of both runs' progress times in the common interval; reported as the
  largest ``|B - A|`` and the signed ``B - A`` at the last common time;
- **shape** from the checkpoints: each checkpoint of the first member is
  paired with the second member's nearest-in-time checkpoint (``|dt|``
  reported); total area, enclosed volume, the reference's roll-up
  observables (``zmodel3d/rollup_observables.py``, computed from each code's
  vertices, faces and potential through the reference's own
  ``potential_sheet_vector``) and the radial-function difference ``dr`` (rays
  from the first member's area-weighted centroid, as in
  ``scripts/tuolumne/m1d3_drift.py``);
- **wall time** from the launch log's epoch stamps: wall since launch at
  ``t = 0.3, 0.6, ...``, at each variant's ``t_pd`` and at 3.45 where reached,
  s/step per interval and overall, and ``wall_python / wall_beatnik`` at each
  common time and at the largest time both reached.

Comparison window (risk R2): a run's series is cut at its first progress line
whose ``max|S|`` exceeds ten times the value three lines earlier while that
value is at least ``SPIKE_FLOOR``, whose ``dt`` is at ``--min-dt``, or whose
compared values are not finite, and at a ``nonfinite`` stop line. A pair is
compared only at times before the earlier of its members' cuts.
"""

import argparse
import datetime
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

TAGS = ("b1", "b4", "pd", "pt")
VARIANTS = ("noflip", "flip")
ACCURACY_PAIRS = (("b1", "pd"), ("b4", "pd"), ("b1", "pt"), ("b4", "pt"),
                  ("pd", "pt"), ("b1", "b4"))
BEATNIK_TAGS = ("b1", "b4")
PYTHON_TAGS = ("pd", "pt")
EXPECTED_RANKS = {"b1": "np=1", "b4": "np=4", "pd": "cores=1", "pt": "cores=1"}
EXPECTED_BR = {"b1": "direct", "b4": "direct", "pd": "direct",
               "pt": "treecode"}

# Flags each job script appends after the arguments file, and how many value
# tokens each takes.
APPENDED = {"--br-approximation": 1, "--br-treecode-theta": 1,
            "--br-treecode-order": 1, "--br-treecode-ncrit": 1,
            "--checkpoint-dir": 1, "--output": 1, "--t-end": 1,
            "--restart-from": 1}
# The only option the two variants' arguments files may differ by.
FLIP_ONLY = ("--remesh-flip-min-gain", ("1e9",))

SCALAR_KEYS = ("centroid_z", "zmax", "volRel", "max|S|", "V", "F", "minQ",
               "minEdge", "dt")
PROGRESS_KEYS = ("step", "t") + SCALAR_KEYS

SPIKE_FACTOR = 10.0     # R2: "max|S| rising more than tenfold ..."
SPIKE_LAG = 3           # "... over a few progress lines"
SPIKE_FLOOR = 0.1       # below it max|S| is still in its start-up growth
WALL_GRID_STEP = 0.3
T_BENCHMARK = 3.45

NTH, NPH = 36, 24       # ray grid of m1d3_drift.py: 5-degree polar bands,
                        # 15-degree azimuths
RAY_BATCH_ENTRIES = 2_000_000   # rays x faces per raycast batch

FIRST_LINE = re.compile(
    r"^(?P<epoch>\d+\.\d+) \[rb_compare\] (?P<tag>\S+) start=(?P<start>\d+\.\d+) "
    r"(?P<ranks>np=\d+|cores=\d+) nodes=1 args: (?P<args>.*)$")
STAMPED = re.compile(r"^(?P<epoch>\d+\.\d+) (?P<body>.*)$")
KEY_VALUE = re.compile(r"(\S+?)=\s*(\S+)")


class Fail(Exception):
    """A loud failure; the message names the run."""


# ===========================================================================
# Run discovery and the launch log
# ===========================================================================


def parse_run_spec(spec):
    m = re.match(r"^([^:=]+):([^:=]+)=(.+)$", spec)
    if not m:
        raise Fail(f"--run {spec!r}: expected TAG:VARIANT=DIR")
    tag, variant, path = m.groups()
    if tag not in TAGS:
        raise Fail(f"--run {spec!r}: tag must be one of {', '.join(TAGS)}")
    if variant not in VARIANTS:
        raise Fail(f"--run {spec!r}: variant must be one of "
                   f"{', '.join(VARIANTS)}")
    return tag, variant, os.path.abspath(path)


def split_options(tokens, where):
    """Group a token list into ``[(flag, (values...)), ...]``."""
    out = []
    for tok in tokens:
        if tok.startswith("--"):
            out.append((tok, []))
        elif not out:
            raise Fail(f"{where}: argument {tok!r} precedes any option")
        else:
            out[-1][1].append(tok)
    return [(flag, tuple(vals)) for flag, vals in out]


def options_dict(options, where):
    seen = {}
    for flag, vals in options:
        if flag in seen:
            raise Fail(f"{where}: option {flag} appears more than once")
        seen[flag] = vals
    return seen


def read_args_file(path):
    with open(path) as fh:
        text = " ".join(line.strip() for line in fh
                        if line.strip() and not line.lstrip().startswith("#"))
    return options_dict(split_options(text.split(), path), path)


def parse_progress(body, where):
    fields = dict(KEY_VALUE.findall(body))
    values = {}
    for key in PROGRESS_KEYS:
        if key not in fields:
            raise Fail(f"{where}: progress line has no {key}=: {body!r}")
        try:
            values[key] = float(fields[key])
        except ValueError:
            raise Fail(f"{where}: progress line {key}={fields[key]!r} is not "
                       f"a number: {body!r}") from None
    return values


def read_launch_log(key, run_dir):
    tag, variant = key
    name = f"{tag}:{variant}"
    path = os.path.join(run_dir, f"{tag}.launch.log")
    if not os.path.isfile(path):
        raise Fail(f"run {name} ({run_dir}): no {tag}.launch.log")
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    if not lines:
        raise Fail(f"run {name} ({path}): empty launch log")
    m = FIRST_LINE.match(lines[0])
    if not m:
        raise Fail(f"run {name} ({path}): first line is not "
                   f"'<epoch> [rb_compare] <tag> start=<epoch> "
                   f"{{np=<n>|cores=1}} nodes=1 args: ...': {lines[0][:160]!r}")
    if m["tag"] != tag:
        raise Fail(f"run {name} ({path}): launch log is for tag {m['tag']!r}")
    if m["ranks"] != EXPECTED_RANKS[tag]:
        raise Fail(f"run {name} ({path}): launched with {m['ranks']}, "
                   f"expected {EXPECTED_RANKS[tag]}")

    options = split_options(m["args"].split(), f"run {name} ({path})")
    appended = options_dict([o for o in options if o[0] in APPENDED],
                            f"run {name} ({path})")
    for flag, vals in appended.items():
        if len(vals) != APPENDED[flag]:
            raise Fail(f"run {name} ({path}): {flag} takes {APPENDED[flag]} "
                       f"value(s), got {vals!r}")
    br = appended.get("--br-approximation", ("",))[0]
    if br != EXPECTED_BR[tag]:
        raise Fail(f"run {name} ({path}): --br-approximation {br!r}, "
                   f"expected {EXPECTED_BR[tag]}")
    solver = options_dict([o for o in options if o[0] not in APPENDED],
                          f"run {name} ({path})")
    t_end = float(appended["--t-end"][0]) if "--t-end" in appended else None
    min_dt = float(solver["--min-dt"][0]) if "--min-dt" in solver else 0.0

    start = float(m["start"])
    progress = []
    stop = None
    for lineno, line in enumerate(lines[1:], start=2):
        s = STAMPED.match(line)
        if not s:
            raise Fail(f"run {name} ({path}:{lineno}): line has no epoch "
                       f"prefix: {line[:160]!r}")
        body = s["body"]
        if body.startswith("step="):
            vals = parse_progress(body, f"run {name} ({path}:{lineno})")
            vals["wall"] = float(s["epoch"]) - start
            progress.append(vals)
        elif "nonfinite" in body and stop is None:
            stop = dict(line=lineno, text=body)
    if not progress:
        raise Fail(f"run {name} ({path}): no progress lines")

    # Non-decreasing time; a repeated time keeps the later line.
    series = []
    for vals in progress:
        if series and vals["t"] < series[-1]["t"]:
            raise Fail(f"run {name} ({path}): progress time goes backwards "
                       f"at t={vals['t']} after t={series[-1]['t']}")
        if series and vals["t"] == series[-1]["t"]:
            series[-1] = vals
        else:
            series.append(vals)

    cut_t, cut_reason = math.inf, None
    smax = [v["max|S|"] for v in series]
    for i, vals in enumerate(series):
        reason = None
        if not all(math.isfinite(vals[k]) for k in SCALAR_KEYS):
            reason = "non-finite progress value"
        elif (i >= SPIKE_LAG and smax[i - SPIKE_LAG] >= SPIKE_FLOOR
              and smax[i] > SPIKE_FACTOR * smax[i - SPIKE_LAG]):
            reason = (f"max|S| {smax[i]:.3g} > {SPIKE_FACTOR:g} x "
                      f"{smax[i - SPIKE_LAG]:.3g} {SPIKE_LAG} lines earlier")
        elif (vals["dt"] <= min_dt * (1.0 + 1e-6)
              and not (t_end is not None and vals["t"] >= t_end - 1e-12)):
            reason = f"dt {vals['dt']:.3g} at --min-dt {min_dt:g}"
        if reason:
            cut_t, cut_reason = vals["t"], reason
            break
    if stop is not None:
        stop_t = series[-1]["t"]
        st = re.search(r"\bt=([0-9.eE+-]+)", stop["text"])
        if st:
            stop_t = float(st.group(1))
        if stop_t < cut_t:
            cut_t, cut_reason = stop_t, f"nonfinite stop: {stop['text']}"

    return dict(
        name=name, tag=tag, variant=variant, dir=run_dir, launch_log=path,
        start=start, ranks=m["ranks"], br=br,
        br_options={k: list(v) for k, v in appended.items()
                    if k.startswith("--br-")},
        t_end=t_end, restart_from=appended.get("--restart-from", (None,))[0],
        solver=solver, series=series, cut_t=cut_t, cut_reason=cut_reason,
        stop=stop)


def check_parity(runs, stage):
    """Raise Fail on any argument difference the design does not allow."""
    reference = {}
    for key in sorted(runs, key=lambda k: (VARIANTS.index(k[1]),
                                           TAGS.index(k[0]))):
        run = runs[key]
        variant = key[1]
        if variant not in reference:
            reference[variant] = run
            continue
        first = reference[variant]
        diff = describe_difference(first["solver"], run["solver"])
        if diff:
            raise Fail(f"argument parity: run {run['name']} "
                       f"({run['launch_log']}) differs from run "
                       f"{first['name']} ({first['launch_log']}) in {diff}")
    for variant, run in reference.items():
        args_path = os.path.join(stage, f"{variant}.args")
        if not os.path.isfile(args_path):
            raise Fail(f"argument parity: {args_path} does not exist")
        diff = describe_difference(read_args_file(args_path), run["solver"])
        if diff:
            raise Fail(f"argument parity: run {run['name']} "
                       f"({run['launch_log']}) differs from {args_path} "
                       f"in {diff}")
    if len(reference) == 2:
        noflip = dict(reference["noflip"]["solver"])
        flip = reference["flip"]["solver"]
        flag, vals = FLIP_ONLY
        if noflip.pop(flag, None) != vals or flag in flip:
            raise Fail(f"argument parity: noflip ({reference['noflip']['name']})"
                       f" must carry {flag} {' '.join(vals)} and flip "
                       f"({reference['flip']['name']}) must not")
        diff = describe_difference(noflip, flip)
        if diff:
            raise Fail(f"argument parity: noflip ({reference['noflip']['name']})"
                       f" and flip ({reference['flip']['name']}) differ "
                       f"beyond {flag} in {diff}")


def describe_difference(a, b):
    parts = []
    for flag in sorted(set(a) | set(b)):
        if a.get(flag) != b.get(flag):
            fmt = lambda v: "absent" if v is None else (" ".join(v) or "set")
            parts.append(f"{flag}: {fmt(b.get(flag))} vs {fmt(a.get(flag))}")
    return "; ".join(parts)


# ===========================================================================
# Checkpoints and shape
# ===========================================================================


def list_checkpoints(run):
    ext = run.get("ext")
    if ext is None:
        ext = "h5" if run["tag"] in BEATNIK_TAGS else "npz"
    files = sorted(glob.glob(os.path.join(run["dir"],
                                          f"checkpoint_t*_step*.{ext}")))
    if not files:
        raise Fail(f"run {run['name']} ({run['dir']}): no checkpoint_t*_step*"
                   f".{ext} checkpoints")
    return files


def face_areas(X, F):
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def centroid(X, F):
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    A = face_areas(X, F)
    return (A[:, None] * (a + b + c) / 3.0).sum(0) / A.sum()


def directions():
    th = (np.arange(NTH) + 0.5) * np.pi / NTH
    ph = np.arange(NPH) * 2 * np.pi / NPH
    T, P = np.meshgrid(th, ph, indexing="ij")
    return np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)],
                    -1).reshape(-1, 3)


def raycast(X, F, o, D):
    """Möller-Trumbore, every ray against every face (m1d3_drift.py's
    casting, batched over rays). Returns the farthest positive hit distance
    per ray (``-inf`` for a miss)."""
    a, b, c = X[F[:, 0]] - o, X[F[:, 1]] - o, X[F[:, 2]] - o
    e1, e2 = b - a, c - a
    s = -a
    q = np.cross(s, e1)
    t_num = np.einsum("mk,mk->m", e2, q)
    r = np.empty(len(D))
    batch = max(1, RAY_BATCH_ENTRIES // max(1, len(F)))
    for i in range(0, len(D), batch):
        d = D[i:i + batch]
        p = np.cross(d[:, None, :], e2[None])
        det = np.einsum("nmk,mk->nm", p, e1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        u = np.einsum("nmk,mk->nm", p, s) * inv
        v = (d @ q.T) * inv
        t = t_num[None, :] * inv
        hit = (ok & (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12)
               & (t > 0))
        r[i:i + batch] = np.where(hit, t, -np.inf).max(1)
    return r


class Checkpoints:
    """Per-run checkpoint list, loaded lazily and cached."""

    def __init__(self, run, load_any, state_type, rollup):
        self.run = run
        self.files = list_checkpoints(run)
        self._load_any, self._state, self._rollup = load_any, state_type, rollup
        self._cache = {}
        self.times = np.array([self.meta(i)["t"] for i in range(len(self.files))])
        order = np.argsort(self.times, kind="stable")
        self.files = [self.files[i] for i in order]
        self.times = self.times[order]

    def meta(self, i):
        return self.load(i, shape=False)

    def load(self, i, shape=True):
        f = self.files[i]
        if f in self._cache and (not shape or "area" in self._cache[f]):
            return self._cache[f]
        try:
            d = self._load_any(f)
        except Exception as exc:  # noqa: BLE001 - re-raised naming the run
            raise Fail(f"run {self.run['name']}: cannot read {f}: {exc}") from exc
        for k in ("time", "step", "vertices", "faces", "potential"):
            if k not in d:
                raise Fail(f"run {self.run['name']}: {f} has no {k!r}")
        X = np.asarray(d["vertices"], np.float64)
        F = np.asarray(d["faces"]).astype(np.int64)
        entry = dict(file=f, t=float(np.asarray(d["time"])),
                     step=int(np.asarray(d["step"])), V=len(X), F=len(F))
        if shape:
            a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
            obs = self._rollup(self._state(vertices=X, faces=F,
                                           potential=np.asarray(d["potential"],
                                                                np.float64)))
            entry.update(
                X=X, Fc=F, area=float(face_areas(X, F).sum()),
                volume=float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()
                             / 6.0),
                centroid=centroid(X, F).tolist(),
                rollup={k: (list(map(float, v)) if isinstance(v, tuple)
                            else float(v)) for k, v in obs.items()})
        self._cache[f] = entry
        return entry


# ===========================================================================
# Comparisons
# ===========================================================================


def scalar_pair(A, B):
    lo = max(A["series"][0]["t"], B["series"][0]["t"])
    cut = min(A["cut_t"], B["cut_t"])
    hi = min(A["series"][-1]["t"], B["series"][-1]["t"])
    tA = np.array([v["t"] for v in A["series"]])
    tB = np.array([v["t"] for v in B["series"]])
    ts = np.union1d(tA, tB)
    ts = ts[(ts >= lo) & (ts <= hi) & (ts < cut)]
    if len(ts) == 0:
        return None
    out = dict(t_first=float(ts[0]), t_last=float(ts[-1]), n_times=len(ts),
               max_abs=dict(), last=dict(), a_last=dict())
    for k in SCALAR_KEYS:
        a = np.interp(ts, tA, [v[k] for v in A["series"]])
        b = np.interp(ts, tB, [v[k] for v in B["series"]])
        out["max_abs"][k] = float(np.abs(b - a).max())
        out["last"][k] = float(b[-1] - a[-1])
        out["a_last"][k] = float(a[-1])
    return out


def shape_pair(A, B, ckA, ckB, D, cast_cache, tol):
    cut = min(A["cut_t"], B["cut_t"])
    rows = []
    for i, tA in enumerate(ckA.times):
        if tA >= cut or tA < ckB.times[0] - tol or tA > ckB.times[-1] + tol:
            continue
        j = int(np.argmin(np.abs(ckB.times - tA)))
        if ckB.times[j] >= cut:
            continue
        a, b = ckA.load(i), ckB.load(j)
        o = np.asarray(a["centroid"])
        key_a = (a["file"], tuple(o))
        if key_a not in cast_cache:
            cast_cache[key_a] = raycast(a["X"], a["Fc"], o, D)
        rA = cast_cache[key_a]
        rB = raycast(b["X"], b["Fc"], o, D)
        both = np.isfinite(rA) & np.isfinite(rB)
        dr = rB[both] - rA[both]
        ra, rb = a["rollup"], b["rollup"]
        rows.append(dict(
            t_a=a["t"], t_b=b["t"], abs_dt=abs(b["t"] - a["t"]),
            step_a=a["step"], step_b=b["step"],
            V_a=a["V"], V_b=b["V"], F_a=a["F"], F_b=b["F"],
            area_a=a["area"], area_rel=b["area"] / a["area"] - 1.0,
            volume_a=a["volume"], volume_rel=b["volume"] / a["volume"] - 1.0,
            rise=b["centroid"][2] - a["centroid"][2],
            center_dist=float(np.linalg.norm(np.subtract(rb["center"],
                                                         ra["center"]))),
            ring_R=rb["ring_R"] - ra["ring_R"],
            ring_Z=rb["ring_Z"] - ra["ring_Z"],
            roll_up_radius=rb["roll_up_radius"] - ra["roll_up_radius"],
            max_height=rb["max_height"] - ra["max_height"],
            total_circ_rel=rb["total_circ"] / ra["total_circ"] - 1.0,
            max_Smag=rb["max_Smag"] - ra["max_Smag"],
            dr_max=float(np.abs(dr).max()) if dr.size else math.nan,
            dr_rms=float(np.sqrt((dr ** 2).mean())) if dr.size else math.nan,
            rays_missed=int(len(D) - both.sum()),
            rollup_a=ra, rollup_b=rb))
    return rows


def wall_at(run, t):
    s = run["series"]
    ts = [v["t"] for v in s]
    if not ts[0] <= t <= ts[-1]:
        return None
    return (float(np.interp(t, ts, [v["wall"] for v in s])),
            float(np.interp(t, ts, [v["step"] for v in s])))


def wall_grid(t_pd):
    grid = {round(WALL_GRID_STEP * k, 10)
            for k in range(1, int(T_BENCHMARK / WALL_GRID_STEP) + 1)}
    grid.add(T_BENCHMARK)
    if t_pd is not None:
        grid.add(t_pd)
    return sorted(grid)


def run_wall(run, grid):
    s = run["series"]
    last = s[-1]
    rows, prev_wall, prev_step = [], 0.0, 0.0
    for t in grid:
        w = wall_at(run, t)
        if w is None:
            continue
        wall, step = w
        rows.append(dict(t=t, wall=wall, step=step,
                         s_per_step_interval=((wall - prev_wall)
                                              / (step - prev_step)
                                              if step > prev_step else math.nan)))
        prev_wall, prev_step = wall, step
    return dict(t_last=last["t"], step_last=int(last["step"]),
                wall_last=last["wall"],
                s_per_step=(last["wall"] / last["step"] if last["step"] > 0
                            else math.nan),
                at=rows)


def speedups(py, bk, grid):
    t_common = min(py["series"][-1]["t"], bk["series"][-1]["t"])
    times = [t for t in grid if t <= t_common] + [t_common]
    rows = []
    for t in sorted(set(times)):
        wp, wb = wall_at(py, t), wall_at(bk, t)
        if wp is None or wb is None:
            continue
        rows.append(dict(t=t, largest_common=(t == t_common),
                         wall_python=wp[0], wall_beatnik=wb[0],
                         speedup=wp[0] / wb[0] if wb[0] > 0 else math.nan))
    return rows


# ===========================================================================
# Report
# ===========================================================================


def g(x, fmt="{:.3e}"):
    if x is None:
        return "—"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return fmt.format(x)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def shape_rows_shown(rows):
    """Rows nearest each multiple of WALL_GRID_STEP, plus the last."""
    if not rows:
        return []
    keep = {len(rows) - 1}
    t = np.array([r["t_a"] for r in rows])
    for k in range(int(t[-1] / WALL_GRID_STEP) + 1):
        keep.add(int(np.argmin(np.abs(t - k * WALL_GRID_STEP))))
    return [rows[i] for i in sorted(keep)]


def write_markdown(path, report):
    L = ["# Rising bubble: Beatnik against the Python reference", "",
         f"Generated {report['generated']} by `scripts/tuolumne/rb_compare.py`.",
         f"Stage `{report['stage']}`; `COMMIT` header:", "", "```"]
    L += report["commit_head"] + ["```", "",
         "Hardware: Beatnik on AMD MI300A GPUs (one GPU per rank, `b1` one "
         "rank, `b4` four ranks on one node); Python on one CPU core of the "
         "same node type (`flux run -N 1 -n 1`, `OMP_NUM_THREADS=1`).", "",
         "Differences are `B - A` for pair `A–B`; `_rel` columns are "
         "`B/A - 1`. Scalars are interpolated in time onto the union of both "
         "runs' progress times; shapes pair each checkpoint of `A` with the "
         "nearest-in-time checkpoint of `B`.", "", "## Runs", ""]
    rows = []
    for r in report["runs"]:
        rows.append([r["name"], f"`{r['dir']}`", r["ranks"], r["br"],
                     str(r["progress_lines"]), g(r["t_last"], "{:.4f}"),
                     str(r["step_last"]), str(r["checkpoints"]),
                     g(r["checkpoint_t_last"], "{:.4f}"),
                     "—" if r["cut_t"] is None else
                     f"{r['cut_t']:.4f} ({r['cut_reason']})",
                     r["restart_from"] or "—"])
    L += md_table(["run", "dir", "ranks", "BR", "progress lines", "t last",
                   "step last", "checkpoints", "ckpt t last", "R2 cut",
                   "restart from"], rows)
    if report["skipped"]:
        L += ["", "Skipped pairs:", ""]
        L += [f"- {s['pair']}: {s['reason']}" for s in report["skipped"]]

    groups = [(f"Variant `{v}`", [p for p in report["pairs"]
                                  if p["kind"] == "accuracy"
                                  and p["variant"] == v]) for v in VARIANTS]
    groups.append(("Mesh-operation sensitivity, `noflip–flip`",
                   [p for p in report["pairs"] if p["kind"] == "mesh_ops"]))
    for title, pairs in groups:
        if not pairs:
            continue
        L += ["", f"## {title}", "", "### Scalars: max |B − A| over the "
              "common interval", ""]
        rows = []
        for p in pairs:
            s = p["scalars"]
            rows.append([p["pair"], g(s["t_first"], "{:.4f}"),
                         g(s["t_last"], "{:.4f}"), str(s["n_times"])]
                        + [g(s["max_abs"][k]) for k in SCALAR_KEYS])
        L += md_table(["pair", "t from", "t to", "n"]
                      + [k.replace("|", "\\|") for k in SCALAR_KEYS], rows)
        L += ["", "### Scalars: B − A at the last common time", ""]
        rows = [[p["pair"], g(p["scalars"]["t_last"], "{:.4f}")]
                + [g(p["scalars"]["last"][k]) for k in SCALAR_KEYS]
                for p in pairs]
        L += md_table(["pair", "t"] + [k.replace("|", "\\|")
                                       for k in SCALAR_KEYS], rows)
        L += ["", "### Shape and roll-up (checkpoints nearest each multiple of "
              f"{WALL_GRID_STEP}, and the last; every pair is in the JSON)", ""]
        rows = []
        for p in pairs:
            for r in shape_rows_shown(p["shape"]):
                rows.append([p["pair"], g(r["t_a"], "{:.4f}"), g(r["abs_dt"]),
                             f"{r['V_a']}/{r['V_b']}", g(r["area_rel"]),
                             g(r["volume_rel"]), g(r["rise"]),
                             g(r["center_dist"]), g(r["ring_R"]),
                             g(r["ring_Z"]), g(r["roll_up_radius"]),
                             g(r["max_height"]), g(r["total_circ_rel"]),
                             g(r["max_Smag"]), g(r["dr_max"]), g(r["dr_rms"]),
                             str(r["rays_missed"])])
        L += md_table(["pair", "t_A", "\\|Δt\\|", "V A/B", "area_rel",
                       "volume_rel", "rise", "\\|Δcenter\\|", "ring_R",
                       "ring_Z", "roll_up_radius", "max_height",
                       "total_circ_rel", "max_Smag", "dr max", "dr rms",
                       "rays missed"], rows)

    for v in VARIANTS:
        wall = report["wall"].get(v)
        if not wall:
            continue
        L += ["", f"## Wall time, variant `{v}`", "",
              f"`t_pd` = {g(wall['t_pd'], '{:.4f}')}. Wall is seconds since "
              "the launch-log start stamp, interpolated in `t` between "
              "progress lines.", ""]
        rows = []
        for name, rw in wall["runs"].items():
            rows.append([name, g(rw["t_last"], "{:.4f}"), str(rw["step_last"]),
                         g(rw["wall_last"], "{:.1f}"), g(rw["s_per_step"])])
        L += md_table(["run", "t last", "step last", "wall last (s)",
                       "s/step overall"], rows)
        rows = []
        for name, rw in wall["runs"].items():
            for a in rw["at"]:
                rows.append([name, g(a["t"], "{:.4f}"), g(a["wall"], "{:.1f}"),
                             g(a["step"], "{:.0f}"),
                             g(a["s_per_step_interval"])])
        if rows:
            L += [""] + md_table(["run", "t", "wall (s)", "step",
                                  "s/step since previous t"], rows)
        rows = []
        for sp in wall["speedups"]:
            for r in sp["rows"]:
                rows.append([sp["pair"], g(r["t"], "{:.4f}")
                             + (" (largest common)" if r["largest_common"]
                                else ""),
                             g(r["wall_python"], "{:.1f}"),
                             g(r["wall_beatnik"], "{:.1f}"),
                             g(r["speedup"], "{:.3g}")])
        L += [""] + md_table(["python / beatnik", "t", "wall python (s)",
                              "wall beatnik (s)", "speedup"], rows)
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def count_nonfinite(obj):
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_nonfinite(v) for v in obj)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    help="staged directory: <variant>.args, COMMIT, reference/")
    ap.add_argument("--run", action="append", required=True, metavar="TAG:VARIANT=DIR")
    ap.add_argument("--out", required=True, help="report directory (empty or absent)")
    args = ap.parse_args(argv)

    stage = os.path.abspath(args.stage)
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "regression_tests"))
    sys.path.insert(0, os.path.join(stage, "reference"))
    from compare_output import load_any
    from zmodel3d.mesh_solver import MeshPotentialZModelState
    from zmodel3d.rollup_observables import rollup_observables

    out = os.path.abspath(args.out)
    if os.path.isdir(out) and os.listdir(out):
        raise Fail(f"refusing to write into non-empty --out {out}")

    dirs = {}
    for spec in args.run:
        tag, variant, path = parse_run_spec(spec)
        if (tag, variant) in dirs:
            raise Fail(f"run {tag}:{variant} given twice")
        dirs[(tag, variant)] = path
    runs = {k: read_launch_log(k, d) for k, d in dirs.items()}
    check_parity(runs, stage)
    cks = {k: Checkpoints(r, load_any, MeshPotentialZModelState,
                          rollup_observables) for k, r in runs.items()}

    pair_specs = [("accuracy", v, (a, v), (b, v))
                  for v in VARIANTS for a, b in ACCURACY_PAIRS]
    pair_specs += [("mesh_ops", None, (t, "noflip"), (t, "flip")) for t in TAGS]
    D = directions()
    cast_cache = {}
    pairs, skipped = [], []
    for kind, variant, ka, kb in pair_specs:
        label = (f"{ka[0]}–{kb[0]}" if kind == "accuracy"
                 else f"{ka[0]} noflip–flip")
        full = label if kind == "mesh_ops" else f"{label} ({variant})"
        missing = [f"{k[0]}:{k[1]}" for k in (ka, kb) if k not in runs]
        if missing:
            skipped.append(dict(pair=full, reason="absent: " + ", ".join(missing)))
            continue
        A, B = runs[ka], runs[kb]
        scal = scalar_pair(A, B)
        if scal is None:
            skipped.append(dict(pair=full, reason="no common progress time "
                                "before the R2 cut"))
            continue
        tol = 0.5 * float(A["solver"].get("--checkpoint-every-time", ("0",))[0])
        shape = shape_pair(A, B, cks[ka], cks[kb], D, cast_cache, tol)
        print(f"rb_compare: {full}: {scal['n_times']} common progress times, "
              f"{len(shape)} checkpoint pairs", flush=True)
        pairs.append(dict(kind=kind, variant=variant, pair=label,
                          a=A["name"], b=B["name"],
                          cut_t=min(A["cut_t"], B["cut_t"]),
                          scalars=scal, shape=shape))

    wall = {}
    for v in VARIANTS:
        present = {t: runs[(t, v)] for t in TAGS if (t, v) in runs}
        if not present:
            continue
        t_pd = present["pd"]["series"][-1]["t"] if "pd" in present else None
        grid = wall_grid(t_pd)
        wall[v] = dict(
            t_pd=t_pd, grid=grid,
            runs={t: run_wall(r, grid) for t, r in present.items()},
            speedups=[dict(pair=f"{p}/{b}", rows=speedups(present[p],
                                                          present[b], grid))
                      for p in PYTHON_TAGS for b in BEATNIK_TAGS
                      if p in present and b in present])

    commit_path = os.path.join(stage, "COMMIT")
    commit_head = []
    if os.path.isfile(commit_path):
        with open(commit_path) as fh:
            commit_head = [ln.rstrip("\n") for ln in fh
                           if ln.split(" ", 1)[0] in
                           ("staged_at", "beatnik_dev_head",
                            "beatnik_production_head", "bin/adaptive_mesh_bubble",
                            "reference_head")]

    run_rows = []
    for k in sorted(runs, key=lambda k: (VARIANTS.index(k[1]), TAGS.index(k[0]))):
        r, ck = runs[k], cks[k]
        run_rows.append(dict(
            name=r["name"], dir=r["dir"], launch_log=r["launch_log"],
            ranks=r["ranks"], br=r["br"], br_options=r["br_options"],
            start=r["start"], t_end=r["t_end"], restart_from=r["restart_from"],
            progress_lines=len(r["series"]), t_last=r["series"][-1]["t"],
            step_last=int(r["series"][-1]["step"]),
            last_progress=r["series"][-1],
            checkpoints=len(ck.files), checkpoint_t_last=float(ck.times[-1]),
            cut_t=None if math.isinf(r["cut_t"]) else r["cut_t"],
            cut_reason=r["cut_reason"], stop=r["stop"]))
    for p in pairs:
        if math.isinf(p["cut_t"]):
            p["cut_t"] = None

    report = dict(
        generated=datetime.datetime.now().isoformat(timespec="seconds"),
        stage=stage, commit_head=commit_head,
        invocation=" ".join([os.path.basename(__file__)]
                            + (argv if argv is not None else sys.argv[1:])),
        runs=run_rows, pairs=pairs, skipped=skipped, wall=wall)

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "rb_compare.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    write_markdown(os.path.join(out, "rb_compare.md"), report)
    print(f"rb_compare: {len(pairs)} pairs compared, {len(skipped)} skipped; "
          f"{count_nonfinite(report)} non-finite numbers; wrote "
          f"{out}/rb_compare.{{json,md}}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Fail as exc:
        print(f"rb_compare: FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
