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
"""Large roll-up comparison of the 50-step restarts at t = 3.0
(`tasks/steve-large-rollup.md`, "The comparison"). Analysis of files already
written; runs on the login node.

    /usr/tce/bin/python3 -I scripts/tuolumne/sl_compare.py \\
        --stage /p/lustre5/stewartj/beatnik/rb/stage \\
        --run c1=<dir> --run c4=<dir> --run ld1=<dir> --run ld4=<dir> \\
        --run lf4=<dir> \\
        --out /p/lustre5/stewartj/beatnik/rb/report

Each ``--run TAG=DIR`` names one ``sl_run.flux`` output directory: ``TAG`` is
``c1``/``c4`` (coarse restart, direct BR, 1/4 ranks), ``ld1``/``ld4``
(refined ``split4`` restart, direct BR, 1/4 ranks) or ``lf4`` (refined, FMM,
4 ranks). ``DIR`` holds ``<TAG>.launch.log`` and its ``checkpoint_t*_step*.h5``
files. Writes ``sl_compare.json`` and ``sl_compare.md`` into ``--out``.

Refusals, each before anything is created under ``--out`` (exit 1, naming the
run and the flag where there is one):

- ``--out`` exists and is not an empty directory;
- a run's directory, launch log or checkpoints are missing;
- the launch log's first line is not
  ``<epoch> [sl_run] <tag> start=<epoch> np=<n> nodes=1 br=<br> args: ...``
  for the run's tag, rank count and BR mode;
- argument parity: with ``--br-approximation``, the three ``--br-treecode-*``
  flags, ``--checkpoint-dir``, ``--output`` and ``--restart-from`` removed, a
  run's arguments differ from ``<stage>/large.args``;
- ``--restart-from`` is not ``COARSE_RESTART`` for a ``c*`` run, or not
  ``SPLIT4_RESTART`` for an ``ld*``/``lf4`` run.

Computed, for the pairs ``ld4–lf4 ld1–ld4 c4–ld4 c1–c4`` (first-named run is
A; a pair with a member absent is listed as skipped), with ``rb_compare``'s
own functions:

- scalars from the progress lines, interpolated onto the union of both runs'
  times over the common interval (``rb_compare.scalar_pair``);
- shape and roll-up rows for each checkpoint of A inside B's time span,
  paired with B's nearest-in-time checkpoint (``rb_compare.shape_pair``,
  tolerance 0);
- wall time from the launch-log epoch stamps only: setup (start to the first
  progress line), median and mean s/step of the per-step intervals from the
  second progress line on, wall to the last step, ``step - step_0``, peak
  ``rss_kb``; and the ``lf4/ld4``, ``ld1/ld4`` and ``c1/c4`` ratios.

A run is compared up to its last finite step: it is cut at the first progress
line with a non-finite compared scalar, or at a ``nonfinite`` stop line,
whichever is earlier. No other cut applies.
"""

import argparse
import datetime
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rb_compare import (Checkpoints, Fail, SCALAR_KEYS, count_nonfinite,  # noqa: E402
                        describe_difference, directions, g, md_table,
                        options_dict, parse_progress, read_args_file,
                        scalar_pair, shape_pair, split_options)

DEFAULT_REFERENCE = "/p/lustre5/stewartj/beatnik/rb_stage/reference"
RESTART_DIR = "/p/lustre5/stewartj/beatnik/rb/restart"
RESTART_NAME = "checkpoint_t00003p000000_step0002001.h5"
COARSE_RESTART = os.path.join(RESTART_DIR, RESTART_NAME)
SPLIT4_RESTART = os.path.join(RESTART_DIR, "split4", RESTART_NAME)

TAGS = ("c1", "c4", "ld1", "ld4", "lf4")
EXPECTED = {  # tag: (np, br, restart file)
    "c1": ("1", "direct", COARSE_RESTART),
    "c4": ("4", "direct", COARSE_RESTART),
    "ld1": ("1", "direct", SPLIT4_RESTART),
    "ld4": ("4", "direct", SPLIT4_RESTART),
    "lf4": ("4", "fmm", SPLIT4_RESTART),
}
PAIRS = (("ld4", "lf4"), ("ld1", "ld4"), ("c4", "ld4"), ("c1", "c4"))
RATIOS = (("lf4", "ld4"), ("ld1", "ld4"), ("c1", "c4"))
# Runs whose per-step stamps measure sl_run.flux's stamp loop (about 3 ms per
# line), not the solver: a coarse step is faster than that (T2 log, "Coarse
# controls": at most 10 ms/step).
STAMP_LIMITED = ("c1", "c4")
STAMP_NOTE = "stamp-loop-limited (≤ 10 ms/step bound), not solver cost"

# Flags sl_run.flux appends after large.args, and how many values each takes.
APPENDED = {"--br-approximation": 1, "--br-treecode-theta": 1,
            "--br-treecode-order": 1, "--br-treecode-ncrit": 1,
            "--checkpoint-dir": 1, "--output": 1, "--restart-from": 1}

FIRST_LINE = re.compile(
    r"^(?P<epoch>\d+\.\d+) \[sl_run\] (?P<tag>\S+) start=(?P<start>\d+\.\d+) "
    r"np=(?P<np>\d+) nodes=1 br=(?P<br>\S+) args: (?P<args>.*)$")
STAMPED = re.compile(r"^(?P<epoch>\d+\.\d+) (?P<body>.*)$")
RESTARTED = re.compile(r"^restarted from \S+ at step=(?P<step>\d+) ")
STOP_STEP = re.compile(r"\bstep=(?P<step>\d+)")
RSS = re.compile(r"^rss_kb=(?P<kb>\d+)\s*$")

HARDWARE = ("Hardware: AMD MI300A, one GPU per rank, one node (`c1`/`ld1` one "
            "rank, `c4`/`ld4`/`lf4` four ranks).")


# ===========================================================================
# Runs and the launch log
# ===========================================================================


def parse_run_spec(spec):
    m = re.match(r"^([^=]+)=(.+)$", spec)
    if not m:
        raise Fail(f"--run {spec!r}: expected TAG=DIR")
    tag, path = m.groups()
    if tag not in TAGS:
        raise Fail(f"--run {spec!r}: tag must be one of {', '.join(TAGS)}")
    return tag, os.path.abspath(path)


def read_launch_log(tag, run_dir):
    """Parse ``<tag>.launch.log``; return the run dict ``rb_compare``'s
    ``Checkpoints``, ``scalar_pair`` and ``shape_pair`` take."""
    where = f"run {tag} ({run_dir})"
    if not os.path.isdir(run_dir):
        raise Fail(f"{where}: directory does not exist")
    path = os.path.join(run_dir, f"{tag}.launch.log")
    if not os.path.isfile(path):
        raise Fail(f"{where}: no {tag}.launch.log")
    where = f"run {tag} ({path})"
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    if not lines:
        raise Fail(f"{where}: empty launch log")
    m = FIRST_LINE.match(lines[0])
    if not m:
        raise Fail(f"{where}: first line is not '<epoch> [sl_run] <tag> "
                   f"start=<epoch> np=<n> nodes=1 br=<br> args: ...': "
                   f"{lines[0][:160]!r}")
    np_want, br_want, _ = EXPECTED[tag]
    if m["tag"] != tag:
        raise Fail(f"{where}: launch log is for tag {m['tag']!r}")
    if m["np"] != np_want:
        raise Fail(f"{where}: launched with np={m['np']}, expected np={np_want}")
    if m["br"] != br_want:
        raise Fail(f"{where}: launched with br={m['br']}, expected br={br_want}")

    options = split_options(m["args"].split(), where)
    appended = options_dict([o for o in options if o[0] in APPENDED], where)
    for flag, vals in appended.items():
        if len(vals) != APPENDED[flag]:
            raise Fail(f"{where}: {flag} takes {APPENDED[flag]} value(s), "
                       f"got {vals!r}")
    br_arg = appended.get("--br-approximation", ("",))[0]
    if br_arg != br_want:
        raise Fail(f"{where}: --br-approximation {br_arg!r}, expected "
                   f"{br_want}")
    solver = options_dict([o for o in options if o[0] not in APPENDED], where)

    start = float(m["start"])
    progress, stop, step0, rss = [], None, None, []
    for lineno, line in enumerate(lines[1:], start=2):
        s = STAMPED.match(line)
        if not s:
            raise Fail(f"{where}:{lineno}: line has no epoch prefix: "
                       f"{line[:160]!r}")
        body = s["body"]
        if body.startswith("step="):
            vals = parse_progress(body, f"{where}:{lineno}")
            vals["wall"] = float(s["epoch"]) - start
            progress.append(vals)
            continue
        r = RESTARTED.match(body)
        if r and step0 is None:
            step0 = int(r["step"])
        elif "nonfinite" in body and stop is None:
            st = STOP_STEP.search(body)
            stop = dict(line=lineno, text=body,
                        step=int(st["step"]) if st else None)
        rk = RSS.match(body)
        if rk:
            rss.append(int(rk["kb"]))
    if step0 is None:
        raise Fail(f"{where}: no 'restarted from ... at step=' line")
    if not progress:
        raise Fail(f"{where}: no progress lines")
    for prev, cur in zip(progress, progress[1:]):
        if cur["step"] <= prev["step"]:
            raise Fail(f"{where}: progress step does not increase at "
                       f"step={cur['step']:.0f} after step={prev['step']:.0f}")

    # Scalar series: non-decreasing time; a repeated printed time keeps the
    # later line (as rb_compare does).
    series = []
    for vals in progress:
        if series and vals["t"] < series[-1]["t"]:
            raise Fail(f"{where}: progress time goes backwards at "
                       f"t={vals['t']} after t={series[-1]['t']}")
        if series and vals["t"] == series[-1]["t"]:
            series[-1] = vals
        else:
            series.append(vals)

    # Cut: first non-finite compared scalar, or a nonfinite stop line.
    cut_t, cut_reason = math.inf, None
    for vals in series:
        if not all(math.isfinite(vals[k]) for k in SCALAR_KEYS):
            cut_t, cut_reason = vals["t"], (f"non-finite progress value at "
                                            f"step={vals['step']:.0f}")
            break
    if stop is not None:
        finite = [v for v in series
                  if stop["step"] is None or v["step"] < stop["step"]]
        stop_t = (math.nextafter(finite[-1]["t"], math.inf) if finite
                  else series[0]["t"])
        if stop_t < cut_t:
            cut_t, cut_reason = stop_t, f"nonfinite stop: {stop['text']}"

    return dict(
        name=tag, tag=tag, ext="h5", dir=run_dir, launch_log=path,
        start=start, np=int(m["np"]), br=m["br"],
        br_options={k: list(v) for k, v in appended.items()
                    if k.startswith("--br-")},
        restart_from=appended.get("--restart-from", (None,))[0],
        solver=solver, step0=step0, progress=progress, series=series,
        cut_t=cut_t, cut_reason=cut_reason, stop=stop,
        rss_kb_peak=max(rss) if rss else None)


def parity_failures(runs, args_path):
    """Every argument-parity and ``--restart-from`` failure, one message each,
    naming the run and the flag."""
    large = read_args_file(args_path)
    msgs = []
    for tag in TAGS:
        if tag not in runs:
            continue
        run = runs[tag]
        diff = describe_difference(large, run["solver"])
        if diff:
            msgs.append(f"argument parity: run {tag} ({run['launch_log']}) "
                        f"differs from {args_path} in {diff} "
                        f"(run's value vs large.args)")
        want = EXPECTED[tag][2]
        got = run["restart_from"]
        if got is None or os.path.normpath(got) != want:
            msgs.append(f"argument parity: run {tag} ({run['launch_log']}) "
                        f"--restart-from {got or 'absent'}, expected {want}")
    return msgs


# ===========================================================================
# Wall time
# ===========================================================================


def wall_at_step(run, step):
    P = run["progress"]
    steps = [v["step"] for v in P]
    if not steps[0] <= step <= steps[-1]:
        return None
    return float(np.interp(step, steps, [v["wall"] for v in P]))


def run_wall(run):
    P = run["progress"]
    step0 = run["step0"]
    intervals = [(b["wall"] - a["wall"]) / (b["step"] - a["step"])
                 for a, b in zip(P, P[1:])]
    last = P[-1]
    steps = int(last["step"]) - step0
    return dict(
        step0=step0, step_first=int(P[0]["step"]), step_last=int(last["step"]),
        steps=steps, setup=P[0]["wall"],
        s_per_step_median=float(np.median(intervals)) if intervals else None,
        s_per_step_mean=float(np.mean(intervals)) if intervals else None,
        n_intervals=len(intervals), wall_last=last["wall"],
        wall_per_step_total=last["wall"] / steps if steps > 0 else None,
        rss_kb_peak=run["rss_kb_peak"],
        stamp_limited=run["tag"] in STAMP_LIMITED)


def ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def wall_ratios(runs, walls):
    rows, skipped = [], []
    for num, den in RATIOS:
        missing = [t for t in (num, den) if t not in runs]
        if missing:
            skipped.append(dict(pair=f"{num}/{den}",
                                reason="absent: " + ", ".join(missing)))
            continue
        common = min(walls[num]["step_last"], walls[den]["step_last"])
        wn, wd = wall_at_step(runs[num], common), wall_at_step(runs[den], common)
        rows.append(dict(
            pair=f"{num}/{den}",
            s_per_step_median=ratio(walls[num]["s_per_step_median"],
                                    walls[den]["s_per_step_median"]),
            common_step=common, wall_num=wn, wall_den=wd,
            wall_to_common=ratio(wn, wd),
            stamp_limited=num in STAMP_LIMITED or den in STAMP_LIMITED))
    return rows, skipped


# ===========================================================================
# Report
# ===========================================================================


def esc(k):
    return k.replace("|", "\\|")


def write_markdown(path, report):
    L = ["# Large roll-up: 50-step restarts at t = 3.0", "",
         f"Generated {report['generated']} by `scripts/tuolumne/sl_compare.py` "
         f"in {report['script_wall_s']:.1f} s (login node).", "",
         f"Invocation: `{report['invocation']}`", "",
         f"Stage `{report['stage']}`; reference `{report['reference']}`. "
         "`COMMIT` header:", "", "```"]
    L += report["commit_head"] + ["```", "", HARDWARE, "",
         "Differences are `B - A` for pair `A–B`; `_rel` columns are "
         "`B/A - 1`. Scalars are interpolated in time onto the union of both "
         "runs' progress times over the common interval; each checkpoint of "
         "`A` inside `B`'s time span is paired with `B`'s nearest-in-time "
         "checkpoint. A run is cut only at a non-finite progress scalar or a "
         "`nonfinite` stop line. The report draws no pass/fail line.", "",
         "## Runs", ""]
    rows = []
    for r in report["runs"]:
        rows.append([r["name"], f"`{r['dir']}`", str(r["np"]), r["br"],
                     f"`{r['restart_from']}`", str(r["step0"]),
                     f"{r['progress_lines']} ({r['distinct_t']} distinct t)",
                     str(r["step_last"]), g(r["t_last"], "{:.4f}"),
                     str(r["checkpoints"]), g(r["checkpoint_t_last"], "{:.4f}"),
                     "—" if r["cut_t"] is None else
                     f"{r['cut_t']:.6f} ({r['cut_reason']})"])
    L += md_table(["run", "dir", "np", "BR", "restart from", "step_0",
                   "progress lines", "step last", "t last", "checkpoints",
                   "ckpt t last", "cut"], rows)
    if report["skipped"]:
        L += ["", "Skipped pairs:", ""]
        L += [f"- {s['pair']}: {s['reason']}" for s in report["skipped"]]

    pairs = report["pairs"]
    if pairs:
        L += ["", "## Scalars: max |B − A| over the common interval", ""]
        rows = [[p["pair"], g(p["scalars"]["t_first"], "{:.4f}"),
                 g(p["scalars"]["t_last"], "{:.4f}"),
                 str(p["scalars"]["n_times"])]
                + [g(p["scalars"]["max_abs"][k]) for k in SCALAR_KEYS]
                for p in pairs]
        L += md_table(["pair", "t from", "t to", "n"]
                      + [esc(k) for k in SCALAR_KEYS], rows)
        L += ["", "## Scalars: B − A at the last common time", ""]
        rows = [[p["pair"], g(p["scalars"]["t_last"], "{:.4f}")]
                + [g(p["scalars"]["last"][k]) for k in SCALAR_KEYS]
                for p in pairs]
        L += md_table(["pair", "t"] + [esc(k) for k in SCALAR_KEYS], rows)
        L += ["", "## Shape and roll-up (every checkpoint pair)", ""]
        rows = []
        for p in pairs:
            for r in p["shape"]:
                rows.append([p["pair"], g(r["t_a"], "{:.4f}"), g(r["abs_dt"]),
                             f"{r['step_a']}/{r['step_b']}",
                             f"{r['V_a']}/{r['V_b']}", g(r["area_rel"]),
                             g(r["volume_rel"]), g(r["rise"]),
                             g(r["center_dist"]), g(r["ring_R"]),
                             g(r["ring_Z"]), g(r["roll_up_radius"]),
                             g(r["max_height"]), g(r["total_circ_rel"]),
                             g(r["max_Smag"]), g(r["dr_max"]), g(r["dr_rms"]),
                             str(r["rays_missed"])])
        L += md_table(["pair", "t_A", "\\|Δt\\|", "step A/B", "V A/B",
                       "area_rel", "volume_rel", "rise", "\\|Δcenter\\|",
                       "ring_R", "ring_Z", "roll_up_radius", "max_height",
                       "total_circ_rel", "max_Smag", "dr max", "dr rms",
                       "rays missed"], rows)

    L += ["", "## Wall time", "",
          "Seconds from the launch-log epoch stamps only. Setup is launch "
          "start to the first progress line (restart load, startup "
          "checkpoint, first step). s/step is over the per-step intervals "
          "from the second progress line on. `wall/(step − step_0)` is the "
          "wall to the last step over the steps taken.", ""]
    rows = []
    for name, w in report["wall"]["runs"].items():
        rows.append([name, str(w["step0"]), str(w["step_last"]),
                     str(w["steps"]), g(w["setup"], "{:.3f}"),
                     g(w["s_per_step_median"]), g(w["s_per_step_mean"]),
                     str(w["n_intervals"]), g(w["wall_last"], "{:.3f}"),
                     g(w["wall_per_step_total"]),
                     "—" if w["rss_kb_peak"] is None else str(w["rss_kb_peak"]),
                     STAMP_NOTE if w["stamp_limited"] else ""])
    L += md_table(["run", "step_0", "step last", "steps", "setup (s)",
                   "s/step median", "s/step mean", "intervals",
                   "wall to last step (s)", "wall/(step − step_0)",
                   "peak rss_kb (per rank)", "note"], rows)
    if report["wall"]["ratios"]:
        L += ["", "Ratios (numerator/denominator):", ""]
        rows = [[r["pair"], g(r["s_per_step_median"], "{:.4g}"),
                 str(r["common_step"]), g(r["wall_num"], "{:.3f}"),
                 g(r["wall_den"], "{:.3f}"), g(r["wall_to_common"], "{:.4g}"),
                 STAMP_NOTE if r["stamp_limited"] else ""]
                for r in report["wall"]["ratios"]]
        L += md_table(["ratio", "median s/step", "last common step",
                       "wall num (s)", "wall den (s)", "wall to common step",
                       "note"], rows)
    if report["wall"]["skipped"]:
        L += ["", "Skipped ratios:", ""]
        L += [f"- {s['pair']}: {s['reason']}" for s in report["wall"]["skipped"]]

    L += ["", "## Readings", "",
          "- `ld4–lf4` against `ld1–ld4`: the FMM error against the rank "
          "floor. For context, the milestone FMM claim is τ_A = 1.5e-3 "
          "relative velocity at level 4.",
          "- `c4–ld4` against `c1–c4`: refinement against the floor. Large "
          "`max|S|`/`minQ` gaps at the first steps with `centroid_z`, "
          "`volRel` and the shape rows near round-off at step 2001 are the "
          "refinement transient (R4), not a solver defect."]
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    t_script = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    help="staged directory holding large.args and COMMIT")
    ap.add_argument("--run", action="append", required=True, metavar="TAG=DIR")
    ap.add_argument("--reference", default=DEFAULT_REFERENCE,
                    help="reference checkout holding zmodel3d/ "
                         f"(default {DEFAULT_REFERENCE})")
    ap.add_argument("--out", required=True, help="report directory (empty or absent)")
    args = ap.parse_args(argv)

    out = os.path.abspath(args.out)
    if os.path.exists(out) and not (os.path.isdir(out) and not os.listdir(out)):
        raise Fail(f"refusing to write into non-empty --out {out}")

    stage = os.path.abspath(args.stage)
    args_path = os.path.join(stage, "large.args")
    if not os.path.isfile(args_path):
        raise Fail(f"--stage {stage}: no large.args")
    reference = os.path.abspath(args.reference)
    for f in ("rollup_observables.py", "mesh_solver.py"):
        if not os.path.isfile(os.path.join(reference, "zmodel3d", f)):
            raise Fail(f"--reference {reference}: no zmodel3d/{f}")
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "regression_tests"))
    sys.path.insert(0, reference)
    from compare_output import load_any
    from zmodel3d.mesh_solver import MeshPotentialZModelState
    from zmodel3d.rollup_observables import rollup_observables

    dirs = {}
    for spec in args.run:
        tag, path = parse_run_spec(spec)
        if tag in dirs:
            raise Fail(f"run {tag} given twice")
        dirs[tag] = path
    runs = {t: read_launch_log(t, dirs[t]) for t in TAGS if t in dirs}
    msgs = parity_failures(runs, args_path)
    if msgs:
        raise Fail("\n  ".join([f"{len(msgs)} parity failure(s):"] + msgs))
    t0 = time.monotonic()
    cks = {t: Checkpoints(r, load_any, MeshPotentialZModelState,
                          rollup_observables) for t, r in runs.items()}
    print(f"sl_compare: {len(runs)} runs read, checkpoint headers in "
          f"{time.monotonic() - t0:.1f} s", flush=True)

    D = directions()
    cast_cache = {}
    pairs, skipped = [], []
    for ta, tb in PAIRS:
        label = f"{ta}–{tb}"
        missing = [t for t in (ta, tb) if t not in runs]
        if missing:
            skipped.append(dict(pair=label, reason="absent: " + ", ".join(missing)))
            continue
        A, B = runs[ta], runs[tb]
        scal = scalar_pair(A, B)
        if scal is None:
            skipped.append(dict(pair=label, reason="no common progress time "
                                "before the cut"))
            continue
        t0 = time.monotonic()
        shape = shape_pair(A, B, cks[ta], cks[tb], D, cast_cache, 0.0)
        dt_shape = time.monotonic() - t0
        print(f"sl_compare: {label}: {scal['n_times']} common progress times, "
              f"{len(shape)} checkpoint pairs, shape {dt_shape:.1f} s", flush=True)
        cut = min(A["cut_t"], B["cut_t"])
        pairs.append(dict(pair=label, a=ta, b=tb,
                          cut_t=None if math.isinf(cut) else cut,
                          scalars=scal, shape=shape, shape_wall_s=dt_shape))

    walls = {t: run_wall(r) for t, r in runs.items()}
    ratios, ratio_skipped = wall_ratios(runs, walls)

    commit_path = os.path.join(stage, "COMMIT")
    commit_head = []
    if os.path.isfile(commit_path):
        with open(commit_path) as fh:
            commit_head = [ln.rstrip("\n") for ln in fh
                           if ln.startswith(("dev HEAD", "production-checkout HEAD",
                                             "binaries copied from", "staged_at"))]

    run_rows = []
    for t, r in runs.items():
        ck = cks[t]
        run_rows.append(dict(
            name=t, dir=r["dir"], launch_log=r["launch_log"], np=r["np"],
            br=r["br"], br_options=r["br_options"], start=r["start"],
            restart_from=r["restart_from"], step0=r["step0"],
            progress_lines=len(r["progress"]), distinct_t=len(r["series"]),
            t_last=r["series"][-1]["t"], step_last=int(r["progress"][-1]["step"]),
            last_progress=r["progress"][-1], checkpoints=len(ck.files),
            checkpoint_t_last=float(ck.times[-1]),
            cut_t=None if math.isinf(r["cut_t"]) else r["cut_t"],
            cut_reason=r["cut_reason"], stop=r["stop"]))

    report = dict(
        generated=datetime.datetime.now().isoformat(timespec="seconds"),
        stage=stage, reference=reference, commit_head=commit_head,
        hardware=HARDWARE,
        invocation=" ".join([os.path.basename(__file__)]
                            + (argv if argv is not None else sys.argv[1:])),
        runs=run_rows, pairs=pairs, skipped=skipped,
        wall=dict(runs=walls, ratios=ratios, skipped=ratio_skipped,
                  stamp_note=STAMP_NOTE))
    report["script_wall_s"] = time.monotonic() - t_script

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "sl_compare.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    write_markdown(os.path.join(out, "sl_compare.md"), report)
    print(f"sl_compare: {len(pairs)} pairs compared, {len(skipped)} skipped; "
          f"{count_nonfinite(report)} non-finite numbers; "
          f"{report['script_wall_s']:.1f} s; wrote "
          f"{out}/sl_compare.{{json,md}}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Fail as exc:
        print(f"sl_compare: FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
