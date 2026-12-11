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
"""Parse profile_bubble launch logs into tidy CSVs.

Port of Canopy's scripts/tuolumne/scaling/parse_scaling.py at commit 9cb0682
(`tasks/steve-profiling.md`, Approach, "Analysis tooling"). Runs on the login
node:

    /usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/parse_profile.py \\
        --ranks --out-dir /p/lustre5/stewartj/beatnik/sp/results \\
        /p/lustre5/stewartj/beatnik/sp/runs/strong_np*

Inputs are sp_run.flux launch logs (<tag>.launch.log) or run directories
holding one. For a directory with several launch logs, the newest one holding
a real done record is used, else the newest one. sp_run.flux prefixes every
line with a `date +%s.%N` stamp and a space; one such leading token is removed
before matching, and lines without it are accepted as they are.

A run is complete only when its log holds a real record
`### BEATNIK_PROFILE done np=<digits> N=<digits> steps=<digits>`; the usage
text of `profile_bubble --help` prints a done line with empty fields, which
does not count. A log without a real done record is an error naming the log,
and nothing is written, unless --allow-partial is given: then a warning is
printed and the log's complete samples are parsed. A sample whose end line is
missing is dropped in every case.

Outputs (in --out-dir); every row carries scaling (always "strong"), np, N,
state (first | steady), sample, step (the solver step the sample took, as
printed), m2l_op_count_cap and basis (the config line's basis, with
"_quantized" appended when quantize_root=1), plus source (the log). Nothing is
divided: timer values are per-step totals in seconds, as printed.
  profile_timers.csv  ...,timer_name,min_s,max_s,mean_s,imbalance
                      every PROFILE_TIMER record of a complete sample;
                      imbalance is (max - mean) / mean in percent
  profile_steps.csv   one row per sample: every end-line field (evals, maint_*,
                      keys_built_max, ..., step_wall_max_s), order, complete,
                      and the config record's theta, ncrit, maintain_policy,
                      complete_octants and empty_leaf_pairs ("unrecorded"
                      where the record lacks the field: steve-profiling's
                      binary prints theta and ncrit but not the other three)
  profile_ranks.csv   per-rank values (--ranks): ...,timer_name,rank,value_s

Runs with different m2l_op_count_cap values may be parsed together; the cap
is carried as data. Two inputs with the same (np, sample) are an error: one
run per point.
"""
import argparse
import csv
import glob
import os
import re
import sys

KV = re.compile(r"(\w+)=(\S*)")
STAMP = re.compile(r"^\d+\.\d+ ")
DONE = re.compile(r"^### BEATNIK_PROFILE done np=(\d+) N=(\d+) steps=(\d+)\s*$")
DONE_LIKE = re.compile(r"### BEATNIK_PROFILE done\b")
CTX_KEYS = ("np", "N", "state", "sample", "step")
END_FIELDS = ("evals", "maint_setup", "maint_migrate", "maint_rebalance",
              "maint_rebuild", "keys_built_max", "op_cache_size_max",
              "op_cap_min", "demanded_max", "demand_saturated",
              "width_changes_max", "overflow_clears_max", "fb_range_guard",
              "fb_count_cap", "fb_dropped", "m2l_pairs", "m2l_fallback",
              "p2p_frac", "occupied_depths_max", "v_owned_min", "v_owned_max",
              "step_wall_max_s")
DONE_GRAMMAR = "### BEATNIK_PROFILE done np=<n> N=<n> steps=<n>"
# config-record fields carried into profile_steps.csv, "unrecorded" if absent
CONFIG_FIELDS = ("theta", "ncrit", "maintain_policy", "complete_octants",
                 "empty_leaf_pairs")


def ctx_of(d):
    return tuple(d[k] for k in CTX_KEYS)


def strip_stamp(line):
    return STAMP.sub("", line, count=1)


def has_done(path):
    with open(path, errors="replace") as f:
        return any(DONE.match(strip_stamp(l)) for l in f)


def pick_log(path):
    if os.path.isfile(path):
        return path
    logs = sorted(glob.glob(os.path.join(path, "*.launch.log")),
                  key=os.path.getmtime)
    if not logs:
        return None
    for log in reversed(logs):
        if has_done(log):
            return log
    return logs[-1]


def parse_log(path, want_ranks):
    """Return (config, calls, timers, ranks, done, fake_done_lines)."""
    cfg = {}
    timers, calls, ranks = [], {}, []
    done = None
    fake = []
    with open(path, errors="replace") as f:
        for lineno, raw in enumerate(f, 1):
            line = strip_stamp(raw)
            if line.startswith("### BEATNIK_PROFILE config"):
                cfg = dict(KV.findall(line))
            elif line.startswith("PROFILE_TIMER "):
                timers.append(dict(KV.findall(line)))
            elif line.startswith("### BEATNIK_PROFILE begin"):
                d = dict(KV.findall(line))
                calls.setdefault(ctx_of(d), dict(d, complete=0))
            elif line.startswith("### BEATNIK_PROFILE end"):
                d = dict(KV.findall(line))
                calls[ctx_of(d)] = dict(d, complete=1)
            elif want_ranks and line.startswith("PROFILE_RANKS "):
                ranks.append(dict(KV.findall(line)))
            elif DONE.match(line):
                done = DONE.match(line).groups()
            elif DONE_LIKE.search(line):
                fake.append(lineno)
    # A sample whose end line is missing has incomplete timer lines.
    complete = {c for c, d in calls.items() if d["complete"]}
    timers = [t for t in timers if ctx_of(t) in complete]
    ranks = [r for r in ranks if ctx_of(r) in complete]
    basis = cfg.get("basis", "unknown")
    if cfg.get("quantize_root") == "1":
        basis += "_quantized"
    common = {"scaling": "strong", "basis": basis, "source": path,
              "m2l_op_count_cap": cfg.get("m2l_op_count_cap", ""),
              "order": cfg.get("order", "")}
    common.update({k: cfg.get(k, "unrecorded") for k in CONFIG_FIELDS})
    calls = [dict(d, **common) for d in calls.values()]
    timers = [dict(t, **common) for t in timers]
    ranks = [dict(r, **common) for r in ranks]
    return cfg, calls, timers, ranks, done, fake


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="launch logs or run directories")
    ap.add_argument("--out-dir", default="/p/lustre5/stewartj/beatnik/sp/results")
    ap.add_argument("--ranks", action="store_true",
                    help="also write the per-rank CSV (needed by make_figures.sh)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="parse the complete samples of a log with no done record")
    a = ap.parse_args()

    all_t, all_c, all_r = [], [], []
    errors = []
    seen = {}
    for inp in a.inputs:
        log = pick_log(inp)
        if log is None:
            errors.append(f"{inp}: no *.launch.log here")
            continue
        cfg, c, t, r, done, fake = parse_log(log, a.ranks)
        n_done = sum(x["complete"] for x in c)
        if done is None:
            why = f"no real '{DONE_GRAMMAR}' record"
            if fake:
                why += (f" ({len(fake)} done-like line(s) that are not a real "
                        f"record, first at line {fake[0]})")
            if a.allow_partial:
                print(f"warning: {log}: {why}; incomplete run, parsing its "
                      f"{n_done} complete sample(s) as partial data",
                      file=sys.stderr)
            else:
                errors.append(f"{log}: {why}; the run is incomplete "
                              f"(--allow-partial parses its {n_done} complete "
                              f"sample(s))")
                continue
        elif int(done[2]) != n_done:
            print(f"warning: {log}: done record says steps={done[2]} but "
                  f"{n_done} sample(s) are complete", file=sys.stderr)
        for x in c:
            if not x["complete"]:
                print(f"warning: {log}: sample {x['sample']} (step {x['step']}) "
                      f"has no end line; dropped", file=sys.stderr)
        for x in c:
            k = (x["np"], x["sample"])
            if k in seen and seen[k] != log:
                errors.append(f"{log}: np={k[0]} sample={k[1]} also in "
                              f"{seen[k]}; one run per point")
            seen[k] = log
        print(f"{log}: {n_done}/{len(c)} samples complete, {len(t)} timer rows, "
              f"m2l_op_count_cap={cfg.get('m2l_op_count_cap', '?')}",
              file=sys.stderr)
        all_c += c
        all_t += t
        all_r += r

    if errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(a.out_dir, exist_ok=True)
    head = ["scaling", "np", "N", "state", "sample", "step"]
    tail = ["m2l_op_count_cap", "basis", "source"]
    tpath = os.path.join(a.out_dir, "profile_timers.csv")
    with open(tpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head + ["timer_name", "min_s", "max_s", "mean_s",
                           "imbalance"] + tail)
        for t in all_t:
            mn, mx, mean = (float(t[k]) for k in ("min_s", "max_s", "mean_s"))
            imb = (mx - mean) / mean * 100.0 if mean > 0 else 0.0
            w.writerow([t[k] for k in head] +
                       [t["key"], t["min_s"], t["max_s"], t["mean_s"],
                        f"{imb:.3f}"] + [t[k] for k in tail])

    spath = os.path.join(a.out_dir, "profile_steps.csv")
    with open(spath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head + list(END_FIELDS) +
                           ["order", "complete"] + list(CONFIG_FIELDS) +
                           tail,
                           extrasaction="ignore", restval="")
        w.writeheader()
        for c in all_c:
            w.writerow(c)

    if a.ranks:
        rpath = os.path.join(a.out_dir, "profile_ranks.csv")
        with open(rpath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head + ["timer_name", "rank", "value_s"] + tail)
            for r in all_r:
                for i, v in enumerate(r["v"].split(",")):
                    w.writerow([r[k] for k in head] + [r["key"], i, v] +
                               [r[k] for k in tail])
        print(f"wrote {rpath}", file=sys.stderr)

    print(f"wrote {tpath}\nwrote {spath}", file=sys.stderr)


if __name__ == "__main__":
    main()
