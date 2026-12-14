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
"""Sanity numbers for the profile figures.

Port of Canopy's figures/check_figures.py at commit 9cb0682
(`tasks/steve-profiling.md`, Approach, "Analysis tooling"). Runs on the login
node:

    /usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/check_profile.py \\
        <results dir> <figures dir>

<results dir> holds parse_profile.py's CSVs; <figures dir> is make_figures.sh's
output directory, with one subdirectory per phase set.

1. "other" share: unplotted total / total, from every figure CSV of every phase
   set. It is reported, not bounded; for the maintain set's steady figure a
   share outside [-1 %, +5 %] of ff_maintain is marked, for the log to explain
   (tasks/steve-profiling2.md, T4).
2. Sample spread: (max - min) / median over the steady samples of each phase
   key's across-rank mean per evaluation, reported where it exceeds --spread
   and the median is above 1 ms.
3. Operator-cache cost: steady ilist_s4_op_table_build and dn_build_ilist (ms
   per evaluation, median over steady samples of the across-rank mean), and
   the steady step wall (s, median of drv_step_wall max), per np. A series
   with no steady sample at some np is an error naming it.
4. Step-action fractions: per np, the steady samples' sum of maint_migrate,
   maint_rebalance and maint_rebuild over their sum of evals
   (profile_steps.csv).

Exits non-zero when no figure CSV is found, a figure CSV has no "other" row,
or a step-wall or operator-cache series has no steady sample.
"""
import argparse
import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

SETS = ["default", "extended", "ilist_split", "beatnik", "maintain"]
# The maintain set's steady "other" band, percent of ff_maintain.
MAINTAIN_OTHER_BAND = (-1.0, 5.0)
ACTIONS = ["maint_migrate", "maint_rebalance", "maint_rebuild"]
SPREAD_KEYS = ["dn_build_ilist", "m2l_kernel", "l2l_kernel", "l2p", "p2m", "m2m",
               "p2p_intra_kernel", "p2p_inter_kernel", "m2l_comm", "m2m_allreduce",
               "m2l_allreduce", "p2p_ghost_comm", "dn_pre_m2l", "l2l_comm",
               "dn_post_m2l", "ff_pack", "ff_fwd_wait", "ff_fwd_distribute",
               "ff_fwd_migrate", "ff_maintain", "ff_solve", "ff_contract",
               "ff_rev_wait", "ff_rev_distribute",
               "ff_rev_migrate", "ff_scatter", "ff_diagnostics",
               "ff_evaluate_total", "drv_step_wall"]


def other_share(fig_dir, phase_set):
    """Print each figure's 'other' share; return (figures, problems)."""
    print(f"\n## 'other' / total, phase set '{phase_set}'")
    paths = sorted(glob.glob(os.path.join(fig_dir, phase_set, "*.csv")))
    problems = []
    for path in paths:
        bars = defaultdict(float)
        oth = {}
        with open(path) as f:
            for r in csv.DictReader(f):
                col = [k for k in r if k.startswith("bar_")][0]
                if r["phase"].startswith("other"):
                    oth[int(r["np"])] = float(r[col])
                else:
                    bars[int(r["np"])] += float(r[col])
        missing = sorted(set(bars) - set(oth))
        if missing or not oth:
            problems.append(f"{path}: no 'other' row for np {missing}")
        share = {n: 100 * oth[n] / (bars[n] + oth[n]) for n in oth}
        lo, hi = MAINTAIN_OTHER_BAND
        flag = lambda s: ""
        if phase_set == "maintain" and path.endswith("_steady.csv"):
            flag = lambda s: "" if lo <= s <= hi else " (outside band)"
        print(f"{os.path.basename(path)[:-4]:24s} " +
              " ".join(f"np{n}={s:5.1f}%{flag(s)}"
                       for n, s in sorted(share.items())))
    if not paths:
        print("(no figure CSVs)")
    return len(paths), problems


def load(res_dir, basis):
    evals = {}
    # np -> [evals, migrate, rebalance, rebuild] summed over steady samples
    actions = defaultdict(lambda: [0] * (1 + len(ACTIONS)))
    with open(os.path.join(res_dir, "profile_steps.csv")) as f:
        for r in csv.DictReader(f):
            if r["complete"] == "1" and (basis is None or r["basis"] == basis):
                evals[(int(r["np"]), r["state"], int(r["sample"]))] = int(r["evals"])
                if r["state"] == "steady":
                    acc = actions[int(r["np"])]
                    for i, k in enumerate(["evals"] + ACTIONS):
                        acc[i] += int(r[k])
    # (np, state, key) -> [per-eval across-rank mean per sample], and the
    # per-step across-rank max of drv_step_wall
    d = defaultdict(list)
    wall = defaultdict(list)
    bases = set()
    with open(os.path.join(res_dir, "profile_timers.csv")) as f:
        for r in csv.DictReader(f):
            if basis is not None and r["basis"] != basis:
                continue
            bases.add(r["basis"])
            k = (int(r["np"]), r["state"], int(r["sample"]))
            d[(k[0], k[1], r["timer_name"])].append(float(r["mean_s"]) / evals[k])
            if r["timer_name"] == "drv_step_wall":
                wall[(k[0], k[1])].append(float(r["max_s"]))
    if len(bases) > 1:
        raise SystemExit(f"error: --basis is required: the CSV holds {sorted(bases)}")
    return d, wall, actions


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="parse_profile.py output directory")
    ap.add_argument("figures", help="make_figures.sh output directory")
    ap.add_argument("--basis", default=None)
    ap.add_argument("--spread", type=float, default=15.0, help="percent threshold")
    a = ap.parse_args()

    nfig, problems = 0, []
    for s in SETS:
        n, p = other_share(a.figures, s)
        nfig += n
        problems += p

    d, wall, actions = load(a.results, a.basis)
    print(f"\n## steady sample spread above {a.spread:g}% (phases > 1 ms per evaluation)")
    for (n, st, k), v in sorted(d.items()):
        if k not in SPREAD_KEYS or st != "steady" or len(v) < 2:
            continue
        med = statistics.median(v)
        if med > 1e-3 and 100 * (max(v) - min(v)) / med > a.spread:
            print(f"np{n:<3d} {k:18s} {100 * (max(v) - min(v)) / med:5.0f}%  "
                  f"median {med * 1e3:9.2f} ms over {len(v)} samples")

    print("\n## steady operator build / ilist build (ms per evaluation) / step wall (s)")
    for n in sorted({k[0] for k in d}):
        def f(k):
            if (n, "steady", k) not in d:
                raise SystemExit(f"error: no steady sample of {k} at np {n} "
                                 f"in {a.results}")
            return statistics.median(d[(n, "steady", k)]) * 1e3
        if (n, "steady") not in wall:
            raise SystemExit(f"error: no steady sample of drv_step_wall at "
                             f"np {n} in {a.results}")
        w = statistics.median(wall[(n, "steady")])
        print(f"np{n:<3d} {f('ilist_s4_op_table_build'):8.2f} / "
              f"{f('dn_build_ilist'):8.2f} / {w:7.3f}")

    print("\n## steady step-action fractions (of evaluations): "
          "migrate / rebalance / rebuild")
    for n in sorted(actions):
        ev, *acts = actions[n]
        fr = [x / ev for x in acts] if ev else [0.0] * len(acts)
        print(f"np{n:<3d} " + " / ".join(f"{x:5.3f}" for x in fr) +
              f"   (sum {sum(fr):5.3f} over {ev} evaluations)")

    if nfig == 0:
        problems.append(f"no figure CSVs under {a.figures}")
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
