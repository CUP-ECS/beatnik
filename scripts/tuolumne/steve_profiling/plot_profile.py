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
"""Grouped-bar phase breakdowns from parse_profile.py output.

Port of Canopy's figures/plot_scaling.py at commit 9cb0682
(`tasks/steve-profiling.md`, Approach, "Analysis tooling"). Runs on the login
node as `/usr/tce/bin/python3 -I`.

One figure per (scaling, state), states first and steady: x = phases, one bar
per rank count. A sample's timer values are per-step totals; each is divided
by that sample's `evals` (profile_steps.csv), so a bar reads as ms per BR
evaluation, comparable to Canopy's per-solve bars. Bar = median over the
state's samples of the across-rank mean (or max, with --stat max) per
evaluation; error bars = median over samples of the across-rank min and max
per evaluation. A `first` sample holds the cold evaluation and two warm ones,
so its bar is the mean of those three. Writes
<out>/fmm_<scaling>_<state>.{pdf,png,csv}. The input CSVs may hold several
bases (parse_profile.py's basis column); pick one with --basis.

Phases come from PHASES below (Canopy's, verbatim) or a --phases JSON file of
the same shape:
  [["Display label", ["timer_key", ...]], ...]
A phase with several keys is their sum. An optional third element lists keys
to subtract, for the untimed remainder of an enclosing timer:
  ["Allreduce host copies", ["dn_post_m2l"],
   ["m2l_allreduce", "l2l_kernel", "l2l_comm"]]
With --ranks (profile_ranks.csv) the sum is taken per rank before
min/max/mean, so merged error bars are exact; without it the min/max of a
merged phase are the sums of the per-key min/max (an outer bound) and the CSV
says so.

Each figure CSV ends, per np, with an "other" row: the total (--total keys,
default Canopy's solve total upward_total + downward_total + p2p_total) less
the plotted bars. A phase key that is absent from a sample is an error, unless
--absent-as-zero is given: then it counts as 0. Canopy prints a timer key only
once the run has hit it, so the maintain set (one run never records
`redistribute`, another never `repartition`) is plotted with the flag and every
other set without it. The barrier waits in OPTIONAL_KEYS (`ff_fwd_wait`,
`ff_rev_wait`) count as 0 when absent in every set, so logs from binaries
without them still plot.

phase_stats and phase_row are the definition of a bar; compare_profile.py
imports them.
"""
import argparse
import csv
import json
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# The 7 phases of the original "where a cold solve spends its time" chart,
# then the communication phases. Keys are Canopy_Profiling.hpp TIMER_* names.
PHASES = [
    ["Interaction-list build", ["dn_build_ilist"]],
    ["L2P", ["l2p"]],
    ["M2L kernel", ["m2l_kernel"]],
    ["L2L kernel", ["l2l_kernel"]],
    ["P2M", ["p2m"]],
    ["M2M", ["m2m"]],
    ["P2P", ["p2p_intra_kernel", "p2p_inter_kernel"]],
    ["M2L comm", ["m2l_comm"]],
    ["M2M Allreduce", ["m2m_allreduce"]],
    ["M2L shared-locals Allreduce", ["m2l_allreduce"]],
    ["P2P ghost comm", ["p2p_ghost_comm"]],
]
# Solve total for the "other" check row in each figure's CSV.
SOLVE_TOTAL_KEYS = ["upward_total", "downward_total", "p2p_total"]

RANKS = [1, 4, 16, 32, 64]
# Ordinal one-hue ramp (light -> dark = fewer -> more ranks), by position.
RAMP = ["#b3d1f5", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
STATES = {"first": "first step", "steady": "steady steps"}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}

BASIS_LABELS = {"cartesian_taylor": "Cartesian-Taylor",
                "cartesian_taylor_quantized": "Cartesian-Taylor, quantized root",
                "laplace": "Laplace", "laplace_quantized": "Laplace, quantized root"}


def bases_in(path):
    with open(path) as f:
        return sorted({r["basis"] for r in csv.DictReader(f)})


def load_steps(path, basis):
    # (scaling, np, state, sample) -> evals; (scaling, np) -> (N, cap, order)
    evals, meta = {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["basis"] != basis or r["state"] not in STATES:
                continue
            if r["complete"] != "1":
                continue
            k = (r["scaling"], int(r["np"]), r["state"], int(r["sample"]))
            evals[k] = int(r["evals"])
            meta[(r["scaling"], int(r["np"]))] = (int(r["N"]),
                                                   r["m2l_op_count_cap"],
                                                   r["order"])
    return evals, meta


def load_timers(path, basis):
    # (scaling, np, state, sample) -> key -> (min, max, mean)
    d = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["basis"] != basis or r["state"] not in STATES:
                continue
            k = (r["scaling"], int(r["np"]), r["state"], int(r["sample"]))
            d[k][r["timer_name"]] = (float(r["min_s"]), float(r["max_s"]),
                                     float(r["mean_s"]))
    return d


def load_ranks(path, basis):
    # (scaling, np, state, sample) -> key -> {rank: value}
    d = defaultdict(lambda: defaultdict(dict))
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["basis"] != basis or r["state"] not in STATES:
                continue
            k = (r["scaling"], int(r["np"]), r["state"], int(r["sample"]))
            d[k][r["timer_name"]][int(r["rank"])] = float(r["value_s"])
    return d


# Keys that count as 0 when absent in every phase set: the barrier waits
# (ff-adapter-comm T1), which logs from binaries without them never print.
OPTIONAL_KEYS = ("ff_fwd_wait", "ff_rev_wait")


def phase_stats(keys, timers, ranks, minus, where, absent_as_zero=False):
    """(min, max, mean, exact) of the summed keys, less `minus`, for one sample.

    A key absent from the sample is an error, or counts as 0 on every rank
    with absent_as_zero (Canopy prints a key only once the run has hit it).
    A key in OPTIONAL_KEYS always counts as 0 when absent.
    """
    if not absent_as_zero:
        for k in list(keys) + list(minus):
            if k not in timers and k not in OPTIONAL_KEYS:
                raise SystemExit(f"error: timer key {k} absent at {where}")
    if minus and ranks is None:
        raise SystemExit("a phase that subtracts keys needs --ranks")
    if (len(keys) == 1 and not minus) or ranks is None:
        vals = [timers.get(k, (0.0, 0.0, 0.0)) for k in keys]
        return (sum(v[0] for v in vals), sum(v[1] for v in vals),
                sum(v[2] for v in vals), len(keys) == 1)
    nr = max(len(ranks.get(k, {})) for k in list(keys) + list(minus))
    if nr == 0:
        # Every key of the phase is absent (absent_as_zero): the sample's
        # rank count is that of any key it does hold.
        nr = max((len(v) for v in ranks.values()), default=1)
    per = [sum(ranks.get(k, {}).get(i, 0.0) for k in keys) -
           sum(ranks.get(k, {}).get(i, 0.0) for k in minus) for i in range(nr)]
    return min(per), max(per), sum(per) / len(per), True


def phase_row(phases, total_keys, timers, ranks, evals, scaling, np_, state,
              stat="mean", absent_as_zero=False):
    """The bars of one (scaling, np, state), or None if it has no samples.

    Returns (row, other, evals_seen): row maps each phase label to
    (height, lo, hi, nsamples, exact) in ms per evaluation; other is the
    total less the plotted bars.
    """
    samples = sorted(k[3] for k in timers if k[:3] == (scaling, np_, state))
    if not samples:
        return None
    row = {}
    evals_seen = set()
    for label, keys, *minus in phases + [["Total", total_keys]]:
        minus = minus[0] if minus else ()
        st = []
        for s in samples:
            k = (scaling, np_, state, s)
            if k not in evals:
                raise SystemExit(f"error: no profile_steps.csv row for {k}")
            e = evals[k]
            evals_seen.add(e)
            mn, mx, mean, ex = phase_stats(
                keys, timers[k], ranks[k] if ranks else None, minus,
                f"np={np_} state={state} sample={s}", absent_as_zero)
            st.append((mn / e, mx / e, mean / e, ex))
        mn = statistics.median(x[0] for x in st)
        mx = statistics.median(x[1] for x in st)
        mean = statistics.median(x[2] for x in st)
        h = mx if stat == "max" else mean
        row[label] = (h * 1e3, mn * 1e3, mx * 1e3, len(samples),
                      all(x[3] for x in st))
    plotted = sum(row[p[0]][0] for p in phases)
    other = row.pop("Total")[0] - plotted
    return row, other, evals_seen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    res = "/p/lustre5/stewartj/beatnik/sp/results"
    ap.add_argument("--timers", default=os.path.join(res, "profile_timers.csv"))
    ap.add_argument("--steps", default=None,
                    help="profile_steps.csv (default: beside --timers)")
    ap.add_argument("--ranks", default=None,
                    help="profile_ranks.csv, for exact merged-phase error bars")
    ap.add_argument("--phases", default=None, help="JSON phase list")
    ap.add_argument("--total", default=",".join(SOLVE_TOTAL_KEYS),
                    help="comma-separated keys whose sum is the 'other' row's total")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stat", choices=["mean", "max"], default="mean",
                    help="bar height: across-rank mean (default) or max")
    ap.add_argument("--log-y", action="store_true")
    ap.add_argument("--np", default=",".join(map(str, RANKS)),
                    help=f"rank counts, in bar order (at most {len(RAMP)})")
    ap.add_argument("--basis", default=None,
                    help="e.g. cartesian_taylor_quantized; required if the CSV "
                         "holds more than one")
    ap.add_argument("--scalings", default="strong")
    ap.add_argument("--states", default="first,steady")
    ap.add_argument("--absent-as-zero", action="store_true",
                    help="count a phase or total key absent from a sample as 0 "
                         "instead of failing (the maintain set only)")
    a = ap.parse_args()

    ranks_list = [int(x) for x in a.np.split(",")]
    if len(ranks_list) > len(RAMP):
        ap.error(f"--np takes at most {len(RAMP)} rank counts")
    colors = dict(zip(ranks_list, RAMP))
    phases = PHASES
    if a.phases:
        with open(a.phases) as f:
            phases = json.load(f)
    total_keys = a.total.split(",")
    steps_path = a.steps or os.path.join(os.path.dirname(a.timers),
                                         "profile_steps.csv")
    basis = a.basis
    if basis is None:
        found = bases_in(a.timers)
        if len(found) != 1:
            ap.error(f"--basis is required: the CSV holds {found}")
        basis = found[0]
    evals, meta = load_steps(steps_path, basis)
    timers = load_timers(a.timers, basis)
    ranks = load_ranks(a.ranks, basis) if a.ranks else None
    os.makedirs(a.out_dir, exist_ok=True)

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False})

    for scaling in a.scalings.split(","):
        for state in a.states.split(","):
            # np -> phase label -> (height, lo, hi, nsamples, exact)
            table = {}
            other = {}
            evals_seen = set()
            for np_ in ranks_list:
                got = phase_row(phases, total_keys, timers, ranks, evals,
                                scaling, np_, state, a.stat, a.absent_as_zero)
                if got is None:
                    continue
                table[np_], other[np_], seen = got
                evals_seen |= seen
            if not table:
                print(f"skip {scaling}/{state}: no data")
                continue

            stem = os.path.join(a.out_dir, f"fmm_{scaling}_{state}")
            with open(stem + ".csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["basis", "scaling", "state", "np", "N",
                            "m2l_op_count_cap", "phase",
                            f"bar_{a.stat}_ms_per_eval", "min_ms_per_eval",
                            "max_ms_per_eval", "n_samples", "minmax_exact"])
                for np_, row in table.items():
                    n, cap, _ = meta[(scaling, np_)]
                    for label, (h, mn, mx, ns, ex) in row.items():
                        w.writerow([basis, scaling, state, np_, n, cap, label,
                                    f"{h:.6g}", f"{mn:.6g}", f"{mx:.6g}",
                                    ns, int(ex)])
                    w.writerow([basis, scaling, state, np_, n, cap,
                                f"other ({' + '.join(total_keys)} - plotted phases)",
                                f"{other[np_]:.6g}", "", "", "", ""])

            labels = [p[0] for p in phases]
            nb = len(ranks_list)
            width = 0.8 / nb
            fig, ax = plt.subplots(figsize=(max(8, 0.95 * len(labels)), 5))
            for j, np_ in enumerate(ranks_list):
                if np_ not in table:
                    continue
                xs = [i + (j - (nb - 1) / 2) * width for i in range(len(labels))]
                h = [table[np_][l][0] for l in labels]
                lo = [max(0.0, table[np_][l][0] - table[np_][l][1]) for l in labels]
                hi = [max(0.0, table[np_][l][2] - table[np_][l][0]) for l in labels]
                ax.bar(xs, h, width, color=colors[np_], edgecolor="white",
                       linewidth=1, label=f"{np_} rank{'s' if np_ > 1 else ''}",
                       yerr=[lo, hi], capsize=2,
                       error_kw={"elinewidth": 0.8, "ecolor": "#3d3d3a"})
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_ylabel(f"ms per BR evaluation, across-rank {a.stat}")
            if a.log_y:
                ax.set_yscale("log")
            ax.yaxis.grid(True, color="#e5e5e2", linewidth=0.8)
            ax.set_axisbelow(True)
            n0 = min(table)
            n, _, order = meta[(scaling, n0)]
            blabel = BASIS_LABELS.get(basis, basis)
            if order:
                blabel = blabel.replace("Cartesian-Taylor",
                                        f"Cartesian-Taylor p={order}")
            slabel = STATES[state]
            if state == "first":
                ne = "/".join(NUMBER_WORDS.get(e, str(e))
                              for e in sorted(evals_seen))
                slabel += f", mean of its {ne} evaluations (cold + warm)"
            ax.set_title(f"Beatnik FMM, {blabel}: {scaling} scaling\n{slabel}\n"
                         f"N = {n:,} total; error bars min-max across ranks",
                         fontsize=12)
            ax.legend(title="MPI ranks (1 per GPU)", frameon=False)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(f"{stem}.{ext}", dpi=300)
            plt.close(fig)
            print(f"wrote {stem}.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
