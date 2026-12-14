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
"""Compare parse_profile.py results across configurations.

Specified in `tasks/steve-profiling2.md`, Approach, "Analysis tooling",
"`compare_profile.py`". Runs on the login node:

    /usr/tce/bin/python3 -I scripts/tuolumne/steve_profiling/compare_profile.py \\
        --run baseline=<dir> --run exact=<dir> --run admissible=<dir> \\
        --out-dir <out>

Each <dir> holds parse_profile.py's three CSVs (run with --ranks). A label is
baseline, exact or admissible; its maintain phase set is
phases_maintain_exact.json for baseline and exact and
phases_maintain_admissible.json for admissible, and its profile_steps.csv
maintain_policy must agree (baseline may be "unrecorded": steve-profiling's
binary ran Canopy's default, exact).

A bar is plot_profile.py's statistic, computed by its phase_row: the median
over samples of the across-rank mean, divided by evals, in ms per BR
evaluation; error bars are the medians of the across-rank min and max. The
maintain set counts an absent timer key as 0, as plot_profile.py
--absent-as-zero does; every other set fails on one, except the keys in
plot_profile.OPTIONAL_KEYS (the barrier waits), which count as 0 in every set.

Refuses (exit 1, naming the field) inputs that differ in N, order, theta,
ncrit or basis, or whose sets of np differ. A differing m2l_op_count_cap is
named in each figure title. Writes to <out>/compare/:

  step_wall.{pdf,png,csv}       steady median and first step_wall_max_s
                                against np; CSV adds the speed-ups against
                                baseline and of admissible against exact
  <set>_<state>.{pdf,png,csv}   set in beatnik, extended, maintain; state in
                                first, steady; one panel per np, one bar per
                                label per phase
  maintain_actions.{pdf,png,csv} per np, the steady fraction of evaluations
                                that were Migrate, Rebalance and Rebuild
"""
import argparse
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_profile  # noqa: E402
from plot_profile import (load_ranks, load_steps, load_timers,  # noqa: E402
                          phase_row, bases_in, plt)

LABELS = ["baseline", "exact", "admissible"]
POLICY = {"baseline": "exact", "exact": "exact", "admissible": "admissible"}
COLORS = {"baseline": "#8c8c88", "exact": "#3987e5", "admissible": "#e5893a"}
ACTIONS = [("Migrate", "maint_migrate", "#5fa55a"),
           ("Rebalance", "maint_rebalance", "#3987e5"),
           ("Rebuild", "maint_rebuild", "#d1495b")]
SCALING = "strong"
STATES = ["first", "steady"]


def phase_sets(label):
    """set -> (phases, total keys, absent_as_zero) for one label."""
    def js(name):
        with open(os.path.join(HERE, name)) as f:
            return json.load(f)
    return {
        "beatnik": (js("phases_beatnik.json"), ["ff_evaluate_total"], False),
        "extended": (js("phases_extended.json"),
                     plot_profile.SOLVE_TOTAL_KEYS, False),
        "maintain": (js(f"phases_maintain_{POLICY[label]}.json"),
                     ["ff_maintain"], True),
    }


def read_steps(path):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["complete"] == "1"]


class Run:
    def __init__(self, label, res):
        self.label, self.res = label, res
        timers = os.path.join(res, "profile_timers.csv")
        found = bases_in(timers)
        if len(found) != 1:
            raise SystemExit(f"error: {res}: expected one basis, found {found}")
        self.basis = found[0]
        self.steps = read_steps(os.path.join(res, "profile_steps.csv"))
        self.evals, self.meta = load_steps(
            os.path.join(res, "profile_steps.csv"), self.basis)
        self.timers = load_timers(timers, self.basis)
        self.ranks = load_ranks(os.path.join(res, "profile_ranks.csv"),
                                self.basis)
        self.nps = sorted({int(r["np"]) for r in self.steps})
        pol = {r["maintain_policy"] for r in self.steps}
        allowed = {POLICY[label]} | ({"unrecorded"} if label == "baseline"
                                     else set())
        if not pol <= allowed:
            raise SystemExit(f"error: {res}: maintain_policy {sorted(pol)} "
                             f"does not match label '{label}' "
                             f"(allowed {sorted(allowed)})")

    def field(self, name):
        return sorted({r[name] for r in self.steps})

    def caps(self):
        return {n: self.meta[(SCALING, n)][1] for n in self.nps}

    def walls(self, np_, state):
        return [float(r["step_wall_max_s"]) for r in self.steps
                if int(r["np"]) == np_ and r["state"] == state]


def check_same(runs):
    for name in ("N", "order", "theta", "ncrit"):
        vals = {r.label: r.field(name) for r in runs}
        for lab, v in vals.items():
            if len(v) != 1:
                raise SystemExit(f"error: {name} is not one value within "
                                 f"{lab}: {v}")
        if len({tuple(v) for v in vals.values()}) != 1:
            raise SystemExit(f"error: inputs differ in {name}: " +
                             ", ".join(f"{l}={v[0]}" for l, v in vals.items()))
    if len({r.basis for r in runs}) != 1:
        raise SystemExit("error: inputs differ in basis: " +
                         ", ".join(f"{r.label}={r.basis}" for r in runs))
    if len({tuple(r.nps) for r in runs}) != 1:
        raise SystemExit("error: inputs differ in their sets of np: " +
                         ", ".join(f"{r.label}={r.nps}" for r in runs))


def cap_note(runs):
    caps = {r.label: r.caps() for r in runs}
    every = {c for cs in caps.values() for c in cs.values()}
    if len(every) == 1:
        return f"m2l_op_count_cap = {every.pop()}"
    parts = []
    for lab, cs in caps.items():
        if len(set(cs.values())) == 1:
            parts.append(f"{lab} {next(iter(cs.values()))}")
        else:
            parts.append(f"{lab} " + ", ".join(f"np{n} {c}"
                                               for n, c in sorted(cs.items())))
    return "m2l_op_count_cap differs: " + "; ".join(parts)


def save(fig, stem):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {stem}.{{pdf,png,csv}}")


def step_wall(runs, nps, out, note):
    rows = {}
    for r in runs:
        for n in nps:
            first, steady = r.walls(n, "first"), r.walls(n, "steady")
            if not first or not steady:
                raise SystemExit(f"error: {r.label} np {n}: no "
                                 f"{'first' if not first else 'steady'} sample")
            rows[(r.label, n)] = (statistics.median(first),
                                  statistics.median(steady), len(steady))
    labels = [r.label for r in runs]
    stem = os.path.join(out, "step_wall")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["np", "label", "first_step_wall_s",
                    "steady_median_step_wall_s", "n_steady_samples",
                    "steady_speedup_vs_baseline", "first_speedup_vs_baseline",
                    "steady_speedup_admissible_vs_exact",
                    "first_speedup_admissible_vs_exact"])
        for n in nps:
            for lab in labels:
                fw, sw, ns = rows[(lab, n)]
                vb = ["", ""]
                if "baseline" in labels:
                    bf, bs, _ = rows[("baseline", n)]
                    vb = [f"{bs / sw:.4f}", f"{bf / fw:.4f}"]
                ve = ["", ""]
                if lab == "admissible" and "exact" in labels:
                    ef, es, _ = rows[("exact", n)]
                    ve = [f"{es / sw:.4f}", f"{ef / fw:.4f}"]
                w.writerow([n, lab, f"{fw:.6g}", f"{sw:.6g}", ns] + vb + ve)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (idx, title) in zip(axes, [(1, "steady steps, median"),
                                       (0, "first step")]):
        for lab in labels:
            ax.plot(nps, [rows[(lab, n)][idx] for n in nps], marker="o",
                    color=COLORS[lab], label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks(nps)
        ax.set_xticklabels([str(n) for n in nps])
        ax.set_xlabel("MPI ranks (1 per GPU)")
        ax.set_ylabel("step_wall_max_s (s)")
        ax.set_title(title, fontsize=11)
        ax.yaxis.grid(True, color="#e5e5e2", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Beatnik FMM step wall, strong scaling\n{note}", fontsize=11)
    save(fig, stem)


def set_figure(runs, nps, set_name, state, out, note):
    sets = {r.label: phase_sets(r.label)[set_name] for r in runs}
    label_lists = {lab: [p[0] for p in s[0]] for lab, s in sets.items()}
    phase_labels = next(iter(label_lists.values()))
    for lab, ll in label_lists.items():
        if ll != phase_labels:
            raise SystemExit(f"error: set {set_name}: {lab}'s phase labels "
                             f"{ll} differ from {phase_labels}")
    # (label, np) -> (row, other)
    table = {}
    for r in runs:
        phases, total, a0 = sets[r.label]
        for n in nps:
            got = phase_row(phases, total, r.timers, r.ranks, r.evals, SCALING,
                            n, state, "mean", a0)
            if got is None:
                raise SystemExit(f"error: {r.label} np {n}: no {state} sample")
            table[(r.label, n)] = got[:2]
    stem = os.path.join(out, f"{set_name}_{state}")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "state", "np", "label", "m2l_op_count_cap", "phase",
                    "bar_mean_ms_per_eval", "min_ms_per_eval",
                    "max_ms_per_eval", "n_samples", "minmax_exact"])
        for n in nps:
            for r in runs:
                row, other = table[(r.label, n)]
                cap = r.caps()[n]
                for ph in phase_labels:
                    h, mn, mx, ns, ex = row[ph]
                    w.writerow([set_name, state, n, r.label, cap, ph,
                                f"{h:.6g}", f"{mn:.6g}", f"{mx:.6g}", ns,
                                int(ex)])
                total = " + ".join(sets[r.label][1])
                w.writerow([set_name, state, n, r.label, cap,
                            f"other ({total} - plotted phases)",
                            f"{other:.6g}", "", "", "", ""])
    nl = len(runs)
    width = 0.8 / nl
    fig, axes = plt.subplots(len(nps), 1, squeeze=False,
                             figsize=(max(10.5, 0.95 * len(phase_labels)),
                                      3.6 * len(nps) + 1.2))
    for ax, n in zip(axes[:, 0], nps):
        for j, r in enumerate(runs):
            row = table[(r.label, n)][0]
            xs = [i + (j - (nl - 1) / 2) * width
                  for i in range(len(phase_labels))]
            h = [row[p][0] for p in phase_labels]
            lo = [max(0.0, row[p][0] - row[p][1]) for p in phase_labels]
            hi = [max(0.0, row[p][2] - row[p][0]) for p in phase_labels]
            ax.bar(xs, h, width, color=COLORS[r.label], edgecolor="white",
                   linewidth=1, label=r.label, yerr=[lo, hi], capsize=2,
                   error_kw={"elinewidth": 0.8, "ecolor": "#3d3d3a"})
        ax.set_xticks(range(len(phase_labels)))
        ax.set_xticklabels(phase_labels, rotation=30, ha="right")
        ax.set_ylabel("ms per BR evaluation")
        ax.set_title(f"np = {n}", fontsize=11)
        ax.yaxis.grid(True, color="#e5e5e2", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Beatnik FMM, phase set '{set_name}', {state} "
                 f"{'step' if state == 'first' else 'steps'}; across-rank "
                 f"mean, error bars min-max across ranks\n{note}", fontsize=11)
    save(fig, stem)


def actions_figure(runs, nps, out, note):
    fr = {}
    for r in runs:
        for n in nps:
            st = [x for x in r.steps if int(x["np"]) == n
                  and x["state"] == "steady"]
            ev = sum(int(x["evals"]) for x in st)
            if not ev:
                raise SystemExit(f"error: {r.label} np {n}: no steady sample")
            fr[(r.label, n)] = ([sum(int(x[k]) for x in st) / ev
                                 for _, k, _ in ACTIONS], ev)
    stem = os.path.join(out, "maintain_actions")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["np", "label", "steady_evals"] +
                   [f"{a.lower()}_fraction" for a, _, _ in ACTIONS])
        for n in nps:
            for r in runs:
                v, ev = fr[(r.label, n)]
                w.writerow([n, r.label, ev] + [f"{x:.4f}" for x in v])
    fig, axes = plt.subplots(1, len(nps), squeeze=False,
                             figsize=(max(10.5, 3.2 * len(nps) + 2), 4.5))
    for ax, n in zip(axes[0], nps):
        bottom = [0.0] * len(runs)
        for i, (name, _, color) in enumerate(ACTIONS):
            v = [fr[(r.label, n)][0][i] for r in runs]
            ax.bar(range(len(runs)), v, 0.6, bottom=bottom, color=color,
                   edgecolor="white", label=name)
            bottom = [b + x for b, x in zip(bottom, v)]
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([r.label for r in runs], rotation=20)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"np = {n}", fontsize=11)
    axes[0, 0].set_ylabel("fraction of steady evaluations")
    axes[0, -1].legend(frameon=False, loc="upper left",
                       bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Canopy maintenance action per evaluation, steady steps\n"
                 f"{note}", fontsize=11)
    save(fig, stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RESULTS_DIR",
                    help=f"repeated; LABEL in {LABELS}, in that order")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    pairs = []
    for spec in a.run:
        lab, sep, res = spec.partition("=")
        if not sep or lab not in LABELS:
            ap.error(f"--run {spec}: expected LABEL=DIR with LABEL in {LABELS}")
        pairs.append((lab, res))
    labs = [l for l, _ in pairs]
    if len(set(labs)) != len(labs) or labs != [l for l in LABELS if l in labs]:
        ap.error(f"--run labels {labs}: each at most once, in the order {LABELS}")

    runs = [Run(lab, res) for lab, res in pairs]
    check_same(runs)
    nps = runs[0].nps
    note = cap_note(runs)
    out = os.path.join(a.out_dir, "compare")
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})

    step_wall(runs, nps, out, note)
    for set_name in ("beatnik", "extended", "maintain"):
        for state in STATES:
            set_figure(runs, nps, set_name, state, out, note)
    actions_figure(runs, nps, out, note)


if __name__ == "__main__":
    main()
