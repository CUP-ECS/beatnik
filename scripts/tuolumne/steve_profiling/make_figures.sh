#!/bin/bash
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
# Port of Canopy's figures/make_figures.sh at commit 9cb0682
# (tasks/steve-profiling.md, Approach, "Analysis tooling"): every phase-set
# figure from parse_profile.py's CSVs (run with --ranks), for the one basis
# cartesian_taylor_quantized. Runs on the login node.
#
# Usage: make_figures.sh <results dir> <output dir> <exact|admissible>
# Output: <output dir>/<phase set>/fmm_strong_{first,steady}.{pdf,png,csv}
#
# The third argument is the runs' Canopy maintain policy. It picks the maintain
# set's phases, phases_maintain_<policy>.json (tasks/steve-profiling2.md,
# Approach, "Analysis tooling"), and must match profile_steps.csv: every
# maintain_policy value equals it, or is "unrecorded" (steve-profiling's binary,
# whose policy was Canopy's default, exact) when it is exact. The maintain set
# counts absent timer keys as 0 (plot_profile.py --absent-as-zero); every other
# set fails on one, except the barrier waits ff_fwd_wait and ff_rev_wait
# (plot_profile.OPTIONAL_KEYS), which count as 0 in every set.
set -euo pipefail
if [ $# -ne 3 ] || { [ "$3" != exact ] && [ "$3" != admissible ]; }; then
  echo "usage: $0 <results dir> <output dir> <exact|admissible>" >&2
  exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
RES=$1
OUT=$2
POLICY=$3
PY="/usr/tce/bin/python3 -I"
BASIS=cartesian_taylor_quantized

$PY - "$RES/profile_steps.csv" "$POLICY" <<'EOF'
import csv, sys
path, policy = sys.argv[1], sys.argv[2]
allowed = {policy} | ({"unrecorded"} if policy == "exact" else set())
with open(path) as f:
    found = {r["maintain_policy"] for r in csv.DictReader(f)}
bad = sorted(found - allowed)
if bad or not found:
    sys.exit(f"error: maintain policy mismatch: {path} has maintain_policy "
             f"{sorted(found)}, but the argument is '{policy}' (allowed: "
             f"{sorted(allowed)})")
EOF

# phase set -> plot_profile.py arguments ("" = PHASES in plot_profile.py)
declare -A SETS=(
  [default]=""
  [extended]="--phases $HERE/phases_extended.json"
  [ilist_split]="--phases $HERE/phases_ilist_split.json"
  [beatnik]="--phases $HERE/phases_beatnik.json --total ff_evaluate_total"
  [maintain]="--phases $HERE/phases_maintain_$POLICY.json --total ff_maintain --absent-as-zero"
)

for set in default extended ilist_split beatnik maintain; do
  $PY "$HERE/plot_profile.py" --basis "$BASIS" ${SETS[$set]} \
      --timers "$RES/profile_timers.csv" \
      --steps  "$RES/profile_steps.csv" \
      --ranks  "$RES/profile_ranks.csv" \
      --out-dir "$OUT/$set"
done
