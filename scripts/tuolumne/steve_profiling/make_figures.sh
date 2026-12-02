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
# Usage: make_figures.sh <results dir> <output dir>
# Output: <output dir>/<phase set>/fmm_strong_{first,steady}.{pdf,png,csv}
set -euo pipefail
if [ $# -ne 2 ]; then
  echo "usage: $0 <results dir> <output dir>" >&2
  exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
RES=$1
OUT=$2
PY="/usr/tce/bin/python3 -I"
BASIS=cartesian_taylor_quantized

# phase set -> plot_profile.py arguments ("" = PHASES in plot_profile.py)
declare -A SETS=(
  [default]=""
  [extended]="--phases $HERE/phases_extended.json"
  [ilist_split]="--phases $HERE/phases_ilist_split.json"
  [beatnik]="--phases $HERE/phases_beatnik.json --total ff_evaluate_total"
)

for set in default extended ilist_split beatnik; do
  $PY "$HERE/plot_profile.py" --basis "$BASIS" ${SETS[$set]} \
      --timers "$RES/profile_timers.csv" \
      --steps  "$RES/profile_steps.csv" \
      --ranks  "$RES/profile_ranks.csv" \
      --out-dir "$OUT/$set"
done
