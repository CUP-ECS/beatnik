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
# Every comparison figure of tasks/steve-profiling2.md, Approach, "Analysis
# tooling", "compare_profile.py": the three configurations' parse_profile.py
# results (each run with --ranks), compared by compare_profile.py. Runs on the
# login node.
#
# Usage: make_compare.sh <baseline results> <exact results> <admissible results> <output dir>
# Output: <output dir>/compare/{step_wall,maintain_actions,<set>_<state>}.{pdf,png,csv}
#         for set in beatnik, extended, maintain and state in first, steady
set -euo pipefail
if [ $# -ne 4 ]; then
  echo "usage: $0 <baseline results> <exact results> <admissible results> <output dir>" >&2
  exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
PY="/usr/tce/bin/python3 -I"

$PY "$HERE/compare_profile.py" \
    --run "baseline=$1" --run "exact=$2" --run "admissible=$3" \
    --out-dir "$4"
