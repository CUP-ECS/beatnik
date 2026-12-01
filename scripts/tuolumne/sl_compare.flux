#!/bin/bash
# flux: --job-name=sl_compare
# flux: --nodes=1
# flux: --exclusive
# flux: -t 120m
# flux: --output=/p/lustre5/stewartj/beatnik/rb/logs/{{name}}.{{jobid}}.log
# flux: -q pbatch
# flux: --bank=unm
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
# steve-large-rollup (`tasks/steve-large-rollup.md`) comparison job: runs
# scripts/tuolumne/sl_compare.py on the five 50-step restarts
# (c1 c4 ld1 ld4 lf4) and writes rb/report/sl_compare.{md,json}.
#
# Usage (from the repository root; takes no arguments):
#   flux batch scripts/tuolumne/sl_compare.flux
#
# The comparison is CPU-only Python over files already written: it runs in
# the batch shell, with no `flux run`, no GPU and no binding. It runs here,
# not on the login node, because the refined runs' raycasts and roll-up
# observables over 966,144 faces take of the order of an hour (design R7).
# `/usr/bin/time -v` puts its wall time and peak RSS in the job log.
#
# Environment: the PRODUCTION spack env through the resolver
# (BEATNIK_USE_PROD=1), sourced first as every batch script does. Python is
# /usr/tce/bin/python3 with -I. For provenance the job echoes the md5 of
# sl_compare.py, rb_compare.py and tests/regression_tests/compare_output.py,
# and the stage's COMMIT, before the comparison starts.
#
# sl_compare.py refuses a non-empty --out, so a second submission after a
# report exists exits 1 and changes nothing.
############################################################################

set -u

# Any `module load` belongs HERE, before the resolver source. Tuolumne needs none.

beatnik_find_repo() {
    local _d
    for _d in "$(dirname "${BASH_SOURCE[0]}")/../.." "${PWD}"; do
        _d="$(cd "${_d}" 2>/dev/null && pwd)" || continue
        while [ -n "${_d}" ] && [ "${_d}" != "/" ]; do
            if [ -f "${_d}/scripts/lib/beatnik_env.sh" ]; then
                printf '%s\n' "${_d}"
                return 0
            fi
            _d="$(dirname "${_d}")"
        done
    done
    return 1
}
export BEATNIK_USE_PROD=1
export BEATNIK_REPO="${BEATNIK_REPO:-$(beatnik_find_repo)}"
if [ -z "${BEATNIK_REPO}" ]; then
    echo "[sl_compare] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

if [ $# -ne 0 ]; then
    echo "[sl_compare] FAIL: takes no arguments" >&2
    exit 2
fi

RB=/p/lustre5/stewartj/beatnik/rb
STAGE="${RB}/stage"
PY=/usr/tce/bin/python3
SCRIPT="${BEATNIK_REPO}/scripts/tuolumne/sl_compare.py"
CMD=( "${PY}" -I "${SCRIPT}"
      --stage "${STAGE}"
      --run "c1=${RB}/runs/c1"
      --run "c4=${RB}/runs/c4"
      --run "ld1=${RB}/runs/ld1"
      --run "ld4=${RB}/runs/ld4"
      --run "lf4=${RB}/runs/lf4"
      --out "${RB}/report" )

beatnik_env_summary
echo "[sl_compare] host      = $(hostname)"
echo "[sl_compare] jobid     = ${FLUX_JOB_ID:-unknown}"
echo "[sl_compare] spack env status ="
spack env status 2>&1 | sed 's/^/[sl_compare]   /'
echo "[sl_compare] python    = $("${PY}" --version 2>&1)"
echo "[sl_compare] md5       ="
md5sum "${SCRIPT}" \
       "${BEATNIK_REPO}/scripts/tuolumne/rb_compare.py" \
       "${BEATNIK_REPO}/tests/regression_tests/compare_output.py" \
    | sed 's/^/[sl_compare]   /'
echo "[sl_compare] COMMIT    ="
sed 's/^/[sl_compare]   /' "${STAGE}/COMMIT"
echo "[sl_compare] command   = ${CMD[*]}"

START=$(date +%s.%N)
/usr/bin/time -v "${CMD[@]}"
RC=$?
END=$(date +%s.%N)
WALL=$(awk -v a="${START}" -v b="${END}" 'BEGIN{printf "%.1f", b - a}')

for f in sl_compare.md sl_compare.json; do
    if [ -f "${RB}/report/${f}" ]; then
        echo "[sl_compare] wrote     ${RB}/report/${f} ($(stat -c %s "${RB}/report/${f}") B)"
    else
        echo "[sl_compare] missing   ${RB}/report/${f}"
    fi
done
echo "[sl_compare] rc=${RC} wall=${WALL}"
exit "${RC}"
