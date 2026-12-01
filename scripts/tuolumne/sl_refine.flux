#!/bin/bash
# flux: --job-name=sl_refine
# flux: --nodes=1
# flux: --exclusive
# flux: -t 15m
# flux: --output=/p/lustre5/stewartj/beatnik/rb/logs/{{name}}.{{jobid}}.log
# flux: -q pdebug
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
# steve-large-rollup (`tasks/steve-large-rollup.md`) refine job: one
# refine_checkpoint launch at 4 ranks, from the STAGED directory.
#
# Usage (submit from the repository root):
#   "$TASKLOOP_SUBMIT" --purpose "..." scripts/tuolumne/sl_refine.flux -- \
#       <stage> <input.h5> <out dir> <k>
#
# Arguments:
#   $1  stage directory, holding
#         bin/refine_checkpoint  the staged binary
#         COMMIT                 the commits the stage was built from
#   $2  input checkpoint (.h5)
#   $3  output directory: refine_checkpoint's --output-dir
#   $4  --splits
#
# The script runs `<stage>/bin/refine_checkpoint --input <$2> --output-dir <$3>
# --splits <$4>` and nothing else. It makes no check of its own on the output
# directory or on k: those refusals are the tool's.
#
# Environment: the PRODUCTION spack env's runtime libraries through the
# resolver (BEATNIK_USE_PROD=1). The binary is the staged copy, and the job
# echoes <stage>/COMMIT: the checkout and the env may move between submission
# and start.
#
# Output:
#   <out>/refine.log  the launch's output, every line prefixed `date +%s.%N`,
#                     after a first line recording the full argument list.
#                     Appended to, so a refused second launch into <out>
#                     keeps the first launch's record above its own.
# and in the job log one summary line:
#   [sl_refine] rc=<rc> wall=<s>
# The exit status is the launch's.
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
    echo "[sl_refine] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

if [ $# -ne 4 ]; then
    echo "[sl_refine] FAIL: usage: <stage> <input.h5> <out dir> <k>" >&2
    exit 2
fi
STAGE="$(cd "$1" && pwd)" || exit 1
INPUT="$2"
OUT="$3"
SPLITS="$4"
EXE="${STAGE}/bin/refine_checkpoint"
LAUNCH_LOG="${OUT}/refine.log"

for _f in "${EXE}" "${STAGE}/COMMIT"; do
    if [ ! -f "${_f}" ]; then
        echo "[sl_refine] FAIL: staged file missing: ${_f}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" || exit 1

# --- provenance ------------------------------------------------------------
beatnik_env_summary
echo "[sl_refine] exe       = ${EXE}"
echo "[sl_refine] spack     ="
spack find -lv beatnik 2>&1 | sed 's/^/[sl_refine]   /'
echo "[sl_refine] compiler  = $(hipcc --version 2>/dev/null | head -1 || echo unknown)"
echo "[sl_refine] COMMIT    ="
sed 's/^/[sl_refine]   /' "${STAGE}/COMMIT"
echo "[sl_refine] input md5 = $(md5sum "${INPUT}" 2>&1)"
echo "[sl_refine] jobid     = $(flux getattr jobid 2>/dev/null || echo unknown)  host = $(hostname)"
echo "[sl_refine] submit    = \"\$TASKLOOP_SUBMIT\" --purpose \"...\" <job file> -- $*"

# Launch cap: the job's remaining time less 600 s.
cap_fail() {
    echo "[sl_refine] FAIL: $1" >&2
    echo "[sl_refine] rc=1 wall=0.0"
    exit 1
}
_left="$(flux job timeleft 2>&1)" || cap_fail "flux job timeleft failed: ${_left}"
_left="${_left%%.*}"
[[ "${_left}" =~ ^[0-9]+$ ]] || cap_fail "flux job timeleft gave a non-integer: '${_left}'"
CAP=$(( _left - 600 ))
[ "${CAP}" -gt 0 ] || cap_fail "launch cap ${CAP} s is not positive (timeleft ${_left} s)"
echo "[sl_refine] cap       = ${CAP}s (flux job timeleft ${_left}s less 600 s)"

RUN=( --input "${INPUT}" --output-dir "${OUT}" --splits "${SPLITS}" )

# --- launch ----------------------------------------------------------------
echo "[sl_refine] === np=4 nodes=1 ${RUN[*]}"
_t0=$(date +%s.%N)
echo "${_t0} [sl_refine] start=${_t0} np=4 nodes=1 args: ${RUN[*]}" >> "${LAUNCH_LOG}"
flux run -t "${CAP}s" \
    --ntasks=4 \
    --nodes=1 \
    --exclusive \
    --gpus-per-task=1 \
    --cores-per-task=24 \
    --setopt=mpibind=verbose:1 \
    "${EXE}" "${RUN[@]}" 2>&1 \
    | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done \
    >> "${LAUNCH_LOG}"
_rc=${PIPESTATUS[0]}
_wall=$(awk -v a="${_t0}" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')

# Echo the tool's own lines and any error into the job log too.
grep -E 'refine_checkpoint|rror|timeout|expired' "${LAUNCH_LOG}" | tail -n 40

echo "[sl_refine] rc=${_rc} wall=${_wall}"
exit "${_rc}"
