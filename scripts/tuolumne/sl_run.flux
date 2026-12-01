#!/bin/bash
# flux: --job-name=sl_run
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
# steve-large-rollup (`tasks/steve-large-rollup.md`) restart job: one
# adaptive_mesh_bubble launch restarted from a checkpoint, from the STAGED
# directory. The run length comes from the args file's --steps.
#
# Usage (submit a copy in <stage>/jobs/ from the repository root; a copy
# differs from this file only in its `# flux: -q` and `# flux: -t` lines):
#   "$TASKLOOP_SUBMIT" --purpose "..." <stage>/jobs/sl_run.<q>-<t>.flux -- \
#       <stage>/large.args <np> <br> <out> <tag> <restart path>
#
# Arguments:
#   $1  arguments file: the solver arguments; lines starting with `#` are
#       dropped and the rest joined with spaces. Its directory is the stage,
#       which holds
#         bin/adaptive_mesh_bubble  copied from the production install prefix
#         COMMIT                    the commits the stage was built from
#   $2  rank count, 1 or 4 (one GPU per rank, one node)
#   $3  Birkhoff-Rott mode, `direct` or `fmm`
#   $4  output directory; the run's --checkpoint-dir
#   $5  tag (c1, c4, ld4, ...): names the launch log and the summary line
#   $6  --restart-from path (required)
#
# The script appends `--br-approximation <br>` and, for `fmm`,
# `--br-treecode-theta 0.3 --br-treecode-order 3 --br-treecode-ncrit 64`
# (FmmParams' defaults, written out), then `--checkpoint-dir <out>
# --output <out>/unused.mp4 --restart-from <$6>`. Under `--no-video` the
# binary ignores --output.
#
# Every launch is a restart, so the script always refuses a restart path that
# does not exist and an output directory that already holds `*.h5`
# checkpoints. Each refusal prints `[sl_run] FAIL:` and the summary line with
# end=failure, and exits 1 before the RSS sampler, the launch log or the
# launch.
#
# Environment: the PRODUCTION spack env's runtime libraries through the
# resolver (BEATNIK_USE_PROD=1). The binary is the staged copy, and the job
# echoes <stage>/COMMIT: the checkout and the env may move between submission
# and start.
#
# Output, all under <out>:
#   <tag>.launch.log  the launch's output, every line prefixed `date +%s.%N`;
#                     its first line is
#                     `<epoch> [sl_run] <tag> start=<epoch> np=<n> nodes=1 br=<br> args: <full argument list>`
#   rss.log           `<epoch> <pid> <rss_kb> ...` every 60 s
# and in the job log one summary line:
#   [sl_run] <tag> rc=<rc> wall=<s> end=<steps|cap|solver_stop|failure>
#
# How a run ends. The launch is capped 10 minutes under the job's remaining
# time (`flux job timeleft`) with `flux run -t <cap>s`; a launch wall within
# 60 s of the cap counts as a cap kill. Exit status:
#   0        end=steps (the launch exited 0), or end=cap with
#            <out>/checkpoint_latest.h5 to restart from;
#   non-zero end=solver_stop (a `nonfinite` stop line), end=failure, a
#            refused restart path or output directory, or no launch cap.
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
    echo "[sl_run] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

if [ $# -ne 6 ]; then
    echo "[sl_run] FAIL: usage: <args file> <np: 1|4> <br: direct|fmm> <out> <tag> <restart path>" >&2
    exit 2
fi
ARGS_FILE="$1"
NP="$2"
BR="$3"
OUT="$4"
TAG="$5"
RESTART="$6"
case "${NP}" in
    1|4) ;;
    *) echo "[sl_run] FAIL: np must be 1 or 4, got '${NP}'" >&2; exit 2 ;;
esac
case "${BR}" in
    direct) BR_FLAGS=( --br-approximation direct ) ;;
    fmm)    BR_FLAGS=( --br-approximation fmm --br-treecode-theta 0.3
                       --br-treecode-order 3 --br-treecode-ncrit 64 ) ;;
    *) echo "[sl_run] FAIL: br must be direct or fmm, got '${BR}'" >&2; exit 2 ;;
esac
STAGE="$(cd "$(dirname "${ARGS_FILE}")" && pwd)" || exit 1
EXE="${STAGE}/bin/adaptive_mesh_bubble"
LAUNCH_LOG="${OUT}/${TAG}.launch.log"

for _f in "${ARGS_FILE}" "${EXE}" "${STAGE}/COMMIT"; do
    if [ ! -f "${_f}" ]; then
        echo "[sl_run] FAIL: staged file missing: ${_f}" >&2
        exit 1
    fi
done

# --- provenance ------------------------------------------------------------
beatnik_env_summary
echo "[sl_run] exe       = ${EXE}"
echo "[sl_run] spack     ="
spack find -lv beatnik 2>&1 | sed 's/^/[sl_run]   /'
echo "[sl_run] compiler  = $(hipcc --version 2>/dev/null | head -1 || echo unknown)"
echo "[sl_run] COMMIT    ="
sed 's/^/[sl_run]   /' "${STAGE}/COMMIT"
echo "[sl_run] restart md5 = $(md5sum "${RESTART}" 2>&1)"
echo "[sl_run] jobid     = $(flux getattr jobid 2>/dev/null || echo unknown)  host = $(hostname)"
echo "[sl_run] submit    = \"\$TASKLOOP_SUBMIT\" --purpose \"...\" ${STAGE}/jobs/<job file> -- $*"

# --- refusals: every launch is a restart ------------------------------------
refuse() {
    echo "[sl_run] FAIL: $1" >&2
    echo "[sl_run] ${TAG} rc=1 wall=0.0 end=failure"
    exit 1
}
[ -e "${RESTART}" ] || refuse "restart file missing: ${RESTART}"
if compgen -G "${OUT}/*.h5" > /dev/null; then
    refuse "${OUT} already holds checkpoints (*.h5); refusing to mix runs."
fi
mkdir -p "${OUT}" || exit 1

# Launch cap: the job's remaining time less 600 s. A launch wall at or past
# CAP_DETECT (the cap less 60 s) counts as a cap kill.
_left="$(flux job timeleft 2>&1)" || refuse "flux job timeleft failed: ${_left}"
_left="${_left%%.*}"
[[ "${_left}" =~ ^[0-9]+$ ]] || refuse "flux job timeleft gave a non-integer: '${_left}'"
CAP=$(( _left - 600 ))
[ "${CAP}" -gt 0 ] || refuse "launch cap ${CAP} s is not positive (timeleft ${_left} s)"
CAP_DETECT=$(( CAP - 60 ))
echo "[sl_run] cap       = ${CAP}s (flux job timeleft ${_left}s less 600 s), cap kill at wall >= ${CAP_DETECT}s"

read -r -a BASE <<< "$(grep -v '^[[:space:]]*#' "${ARGS_FILE}" | tr '\n' ' ')"
RUN=( "${BR_FLAGS[@]}" --checkpoint-dir "${OUT}" --output "${OUT}/unused.mp4" --restart-from "${RESTART}" )

# --- RSS sampler (the batch script runs on the job's node) ------------------
(
    while true; do
        echo "$(date +%s) $(ps -C adaptive_mesh_bubble -o pid=,rss= | tr '\n' ' ')" >> "${OUT}/rss.log"
        sleep 60
    done
) &
RSS_PID=$!

# --- launch ----------------------------------------------------------------
echo "[sl_run] === ${TAG}: np=${NP} nodes=1 br=${BR} ${BASE[*]} ${RUN[*]}"
_t0=$(date +%s.%N)
echo "${_t0} [sl_run] ${TAG} start=${_t0} np=${NP} nodes=1 br=${BR} args: ${BASE[*]} ${RUN[*]}" > "${LAUNCH_LOG}"
flux run -t "${CAP}s" \
    --ntasks="${NP}" \
    --nodes=1 \
    --exclusive \
    --gpus-per-task=1 \
    --cores-per-task=24 \
    --setopt=mpibind=verbose:1 \
    /usr/bin/time -f "rss_kb=%M" \
    "${EXE}" "${BASE[@]}" "${RUN[@]}" 2>&1 \
    | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done \
    >> "${LAUNCH_LOG}"
_rc=${PIPESTATUS[0]}
_wall=$(awk -v a="${_t0}" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')

kill "${RSS_PID}" 2>/dev/null
wait "${RSS_PID}" 2>/dev/null

# Echo the launch's last progress, stop and rss lines into the job log too.
grep -E 'step=|nonfinite|rss_kb=|[Ss]top|rror|timeout|expired' "${LAUNCH_LOG}" | tail -n 40

# --- classify the end ------------------------------------------------------
_capped=0
if grep -qE 'type=timeout|expired' "${LAUNCH_LOG}" \
   || awk -v w="${_wall}" -v c="${CAP_DETECT}" 'BEGIN { exit !(w >= c) }'; then
    _capped=1
fi
if [ "${_rc}" -eq 0 ]; then
    _end=steps; _status=0
elif grep -q 'nonfinite' "${LAUNCH_LOG}"; then
    _end=solver_stop; _status=1
elif [ "${_capped}" -eq 1 ] && [ -e "${OUT}/checkpoint_latest.h5" ]; then
    _end=cap; _status=0
    echo "[sl_run] ${TAG} cap checkpoint=$(readlink "${OUT}/checkpoint_latest.h5")"
else
    _end=failure; _status="${_rc}"
fi
echo "[sl_run] ${TAG} rc=${_rc} wall=${_wall} end=${_end}"
exit "${_status}"
