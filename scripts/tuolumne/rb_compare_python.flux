#!/bin/bash
# flux: --job-name=rb_compare_python
# flux: --nodes=1
# flux: --exclusive
# flux: -t 300m
# flux: --output=/p/lustre5/stewartj/beatnik/rb_logs/{{name}}.{{jobid}}.log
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
# rising_bubble_python_beatnik Python run (`tasks/rising_bubble_python_beatnik.md`
# T1, T3j): one launch of the reference driver
# `examples/run_adaptive_mesh_bubble.py` on the rising-bubble benchmark, on
# one CPU core, from the STAGED copy of the reference.
#
# NO GPU, NO MPI, NO BEATNIK BINARY. The resolver is still sourced first, as
# every batch script here must, with BEATNIK_USE_PROD=1.
#
# Usage (submit a copy in <stage>/jobs/ from the repository root; a copy
# differs from this file only in its `# flux: -q` and `# flux: -t` lines):
#   "$TASKLOOP_SUBMIT" --purpose "..." <stage>/jobs/rb_compare_python.<q>-<t>.flux -- \
#       <stage>/<variant>.args <br: direct|treecode> <out> <t_end> <tag> [restart path]
#
# Arguments:
#   $1  arguments file: the solver arguments; lines starting with `#` are
#       dropped and the rest joined with spaces. Its directory is the stage,
#       which holds
#         reference/examples/, reference/zmodel3d/  the reference's working
#                                   trees; the driver puts `parents[1]`
#                                   (reference/) on sys.path, so it imports the
#                                   staged zmodel3d/
#         COMMIT                    the commits the stage was built from
#   $2  BR mode: `direct` appends `--br-approximation direct`; `treecode`
#       appends `--br-approximation treecode --br-treecode-theta 0.3
#       --br-treecode-order 2 --br-treecode-ncrit 64`
#   $3  output directory; the run's --checkpoint-dir
#   $4  --t-end
#   $5  tag (pd, pt, ...): names the launch log and the summary line
#   $6  optional --restart-from path; absent means a cold start
#
# After the BR flags the script appends `--checkpoint-dir <out> --output
# <out>/unused.mp4 --t-end <t_end>` and, when $6 is given, `--restart-from
# <$6>`. Under `--no-video` the driver writes no video to --output.
#
# A cold start refuses an output directory that already holds `*.npz`
# checkpoints: it prints `[rb_compare] FAIL:` naming the directory and exits 1
# before the launch, the RSS sampler or the launch log.
#
# Launch: `cd <stage>/reference && flux run -N 1 -n 1 /usr/bin/time -f
# rss_kb=%M timeout -s INT <cap>s /usr/tce/bin/python3 -u
# examples/run_adaptive_mesh_bubble.py ...`, with PYTHONDONTWRITEBYTECODE=1
# and OMP_NUM_THREADS=1.
#
# Output, all under <out>:
#   <tag>.launch.log  the launch's output, every line prefixed `date +%s.%N`;
#                     its first line records the full argument list
#   rss.log           `<epoch> <pid> <rss_kb> <comm> ...` every 60 s
# and in the job log one summary line:
#   [rb_compare] <tag> rc=<rc> wall=<s> end=<t_end|cap|solver_stop|failure>
#
# How a run ends. `timeout` sends SIGINT 10 minutes under the job's remaining
# time (`flux job timeleft`); the driver catches the KeyboardInterrupt, prints
# `interrupted at step=`, and writes its last finite state as a final
# checkpoint. The driver prints `saved final finite checkpoint` at the end of
# every run, so end=cap is read from `timeout`'s exit status 124, and the
# `interrupted at step=` line is reported as its confirmation. Exit status:
#   0        end=t_end (the launch exited 0 with no `nonfinite` stop line), or
#            end=cap with <out>/checkpoint_latest.npz;
#   non-zero end=solver_stop (the driver's `nonfinite` stop line; the driver
#            itself exits 0 after it), end=failure, a refused output
#            directory, or no launch cap.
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
    echo "[rb_compare] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

if [ $# -lt 5 ] || [ $# -gt 6 ]; then
    echo "[rb_compare] FAIL: usage: <args file> <br: direct|treecode> <out> <t_end> <tag> [restart path]" >&2
    exit 2
fi
ARGS_FILE="$1"
BR="$2"
OUT="$3"
T_END="$4"
TAG="$5"
RESTART="${6:-}"
case "${BR}" in
    direct)   BR_ARGS=( --br-approximation direct ) ;;
    treecode) BR_ARGS=( --br-approximation treecode --br-treecode-theta 0.3
                        --br-treecode-order 2 --br-treecode-ncrit 64 ) ;;
    *) echo "[rb_compare] FAIL: br must be direct or treecode, got '${BR}'" >&2; exit 2 ;;
esac
STAGE="$(cd "$(dirname "${ARGS_FILE}")" && pwd)" || exit 1
REF="${STAGE}/reference"
DRIVER=examples/run_adaptive_mesh_bubble.py
PYTHON=/usr/tce/bin/python3
# The staged trees stay as staged (no __pycache__), and the run uses one core.
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1

for _f in "${ARGS_FILE}" "${REF}/${DRIVER}" "${REF}/zmodel3d/__init__.py" "${STAGE}/COMMIT"; do
    if [ ! -f "${_f}" ]; then
        echo "[rb_compare] FAIL: staged file missing: ${_f}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" || exit 1
OUT="$(cd "${OUT}" && pwd)" || exit 1
LAUNCH_LOG="${OUT}/${TAG}.launch.log"

# --- provenance ------------------------------------------------------------
beatnik_env_summary
echo "[rb_compare] driver    = ${REF}/${DRIVER}"
echo "[rb_compare] spack     ="
spack find -lv beatnik 2>&1 | sed 's/^/[rb_compare]   /'
echo "[rb_compare] compiler  = $(hipcc --version 2>/dev/null | head -1 || echo unknown)"
echo "[rb_compare] COMMIT    ="
sed 's/^/[rb_compare]   /' "${STAGE}/COMMIT"
echo "[rb_compare] python    = ${PYTHON} ($(${PYTHON} --version 2>&1))"
echo "[rb_compare] numpy     = $(${PYTHON} -c 'import numpy; print(numpy.__version__)' 2>&1)"
echo "[rb_compare] scipy     = $(${PYTHON} -c 'import scipy; print(scipy.__version__)' 2>&1)"
echo "[rb_compare] nproc (flux run -N 1 -n 1) = $(flux run -N 1 -n 1 nproc 2>&1)"
echo "[rb_compare] OMP_NUM_THREADS = ${OMP_NUM_THREADS}  PYTHONDONTWRITEBYTECODE = ${PYTHONDONTWRITEBYTECODE}"
echo "[rb_compare] jobid     = $(flux getattr jobid 2>/dev/null || echo unknown)  host = $(hostname)"
echo "[rb_compare] submit    = \"\$TASKLOOP_SUBMIT\" --purpose \"...\" ${STAGE}/jobs/<job file> -- $*"

# --- refuse a populated output directory on a cold start --------------------
if [ -z "${RESTART}" ] && compgen -G "${OUT}/*.npz" > /dev/null; then
    echo "[rb_compare] FAIL: ${OUT} already holds checkpoints (*.npz) and no restart path was given; refusing to mix runs." >&2
    echo "[rb_compare] ${TAG} rc=1 wall=0.0 end=failure"
    exit 1
fi

# Launch cap: the job's remaining time less 600 s, enforced by `timeout -s INT`.
cap_fail() {
    echo "[rb_compare] FAIL: $1" >&2
    echo "[rb_compare] ${TAG} rc=1 wall=0.0 end=failure"
    exit 1
}
_left="$(flux job timeleft 2>&1)" || cap_fail "flux job timeleft failed: ${_left}"
_left="${_left%%.*}"
[[ "${_left}" =~ ^[0-9]+$ ]] || cap_fail "flux job timeleft gave a non-integer: '${_left}'"
CAP=$(( _left - 600 ))
[ "${CAP}" -gt 0 ] || cap_fail "launch cap ${CAP} s is not positive (timeleft ${_left} s)"
echo "[rb_compare] cap       = ${CAP}s (flux job timeleft ${_left}s less 600 s), SIGINT by timeout"

read -r -a BASE <<< "$(grep -v '^[[:space:]]*#' "${ARGS_FILE}" | tr '\n' ' ')"
RUN=( "${BR_ARGS[@]}" --checkpoint-dir "${OUT}" --output "${OUT}/unused.mp4" --t-end "${T_END}" )
if [ -n "${RESTART}" ]; then
    if [ ! -e "${RESTART}" ]; then
        echo "[rb_compare] FAIL: restart file missing: ${RESTART}" >&2
        echo "[rb_compare] ${TAG} rc=1 wall=0.0 end=failure"
        exit 1
    fi
    RUN+=( --restart-from "${RESTART}" )
fi

# --- RSS sampler (the batch script runs on the job's node) ------------------
(
    while true; do
        _p="$(pgrep -d, -f "${DRIVER}")"
        echo "$(date +%s) $( [ -n "${_p}" ] && ps -o pid=,rss=,comm= -p "${_p}" | tr '\n' ' ')" >> "${OUT}/rss.log"
        sleep 60
    done
) &
RSS_PID=$!

# --- launch ----------------------------------------------------------------
cd "${REF}" || exit 1
echo "[rb_compare] cwd       = $(pwd)"
echo "[rb_compare] === ${TAG}: cores=1 nodes=1 ${BASE[*]} ${RUN[*]}"
_t0=$(date +%s.%N)
echo "${_t0} [rb_compare] ${TAG} start=${_t0} cores=1 nodes=1 args: ${BASE[*]} ${RUN[*]}" > "${LAUNCH_LOG}"
flux run -N 1 -n 1 \
    /usr/bin/time -f "rss_kb=%M" \
    timeout -s INT "${CAP}s" \
    "${PYTHON}" -u "${DRIVER}" "${BASE[@]}" "${RUN[@]}" 2>&1 \
    | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done \
    >> "${LAUNCH_LOG}"
_rc=${PIPESTATUS[0]}
_wall=$(awk -v a="${_t0}" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')

kill "${RSS_PID}" 2>/dev/null
wait "${RSS_PID}" 2>/dev/null

# Echo the launch's last progress, stop and rss lines into the job log too.
grep -E 'step=|nonfinite|rss_kb=|[Ss]top|rror|Traceback|saved final' "${LAUNCH_LOG}" | tail -n 40

# --- classify the end ------------------------------------------------------
if [ "${_rc}" -eq 124 ]; then
    if grep -q 'interrupted at step=' "${LAUNCH_LOG}"; then
        echo "[rb_compare] ${TAG} cap confirmed: $(grep -m1 -o 'interrupted at step=.*' "${LAUNCH_LOG}")"
    else
        echo "[rb_compare] ${TAG} cap: timeout fired but the log has no 'interrupted at step=' line"
    fi
    if [ -e "${OUT}/checkpoint_latest.npz" ]; then
        _end=cap; _status=0
    else
        _end=failure; _status=1
    fi
elif [ "${_rc}" -eq 0 ] && grep -q 'nonfinite' "${LAUNCH_LOG}"; then
    _end=solver_stop; _status=1
elif [ "${_rc}" -eq 0 ]; then
    _end=t_end; _status=0
else
    _end=failure; _status="${_rc}"
fi
echo "[rb_compare] ${TAG} rc=${_rc} wall=${_wall} end=${_end}"
exit "${_status}"
