#!/bin/bash
# flux: --job-name=sp_run
# flux: --nodes=1
# flux: --exclusive
# flux: -t 15m
# flux: --output=/p/lustre5/stewartj/beatnik/sp/logs/{{name}}.{{jobid}}.log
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
# steve-profiling (`tasks/steve-profiling.md`) profiling job: one
# profile_bubble launch restarted from a checkpoint, from the STAGED
# directory. The run length comes from the args file's --steps.
#
# Usage (submit a copy in <stage>/jobs/ from the repository root; a copy,
# named sp_run.n<nodes>.<queue>-<t>m.flux, differs from this file only in its
# --nodes, -q, -t and --output directive lines):
#   "$TASKLOOP_SUBMIT" --purpose "..." <stage>/jobs/sp_run.n<m>.<q>-<t>m.flux -- \
#       <stage>/profile.args <np> <out> <tag> <restart path>
#
# Arguments:
#   $1  arguments file: the solver arguments; lines starting with `#` are
#       dropped and the rest joined with spaces. Its directory is the stage,
#       which holds
#         bin/profile_bubble  copied from the profiling env's install prefix
#         COMMIT              the commits and prefix the stage was built from
#   $2  rank count, one of 1, 4, 16, 32, 64 (4 ranks per node, one GPU each)
#   $3  output directory
#   $4  tag (strong_np04, smoke, ...): names the launch log and summary line
#   $5  --restart-from path (required)
#
# The script appends only `--restart-from <$5>`: everything else, the FMM
# flags and the cap included, is in the args file.
#
# The script refuses a restart path that does not exist, an output directory
# that already holds <tag>.launch.log, and any other rank count. Each refusal
# prints `[sp_run] FAIL:` and the summary line with end=failure, and exits 1
# before the RSS sampler, the launch log or the launch.
#
# Environment: the PROFILING spack env (~/spack_envs/tuolumne_beatnik_profiling)
# through the resolver, selected by exporting BEATNIK_SPACK_PROD_ENV and
# BEATNIK_USE_PROD=1 before sourcing it; the job fails unless the active env
# is that one. The binary is the staged copy, and the job echoes
# <stage>/COMMIT and the restart file's md5: the checkout and the env may move
# between submission and start.
#
# Output, all under <out>:
#   <tag>.launch.log  the launch's output, every line prefixed `date +%s.%N`;
#                     its first line is
#                     `<epoch> [sp_run] <tag> start=<epoch> np=<n> nodes=<m> args: <full argument list>`
#   rss.log           `<epoch> <pid> <rss_kb> ...` every 60 s, first node only
#   <host>-profile_bubble-<pid>.core
#                     a crashing rank's core file (core_pattern %h-%e-%p.core,
#                     written to the launch's working directory, <out>)
#   stacks.<n>.<host>.txt
#                     the start-up watchdog's snapshots, below
# and in the job log one summary line:
#   [sp_run] <tag> rc=<rc> wall=<s> end=<done|cap|failure>
#
# Diagnostics. None changes what the binary computes or its timed steps: no
# serialized kernels and no added synchronization.
#   - The core size limit is raised to the hard limit (the batch default is
#     16 KB, too small for a usable core) and propagated by `flux run`; the
#     launch runs from <out>, so cores land there.
#   - ROCr's VM-fault and queue-fault messages are enabled explicitly
#     (HSA_ENABLE_VM_FAULT_MESSAGE, HSA_ENABLE_QUEUE_FAULT_MESSAGE) and HIP
#     logs errors only (AMD_LOG_LEVEL=1).
#   - Start-up marks: `flux run -vvv` prints the job's and the exec system's
#     events with their times, MPICH_VERSION_DISPLAY=1 prints Cray MPICH's
#     version from rank 0 when MPI_Init completes, and the binary prints
#     `restarted from` once the restart is read.
#   - Start-up watchdog: if no `restarted from` line reaches the launch log
#     within WATCHDOG_S seconds of the launch, it writes two snapshots, 120 s
#     apart, of every node's processes (state and wchan) and the user stacks
#     (eu-stack) of each `profile_bubble` and `time` process, into
#     stacks.<n>.<host>.txt, and marks each in the launch log. It only reads;
#     the launch continues to its end.
#
# How a run ends. The launch is capped 10 minutes under the job's remaining
# time (`flux job timeleft`) with `flux run -t <cap>s`. It counts as a cap
# kill only on the scheduler's own timeout exception (`job.exception ...
# type=timeout`) or a launch wall within 60 s of the cap. A task crash, after
# which flux-shell waits out its exit-timeout, reads end=failure. end=done
# requires the `### BEATNIK_PROFILE done` line, whatever the rc: a multi-node
# run can segfault at exit after printing it (steve-profiling risk R6), and
# its records are complete. Exit status:
#   0        end=done;
#   non-zero end=cap, end=failure, a refusal, or no launch cap.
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
export BEATNIK_SPACK_PROD_ENV="${HOME}/spack_envs/tuolumne_beatnik_profiling"
export BEATNIK_USE_PROD=1
export BEATNIK_REPO="${BEATNIK_REPO:-$(beatnik_find_repo)}"
if [ -z "${BEATNIK_REPO}" ]; then
    echo "[sp_run] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

case "${BEATNIK_ACTIVE_SPACK_ENV}" in
    *tuolumne_beatnik_profiling) ;;
    *) echo "[sp_run] FAIL: active spack env is '${BEATNIK_ACTIVE_SPACK_ENV}', not the profiling env" >&2
       exit 1 ;;
esac

if [ $# -ne 5 ]; then
    echo "[sp_run] FAIL: usage: <args file> <np: 1|4|16|32|64> <out> <tag> <restart path>" >&2
    exit 2
fi
ARGS_FILE="$1"
NP="$2"
OUT="$3"
TAG="$4"
RESTART="$5"
STAGE="$(cd "$(dirname "${ARGS_FILE}")" && pwd)" || exit 1
EXE="${STAGE}/bin/profile_bubble"
LAUNCH_LOG="${OUT}/${TAG}.launch.log"

for _f in "${ARGS_FILE}" "${EXE}" "${STAGE}/COMMIT"; do
    if [ ! -f "${_f}" ]; then
        echo "[sp_run] FAIL: staged file missing: ${_f}" >&2
        exit 1
    fi
done

# --- provenance ------------------------------------------------------------
beatnik_env_summary
echo "[sp_run] exe       = ${EXE}"
echo "[sp_run] exe md5   = $(md5sum "${EXE}" 2>&1)"
echo "[sp_run] spack     ="
spack find -lv beatnik canopy 2>&1 | sed 's/^/[sp_run]   /'
echo "[sp_run] COMMIT    ="
sed 's/^/[sp_run]   /' "${STAGE}/COMMIT"
echo "[sp_run] restart md5 = $(md5sum "${RESTART}" 2>&1)"
echo "[sp_run] jobid     = $(flux getattr jobid 2>/dev/null || echo unknown)  host = $(hostname)"
echo "[sp_run] submit    = \"\$TASKLOOP_SUBMIT\" --purpose \"...\" ${STAGE}/jobs/<job file> -- $*"

# --- refusals ----------------------------------------------------------------
refuse() {
    echo "[sp_run] FAIL: $1" >&2
    echo "[sp_run] ${TAG} rc=1 wall=0.0 end=failure"
    exit 1
}
case "${NP}" in
    1|4|16|32|64) ;;
    *) refuse "np must be 1, 4, 16, 32 or 64, got '${NP}'" ;;
esac
NODES=$(( (NP + 3) / 4 ))
[ -e "${RESTART}" ] || refuse "restart file missing: ${RESTART}"
[ -e "${LAUNCH_LOG}" ] && refuse "${LAUNCH_LOG} exists; refusing to mix runs."
mkdir -p "${OUT}" || exit 1
# Absolute paths: the launch runs from ${OUT}.
OUT="$(cd "${OUT}" && pwd)" || exit 1
RESTART="$(cd "$(dirname "${RESTART}")" && pwd)/$(basename "${RESTART}")"
LAUNCH_LOG="${OUT}/${TAG}.launch.log"

# Launch cap: the job's remaining time less 600 s. A launch wall at or past
# CAP_DETECT (the cap less 60 s) counts as a cap kill.
_left="$(flux job timeleft 2>&1)" || refuse "flux job timeleft failed: ${_left}"
_left="${_left%%.*}"
[[ "${_left}" =~ ^[0-9]+$ ]] || refuse "flux job timeleft gave a non-integer: '${_left}'"
CAP=$(( _left - 600 ))
[ "${CAP}" -gt 0 ] || refuse "launch cap ${CAP} s is not positive (timeleft ${_left} s)"
CAP_DETECT=$(( CAP - 60 ))
echo "[sp_run] cap       = ${CAP}s (flux job timeleft ${_left}s less 600 s), cap kill at wall >= ${CAP_DETECT}s"

read -r -a BASE <<< "$(grep -v '^[[:space:]]*#' "${ARGS_FILE}" | tr '\n' ' ')"
RUN=( --restart-from "${RESTART}" )

# --- RSS sampler (the batch script runs on the job's first node) -------------
(
    while true; do
        echo "$(date +%s) $(ps -C profile_bubble -o pid=,rss= | tr '\n' ' ')" >> "${OUT}/rss.log"
        sleep 60
    done
) &
RSS_PID=$!

# --- diagnostics (see the header) ---------------------------------------------
ulimit -c "$(ulimit -H -c)"
export HSA_ENABLE_VM_FAULT_MESSAGE=1
export HSA_ENABLE_QUEUE_FAULT_MESSAGE=1
export AMD_LOG_LEVEL=1
export MPICH_VERSION_DISPLAY=1
WATCHDOG_S=300
echo "[sp_run] diag      = core limit $(ulimit -c) to ${OUT} (core_pattern $(cat /proc/sys/kernel/core_pattern 2>&1)); watchdog ${WATCHDOG_S}s"

# Start-up watchdog: reads only; started once the launch log exists.
sp_watchdog() {
    local _deadline=$(( $(date +%s) + WATCHDOG_S )) _snap
    while [ "$(date +%s)" -lt "${_deadline}" ]; do
        grep -q 'restarted from' "${LAUNCH_LOG}" && return 0
        sleep 10
    done
    for _snap in 1 2; do
        echo "$(date +%s.%N) [sp_run] watchdog: no 'restarted from' ${WATCHDOG_S}s after launch; snapshot ${_snap} to ${OUT}/stacks.${_snap}.<host>.txt" >> "${LAUNCH_LOG}"
        flux exec -r all bash -c '
            f="$1/stacks.$2.$(hostname).txt"
            {
                echo "=== $(hostname) $(date +%s.%N)"
                ps -u "$(id -u)" -o pid,ppid,stat,wchan:32,etime,args --sort=pid
                for p in $(pgrep -u "$(id -u)" -x "profile_bubble|time"); do
                    echo "--- pid ${p} comm $(cat /proc/${p}/comm 2>&1) wchan $(cat /proc/${p}/wchan 2>&1)"
                    timeout -s KILL 90 eu-stack -p "${p}" 2>&1
                done
            } > "${f}" 2>&1' _ "${OUT}" "${_snap}" 2>&1 \
            | sed 's/^/[sp_run] watchdog flux exec: /'
        echo "$(date +%s.%N) [sp_run] watchdog: snapshot ${_snap} written" >> "${LAUNCH_LOG}"
        [ "${_snap}" -eq 1 ] && sleep 120
    done
}

# --- launch ----------------------------------------------------------------
echo "[sp_run] === ${TAG}: np=${NP} nodes=${NODES} ${BASE[*]} ${RUN[*]}"
_t0=$(date +%s.%N)
echo "${_t0} [sp_run] ${TAG} start=${_t0} np=${NP} nodes=${NODES} args: ${BASE[*]} ${RUN[*]}" > "${LAUNCH_LOG}"
sp_watchdog &
WATCHDOG_PID=$!
cd "${OUT}" || refuse "cannot cd to ${OUT}"
flux run -vvv -t "${CAP}s" \
    --ntasks="${NP}" \
    --nodes="${NODES}" \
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

kill "${RSS_PID}" "${WATCHDOG_PID}" 2>/dev/null
wait "${RSS_PID}" "${WATCHDOG_PID}" 2>/dev/null

# Echo the launch's record boundaries, rss, error and diagnostic lines into
# the job log.
grep -E 'BEATNIK_PROFILE (config|done)|restarted from|nonfinite|rss_kb=|exceeded cap|rror|job\.exception|fault|terminated by signal|watchdog|MPI VERSION' "${LAUNCH_LOG}" | tail -n 40
ls -l "${OUT}"/*.core 2>/dev/null | sed 's/^/[sp_run] core: /'

# --- classify the end ------------------------------------------------------
# sp_classify <launch log> <wall s> <cap-detect s>: prints `<end> <capped>`.
# Only the scheduler's own timeout exception, or a wall at or past the
# cap-detect bound, is a cap kill.
sp_classify() {
    local _capped=0
    if grep -qE 'job\.exception [^ ]+ type=timeout ' "$1" \
       || awk -v w="$2" -v c="$3" 'BEGIN { exit !(w >= c) }'; then
        _capped=1
    fi
    if grep -qE '^[0-9.]+ ### BEATNIK_PROFILE done np=[0-9]' "$1"; then
        echo "done ${_capped}"
    elif [ "${_capped}" -eq 1 ]; then
        echo "cap ${_capped}"
    else
        echo "failure ${_capped}"
    fi
}
read -r _end _capped <<< "$(sp_classify "${LAUNCH_LOG}" "${_wall}" "${CAP_DETECT}")"
case "${_end}" in
    done) _status=0 ;;
    cap)  _status=1 ;;
    *)    _status="${_rc}"
          [ "${_status}" -eq 0 ] && _status=1 ;;
esac
echo "[sp_run] ${TAG} rc=${_rc} wall=${_wall} end=${_end}"
exit "${_status}"
