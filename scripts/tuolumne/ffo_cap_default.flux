#!/bin/bash
# flux: --job-name=ffo_cap_default
# flux: --nodes=1
# flux: --exclusive
# flux: -t 15m
# flux: --output=/p/lustre5/stewartj/beatnik/ffo/T1/{{name}}.{{jobid}}.log
# flux: -q pdebug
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
#
# ff-evaluate-overheads T1 (tasks/ff-evaluate-overheads.md): the default
# `FmmParams::m2l_op_count_cap` (262144) does not overflow on the production
# bubble, and an explicit `--br-fmm-m2l-op-count-cap 32768` still does.
#
# Two `profile_bubble` launches at np 4 from the DEV env, each a 3-step
# restart of the 483074-vertex split4 checkpoint with the steve-profiling T3
# verify arguments (`/p/lustre5/stewartj/beatnik/sp/stage/t3_verify.args`)
# minus their `--br-fmm-m2l-op-count-cap 262144` pair:
#
#   launch A  adds nothing                         -> the FmmParams default
#   launch B  adds --br-fmm-m2l-op-count-cap 32768 -> Canopy's own default
#
# A alone cannot tell "the default is 262144 and covers the demand" from "the
# cap is broken and never binds"; B is the failure direction that rules the
# second out. The script greps each launch log and prints one PASS/FAIL line
# per exit-criterion clause; the job exits non-zero if any clause fails.
#
# Only the args FILE is read from the profiling stage; its binary is never
# run. `profile_bubble` resolves through `beatnik_exe` in the dev env.
#
# Submit from the checkout:  flux batch scripts/tuolumne/ffo_cap_default.flux
# Output: /p/lustre5/stewartj/beatnik/ffo/T1/ffo_cap_default.<jobid>.log, and
# the per-launch logs in /p/lustre5/stewartj/beatnik/ffo/T1/<jobid>/.
############################################################################

set -u

# Any `module load` belongs HERE, before the resolver source. Tuolumne needs none.

# `flux batch` runs a spooled copy, so walk up from PWD as the fallback.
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
export BEATNIK_REPO="${BEATNIK_REPO:-$(beatnik_find_repo)}"
if [ -z "${BEATNIK_REPO}" ]; then
    echo "[ffo] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi
if [ "${BEATNIK_USE_PROD:-}" = "1" ]; then
    echo "[ffo] FAIL: BEATNIK_USE_PROD=1; ff-evaluate-overheads T1 runs the DEV env." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

ARGS_FILE=/p/lustre5/stewartj/beatnik/sp/stage/t3_verify.args
RESTART=/p/lustre5/stewartj/beatnik/rb/restart/split4/checkpoint_t00003p000000_step0002001.h5
JOBID="$(flux getattr jobid 2>/dev/null || echo unknown)"
OUT="/p/lustre5/stewartj/beatnik/ffo/T1/${JOBID}"
NP=4

EXE="$(beatnik_exe profile_bubble)" || exit 1

# --- provenance ------------------------------------------------------------
beatnik_env_summary
echo "[ffo] spack     ="
spack find -lv beatnik canopy 2>&1 | sed 's/^/[ffo]   /'
echo "[ffo] exe       = ${EXE}"
echo "[ffo] exe mtime = $(date -r "${EXE}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo unknown)"
echo "[ffo] exe md5   = $(md5sum "${EXE}" 2>&1)"
echo "[ffo] commit    = $(git -C "${BEATNIK_REPO}" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "[ffo] dirty     = $(git -C "${BEATNIK_REPO}" status --porcelain -- src tests examples 2>/dev/null | wc -l) file(s) modified under src tests examples"
echo "[ffo] args file = ${ARGS_FILE}"
echo "[ffo] restart   = ${RESTART}"
echo "[ffo] jobid     = ${JOBID}  host = $(hostname)"
echo "[ffo] submit    = flux batch scripts/tuolumne/ffo_cap_default.flux"

case "${EXE}" in
    /p/lustre5/stewartj/beatnik/sp/*)
        echo "[ffo] FAIL: resolved the profiling stage's binary, not the dev env's." >&2
        exit 1 ;;
esac
for _f in "${ARGS_FILE}" "${RESTART}"; do
    if [ ! -f "${_f}" ]; then
        echo "[ffo] FAIL: missing input ${_f}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" || exit 1

# --- arguments: the verify set minus its explicit cap ------------------------
read -r -a _RAW <<< "$(grep -v '^[[:space:]]*#' "${ARGS_FILE}" | tr '\n' ' ')"
BASE=()
_ncap=0
_i=0
while [ "${_i}" -lt "${#_RAW[@]}" ]; do
    if [ "${_RAW[${_i}]}" = "--br-fmm-m2l-op-count-cap" ]; then
        _ncap=$(( _ncap + 1 ))
        if [ "${_RAW[$(( _i + 1 ))]:-}" != "262144" ]; then
            echo "[ffo] FAIL: --br-fmm-m2l-op-count-cap in ${ARGS_FILE} is '${_RAW[$(( _i + 1 ))]:-}', not 262144" >&2
            exit 1
        fi
        _i=$(( _i + 2 ))
        continue
    fi
    BASE+=( "${_RAW[${_i}]}" )
    _i=$(( _i + 1 ))
done
if [ "${_ncap}" -ne 1 ]; then
    echo "[ffo] FAIL: --br-fmm-m2l-op-count-cap 262144 appears ${_ncap} times in ${ARGS_FILE}, expected exactly 1" >&2
    exit 1
fi
RUN=( --restart-from "${RESTART}" )

# --- launches ----------------------------------------------------------------
_rc=0
launch() {
    local _tag="$1"; shift
    local _log="${OUT}/${_tag}.launch.log"
    echo "[ffo] === ${_tag}: np=${NP} ${BASE[*]} $* ${RUN[*]}"
    local _t0; _t0=$(date +%s)
    ( cd "${OUT}" && flux run -vvv \
        --ntasks=${NP} \
        --nodes=1 \
        --exclusive \
        --gpus-per-task=1 \
        --cores-per-task=24 \
        --setopt=mpibind=verbose:1 \
        "${EXE}" "${BASE[@]}" "$@" "${RUN[@]}" ) > "${_log}" 2>&1
    local _lrc=$?
    echo "[ffo] ${_tag} rc=${_lrc} wall=$(( $(date +%s) - _t0 ))s log=${_log}"
    grep -E 'BEATNIK_PROFILE (config|end|done)|restarted from|exceeded cap|rror|job\.exception|terminated by signal' "${_log}" | tail -n 40 | sed "s/^/[ffo] ${_tag}| /"
    [ "${_lrc}" -eq 0 ] || _rc=1
}

launch A
launch B --br-fmm-m2l-op-count-cap 32768

# --- exit criterion, one line per clause ----------------------------------
check() {
    if eval "$2"; then echo "[ffo] PASS: $1"; else echo "[ffo] FAIL: $1"; _rc=1; fi
}
LA="${OUT}/A.launch.log"
LB="${OUT}/B.launch.log"
_ends() { grep 'BEATNIK_PROFILE end' "$1"; }
check "A restarted from the split4 checkpoint" "grep -q 'restarted from' '${LA}'"
check "A completed (BEATNIK_PROFILE done)" "grep -q 'BEATNIK_PROFILE done' '${LA}'"
check "A config reads m2l_op_count_cap=262144" \
    "grep 'BEATNIK_PROFILE config' '${LA}' | grep -q ' m2l_op_count_cap=262144 '"
check "A has at least one end line" "[ \$(_ends '${LA}' | wc -l) -ge 1 ]"
check "A every end line reads fb_count_cap=0" \
    "[ \$(_ends '${LA}' | grep -vc ' fb_count_cap=0 ') -eq 0 ]"
check "A every end line reads overflow_clears_max=0" \
    "[ \$(_ends '${LA}' | grep -vc ' overflow_clears_max=0 ') -eq 0 ]"
check "A prints no 'exceeded cap' line" "! grep -q 'exceeded cap' '${LA}'"
check "B restarted from the split4 checkpoint" "grep -q 'restarted from' '${LB}'"
check "B completed (BEATNIK_PROFILE done)" "grep -q 'BEATNIK_PROFILE done' '${LB}'"
check "B config reads m2l_op_count_cap=32768" \
    "grep 'BEATNIK_PROFILE config' '${LB}' | grep -q ' m2l_op_count_cap=32768 '"
check "B prints 'exceeded cap 32768'" "grep -q 'exceeded cap 32768' '${LB}'"
check "B has a non-zero fb_count_cap in an end line" \
    "_ends '${LB}' | grep -qE ' fb_count_cap=[1-9]'"

# --- per-step figures for the progress log --------------------------------
for _t in A B; do
    _ends "${OUT}/${_t}.launch.log" | sed -nE 's/.* (step=[0-9]+) .*( op_cache_size_max=[^ ]+).*( op_cap_min=[^ ]+).*( demanded_max=[^ ]+).*( overflow_clears_max=[^ ]+).*( fb_count_cap=[^ ]+).*( step_wall_max_s=[^ ]+).*/\1\2\3\4\5\6\7/p' \
        | sed "s/^/[ffo] ${_t} step: /"
done

if [ "${_rc}" -eq 0 ]; then
    echo "[ffo] SUMMARY: PASS"
else
    echo "[ffo] SUMMARY: FAIL"
fi
exit "${_rc}"
