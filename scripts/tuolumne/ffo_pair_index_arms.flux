#!/bin/bash
# flux: --job-name=ffo_pair_index_arms
# flux: --nodes=1
# flux: --exclusive
# flux: -t 20m
# flux: --output=/p/lustre5/stewartj/beatnik/ffo/diag/{{name}}.{{jobid}}.log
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
# ff-evaluate-overheads T3a (tasks/ff-evaluate-overheads.md): the two rebuild
# strategies of the far-field adapter's near-field pair-count index,
# FmmParams::pair_index_build = HashMap (`hash`) and FlatKeys (`flat`),
# measured against each other in one job. Runs Beatnik_Probe_FmmCost on HIP,
# FMM-driven, 120 steps with a [cost] row every 40, at (level 4, np 1),
# (level 5, np 1), (level 4, np 4) and (level 5, np 4), with ncrit=8 order=3
# mac_theta=0.3 m2l_op_count_cap=65536 passed explicitly. Each configuration
# launches arm `hash` then arm `flat` back to back
# (run=t3a_<arm>_L<l>_np<n>), so drift over the job hits both arms alike.
# Then two launches that must exit non-zero, each named in the message:
# `pair_index_build=sorted` (naming pair_index_build) and `bogus=1` (naming
# bogus).
#
# Each [cost] row carries ff_diagnostics, its sub-phase ff_diag_pair_count and
# the integer p2p_pairs, which must equal ff-evaluate-overheads T2's row for
# the same configuration and step under both arms.
#
# Usage:  flux batch scripts/tuolumne/ffo_pair_index_arms.flux
# Reduce: python3 tests/regression_tests/fmm_profile_reduce.py --format probe <log>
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
    echo "[ffa] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi
if [ "${BEATNIK_USE_PROD:-}" = "1" ]; then
    echo "[ffa] FAIL: BEATNIK_USE_PROD=1. ff-evaluate-overheads measures the DEV" >&2
    echo "  env: the production binary has no level-2 timers to read." >&2
    exit 1
fi
if [ "$#" -ne 0 ]; then
    echo "[ffa] FAIL: usage: flux batch scripts/tuolumne/ffo_pair_index_arms.flux" >&2
    exit 2
fi
LABEL="t3a"

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

EXE="$(beatnik_exe Beatnik_Probe_FmmCost_MPI_HIP)" || exit 1

# --- provenance ------------------------------------------------------------
CANOPY_SRC="${CANOPY_SRC:-$(cd "${BEATNIK_REPO}/../canopy" 2>/dev/null && pwd)}"
export BEATNIK_CANOPY_HASH="$(git -C "${CANOPY_SRC}" rev-parse HEAD 2>/dev/null || echo unknown)"
beatnik_env_summary
echo "[ffa] spack     ="
spack find -lv beatnik canopy 2>&1 | sed 's/^/[ffa]   /'
echo "[ffa] exe       = ${EXE}"
echo "[ffa] exe mtime = $(date -r "${EXE}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo unknown)"
echo "[ffa] exe md5   = $(md5sum "${EXE}" 2>&1)"
echo "[ffa] commit    = $(git -C "${BEATNIK_REPO}" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "[ffa] dirty     = $(git -C "${BEATNIK_REPO}" status --porcelain -- src tests examples 2>/dev/null | wc -l) file(s) modified under src tests examples"
echo "[ffa] canopy commit = ${BEATNIK_CANOPY_HASH}"
echo "[ffa] jobid     = $(flux getattr jobid 2>/dev/null || echo unknown)  host = $(hostname)"
echo "[ffa] submit    = flux batch scripts/tuolumne/ffo_pair_index_arms.flux"

# The binding, copied exactly from scripts/tuolumne/sp_run.flux.
launch() {
    local _np="$1"; shift
    local _nodes=$(( (_np + 3) / 4 ))
    echo "[ffa] command: flux run --ntasks=${_np} --nodes=${_nodes}" \
         "--exclusive --gpus-per-task=1 --cores-per-task=24" \
         "--setopt=mpibind=verbose:1 ${EXE} $*"
    flux run \
        --ntasks="${_np}" \
        --nodes="${_nodes}" \
        --exclusive \
        --gpus-per-task=1 \
        --cores-per-task=24 \
        --setopt=mpibind=verbose:1 \
        "${EXE}" "$@"
}

KNOBS="ncrit=8 order=3 mac_theta=0.3 m2l_op_count_cap=65536"
_rc=0
_t_job0="$(date +%s)"
for _cfg in "4 1" "5 1" "4 4" "5 4"; do
    # shellcheck disable=SC2086
    set -- ${_cfg}
    _level="$1"; _np="$2"
    for _arm in hash flat; do
        _run="${LABEL}_${_arm}_L${_level}_np${_np}"
        echo "[ffa] === ${_run} ==="
        _t0="$(date +%s)"
        # shellcheck disable=SC2086
        launch "${_np}" "${_level}" 120 40 ${KNOBS} \
            "pair_index_build=${_arm}" "run=${_run}" \
            || { echo "[ffa] FAIL: ${_run}" >&2; _rc=1; }
        echo "[ffa] LAUNCH ${_run} wall=$(( $(date +%s) - _t0 ))s"
    done
done

# The failure directions: a value the key does not accept, and an unknown
# key, must each stop the probe with a message naming the offender.
# expect_failure <name> <pattern> <probe key=value>
expect_failure() {
    local _name="$1" _pattern="$2" _kv="$3"
    echo "[ffa] === ${LABEL}_${_name} (must exit non-zero naming ${_name}) ==="
    local _out _frc
    # shellcheck disable=SC2086
    _out="$(launch 1 4 120 40 ${KNOBS} "${_kv}" "run=${LABEL}_${_name}" 2>&1)"
    _frc=$?
    printf '%s\n' "${_out}" | grep -v '^mpibind' | tail -n 20 | sed "s/^/[ffa] ${_name}| /"
    if [ "${_frc}" -ne 0 ] && printf '%s\n' "${_out}" | grep -q "${_pattern}"; then
        echo "[ffa] PASS: ${_kv} exited rc=${_frc} naming ${_name}"
    else
        echo "[ffa] FAIL: ${_kv} exited rc=${_frc}; expected non-zero and a message naming ${_name}" >&2
        _rc=1
    fi
}
expect_failure pair_index_build "pair_index_build must be hash or flat, got 'sorted'" pair_index_build=sorted
expect_failure bogus "unknown key 'bogus'" bogus=1

echo "[ffa] total wall $(( $(date +%s) - _t_job0 ))s rc=${_rc}"
exit "${_rc}"
