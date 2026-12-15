#!/bin/bash
# flux: --job-name=ffo_diag_probe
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
# ff-evaluate-overheads T2/T3/T4 (tasks/ff-evaluate-overheads.md): where the
# time of FarFieldSolver::evaluate's diagnostics phase goes. Runs
# Beatnik_Probe_FmmCost on HIP, FMM-driven, 120 steps with a [cost] row every
# 40, at (level 4, np 1), (level 5, np 1), (level 4, np 4) and (level 5, np 4),
# with ncrit=8 order=3 mac_theta=0.3 m2l_op_count_cap=65536 passed
# explicitly. Those four runs request the near-field pair count (the probe's
# default, p2p_pair_count=1). Then one run at (level 5, np 1) with
# p2p_pair_count=0, run=<label>_L5_np1_off: the pair count left Off, so its
# [cost] rows report p2p_pairs=-1 and p2p_frac=nan and its ff_diagnostics is
# the phase as production pays it. Last, one `bogus=1` launch that must exit
# non-zero naming `bogus` (the probe rejects unknown keys rather than
# ignoring them).
#
# Each [cost] row carries ff_diagnostics and its sub-phases ff_diag_read,
# ff_diag_pair_count and ff_diag_reduce, plus the integer p2p_pairs.
#
# Usage:  flux batch scripts/tuolumne/ffo_diag_probe.flux <label>
#   <label> prefixes every run= value (run=<label>_L<l>_np<n>), so T2, T3 and
#   T4 re-run this script under their own labels.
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
    echo "[ffd] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi
if [ "${BEATNIK_USE_PROD:-}" = "1" ]; then
    echo "[ffd] FAIL: BEATNIK_USE_PROD=1. ff-evaluate-overheads measures the DEV" >&2
    echo "  env: the production binary has no level-2 timers to read." >&2
    exit 1
fi
if [ "$#" -ne 1 ] || [ -z "$1" ]; then
    echo "[ffd] FAIL: usage: flux batch scripts/tuolumne/ffo_diag_probe.flux <label>" >&2
    exit 2
fi
LABEL="$1"

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

EXE="$(beatnik_exe Beatnik_Probe_FmmCost_MPI_HIP)" || exit 1

# --- provenance ------------------------------------------------------------
CANOPY_SRC="${CANOPY_SRC:-$(cd "${BEATNIK_REPO}/../canopy" 2>/dev/null && pwd)}"
export BEATNIK_CANOPY_HASH="$(git -C "${CANOPY_SRC}" rev-parse HEAD 2>/dev/null || echo unknown)"
beatnik_env_summary
echo "[ffd] spack     ="
spack find -lv beatnik canopy 2>&1 | sed 's/^/[ffd]   /'
echo "[ffd] exe       = ${EXE}"
echo "[ffd] exe mtime = $(date -r "${EXE}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo unknown)"
echo "[ffd] exe md5   = $(md5sum "${EXE}" 2>&1)"
echo "[ffd] commit    = $(git -C "${BEATNIK_REPO}" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "[ffd] dirty     = $(git -C "${BEATNIK_REPO}" status --porcelain -- src tests examples 2>/dev/null | wc -l) file(s) modified under src tests examples"
echo "[ffd] canopy commit = ${BEATNIK_CANOPY_HASH}"
echo "[ffd] jobid     = $(flux getattr jobid 2>/dev/null || echo unknown)  host = $(hostname)"
echo "[ffd] submit    = flux batch scripts/tuolumne/ffo_diag_probe.flux ${LABEL}"

# The binding, copied exactly from scripts/tuolumne/sp_run.flux.
launch() {
    local _np="$1"; shift
    local _nodes=$(( (_np + 3) / 4 ))
    echo "[ffd] command: flux run --ntasks=${_np} --nodes=${_nodes}" \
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
    _run="${LABEL}_L${_level}_np${_np}"
    echo "[ffd] === ${_run} ==="
    _t0="$(date +%s)"
    # shellcheck disable=SC2086
    launch "${_np}" "${_level}" 120 40 ${KNOBS} "run=${_run}" \
        || { echo "[ffd] FAIL: ${_run}" >&2; _rc=1; }
    echo "[ffd] LAUNCH ${_run} wall=$(( $(date +%s) - _t0 ))s"
done

# The pair count left Off: the phase as production pays it, and the sentinels.
_run="${LABEL}_L5_np1_off"
echo "[ffd] === ${_run} ==="
_t0="$(date +%s)"
# shellcheck disable=SC2086
launch 1 5 120 40 ${KNOBS} p2p_pair_count=0 "run=${_run}" \
    || { echo "[ffd] FAIL: ${_run}" >&2; _rc=1; }
echo "[ffd] LAUNCH ${_run} wall=$(( $(date +%s) - _t0 ))s"

# The failure direction: an unknown key must stop the probe, naming itself.
echo "[ffd] === ${LABEL}_bogus (must exit non-zero naming bogus) ==="
_bogus_out="$(launch 1 4 120 40 ${KNOBS} bogus=1 "run=${LABEL}_bogus" 2>&1)"
_bogus_rc=$?
printf '%s\n' "${_bogus_out}" | grep -v '^mpibind' | tail -n 20 | sed 's/^/[ffd] bogus| /'
if [ "${_bogus_rc}" -ne 0 ] && printf '%s\n' "${_bogus_out}" | grep -q "unknown key 'bogus'"; then
    echo "[ffd] PASS: bogus=1 exited rc=${_bogus_rc} naming bogus"
else
    echo "[ffd] FAIL: bogus=1 exited rc=${_bogus_rc}; expected non-zero and a message naming bogus" >&2
    _rc=1
fi

echo "[ffd] total wall $(( $(date +%s) - _t_job0 ))s rc=${_rc}"
exit "${_rc}"
