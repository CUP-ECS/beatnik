#!/bin/bash
# flux: --job-name=beatnik_ffac_check
# flux: --nodes=2
# flux: --exclusive
# flux: -t 15m
# flux: --output={{name}}.{{jobid}}.log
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
# ff-adapter-comm T2/T3 exit criterion (tasks/ff-adapter-comm.md): the
# persistent far-field communication plan's unit test,
# Beatnik_Test_FarFieldCommPlan, and the FMM-against-direct velocity test,
# Beatnik_Test_FmmVsDirect, each at EVERY ONE of ranks 1, 2, 3, 4, 5 and 6.
#
# Modelled on scripts/tuolumne/t4_fmm_vs_direct.flux, which says why a unit
# member's rank sweep is a batch script of its own: the tier registers every
# test at one rank and spack mode has no ctest. Two nodes, because tuolumne
# runs 4 ranks per node and the sweep reaches 6.
#
# PER-LAUNCH TIME LIMIT. Every launch carries `flux run -t` (design risk R3):
# a rank-dependent throw or early return in the plan leaves the other ranks in
# a collective or an MPI_Waitall, which presents as a hang, not a failure. A
# launch that reaches its limit is killed by flux and counts as FAIL, so one
# hang cannot eat the job's walltime and hide the rest of the sweep.
#
# ONE OpenMP THREAD FOR THE PLAN TEST. Its Kokkos::Serial/HostSpace instance
# compares against a Cabana::Distributor<HostSpace>, whose kernels run on
# Kokkos::OpenMP; runtime_env.sh exports OMP_NUM_THREADS=24, at which those
# kernels cost about 800x more (ff-adapter-comm T1). `--env=OMP_NUM_THREADS=1`
# runs the comparison at the speed T1 measured; check `mpibind: task ... nths 1`.
#
# Writes no files: neither test touches a checkpoint directory, so
# BEATNIK_TEST_SCRATCH is not set.
#
# Targets the DEVELOPMENT spack env (BEATNIK_USE_PROD is not set), as
# t4_fmm_vs_direct.flux does.
#
# Usage:  flux batch scripts/tuolumne/ff_adapter_comm_check.flux [RANKS...]
#
#   RANKS...  rank counts to run; default `1 2 3 4 5 6`, which is the exit
#             criterion. Overriding it is for DEBUGGING A FAILURE, never for
#             reporting the task: a narrowed sweep silently changes what DONE
#             means.
#
# Then read beatnik_ffac_check.<jobid>.log in the submitting directory. Each
# test decides its own verdict and returns non-zero on failure
# (tests/unit_tests/Beatnik_TestAssert.hpp); this script prints one SUMMARY
# line per binary and exits non-zero if any launch failed.
############################################################################

set -u

# Any `module load` belongs HERE, before the resolver source. Tuolumne needs none.

# Pin the repo root. `flux batch` copies the script into a per-job spool
# directory before running it, so BASH_SOURCE points at /var/tmp/... and cannot
# find the checkout. It does preserve the submitting working directory, so walk
# up from PWD as the fallback; BASH_SOURCE still covers a direct `bash` run.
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
    echo "[ffac] FAIL: cannot locate the Beatnik checkout." >&2
    echo "  Submit from inside it, or export BEATNIK_REPO before flux batch." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

##--------------------------------------------------------------------------##
## Provenance -- a number in the progress log is only reusable if a later
## session can tell which toolchain produced it.
##--------------------------------------------------------------------------##
beatnik_env_summary
echo "[ffac] spack env status:"
spack env status 2>&1 | sed 's/^/[ffac]   /'
echo "[ffac] commit  = $(git -C "${BEATNIK_REPO}" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "[ffac] dirty   = $(git -C "${BEATNIK_REPO}" status --porcelain 2>/dev/null | wc -l) file(s) modified"

# binary name, per-launch time limit, extra `flux run` options
_tests=(
    "Beatnik_Test_FarFieldCommPlan|3m|--env=OMP_NUM_THREADS=1"
    "Beatnik_Test_FmmVsDirect|3m|"
)

declare -A _exe
for _t in "${_tests[@]}"; do
    _name="${_t%%|*}"
    _exe[${_name}]="$(beatnik_exe "${_name}")" || exit 1
    echo "[ffac] exe     = ${_exe[${_name}]}"
    echo "[ffac] exe mtime = $(date -r "${_exe[${_name}]}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo unknown)"
done

if [ "$#" -gt 0 ]; then
    _ranks=( "$@" )
    echo "[ffac] *** RANK SET OVERRIDDEN: ${_ranks[*]} -- this is NOT the exit" \
         "criterion, which is 1 2 3 4 5 6 ***"
else
    _ranks=( 1 2 3 4 5 6 )
fi
echo "[ffac] ranks   = ${_ranks[*]}"

_rc=0
_summaries=()

for _t in "${_tests[@]}"; do
    _name="${_t%%|*}"
    _rest="${_t#*|}"
    _limit="${_rest%%|*}"
    _extra="${_rest#*|}"
    _pass=0
    _fail=0
    _names_failed=""

    for _np in "${_ranks[@]}"; do
        # Tuolumne packs 4 ranks per node; round the node count up. The
        # binding is copied EXACTLY from t4_fmm_vs_direct.flux and must not be
        # simplified: a wrong binding does not fail, it oversubscribes one
        # device and returns a plausible number.
        _nodes=$(( (_np + 3) / 4 ))
        _opts=( --ntasks="${_np}" --nodes="${_nodes}" --exclusive
                --gpus-per-task=1 --cores-per-task=24
                --setopt=mpibind=verbose:1 -t "${_limit}" )
        if [ -n "${_extra}" ]; then
            _opts+=( "${_extra}" )
        fi

        echo "[ffac] === ${_name} at ${_np} rank(s) / ${_nodes} node(s) ==="
        echo "[ffac] command: flux run ${_opts[*]} ${_exe[${_name}]}"

        _t0=$(date +%s)
        flux run "${_opts[@]}" "${_exe[${_name}]}"
        _obs=$?
        _wall=$(( $(date +%s) - _t0 ))

        if [ "${_obs}" -eq 0 ]; then
            echo "[ffac] PASS ${_name} np=${_np} wall=${_wall}s"
            _pass=$(( _pass + 1 ))
        else
            echo "[ffac] FAIL ${_name} np=${_np}: rc=${_obs} wall=${_wall}s" \
                 "(limit ${_limit}; a wall at the limit is a timeout)" >&2
            _fail=$(( _fail + 1 ))
            _names_failed="${_names_failed} np${_np}"
            _rc=1
        fi
    done

    _total=$(( _pass + _fail ))
    if [ "${_total}" -eq 0 ]; then
        _summaries+=( "[ffac] ${_name} SUMMARY: FAIL (no rank count was run)" )
        _rc=1
    elif [ "${_fail}" -eq 0 ]; then
        _summaries+=( "[ffac] ${_name} SUMMARY: PASS (${_pass}/${_total})" )
    else
        _summaries+=( "[ffac] ${_name} SUMMARY: FAIL (${_pass}/${_total}); failed:${_names_failed}" )
    fi
done

##--------------------------------------------------------------------------##
## Report
##--------------------------------------------------------------------------##
for _s in "${_summaries[@]}"; do
    echo "${_s}"
done
echo "[ffac] exit rc=${_rc}"
exit "${_rc}"
