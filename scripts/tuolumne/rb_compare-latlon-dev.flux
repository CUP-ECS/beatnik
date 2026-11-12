#!/bin/bash
# flux: --job-name=rb_compare-latlon-dev
# flux: --nodes=1
# flux: --exclusive
# flux: -t 15m
# flux: --output=/p/lustre5/stewartj/beatnik/rb_logs/{{name}}.{{jobid}}.log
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
# rising_bubble_python_beatnik T0 check (`tasks/rising_bubble_python_beatnik.md`):
# the DEV build's adaptive_mesh_bubble on the benchmark's `--mesh-kind latlon`
# base mesh, at np 1 then np 4, to `--t-end 0.01`.
#
# This is a one-off check of the dev install, not a comparison job: it resolves
# the binary through `beatnik_exe` and takes its provenance from the checkout,
# so it is never staged into rb_stage/.
#
# Usage (from the repository root):
#   "$TASKLOOP_SUBMIT" --purpose "..." scripts/tuolumne/rb_compare-latlon-dev.flux
#
# Each launch runs `scripts/tuolumne/rb_compare/noflip.args` (lines starting
# with `#` dropped, the rest joined with spaces) plus `--br-approximation
# direct --checkpoint-dir <out> --output <out>/unused.mp4 --t-end 0.01`, into
#   /p/lustre5/stewartj/beatnik/rb_smoke/t0_b1   (np 1)
#   /p/lustre5/stewartj/beatnik/rb_smoke/t0_b4   (np 4)
# and refuses an output directory that already holds `*.h5`. A launch's output
# goes to <out>/<tag>.launch.log; the job log carries `[t0] <tag> rc=<rc>` per
# launch. The job exits non-zero if either launch failed.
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
export BEATNIK_REPO="${BEATNIK_REPO:-$(beatnik_find_repo)}"
if [ -z "${BEATNIK_REPO}" ]; then
    echo "[t0] FAIL: cannot locate the Beatnik checkout." >&2
    exit 1
fi

# shellcheck source=../lib/beatnik_env.sh
source "${BEATNIK_REPO}/scripts/lib/beatnik_env.sh" || exit 1

EXE="$(beatnik_exe adaptive_mesh_bubble)" || exit 1
ARGS_FILE="${BEATNIK_REPO}/scripts/tuolumne/rb_compare/noflip.args"
SMOKE=/p/lustre5/stewartj/beatnik/rb_smoke

# --- provenance ------------------------------------------------------------
beatnik_env_summary
echo "[t0] spack     ="
spack find -lv beatnik 2>&1 | sed 's/^/[t0]   /'
echo "[t0] exe       = ${EXE}"
echo "[t0] HEAD      = $(git -C "${BEATNIK_REPO}" rev-parse HEAD)"
echo "[t0] jobid     = $(flux getattr jobid 2>/dev/null || echo unknown)  host = $(hostname)"

if [ ! -f "${ARGS_FILE}" ]; then
    echo "[t0] FAIL: arguments file missing: ${ARGS_FILE}" >&2
    exit 1
fi
read -r -a BASE <<< "$(grep -v '^[[:space:]]*#' "${ARGS_FILE}" | tr '\n' ' ')"

# --- one launch: $1 tag, $2 np ----------------------------------------------
run_one() {
    local tag="$1" np="$2"
    local out="${SMOKE}/t0_${tag}"
    local log="${out}/${tag}.launch.log"
    local left cap rc

    if compgen -G "${out}/*.h5" > /dev/null; then
        echo "[t0] FAIL: ${out} already holds checkpoints (*.h5); refusing to mix runs." >&2
        echo "[t0] ${tag} rc=1"
        return 1
    fi
    mkdir -p "${out}" || return 1

    # Launch cap: the job's remaining time less 120 s.
    left="$(flux job timeleft 2>&1)" || { echo "[t0] FAIL: flux job timeleft: ${left}" >&2; echo "[t0] ${tag} rc=1"; return 1; }
    left="${left%%.*}"
    if ! [[ "${left}" =~ ^[0-9]+$ ]] || [ $(( left - 120 )) -le 0 ]; then
        echo "[t0] FAIL: no launch cap (timeleft '${left}')" >&2
        echo "[t0] ${tag} rc=1"
        return 1
    fi
    cap=$(( left - 120 ))

    local run=( --br-approximation direct --checkpoint-dir "${out}"
                --output "${out}/unused.mp4" --t-end 0.01 )
    echo "[t0] === ${tag}: np=${np} cap=${cap}s ${BASE[*]} ${run[*]}"
    flux run -t "${cap}s" \
        --ntasks="${np}" \
        --nodes=1 \
        --exclusive \
        --gpus-per-task=1 \
        --cores-per-task=24 \
        --setopt=mpibind=verbose:1 \
        "${EXE}" "${BASE[@]}" "${run[@]}" > "${log}" 2>&1
    rc=$?
    grep -E 'step=|V=|rror|not implemented' "${log}" | head -n 5
    echo "[t0] ${tag} rc=${rc}"
    return "${rc}"
}

status=0
run_one b1 1 || status=1
run_one b4 4 || status=1
exit "${status}"
