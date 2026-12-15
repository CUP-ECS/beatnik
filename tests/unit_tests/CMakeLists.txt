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
# unit tier -- SELF-VALIDATING STANDALONE TESTS
# =============================================
#
# These are NOT gtest tests and are deliberately not registered through
# cmake/test_harness/test_harness.cmake. That harness generates one binary per
# Kokkos backend from a `tst<Name>.hpp` and links gtest, which is right for a
# test that wants a backend sweep. The tests here instead:
#
#   * run on Kokkos::DefaultExecutionSpace (one binary, no `_SERIAL`/`_HIP`
#     name suffix), and
#   * decide their own pass/fail and RETURN NON-ZERO ON FAILURE.
#
# The second property is the load-bearing one. In spack mode there is no build
# tree, so there is no ctest to interpret a test's output -- the gate wrapper
# already walks an installed manifest and launches binaries directly, and the
# unit tier has to work the same way. A binary that is authoritative about its
# own verdict works in BOTH modes at once: ctest's default success criterion is
# exit code zero, so `add_test` below needs no PASS_REGULAR_EXPRESSION and no
# other special handling. See tests/unit_tests/Beatnik_TestAssert.hpp.
#
# Both registration styles can coexist; a gtest-harness `unit` test added via
# `Beatnik_add_tests(... LABEL unit ...)` in tests/CMakeLists.txt lands in the
# same tier and the same manifest.
#
# To add a test: drop `Beatnik_Test_<Name>.cpp` in this directory and add it to
# the list below. The target name is the file stem, which is the existing
# `Beatnik_Test_<Name>` convention (cf. Beatnik_Test_PythonCompare, which is
# likewise registered by hand rather than through the harness).
############################################################################

set(BEATNIK_UNIT_TEST_SOURCES
  # Icosphere generation, mesh geometry, adjacency consistency.
  Beatnik_Test_MeshGeometry.cpp
  # The seven surface differential operators, and updateSheetVector.
  Beatnik_Test_T2bOperators.cpp
  # Tangential relaxation -- the tangent-plane-projected neighbour-centroid
  # Laplacian. A RANK-COUNT-AWARE MEMBER OF THIS TIER: every scalar it
  # checks is a global reduction over owned entities, so the same literals hold
  # at any rank count and the batch wrapper's BEATNIK_UNIT_RANKS=4 run is what
  # checks the position halo exchange between sweeps.
  Beatnik_Test_TangentialRelaxation.cpp
  # The FMM Birkhoff-Rott velocity against the direct one on the
  # SAME state, with the far field asserted live through the adapter's P2P pair
  # fraction (a solve that is entirely P2P agrees with BRSolverDirect at every
  # order and reads as success). Three negative cases -- order, basis, blob.
  # ITS RANK SWEEP IS NOT HERE: the tier registers at one rank, so ranks 1-6 are
  # scripts/tuolumne/t4_fmm_vs_direct.flux. Writes no checkpoints, so it needs
  # no BEATNIK_TEST_SCRATCH.
  Beatnik_Test_FmmVsDirect.cpp
  # The master XDMF temporal collection CheckpointIO::write
  # maintains -- asserted on the emitted TEXT, which is what takes Paraview out
  # of the loop (risk R1). Writes to BEATNIK_TEST_SCRATCH, which must name a
  # parallel filesystem: the frames go through MPI-IO.
  Beatnik_Test_CheckpointSeries.cpp
  # The three SurfaceMesh edit adapters over Tessera -- collapseEdges,
  # flipEdges, compact: the V/E/F identities, V-E+F == 2, gid preservation
  # across compact(), and a link-condition-violating collapse rejected rather
  # than applied -- and the passes built on them: collapseShortEdges (T4d2) and
  # the two quality-flip entry points (T4d3). Every check is a global
  # reduction; ITS RANK SWEEP (1-6) IS
  # scripts/tuolumne/t4d1_mesh_edits.flux. Writes no files.
  Beatnik_Test_MeshEdits.cpp
  # Restart: CheckpointIO::read and RestartReader::load round-trip a level-2
  # state exactly (header scalars, V/E/F, every vertex's position and fields
  # by gid, halo depth 2); the checkpoint series continues across a restart
  # into its own directory and refuses one from an earlier frame; and a
  # missing path, a file with no /beatnik group and a state-model mismatch
  # each throw before readMesh. RANK-COUNT AWARE: run at 1 rank and at
  # BEATNIK_UNIT_RANKS=4. Writes to BEATNIK_TEST_SCRATCH, which must name a
  # parallel filesystem: the checkpoints go through MPI-IO.
  Beatnik_Test_Restart.cpp
  # The far-field adapter's persistent communication plan
  # (Beatnik_FarFieldCommPlan.hpp) against Cabana's distributor and migrate:
  # neighbour order, stable steering, reuse across grow/shrink/grow, an empty
  # rank, and two failure directions (an invalid destination makes every rank
  # throw; a size mismatch throws). Runs on Kokkos::Serial/HostSpace and on the
  # default space in one binary. ITS RANK SWEEP (1-6) IS
  # scripts/tuolumne/ff_adapter_comm_check.flux. Writes no files.
  Beatnik_Test_FarFieldCommPlan.cpp
  )

# The registered ctest entry runs at ONE rank; the rank sweep is the
# `regression` tier's job, not this one's, and the four-rank run of this tier is
# `BEATNIK_UNIT_RANKS=4 flux batch scripts/<system>/unit_tests.<scheduler>`.
#
# MULTI-RANK MEMBERS. The recorder is rank-local by design, so a multi-rank
# member calls `report()` on every rank -- the log then names WHICH rank failed
# -- and reduces the returned exit codes in `main` with
# `MPI_Allreduce(..., MPI_MAX, comm)`. That is the `regression` tier's pattern
# and it needs nothing from this file; see Beatnik_TestAssert.hpp for why the
# reduction stays at the call site. A member whose checks are whole-surface
# summary scalars (Beatnik_Test_T2bOperators) asserts `comm_size == 1` rather
# than silently passing after checking nothing.
set(_beatnik_unit_ranks 1)

foreach(_src ${BEATNIK_UNIT_TEST_SOURCES})
  get_filename_component(_target ${_src} NAME_WE)

  add_executable(${_target} ${_src})
  target_link_libraries(${_target} PRIVATE Beatnik MPI::MPI_CXX)
  target_include_directories(${_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  # Launched under mpiexec even at one rank, so the test exercises the same
  # MPI_Init path the real runs do rather than a special-cased serial one.
  add_test(NAME ${_target} COMMAND
    ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${_beatnik_unit_ranks}
    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${_target}> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(${_target} PROPERTIES
    LABELS unit
    PROCESSORS ${_beatnik_unit_ranks}
    ENVIRONMENT OMP_NUM_THREADS=1)

  # Record the target for the installed-binary path's manifest (see
  # tests/CMakeLists.txt). Single-sourced from the same loop that applied the
  # label, so the two cannot drift.
  set_property(GLOBAL APPEND PROPERTY BEATNIK_UNIT_TARGETS ${_target})

  # +testing installs the tier AS A TIER, so a later task's unit test inherits
  # this for free. share/Beatnik/tests is the harness convention and is what
  # the spack package prepends to PATH.
  if(Beatnik_INSTALL_TEST_EXECUTABLES)
    install(TARGETS ${_target}
            RUNTIME DESTINATION ${CMAKE_INSTALL_DATADIR}/Beatnik/tests)
  endif()
endforeach()
