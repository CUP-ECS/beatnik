/****************************************************************************
 * Copyright (c) 2025 by the Beatnik authors                                *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the Beatnik library. Beatnik is distributed under a *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/
/**
 * @file profile_bubble.cpp
 * @brief Per-step FMM phase profile of a restarted rising bubble.
 *
 * Takes `adaptive_mesh_bubble`'s exact command line (`parseCommandLine`,
 * `reconcileDerivedParams`), runs `Solver::setup()` from `--restart-from`,
 * then calls `Solver::advanceOneStep()` `--steps` times and prints one block
 * of timer and diagnostic records per step on rank 0. It never calls
 * `Solver::finalize()`, so it writes no checkpoint. The solver does all the
 * physics; this file only snapshots, steps, differences and prints.
 *
 * REFUSALS, before setup, each exiting non-zero with `profile_bubble: error:`
 * and the option to change:
 *   --br-approximation other than fmm (or a Python name mapped onto it);
 *   no --restart-from;
 *   a non-empty --checkpoint-dir (a write would land inside a step wall);
 *   --dynamic-remesh on, or --refine-every not 0 (the records assume fixed
 *   connectivity).
 * After every step it fails if the step was non-finite (`advanceOneStep`
 * returned false), if the global vertex or face count changed, or if a
 * Beatnik timer key and a Canopy timer key have the same name. Every one of
 * those conditions is globally identical, so every rank throws together.
 *
 * WHAT A STEP MEASURES. Per step `k` (1-based within the run): snapshot
 * Beatnik's and Canopy's `timer_totals()` and the driving `BRSolverFMM`'s
 * cumulative `FarFieldDiagnostics` counters; `Kokkos::fence()`,
 * `MPI_Barrier`, start the wall clock, `advanceOneStep()`, `Kokkos::fence()`,
 * stop it; difference. The key set is the union over ranks of both
 * registries' keys, a key a rank lacks reading as 0, plus `drv_step_wall`.
 *
 * UNITS. Every timer value is the **per-step total, in seconds**: the sum
 * over the step's `evals` BR evaluations (3 under TVD-RK3), not a
 * per-evaluation figure. `drv_step_wall` is the step's wall on that rank.
 *
 * RECORDS (rank 0, stdout, one complete line each). `<ctx>` is
 * `np=<ranks> N=<global V> state=<first|steady> sample=<k> step=<solver step>`,
 * `state` is `first` for `k = 1` and `steady` otherwise, and `step` is the
 * solver step the sample takes (`Solver::step()` after it).
 *
 *   ### BEATNIK_PROFILE config np=<n> N=<V> F=<F> basis=cartesian_taylor
 *       order=<p> theta=<t> ncrit=<n> quantize_root=<0|1>
 *       m2l_op_count_cap=<C> maintain_policy=<exact|admissible>
 *       complete_octants=<0|1> empty_leaf_pairs=<all|near_occupied>
 *       steps=<n> restart=<path> t0=<t> step0=<n>
 *       exec_space=<name> canopy_profiling_level=<L>
 *       beatnik_profiling_level=<L>
 *   ### BEATNIK_PROFILE begin <ctx>
 *   PROFILE_RANKS <ctx> key=<k> v=<rank0>,<rank1>,...
 *   PROFILE_TIMER <ctx> key=<k> min_s=<> max_s=<> mean_s=<>
 *   ### BEATNIK_PROFILE end <ctx> evals=<e> maint_setup=<> maint_migrate=<>
 *       maint_rebalance=<> maint_rebuild=<> keys_built_max=<>
 *       op_cache_size_max=<> op_cap_min=<> demanded_max=<>
 *       demand_saturated=<0|1> width_changes_max=<> overflow_clears_max=<>
 *       fb_range_guard=<> fb_count_cap=<> fb_dropped=<> m2l_pairs=<>
 *       m2l_fallback=<> p2p_frac=<> occupied_depths_max=<> v_owned_min=<>
 *       v_owned_max=<> step_wall_max_s=<>
 *   ### BEATNIK_PROFILE done np=<n> N=<V> steps=<n>
 *
 * (`config` and `end` are each one line; they are wrapped here only.)
 * `evals`, `maint_*`, `keys_built_max`, `width_changes_max` and
 * `overflow_clears_max` are deltas over the step; `.._max` and `.._min` are
 * reductions over ranks. `op_cache_size_max`, `op_cap_min`, `demanded_max`,
 * `demand_saturated` and `occupied_depths_max` describe the step's last
 * evaluation. `fb_*`, `m2l_*` and `p2p_frac` are the global values of the
 * step's last evaluation. A field not compiled in prints `-1`. `v_owned_*` is
 * `SurfaceMesh::ownedVertexCount()`. `PROFILE_RANKS` and `PROFILE_TIMER` also
 * carry `drv_step_wall`. The solver's own progress line, when due, falls
 * between `begin` and the first `PROFILE_RANKS` of its step.
 *
 * Canopy's own tables and diagnostic lines are switched off with
 * `Canopy::Profiling::set_reporting(false)` on every rank before setup. A
 * binary without `CANOPY_ENABLE_PROFILING` has no Canopy keys, prints
 * `canopy_profiling_level=0`, and runs; one without Beatnik profiling level 2
 * has no `ff_*` keys.
 */

#include <Beatnik_BRSolverFMM.hpp>
#include <Beatnik_Params.hpp>
#include <Beatnik_Solver.hpp>
#include <Beatnik_Types.hpp>
#include <Profiling.hpp>

#ifdef BEATNIK_ENABLE_CANOPY
#include <Canopy_Profiling.hpp>
#endif

#include "InputFile.hpp"

#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{

#if defined( BEATNIK_ENABLE_CANOPY ) && defined( CANOPY_ENABLE_PROFILING )
constexpr int kCanopyLevel = CANOPY_PROFILING_LEVEL;
#else
constexpr int kCanopyLevel = 0;
#endif

using Snapshot = std::unordered_map<std::string, double>;

Snapshot beatnikTotals()
{
#if defined( BEATNIK_ENABLE_PROFILING )
    return Snapshot( Beatnik::Profiling::timer_totals().begin(),
                     Beatnik::Profiling::timer_totals().end() );
#else
    return Snapshot();
#endif
}

Snapshot canopyTotals()
{
#if defined( BEATNIK_ENABLE_CANOPY ) && defined( CANOPY_ENABLE_PROFILING )
    return Snapshot( Canopy::Profiling::timer_totals().begin(),
                     Canopy::Profiling::timer_totals().end() );
#else
    return Snapshot();
#endif
}

/// `after[k] - before[k]`, a missing key reading as 0.
double delta( const Snapshot& after, const Snapshot& before,
              const std::string& k )
{
    auto a = after.find( k );
    auto b = before.find( k );
    return ( a == after.end() ? 0.0 : a->second ) -
           ( b == before.end() ? 0.0 : b->second );
}

/// The keys of `beatnik` and of `canopy`, each unioned over the ranks of
/// `comm` and sorted. Collective: every rank makes the same two calls.
void unionKeys( MPI_Comm comm, const Snapshot& beatnik, const Snapshot& canopy,
                std::set<std::string>& beatnik_keys,
                std::set<std::string>& canopy_keys )
{
    // One tagged list per rank, so a single gather serves both registries.
    std::string mine;
    for ( const auto& kv : beatnik )
        mine += "B" + kv.first + '\n';
    for ( const auto& kv : canopy )
        mine += "C" + kv.first + '\n';

    int nprocs = 1;
    MPI_Comm_size( comm, &nprocs );
    int len = static_cast<int>( mine.size() );
    std::vector<int> lens( nprocs ), displs( nprocs, 0 );
    MPI_Allgather( &len, 1, MPI_INT, lens.data(), 1, MPI_INT, comm );
    for ( int r = 1; r < nprocs; ++r )
        displs[r] = displs[r - 1] + lens[r - 1];
    std::string all( displs[nprocs - 1] + lens[nprocs - 1], '\0' );
    MPI_Allgatherv( mine.data(), len, MPI_CHAR, &all[0], lens.data(),
                    displs.data(), MPI_CHAR, comm );

    beatnik_keys.clear();
    canopy_keys.clear();
    std::size_t pos = 0;
    std::size_t nl = 0;
    while ( ( nl = all.find( '\n', pos ) ) != std::string::npos )
    {
        const std::string key = all.substr( pos + 1, nl - pos - 1 );
        if ( all[pos] == 'B' )
            beatnik_keys.insert( key );
        else
            canopy_keys.insert( key );
        pos = nl + 1;
    }
}

/// Reduce `local` to min, max and mean over `comm`, on rank 0.
void reduce3( MPI_Comm comm, const std::vector<double>& local,
              std::vector<double>& mn, std::vector<double>& mx,
              std::vector<double>& mean )
{
    int nprocs = 1;
    MPI_Comm_size( comm, &nprocs );
    const int n = static_cast<int>( local.size() );
    mn.assign( n, 0.0 );
    mx.assign( n, 0.0 );
    mean.assign( n, 0.0 );
    MPI_Reduce( local.data(), mn.data(), n, MPI_DOUBLE, MPI_MIN, 0, comm );
    MPI_Reduce( local.data(), mx.data(), n, MPI_DOUBLE, MPI_MAX, 0, comm );
    MPI_Reduce( local.data(), mean.data(), n, MPI_DOUBLE, MPI_SUM, 0, comm );
    for ( auto& v : mean )
        v /= nprocs;
}

/// The lines `--help` prints before the shared option list.
void printUsage( std::ostream& os )
{
    os <<
"Usage: profile_bubble [OPTIONS]\n"
"       profile_bubble --help\n"
"\n"
"Per-step FMM phase profile of a restarted run. Takes adaptive_mesh_bubble's\n"
"command line, restarts from --restart-from, calls Solver::advanceOneStep()\n"
"--steps times and prints timer and diagnostic records on rank 0. Writes no\n"
"checkpoint.\n"
"\n"
"Refused, exiting non-zero with `profile_bubble: error:`:\n"
"  --br-approximation other than fmm (treecode/local/clustered map to fmm);\n"
"  no --restart-from;\n"
"  a non-empty --checkpoint-dir;\n"
"  --dynamic-remesh, or --refine-every other than 0.\n"
"It also fails after a step that is non-finite, that changes the global\n"
"vertex or face count, or whose Beatnik and Canopy timer keys share a name.\n"
"\n"
"Records (timers are per-step totals in seconds over the step's `evals` BR\n"
"evaluations; <ctx> is np=<n> N=<V> state=<first|steady> sample=<k>\n"
"step=<solver step>):\n"
"  ### BEATNIK_PROFILE config np= N= F= basis= order= theta= ncrit=\n"
"      quantize_root= m2l_op_count_cap= maintain_policy= complete_octants=\n"
"      empty_leaf_pairs= steps= restart= t0= step0= exec_space=\n"
"      canopy_profiling_level= beatnik_profiling_level=\n"
"  ### BEATNIK_PROFILE begin <ctx>\n"
"  PROFILE_RANKS <ctx> key=<k> v=<rank0>,<rank1>,...\n"
"  PROFILE_TIMER <ctx> key=<k> min_s= max_s= mean_s=\n"
"  ### BEATNIK_PROFILE end <ctx> evals= maint_setup= maint_migrate=\n"
"      maint_rebalance= maint_rebuild= keys_built_max= op_cache_size_max=\n"
"      op_cap_min= demanded_max= demand_saturated= width_changes_max=\n"
"      overflow_clears_max= fb_range_guard= fb_count_cap= fb_dropped=\n"
"      m2l_pairs= m2l_fallback= p2p_frac= occupied_depths_max=\n"
"      v_owned_min= v_owned_max= step_wall_max_s=\n"
"  ### BEATNIK_PROFILE done np= N= steps=\n"
"(config and end are one line each.)\n"
"\n"
"The options are adaptive_mesh_bubble's:\n"
"\n";
}

/// Reject, before setup, every configuration the records cannot describe.
/// Each condition depends only on the command line, so every rank throws
/// together.
void requireProfilable( const Beatnik::SolverParams& p )
{
    if ( p.zmodel.br_approximation != Beatnik::BRApproximation::Fmm )
        throw std::invalid_argument(
            std::string( "--br-approximation must be fmm (got " ) +
            Beatnik::toString( p.zmodel.br_approximation ) +
            "): profile_bubble profiles the FMM path" );
    if ( !p.checkpoint.restarting() )
        throw std::invalid_argument(
            "--restart-from is required: profile_bubble profiles a restart" );
    if ( p.checkpoint.writing() )
        throw std::invalid_argument(
            "--checkpoint-dir must be empty (got '" + p.checkpoint.directory +
            "'): a checkpoint write would land inside a step wall" );
    if ( p.dynamic_remesh )
        throw std::invalid_argument(
            "--dynamic-remesh is refused; pass --no-dynamic-remesh: the step "
            "records assume fixed connectivity" );
    if ( p.amr.refine_every != 0 )
        throw std::invalid_argument(
            "--refine-every must be 0 (got " +
            std::to_string( p.amr.refine_every ) +
            "): the step records assume fixed connectivity" );
}

const char* basisName( Beatnik::FarFieldBasis b )
{
    return b == Beatnik::FarFieldBasis::CartesianTaylor ? "cartesian_taylor"
                                                        : "solid_harmonic";
}

/// Set up from the restart and run the profiled steps. Collective.
void runProfile( const Beatnik::Example::ClArgs& cl, int rank, int comm_size )
{
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using MemorySpace = ExecutionSpace::memory_space;
    using solver_type = Beatnik::Solver<ExecutionSpace, MemorySpace>;
    using fmm_type = Beatnik::BRSolverFMM<ExecutionSpace, MemorySpace>;
    constexpr int NM = Beatnik::FarFieldDiagnostics::num_maintenance;

    MPI_Comm comm = MPI_COMM_WORLD;

    solver_type solver( comm, cl.solver );
    solver.setup();

    const auto& mesh = solver.mesh();
    const long long n_vertices =
        static_cast<long long>( mesh.globalVertexCount() );
    const long long n_faces = static_cast<long long>( mesh.globalFaceCount() );

    const auto* driving = dynamic_cast<const fmm_type*>( &solver.brSolver() );
    if ( !driving )
        throw std::logic_error(
            "the driving BR solver is not BRSolverFMM under "
            "--br-approximation fmm" );
    const auto& diag = driving->farField().diagnostics();

    const auto& fp = solver.params().fmm;
    const int steps = solver.params().time.steps;
    if ( rank == 0 )
    {
        std::printf(
            "### BEATNIK_PROFILE config np=%d N=%lld F=%lld basis=%s order=%d "
            "theta=%.17g ncrit=%d quantize_root=%d m2l_op_count_cap=%d "
            "maintain_policy=%s complete_octants=%d empty_leaf_pairs=%s "
            "steps=%d restart=%s t0=%.17g step0=%lld exec_space=%s "
            "canopy_profiling_level=%d beatnik_profiling_level=%d\n",
            comm_size, n_vertices, n_faces, basisName( fp.basis ), fp.order,
            static_cast<double>( fp.mac_theta ), fp.ncrit,
            fp.quantize_root_half_width ? 1 : 0, fp.m2l_op_count_cap,
            fp.maintain_policy ==
                    Beatnik::FmmMaintainPolicy::AdmissibleTopology
                ? "admissible"
                : "exact",
            fp.complete_octants ? 1 : 0,
            fp.empty_leaf_pairs ==
                    Beatnik::FmmEmptyLeafPairs::NearOccupied
                ? "near_occupied"
                : "all",
            steps,
            solver.params().checkpoint.restart_from.c_str(),
            static_cast<double>( solver.time() ), solver.step(),
            ExecutionSpace::name(), kCanopyLevel, BEATNIK_PROFILING_LEVEL );
        std::fflush( stdout );
    }

    std::set<std::string> beatnik_keys;
    std::set<std::string> canopy_keys;

    for ( int k = 1; k <= steps; ++k )
    {
        // ---- snapshot ----
        const long long ev0 = diag.evaluations;
        long long m0[NM];
        for ( int a = 0; a < NM; ++a )
            m0[a] = diag.maintenance_counts[a];
        const long long kb0 = diag.local_m2l_op_keys_built;
        const long long wc0 = diag.root_width_changes;
        const long long oc0 = diag.op_cache_overflow_clears;
        const Snapshot b0 = beatnikTotals();
        const Snapshot c0 = canopyTotals();

        char ctx[256];
        std::snprintf( ctx, sizeof( ctx ),
                       "np=%d N=%lld state=%s sample=%d step=%lld", comm_size,
                       n_vertices, k == 1 ? "first" : "steady", k,
                       solver.step() + 1 );
        if ( rank == 0 )
        {
            std::printf( "### BEATNIK_PROFILE begin %s\n", ctx );
            std::fflush( stdout );
        }

        // ---- step ----
        Kokkos::fence();
        MPI_Barrier( comm );
        const double t0 = MPI_Wtime();
        const bool ok = solver.advanceOneStep();
        Kokkos::fence();
        const double wall = MPI_Wtime() - t0;

        // ---- checks; each verdict is global ----
        if ( !ok )
            throw std::runtime_error(
                "step " + std::to_string( k ) + " of " +
                std::to_string( steps ) + " (solver step " +
                std::to_string( solver.step() ) +
                ") produced a non-finite state" );
        const long long nv = static_cast<long long>( mesh.globalVertexCount() );
        const long long nf = static_cast<long long>( mesh.globalFaceCount() );
        if ( nv != n_vertices || nf != n_faces )
            throw std::runtime_error(
                "global entity counts changed at step " + std::to_string( k ) +
                ": V " + std::to_string( n_vertices ) + " -> " +
                std::to_string( nv ) + ", F " + std::to_string( n_faces ) +
                " -> " + std::to_string( nf ) );

        // ---- difference ----
        const Snapshot b1 = beatnikTotals();
        const Snapshot c1 = canopyTotals();
        unionKeys( comm, b1, c1, beatnik_keys, canopy_keys );
        for ( const auto& key : beatnik_keys )
            if ( canopy_keys.count( key ) )
                throw std::runtime_error( "timer key '" + key +
                                          "' is both a Beatnik and a Canopy "
                                          "key; the records would merge them" );

        std::vector<std::string> keys;
        std::vector<double> local;
        std::set<std::string> merged( beatnik_keys );
        merged.insert( canopy_keys.begin(), canopy_keys.end() );
        for ( const auto& key : merged )
        {
            keys.push_back( key );
            local.push_back( beatnik_keys.count( key )
                                 ? delta( b1, b0, key )
                                 : delta( c1, c0, key ) );
        }
        keys.push_back( "drv_step_wall" );
        local.push_back( wall );
        const int nk = static_cast<int>( keys.size() );

        // ---- PROFILE_RANKS ----
        std::vector<double> per_rank( rank == 0 ? nk * comm_size : 0 );
        MPI_Gather( local.data(), nk, MPI_DOUBLE, per_rank.data(), nk,
                    MPI_DOUBLE, 0, comm );
        if ( rank == 0 )
        {
            for ( int i = 0; i < nk; ++i )
            {
                std::printf( "PROFILE_RANKS %s key=%s v=", ctx,
                             keys[i].c_str() );
                for ( int r = 0; r < comm_size; ++r )
                    std::printf( r ? ",%.6e" : "%.6e", per_rank[r * nk + i] );
                std::putchar( '\n' );
            }
        }

        // ---- PROFILE_TIMER and the end line, from one reduction ----
        std::vector<double> diag_local = {
            static_cast<double>( diag.evaluations - ev0 ),
            static_cast<double>( diag.maintenance_counts[0] - m0[0] ),
            static_cast<double>( diag.maintenance_counts[1] - m0[1] ),
            static_cast<double>( diag.maintenance_counts[2] - m0[2] ),
            static_cast<double>( diag.maintenance_counts[3] - m0[3] ),
            static_cast<double>( diag.local_m2l_op_keys_built - kb0 ),
            static_cast<double>( diag.local_m2l_op_cache_size ),
            static_cast<double>( diag.local_m2l_op_cap ),
            static_cast<double>( diag.local_m2l_demanded_op_count ),
            diag.local_m2l_demand_saturated ? 1.0 : 0.0,
            static_cast<double>( diag.root_width_changes - wc0 ),
            static_cast<double>( diag.op_cache_overflow_clears - oc0 ),
            static_cast<double>( diag.local_m2l_occupied_depths ),
            static_cast<double>( mesh.ownedVertexCount() ) };
        local.insert( local.end(), diag_local.begin(), diag_local.end() );

        std::vector<double> mn, mx, mean;
        reduce3( comm, local, mn, mx, mean );
        if ( rank == 0 )
        {
            for ( int i = 0; i < nk; ++i )
                std::printf( "PROFILE_TIMER %s key=%s min_s=%.9e max_s=%.9e "
                             "mean_s=%.9e\n",
                             ctx, keys[i].c_str(), mn[i], mx[i], mean[i] );
            const std::size_t d = static_cast<std::size_t>( nk );
            std::printf(
                "### BEATNIK_PROFILE end %s evals=%.0f maint_setup=%.0f "
                "maint_migrate=%.0f maint_rebalance=%.0f maint_rebuild=%.0f "
                "keys_built_max=%.0f op_cache_size_max=%.0f op_cap_min=%.0f "
                "demanded_max=%.0f demand_saturated=%.0f "
                "width_changes_max=%.0f overflow_clears_max=%.0f "
                "fb_range_guard=%lld fb_count_cap=%lld fb_dropped=%lld "
                "m2l_pairs=%lld m2l_fallback=%lld p2p_frac=%.9e "
                "occupied_depths_max=%.0f v_owned_min=%.0f v_owned_max=%.0f "
                "step_wall_max_s=%.9e\n",
                ctx, mx[d], mx[d + 1], mx[d + 2], mx[d + 3], mx[d + 4],
                mx[d + 5], mx[d + 6], mn[d + 7], mx[d + 8], mx[d + 9],
                mx[d + 10], mx[d + 11],
                diag.global_m2l_fallback_pairs_range_guard,
                diag.global_m2l_fallback_pairs_count_cap,
                diag.global_m2l_fallback_pairs_depth_dropped,
                diag.global_m2l_pair_count, diag.global_m2l_fallback_pair_count,
                diag.p2p_pair_fraction, mx[d + 12], mn[d + 13], mx[d + 13],
                mx[d - 1] );
            std::fflush( stdout );
        }
    }

    if ( rank == 0 )
    {
        std::printf( "### BEATNIK_PROFILE done np=%d N=%lld steps=%d\n",
                     comm_size, n_vertices, steps );
        std::fflush( stdout );
    }
}

} // namespace

//---------------------------------------------------------------------------//
int main( int argc, char* argv[] )
{
    // MPI first: Kokkos may consult the rank when selecting a GPU.
    MPI_Init( &argc, &argv );

    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &comm_size );

    int status = EXIT_SUCCESS;

    // Every Kokkos::View is created inside this scope, so each is destroyed
    // before Kokkos::finalize().
    Kokkos::initialize( argc, argv );
    {
        try
        {
            Beatnik::Example::ClArgs cl;
            Beatnik::Example::applyTightRemeshDefaults(
                cl.solver.remesh_tight );
            Beatnik::Example::parseCommandLine( argc, argv, cl );
            // The `end` record reports `p2p_frac`, so the near-field pair
            // count is requested; no CLI option sets it.
            cl.solver.fmm.p2p_pair_count =
                Beatnik::FarFieldPairCount::EveryEvaluation;

            if ( cl.help )
            {
                if ( rank == 0 )
                {
                    printUsage( std::cout );
                    Beatnik::Example::printSchema( std::cout );
                }
            }
            else
            {
                Beatnik::Example::reconcileDerivedParams( cl );
                requireProfilable( cl.solver );
                if ( rank == 0 )
                    Beatnik::Example::warnIgnored( cl, std::cerr );

#ifdef BEATNIK_ENABLE_CANOPY
                // On every rank, before setup: Canopy's print functions are
                // collectives, so the switch must match across ranks.
                Canopy::Profiling::set_reporting( false );
#endif

                runProfile( cl, rank, comm_size );
            }
        }
        catch ( const std::exception& e )
        {
            if ( rank == 0 )
                std::cerr << "profile_bubble: error: " << e.what()
                          << std::endl;
            status = EXIT_FAILURE;
        }
    }
    Kokkos::finalize();

    // Agree on the exit status so a failure on one rank is a failure of the
    // job.
    int global_status = status;
    MPI_Allreduce( &status, &global_status, 1, MPI_INT, MPI_MAX,
                   MPI_COMM_WORLD );

    MPI_Finalize();
    return global_status;
}
