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
 * @file refine_checkpoint.cpp
 * @brief Uniformly refine a Beatnik checkpoint: split every edge `k` times.
 *
 *     refine_checkpoint --input <checkpoint.h5> --output-dir <dir>
 *                       --splits <k> [--prefix <name>]
 *
 * Loads the checkpoint exactly as a `--restart-from` run does
 * (`RestartReader::load`), bisects every edge of the surface `k` times
 * (`SurfaceMesh::splitEdges` with an all-ones mask, once per pass), and writes
 * one checkpoint into `--output-dir` (`CheckpointIO::write`) that
 * `adaptive_mesh_bubble --restart-from` accepts. The reader re-partitions on
 * load, so the tool runs at any rank count, independent of the rank count that
 * wrote the input.
 *
 * WHAT A PASS DOES
 * ----------------
 * Every face has all three edges split, so it becomes four children and the
 * result is conforming. A new vertex sits at the midpoint of its edge, and its
 * vertex user fields (`potential`, the sheet vector, the material position
 * `u2`) are the linear average of the two endpoints, through Tessera's
 * `DefaultRefinePolicy`. Old vertices keep their positions and values bit for
 * bit. Positions and fields are therefore **linearly interpolated**: the
 * refined surface is the input's piecewise-flat surface, not a smooth
 * reconstruction of it, so its area and enclosed volume equal the input's to
 * round-off and its minimum edge length is exactly half the input's per pass.
 * Face user fields are inherited verbatim by each child; a restart re-bases
 * them through `AdaptiveMesh::resetReferenceState`. All lengths are in the
 * checkpoint's own units; the tool introduces no scale.
 *
 * THE COUNT CHECK, AND ITS GENUS-0 ASSUMPTION
 * -------------------------------------------
 * A pass adds one vertex per edge and maps each face to four, so
 * `V -> V + E` and `F -> 4F`. On a closed genus-0 triangulated surface
 * `E = 3V - 6`, so `V -> 4V - 6`. Every pass is checked against both relations
 * using the global counts, and a mismatch throws naming the pass and both
 * values. A surface of another genus fails the check by construction; the tool
 * is for the closed bubble surface, which is genus 0.
 *
 * THE HEADER
 * ----------
 * `time`, `step`, `initial_volume` and `initial_min_edge` are copied from the
 * loaded `RestartState`, never recomputed: the adaptive `dt` is measured
 * against the `t = 0` minimum edge and the volume projection against the
 * `t = 0` volume, and refinement changes neither. The state model is the
 * input's.
 *
 * REFUSALS
 * --------
 * Exits non-zero, with a message naming the problem and writing nothing, when
 * the input is missing or not a Beatnik checkpoint, when `--splits` is below
 * 1, when `--output-dir` already holds a `*.h5`, or when a pass breaks either
 * count relation. The populated-directory check runs before the checkpoint
 * reader is constructed: a read into a directory holding a checkpoint series
 * would reopen that series.
 *
 * MPI. Every rank makes every collective call — the load, each split, the
 * count reductions and the write — the same number of times. A refusal throws
 * on every rank together, and `main` agrees the exit status with an
 * `MPI_Allreduce`, as `adaptive_mesh_bubble` does.
 */

#include <Beatnik_Config.hpp>
#include <Beatnik_IOInterface.hpp>
#include <Beatnik_MeshInterface.hpp>
#include <Beatnik_Restart.hpp>
#include <Beatnik_SurfaceState.hpp>
#include <Beatnik_Types.hpp>

#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

/// The tool's command line.
struct Args
{
    std::string input;
    std::string output_dir;
    std::string prefix = "checkpoint";
    int splits = 0;
    bool splits_given = false;
    bool help = false;
};

void printUsage( std::ostream& os )
{
    os << "Usage: refine_checkpoint --input <checkpoint.h5> --output-dir <dir> "
          "--splits <k> [--prefix <name>]\n"
          "\n"
          "Split every edge of a Beatnik checkpoint's surface k times and write\n"
          "one checkpoint that adaptive_mesh_bubble --restart-from accepts.\n"
          "\n"
          "  --input <path>       checkpoint to refine (.h5)\n"
          "  --output-dir <dir>   directory for the refined checkpoint; must\n"
          "                       hold no *.h5 (created if absent)\n"
          "  --splits <k>         passes, k >= 1; each maps V -> 4V - 6, F -> 4F\n"
          "  --prefix <name>      checkpoint filename prefix (default "
          "checkpoint)\n"
          "  --help               print this message\n"
          "\n"
          "Last line on rank 0:\n"
          "  [refine_checkpoint] in=<path> out=<path> splits=<k> V=<V0>-><Vk> "
          "F=<F0>-><Fk> t=<t> step=<n> initial_min_edge=<h0>\n";
}

/// Parse a whole string as an int, or throw naming the option.
int parseInt( const std::string& option, const std::string& value )
{
    std::size_t used = 0;
    int out = 0;
    try
    {
        out = std::stoi( value, &used );
    }
    catch ( const std::exception& )
    {
        used = 0;
    }
    if ( used == 0 || used != value.size() )
        throw std::runtime_error( option + " takes an integer, got '" + value +
                                  "'" );
    return out;
}

Args parseCommandLine( int argc, char* argv[] )
{
    Args a;
    for ( int i = 1; i < argc; ++i )
    {
        const std::string opt = argv[i];
        if ( opt == "--help" || opt == "-h" )
        {
            a.help = true;
            continue;
        }
        if ( opt != "--input" && opt != "--output-dir" && opt != "--splits" &&
             opt != "--prefix" )
            throw std::runtime_error( "unknown option '" + opt +
                                      "' (see --help)" );
        if ( i + 1 >= argc )
            throw std::runtime_error( opt + " needs a value" );
        const std::string value = argv[++i];
        if ( opt == "--input" )
            a.input = value;
        else if ( opt == "--output-dir" )
            a.output_dir = value;
        else if ( opt == "--prefix" )
            a.prefix = value;
        else
        {
            a.splits = parseInt( opt, value );
            a.splits_given = true;
        }
    }
    if ( a.help )
        return a;
    if ( a.input.empty() )
        throw std::runtime_error( "--input is required" );
    if ( a.output_dir.empty() )
        throw std::runtime_error( "--output-dir is required" );
    if ( a.prefix.empty() )
        throw std::runtime_error( "--prefix must not be empty" );
    if ( !a.splits_given )
        throw std::runtime_error( "--splits is required" );
    if ( a.splits < 1 )
        throw std::runtime_error( "--splits must be at least 1, got " +
                                  std::to_string( a.splits ) );
    return a;
}

/**
 * @brief Throw, on every rank, if `dir` already holds a `*.h5`.
 *
 * Rank 0 scans the directory and broadcasts the first `*.h5` it finds, so
 * every rank throws together. A directory that does not exist is empty.
 *
 * @note MPI. Collective on `comm`.
 */
void refusePopulatedDirectory( MPI_Comm comm, const std::string& dir )
{
    int rank = 0;
    MPI_Comm_rank( comm, &rank );

    std::string found;
    if ( rank == 0 )
    {
        if ( DIR* d = ::opendir( dir.c_str() ) )
        {
            while ( const dirent* e = ::readdir( d ) )
            {
                const std::string name = e->d_name;
                if ( name.size() > 3 &&
                     name.compare( name.size() - 3, 3, ".h5" ) == 0 )
                {
                    found = name;
                    break;
                }
            }
            ::closedir( d );
        }
    }

    int length = static_cast<int>( found.size() );
    MPI_Bcast( &length, 1, MPI_INT, 0, comm );
    if ( length == 0 )
        return;
    found.resize( static_cast<std::size_t>( length ) );
    MPI_Bcast( &found[0], length, MPI_CHAR, 0, comm );
    throw std::runtime_error( "--output-dir '" + dir + "' already holds '" +
                              found +
                              "'; refusing to write into a populated directory "
                              "(use an empty or new directory)" );
}

/// Format a double so it reads back to the same value.
std::string exact( double v )
{
    char buffer[40];
    std::snprintf( buffer, sizeof( buffer ), "%.17g", v );
    return buffer;
}

} // namespace

//---------------------------------------------------------------------------//
int main( int argc, char* argv[] )
{
    // MPI first: Kokkos may consult the rank when selecting a GPU.
    MPI_Init( &argc, &argv );

    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );

    int status = EXIT_SUCCESS;

    // Every Kokkos::View lives inside this scope, so it is destroyed before
    // Kokkos::finalize().
    Kokkos::initialize( argc, argv );
    {
        try
        {
            const Args args = parseCommandLine( argc, argv );
            if ( args.help )
            {
                if ( rank == 0 )
                    printUsage( std::cout );
            }
            else
            {
                using ExecutionSpace = Kokkos::DefaultExecutionSpace;
                using MemorySpace = ExecutionSpace::memory_space;
                using mesh_type =
                    Beatnik::SurfaceMesh<ExecutionSpace, MemorySpace>;
                using state_type =
                    Beatnik::SurfaceState<ExecutionSpace, MemorySpace>;
                using io_type =
                    Beatnik::CheckpointIO<ExecutionSpace, MemorySpace>;
                using reader_type =
                    Beatnik::RestartReader<ExecutionSpace, MemorySpace>;

                const MPI_Comm comm = MPI_COMM_WORLD;

                // Before the reader exists: `read` would reopen a series it
                // found in the output directory, and a refusal writes nothing.
                refusePopulatedDirectory( comm, args.output_dir );

                io_type io( comm, args.output_dir, args.prefix );

                // `load` throws on a state-model mismatch, so the state takes
                // the input's model.
                state_type state( io.readHeader( args.input ).state_model );
                mesh_type mesh( comm );

                const double t_load = MPI_Wtime();
                const Beatnik::RestartState loaded =
                    reader_type::load( io, args.input, mesh, state );

                const Beatnik::GlobalIndex v0 = mesh.globalVertexCount();
                const Beatnik::GlobalIndex f0 = mesh.globalFaceCount();
                if ( rank == 0 )
                    std::cout << "[refine_checkpoint] loaded " << args.input
                              << ": V=" << v0 << " F=" << f0
                              << " t=" << exact( loaded.time )
                              << " step=" << loaded.step << " state_model="
                              << Beatnik::toString( state.model() )
                              << " load_s=" << ( MPI_Wtime() - t_load )
                              << std::endl;

                Beatnik::GlobalIndex v = v0;
                Beatnik::GlobalIndex f = f0;
                for ( int pass = 1; pass <= args.splits; ++pass )
                {
                    const double t_pass = MPI_Wtime();

                    // Ghost fields current before the midpoints average them.
                    mesh.haloExchange();

                    // Rebuilt every pass: each split renumbers the edges.
                    const std::vector<char> mask(
                        static_cast<std::size_t>( mesh.ownedEdgeCount() ), 1 );
                    mesh.splitEdges( mask );
                    mesh.haloExchange();

                    const Beatnik::GlobalIndex v_new =
                        mesh.globalVertexCount();
                    const Beatnik::GlobalIndex f_new = mesh.globalFaceCount();
                    const Beatnik::GlobalIndex v_want = 4 * v - 6;
                    const Beatnik::GlobalIndex f_want = 4 * f;
                    if ( v_new != v_want || f_new != f_want )
                    {
                        std::ostringstream msg;
                        msg << "pass " << pass << " of " << args.splits
                            << " broke the genus-0 split relations: V " << v
                            << " -> " << v_new << " (want 4V-6 = " << v_want
                            << "), F " << f << " -> " << f_new
                            << " (want 4F = " << f_want << ")";
                        throw std::runtime_error( msg.str() );
                    }
                    v = v_new;
                    f = f_new;
                    if ( rank == 0 )
                        std::cout << "[refine_checkpoint] pass " << pass << "/"
                                  << args.splits << ": V=" << v << " F=" << f
                                  << " pass_s=" << ( MPI_Wtime() - t_pass )
                                  << std::endl;
                }

                // Filled as Solver::writeCheckpoint fills it, from the loaded
                // values: refinement changes none of them.
                Beatnik::CheckpointHeader header;
                header.state_model = state.model();
                header.time = loaded.time;
                header.step = loaded.step;
                header.initial_volume = loaded.initial_volume;
                header.initial_min_edge = loaded.initial_min_edge;
                header.has_material_position = true;

                const double t_write = MPI_Wtime();
                const std::string out = io.write( header, mesh );
                const double write_s = MPI_Wtime() - t_write;

                if ( rank == 0 )
                {
                    std::cout << "[refine_checkpoint] wrote " << out
                              << " write_s=" << write_s << std::endl;
                    std::cout << "[refine_checkpoint] in=" << args.input
                              << " out=" << out << " splits=" << args.splits
                              << " V=" << v0 << "->" << v << " F=" << f0
                              << "->" << f << " t=" << exact( loaded.time )
                              << " step=" << loaded.step
                              << " initial_min_edge="
                              << exact( loaded.initial_min_edge ) << std::endl;
                }
            }
        }
        catch ( const std::exception& e )
        {
            if ( rank == 0 )
                std::cerr << "refine_checkpoint: error: " << e.what()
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
