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
 * @file Beatnik_Test_FarFieldCommPlan.cpp
 * @brief `unit`-tier test of `Beatnik::FarFieldCommPlan`, the far-field
 *        adapter's persistent element-to-rank communication plan.
 *
 * THIS IS ff-adapter-comm T2's AND T3's TEST (`tasks/ff-adapter-comm.md`).
 * Its rank sweep (1-6) is `scripts/tuolumne/ff_adapter_comm_check.flux`; the
 * tier registers it at one rank like every other member.
 *
 * Every case runs for `<Kokkos::Serial, Kokkos::HostSpace>` (when Serial is
 * enabled) and for `<Kokkos::DefaultExecutionSpace, its memory space>`, at
 * any rank count. Each element carries `(source rank, source index,
 * payload)`, and every rank can regenerate every other rank's elements and
 * destinations from a seed, so the expected imports of a rank are known
 * exactly without communication.
 *
 * WHAT IT ASSERTS
 * ---------------
 * 1. **Against Cabana.** Seeded pseudo-random destinations, `-1` and self
 *    included. The plan and a `Cabana::Distributor` + `Cabana::migrate` built
 *    from the same View agree on the neighbour set and every per-neighbour
 *    export and import count; each of Cabana's import blocks holds, as a set,
 *    the expected elements; the plan's neighbours are self first, then
 *    ascending rank, and each of its import blocks holds exactly the expected
 *    elements in ascending source index, payload intact.
 * 2. **Reuse.** One plan object is built and migrated three times with
 *    element counts that grow, shrink and grow past the first (so its buffers
 *    are reallocated), each result checked as in 1; one build migrated twice
 *    gives identical results.
 * 3. **Empty rank.** Rank 0 holds no elements and the others export to it.
 * 4. **Invalid destination** (failure direction). The last rank names
 *    `comm_size`; every rank must catch `std::invalid_argument` from
 *    `build()`, naming that rank, and a `migrate()` after it must throw
 *    `std::logic_error`. The same plan then builds and migrates a valid
 *    layout. A hang is caught by the sweep script's per-launch timeout.
 * 5. **Size mismatch** (failure direction). `migrate()` with a source one
 *    element longer than the build throws `std::logic_error` on every rank,
 *    as does `migrate()` on a plan never built.
 * 6. **Transposed build.** Elements go forward with `build()` and back to
 *    their source ranks with a reverse plan, and the test records the route
 *    as `FarFieldSolver::recordForwardRoute` does: for each returned tuple,
 *    the rank of the reverse plan's neighbour block it came back in. The
 *    route must equal the original destinations; `buildTransposed( reverse,
 *    route )` must return `true` with the same neighbour order and
 *    per-neighbour counts as `build( route )`, and migrate the same elements
 *    to the same positions.
 * 7. **Transposed build, mismatch** (failure direction). One destination of
 *    the recorded route is moved on the last rank, and only that rank calls
 *    `buildTransposed`: it must return `false` without throwing, and a
 *    `migrate()` after it must throw `std::logic_error`; so must a route
 *    holding `comm_size`. A collective inside `buildTransposed` would hang
 *    the launch, which the sweep script's per-launch timeout fails.
 */

#include "Beatnik_TestAssert.hpp"

#include <Beatnik_FarFieldCommPlan.hpp>

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using member_types = Cabana::MemberTypes<int, int, double>;

/// How a case lays elements out over the ranks.
struct Layout
{
    std::uint64_t seed;
    /// Element count per rank is `scale` times a seeded base of 20-59.
    int scale_num = 1;
    int scale_den = 1;
    /// Rank 0 holds no elements, and half of every other rank's elements go
    /// to rank 0.
    bool empty_rank0 = false;
};

std::uint64_t mix( std::uint64_t x )
{
    x += 0x9e3779b97f4a7c15ULL;
    x = ( x ^ ( x >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
    x = ( x ^ ( x >> 27 ) ) * 0x94d049bb133111ebULL;
    return x ^ ( x >> 31 );
}

int elementCount( const Layout& l, int rank )
{
    if ( l.empty_rank0 && rank == 0 )
        return 0;
    const int base =
        20 + static_cast<int>( mix( l.seed * 1000003ULL + rank ) % 40 );
    return base * l.scale_num / l.scale_den;
}

/// Destination of element `i` of `rank`, in `[-1, size)`.
int destination( const Layout& l, int rank, int i, int size )
{
    const std::uint64_t h =
        mix( l.seed * 7919ULL + static_cast<std::uint64_t>( rank ) * 104729ULL +
             static_cast<std::uint64_t>( i ) );
    if ( l.empty_rank0 && ( h >> 40 ) % 2 == 0 )
        return 0;
    return static_cast<int>( h % static_cast<std::uint64_t>( size + 1 ) ) - 1;
}

double payload( const Layout& l, int rank, int i )
{
    return static_cast<double>( l.seed ) * 1.0e6 + rank * 1.0e3 + i + 0.25;
}

/// Record one check with a readable description of what failed.
void expect( Beatnik::Test::Recorder& rec, bool ok, const std::string& what )
{
    if ( ok )
        rec.checkTrue( true, what.c_str(), __FILE__, __LINE__ );
    else
        rec.fail( what );
}

/// The element AoSoA in `MemorySpace`, at that space's default vector length.
template <class MemorySpace>
using aosoa_type = Cabana::AoSoA<member_types, MemorySpace>;

/// A host AoSoA with the same vector length as `aosoa_type<MemorySpace>`, so
/// a mirror between the two is that type. Cabana's default vector length
/// differs between host and device spaces.
template <class MemorySpace>
using host_aosoa_type =
    Cabana::AoSoA<member_types, Kokkos::HostSpace,
                  aosoa_type<MemorySpace>::vector_length>;

template <class MemorySpace>
struct Elements
{
    aosoa_type<MemorySpace> src;
    Kokkos::View<int*, MemorySpace> dests;
};

/// This rank's elements and destinations under `l`, in `MemorySpace`.
template <class MemorySpace>
Elements<MemorySpace> makeElements( const Layout& l, int rank, int size,
                                    int extra = 0 )
{
    const int n = elementCount( l, rank );
    host_aosoa_type<MemorySpace> src_h( "src_h", n + extra );
    Kokkos::View<int*, Kokkos::HostSpace> dests_h( "dests_h", n );
    auto s_rank = Cabana::slice<0>( src_h );
    auto s_index = Cabana::slice<1>( src_h );
    auto s_payload = Cabana::slice<2>( src_h );
    for ( int i = 0; i < n + extra; ++i )
    {
        s_rank( i ) = rank;
        s_index( i ) = i;
        s_payload( i ) = payload( l, rank, i );
        if ( i < n )
            dests_h( i ) = destination( l, rank, i, size );
    }
    Elements<MemorySpace> e;
    e.src = Cabana::create_mirror_view_and_copy( MemorySpace(), src_h );
    e.dests = Kokkos::create_mirror_view_and_copy( MemorySpace(), dests_h );
    return e;
}

/// The indices every rank sends to `me` under `l`, ascending per source.
std::map<int, std::vector<int>> expectedImports( const Layout& l, int me,
                                                 int size )
{
    std::map<int, std::vector<int>> out;
    for ( int r = 0; r < size; ++r )
    {
        const int n = elementCount( l, r );
        for ( int i = 0; i < n; ++i )
            if ( destination( l, r, i, size ) == me )
                out[r].push_back( i );
    }
    return out;
}

/// This rank's export count per destination under `l`.
std::map<int, std::size_t> expectedExports( const Layout& l, int me, int size )
{
    std::map<int, std::size_t> out;
    const int n = elementCount( l, me );
    for ( int i = 0; i < n; ++i )
    {
        const int d = destination( l, me, i, size );
        if ( d >= 0 )
            ++out[d];
    }
    return out;
}

/**
 * Build `plan` for layout `l`, migrate, and check it against the expected
 * imports and against Cabana built from the same destinations. Returns the
 * plan's migrated elements on the host, for the caller's own comparisons.
 */
template <class ExecutionSpace, class MemorySpace>
host_aosoa_type<MemorySpace>
checkMigrate( Beatnik::Test::Recorder& rec,
              Beatnik::FarFieldCommPlan<ExecutionSpace, MemorySpace>& plan,
              const Layout& l, const std::string& label )
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &size );

    auto e = makeElements<MemorySpace>( l, rank, size );
    plan.build( e.dests );
    aosoa_type<MemorySpace> dst( "dst", 0 );
    plan.migrate( e.src, dst );

    Cabana::Distributor<MemorySpace> dist( MPI_COMM_WORLD, e.dests );
    aosoa_type<MemorySpace> dst_c( "dst_c",
                                                    dist.totalNumImport() );
    Cabana::migrate( dist, e.src, dst_c );

    const auto imports = expectedImports( l, rank, size );
    const auto exports = expectedExports( l, rank, size );

    // Neighbour set and per-neighbour counts, plan against Cabana and
    // against the expectation.
    std::map<int, std::pair<std::size_t, std::size_t>> plan_counts;
    std::map<int, std::pair<std::size_t, std::size_t>> cabana_counts;
    for ( int n = 0; n < plan.numNeighbor(); ++n )
        plan_counts[plan.neighborRank( n )] = { plan.numExport( n ),
                                                plan.numImport( n ) };
    for ( int n = 0; n < dist.numNeighbor(); ++n )
        cabana_counts[dist.neighborRank( n )] = { dist.numExport( n ),
                                                  dist.numImport( n ) };
    expect( rec, plan_counts == cabana_counts,
            label + ": plan and Cabana neighbour sets and per-neighbour "
                    "export/import counts agree" );

    bool counts_ok = true;
    std::set<int> expected_neighbors;
    for ( const auto& kv : imports )
        expected_neighbors.insert( kv.first );
    for ( const auto& kv : exports )
        expected_neighbors.insert( kv.first );
    for ( int r : expected_neighbors )
    {
        const auto it = plan_counts.find( r );
        const std::size_t ne = exports.count( r ) ? exports.at( r ) : 0;
        const std::size_t ni = imports.count( r ) ? imports.at( r ).size() : 0;
        if ( it == plan_counts.end() || it->second.first != ne ||
             it->second.second != ni )
            counts_ok = false;
    }
    counts_ok = counts_ok && plan_counts.size() == expected_neighbors.size();
    expect( rec, counts_ok,
            label + ": plan neighbours and counts match the expected "
                    "exports and imports" );

    // Neighbour order: self first if present, then ascending.
    bool order_ok = true;
    int first_other = 0;
    if ( plan.numNeighbor() > 0 && plan_counts.count( rank ) )
    {
        order_ok = plan.neighborRank( 0 ) == rank;
        first_other = 1;
    }
    for ( int n = first_other + 1; n < plan.numNeighbor(); ++n )
        if ( plan.neighborRank( n ) <= plan.neighborRank( n - 1 ) ||
             plan.neighborRank( n ) == rank )
            order_ok = false;
    expect( rec, order_ok,
            label + ": plan neighbours are self first, then ascending rank" );

    expect( rec,
            dst.size() == plan.totalNumImport() &&
                plan.totalNumImport() == dist.totalNumImport(),
            label + ": migrated size equals totalNumImport, equal to "
                    "Cabana's" );

    // The plan's blocks: exactly the expected elements, ascending index.
    auto dst_h = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), dst );
    {
        auto s_rank = Cabana::slice<0>( dst_h );
        auto s_index = Cabana::slice<1>( dst_h );
        auto s_payload = Cabana::slice<2>( dst_h );
        bool blocks_ok = dst_h.size() == plan.totalNumImport();
        std::size_t p = 0;
        for ( int n = 0; n < plan.numNeighbor() && blocks_ok; ++n )
        {
            const int r = plan.neighborRank( n );
            const auto it = imports.find( r );
            const std::size_t want =
                it == imports.end() ? 0 : it->second.size();
            if ( plan.numImport( n ) != want )
            {
                blocks_ok = false;
                break;
            }
            for ( std::size_t j = 0; j < want; ++j, ++p )
            {
                const int i = it->second[j];
                if ( s_rank( p ) != r || s_index( p ) != i ||
                     s_payload( p ) != payload( l, r, i ) )
                    blocks_ok = false;
            }
        }
        expect( rec, blocks_ok && p == dst_h.size(),
                label + ": plan import blocks hold the expected elements in "
                        "neighbour order, ascending source index" );
    }

    // Cabana's blocks, as sets.
    {
        auto dst_ch =
            Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), dst_c );
        auto s_rank = Cabana::slice<0>( dst_ch );
        auto s_index = Cabana::slice<1>( dst_ch );
        auto s_payload = Cabana::slice<2>( dst_ch );
        bool sets_ok = true;
        std::size_t p = 0;
        for ( int n = 0; n < dist.numNeighbor(); ++n )
        {
            const int r = dist.neighborRank( n );
            std::vector<int> got;
            for ( std::size_t j = 0; j < dist.numImport( n ); ++j, ++p )
            {
                if ( s_rank( p ) != r ||
                     s_payload( p ) != payload( l, r, s_index( p ) ) )
                    sets_ok = false;
                got.push_back( s_index( p ) );
            }
            std::sort( got.begin(), got.end() );
            const auto it = imports.find( r );
            const std::vector<int> none;
            if ( got != ( it == imports.end() ? none : it->second ) )
                sets_ok = false;
        }
        expect( rec, sets_ok,
                label + ": Cabana's import blocks hold the same elements as "
                        "sets" );
    }
    return dst_h;
}

/**
 * Migrate `l`'s elements forward with `forward.build()`, send them back to
 * their source ranks with `reverse.build()`, and record the route as
 * `FarFieldSolver::recordForwardRoute` does: at each returned tuple's source
 * index, the rank of the neighbour block of `reverse`'s imports it came back
 * in; `-1` for an element not returned. Sets `route_ok` if every returned
 * tuple is this rank's, each index comes back once, and the route equals
 * the layout's destinations. Collective.
 */
template <class ExecutionSpace, class MemorySpace>
Kokkos::View<int*, MemorySpace>
roundTripRoute( Beatnik::FarFieldCommPlan<ExecutionSpace, MemorySpace>& forward,
                Beatnik::FarFieldCommPlan<ExecutionSpace, MemorySpace>& reverse,
                const Layout& l, bool& route_ok )
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &size );

    auto e = makeElements<MemorySpace>( l, rank, size );
    forward.build( e.dests );
    aosoa_type<MemorySpace> mid( "mid", 0 );
    forward.migrate( e.src, mid );

    // The reverse destinations: each imported element's source rank.
    auto mid_h =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), mid );
    auto m_rank = Cabana::slice<0>( mid_h );
    Kokkos::View<int*, Kokkos::HostSpace> origin_h( "origin_h", mid_h.size() );
    for ( std::size_t p = 0; p < mid_h.size(); ++p )
        origin_h( p ) = m_rank( p );
    auto origin =
        Kokkos::create_mirror_view_and_copy( MemorySpace(), origin_h );
    reverse.build( origin );
    aosoa_type<MemorySpace> back( "back", 0 );
    reverse.migrate( mid, back );

    auto back_h =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), back );
    auto b_rank = Cabana::slice<0>( back_h );
    auto b_index = Cabana::slice<1>( back_h );
    const int n = static_cast<int>( e.dests.extent( 0 ) );
    Kokkos::View<int*, Kokkos::HostSpace> route_h( "route_h", n );
    Kokkos::deep_copy( route_h, -1 );
    bool ok = true;
    std::size_t p = 0;
    for ( int k = 0; k < reverse.numNeighbor(); ++k )
        for ( std::size_t j = 0; j < reverse.numImport( k ); ++j, ++p )
        {
            const int i = b_index( p );
            if ( b_rank( p ) != rank || i < 0 || i >= n || route_h( i ) != -1 )
            {
                ok = false;
                continue;
            }
            route_h( i ) = reverse.neighborRank( k );
        }
    auto dests_h =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), e.dests );
    for ( int i = 0; i < n; ++i )
        if ( route_h( i ) != dests_h( i ) )
            ok = false;
    route_ok = ok && p == back_h.size();
    return Kokkos::create_mirror_view_and_copy( MemorySpace(), route_h );
}

template <class ExecutionSpace, class MemorySpace>
void runChecks( Beatnik::Test::Recorder& rec, const std::string& space )
{
    using plan_type = Beatnik::FarFieldCommPlan<ExecutionSpace, MemorySpace>;
    int rank = 0;
    int size = 1;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    MPI_Comm_size( MPI_COMM_WORLD, &size );
    rec.note( space + ": ranks " + std::to_string( size ) );

    // Case 1: against Cabana, two seeds.
    {
        plan_type plan( MPI_COMM_WORLD );
        checkMigrate( rec, plan, Layout{ 11 }, space + " case 1 seed 11" );
        plan_type plan2( MPI_COMM_WORLD );
        checkMigrate( rec, plan2, Layout{ 12 }, space + " case 1 seed 12" );
    }

    // Case 2: one plan reused, element counts grow, shrink and grow past
    // the first; and one build migrated twice.
    {
        plan_type plan( MPI_COMM_WORLD );
        checkMigrate( rec, plan, Layout{ 21, 2, 1 }, space + " case 2 grow" );
        checkMigrate( rec, plan, Layout{ 22, 1, 4 }, space + " case 2 shrink" );
        const auto first = checkMigrate( rec, plan, Layout{ 23, 10, 1 },
                                         space + " case 2 grow past" );

        // The same build again: identical output.
        auto e = makeElements<MemorySpace>( Layout{ 23, 10, 1 }, rank, size );
        aosoa_type<MemorySpace> again( "again", 0 );
        plan.migrate( e.src, again );
        auto again_h =
            Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), again );
        bool same = again_h.size() == first.size();
        auto a0 = Cabana::slice<0>( again_h );
        auto a1 = Cabana::slice<1>( again_h );
        auto a2 = Cabana::slice<2>( again_h );
        auto f0 = Cabana::slice<0>( first );
        auto f1 = Cabana::slice<1>( first );
        auto f2 = Cabana::slice<2>( first );
        for ( std::size_t p = 0; same && p < again_h.size(); ++p )
            same = a0( p ) == f0( p ) && a1( p ) == f1( p ) &&
                   a2( p ) == f2( p );
        expect( rec, same,
                space + " case 2: a second migrate of one build is "
                        "identical" );
    }

    // Case 3: rank 0 empty, the others export to it.
    {
        plan_type plan( MPI_COMM_WORLD );
        Layout l{ 31 };
        l.empty_rank0 = true;
        checkMigrate( rec, plan, l, space + " case 3 empty rank 0" );
    }

    // Case 4: an invalid destination on the last rank makes every rank throw.
    {
        plan_type plan( MPI_COMM_WORLD );
        const Layout l{ 41 };
        auto e = makeElements<MemorySpace>( l, rank, size );
        if ( rank == size - 1 )
        {
            auto d = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                          e.dests );
            d( 0 ) = size;
            Kokkos::deep_copy( e.dests, d );
        }
        bool threw = false;
        bool names_rank = false;
        try
        {
            plan.build( e.dests );
        }
        catch ( const std::invalid_argument& ex )
        {
            threw = true;
            names_rank = std::string( ex.what() ).find(
                             "rank(s) " + std::to_string( size - 1 ) + " " ) !=
                         std::string::npos;
        }
        expect( rec, threw,
                space + " case 4: build() throws std::invalid_argument on "
                        "every rank" );
        expect( rec, names_rank,
                space + " case 4: the message names rank " +
                    std::to_string( size - 1 ) );

        bool logic = false;
        try
        {
            aosoa_type<MemorySpace> dst( "dst", 0 );
            plan.migrate( e.src, dst );
        }
        catch ( const std::logic_error& )
        {
            logic = true;
        }
        expect( rec, logic,
                space + " case 4: migrate() after a failed build() throws "
                        "std::logic_error" );

        checkMigrate( rec, plan, Layout{ 42 },
                      space + " case 4 rebuilt after the failure" );
    }

    // Case 5: size mismatch, and migrate before any build.
    {
        plan_type plan( MPI_COMM_WORLD );
        bool unbuilt = false;
        try
        {
            auto e = makeElements<MemorySpace>( Layout{ 51 }, rank, size );
            aosoa_type<MemorySpace> dst( "dst", 0 );
            plan.migrate( e.src, dst );
        }
        catch ( const std::logic_error& )
        {
            unbuilt = true;
        }
        expect( rec, unbuilt,
                space + " case 5: migrate() before build() throws "
                        "std::logic_error" );

        const Layout l{ 52 };
        auto e = makeElements<MemorySpace>( l, rank, size );
        plan.build( e.dests );
        auto longer = makeElements<MemorySpace>( l, rank, size, 1 );
        bool mismatch = false;
        try
        {
            aosoa_type<MemorySpace> dst( "dst", 0 );
            plan.migrate( longer.src, dst );
        }
        catch ( const std::logic_error& )
        {
            mismatch = true;
        }
        expect( rec, mismatch,
                space + " case 5: migrate() with a source one element longer "
                        "than the build throws std::logic_error" );
    }

    // Case 6: the transpose of a reverse plan equals build() from the route.
    {
        plan_type forward( MPI_COMM_WORLD );
        plan_type reverse( MPI_COMM_WORLD );
        const Layout l{ 61 };
        bool route_ok = false;
        const auto route = roundTripRoute( forward, reverse, l, route_ok );
        expect( rec, route_ok,
                space + " case 6: the recorded route equals the destinations "
                        "the elements were sent to" );

        plan_type built( MPI_COMM_WORLD );
        built.build( route );
        plan_type transposed( MPI_COMM_WORLD );
        const bool ok = transposed.buildTransposed( reverse, route );
        expect( rec, ok, space + " case 6: buildTransposed returns true" );

        bool same = ok && transposed.numNeighbor() == built.numNeighbor() &&
                    transposed.totalNumExport() == built.totalNumExport() &&
                    transposed.totalNumImport() == built.totalNumImport();
        for ( int n = 0; same && n < built.numNeighbor(); ++n )
            same = transposed.neighborRank( n ) == built.neighborRank( n ) &&
                   transposed.numExport( n ) == built.numExport( n ) &&
                   transposed.numImport( n ) == built.numImport( n );
        expect( rec, same,
                space + " case 6: buildTransposed gives build()'s neighbour "
                        "order and per-neighbour counts" );

        // Migrate with both only if every rank's transpose succeeded, so a
        // failure here is reported rather than hung.
        int all_ok = ok ? 1 : 0;
        MPI_Allreduce( MPI_IN_PLACE, &all_ok, 1, MPI_INT, MPI_LAND,
                       MPI_COMM_WORLD );
        if ( all_ok )
        {
            auto e = makeElements<MemorySpace>( l, rank, size );
            aosoa_type<MemorySpace> a( "a", 0 );
            aosoa_type<MemorySpace> b( "b", 0 );
            built.migrate( e.src, a );
            transposed.migrate( e.src, b );
            auto a_h = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            a );
            auto b_h = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                            b );
            bool equal = a_h.size() == b_h.size();
            auto a0 = Cabana::slice<0>( a_h );
            auto a1 = Cabana::slice<1>( a_h );
            auto a2 = Cabana::slice<2>( a_h );
            auto b0 = Cabana::slice<0>( b_h );
            auto b1 = Cabana::slice<1>( b_h );
            auto b2 = Cabana::slice<2>( b_h );
            for ( std::size_t p = 0; equal && p < a_h.size(); ++p )
                equal = a0( p ) == b0( p ) && a1( p ) == b1( p ) &&
                        a2( p ) == b2( p );
            expect( rec, equal,
                    space + " case 6: the transposed plan migrates the same "
                            "elements to the same positions as build()'s" );
        }
        else
            rec.fail( space + " case 6: buildTransposed returned false on "
                              "some rank; migrates skipped" );
    }

    // Case 7: a perturbed route makes buildTransposed return false on the
    // perturbed rank alone; the other ranks do not call it.
    {
        plan_type forward( MPI_COMM_WORLD );
        plan_type reverse( MPI_COMM_WORLD );
        plan_type transposed( MPI_COMM_WORLD );
        const Layout l{ 71 };
        bool route_ok = false;
        const auto route = roundTripRoute( forward, reverse, l, route_ok );
        expect( rec, route_ok,
                space + " case 7: the recorded route equals the destinations "
                        "the elements were sent to" );

        if ( rank == size - 1 )
        {
            auto route_h = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), route );
            const int n = static_cast<int>( route_h.extent( 0 ) );
            // Move the first exported element to the next rank, or, at one
            // rank, stop exporting it; with no exported element, export
            // element 0 to rank 0, which sent nothing back.
            int i0 = -1;
            for ( int i = 0; i < n && i0 < 0; ++i )
                if ( route_h( i ) >= 0 )
                    i0 = i;
            if ( i0 >= 0 )
                route_h( i0 ) = size > 1 ? ( route_h( i0 ) + 1 ) % size : -1;
            else
            {
                i0 = 0;
                route_h( 0 ) = 0;
            }

            auto tryTransposed = [&]( const std::string& what ) {
                auto moved = Kokkos::create_mirror_view_and_copy(
                    MemorySpace(), route_h );
                bool result = true;
                bool threw = false;
                try
                {
                    result = transposed.buildTransposed( reverse, moved );
                }
                catch ( ... )
                {
                    threw = true;
                }
                expect( rec, !threw && !result,
                        space + " case 7: buildTransposed returns false, "
                                "without throwing, on " + what );

                bool logic = false;
                try
                {
                    auto e = makeElements<MemorySpace>( l, rank, size );
                    aosoa_type<MemorySpace> dst( "dst", 0 );
                    transposed.migrate( e.src, dst );
                }
                catch ( const std::logic_error& )
                {
                    logic = true;
                }
                expect( rec, logic,
                        space + " case 7: migrate() after it throws "
                                "std::logic_error (" + what + ")" );
            };
            tryTransposed( "a moved destination" );
            route_h( i0 ) = size;
            tryTransposed( "a destination of comm_size" );
        }
    }
}

} // namespace

int main( int argc, char* argv[] )
{
    MPI_Init( &argc, &argv );
    Kokkos::initialize( argc, argv );

    int rc = 1;
    {
        Beatnik::Test::Recorder rec( "Beatnik_Test_FarFieldCommPlan" );
        try
        {
#ifdef KOKKOS_ENABLE_SERIAL
            runChecks<Kokkos::Serial, Kokkos::HostSpace>( rec, "Serial" );
#endif
            // One binary on the default execution space, no backend suffix --
            // the `unit` tier's convention; see tests/unit_tests/CMakeLists.txt.
            using ExecSpace = Kokkos::DefaultExecutionSpace;
            runChecks<ExecSpace, typename ExecSpace::memory_space>(
                rec, ExecSpace::name() );
        }
        catch ( const std::exception& e )
        {
            rec.fail( std::string( "unexpected exception: " ) + e.what() );
        }
        catch ( ... )
        {
            rec.fail( "unexpected non-std exception" );
        }
        rc = rec.report();
    }

    Kokkos::finalize();

    // ONE VERDICT ACROSS THE RANKS. Every rank reported, so the log names which
    // rank failed; see Beatnik_TestAssert.hpp for why the reduction is here.
    int global_rc = rc;
    MPI_Allreduce( &rc, &global_rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD );

    MPI_Finalize();
    return global_rc;
}
