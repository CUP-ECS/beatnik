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
 * @file Beatnik_FarFieldCommPlan.hpp
 * @brief A persistent, deterministic element-to-rank communication plan for
 *        the far-field adapter's forward and reverse migrates.
 *
 * WHAT IT IS
 * ----------
 * `FarFieldCommPlan` moves AoSoA tuples between ranks the way a
 * `Cabana::Distributor` followed by `Cabana::migrate` does: one destination
 * rank per local element, `-1` for "not exported", and imports landing in
 * contiguous blocks, one per neighbour in neighbour order. Unlike Cabana's it
 * is built for reuse: one object lives as long as the far-field solver and is
 * rebuilt in place at every evaluation.
 *
 * - **Ownership.** The plan owns a duplicate of the communicator it is
 *   constructed from (freed by the destructor), its count and steering Views
 *   and its send and receive buffers. It holds no reference to the
 *   destination View passed to a build or to any AoSoA passed to
 *   `migrate()`.
 * - **Units.** Every count is a number of elements (tuples): `numExport( n )`
 *   elements go to `neighborRank( n )`. The send and receive buffers are
 *   arrays of the AoSoA's `tuple_type`, held as bytes so one plan serves any
 *   tuple type; MPI messages are byte counts.
 * - **Allocation.** Views are allocated in the constructor and grown — never
 *   shrunk — in the builds and `migrate()` when a call needs more than the
 *   last one did. A run at a fixed element count allocates nothing after its
 *   first evaluation.
 * - **Kernels** run on `Kokkos::RangePolicy<ExecutionSpace>`, never on
 *   `MemorySpace::execution_space`: on a `Kokkos::Serial` build whose
 *   `MemorySpace` is `Kokkos::HostSpace`, the latter is `Kokkos::OpenMP`.
 * - **MPI.** `build()` makes one collective, an `MPI_Alltoall` of the
 *   per-rank export counts. `buildTransposed()` makes none: it takes the
 *   counts from a built plan of the opposite direction (see its comment).
 *   `migrate()` makes none: one `MPI_Irecv` per
 *   import neighbour with an exact source, one `MPI_Isend` per export
 *   neighbour, one `MPI_Waitall`. There is no barrier and no wildcard
 *   receive. MPI's non-overtaking rule on one (source, tag, communicator)
 *   keeps successive migrates apart. Buffers are handed to MPI as
 *   `MemorySpace` pointers: device pointers on a GPU build, which needs a
 *   GPU-aware MPI, as `Cabana::migrate` does.
 *
 * ORDER
 * -----
 * The plan is deterministic by construction:
 *   - **Neighbours** are the ranks with a non-zero export or import count,
 *     **this rank first if present, then the rest in ascending rank**.
 *   - **Export steering is stable**: within each destination's block the
 *     elements are in ascending local index. It is computed by counting per
 *     fixed-size block of elements and an exclusive scan over (destination,
 *     block), not by an atomic counter.
 *   - Imports therefore land as: the block from `neighborRank( 0 )`, then the
 *     block from `neighborRank( 1 )`, …, each block in ascending source index.
 *
 * Cabana's own order differs: it swaps self to the front of its neighbour
 * list (moving its first export neighbour to self's slot), appends
 * import-only neighbours in message arrival order, and on a GPU fills each
 * block in `atomic_fetch_add` order.
 *
 * ERRORS
 * ------
 * `build()` is collective and every rank reaches its one collective. A rank
 * holding a destination outside `[-1, comm_size)` sends `-1` in every slot of
 * the `MPI_Alltoall`, so every rank sees it and every rank throws
 * `std::invalid_argument` naming the offending ranks. `buildTransposed()`
 * neither throws nor communicates: it returns `false` on this rank alone, and
 * a caller that needs every rank to agree reduces the result. `migrate()`
 * throws `std::logic_error` before posting any message if no `build()` or
 * `buildTransposed()` has succeeded, or if the source's size differs from the
 * element count of the last build — local checks, which every rank takes
 * alike when every rank passes the same arrays.
 *
 * PROVENANCE
 * ----------
 * The element-rank convention and the import layout follow Cabana `a62b012`,
 * `core/src/impl/Cabana_CommunicationPlan_Mpi.hpp` (`createWithoutTopology`)
 * and `core/src/impl/Cabana_Migrate_Mpi.hpp` (`migrateData`); the accessor
 * names are those of `Cabana_CommunicationPlanBase.hpp`. No Cabana
 * type is named here: `migrate()` uses only the AoSoA's `tuple_type`,
 * `size()`, `resize()`, `getTuple()` and `setTuple()`.
 */

#ifndef BEATNIK_FARFIELDCOMMPLAN_HPP
#define BEATNIK_FARFIELDCOMMPLAN_HPP

#include <Kokkos_Core.hpp>

#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace Beatnik
{

//---------------------------------------------------------------------------//
/**
 * @brief Persistent element-to-rank communication plan (see the file
 *        header).
 *
 * @tparam ExecutionSpace Kokkos execution space every kernel runs on.
 * @tparam MemorySpace    Kokkos memory space of the destination View, the
 *                        AoSoAs and the buffers.
 */
template <class ExecutionSpace, class MemorySpace>
class FarFieldCommPlan
{
  public:
    using execution_space = ExecutionSpace;
    using memory_space = MemorySpace;

    /**
     * @brief Duplicate `comm` and allocate the per-rank count Views.
     *
     * @note MPI. Collective over `comm` (`MPI_Comm_dup`).
     */
    explicit FarFieldCommPlan( MPI_Comm comm )
    {
        MPI_Comm_dup( comm, &_comm );
        MPI_Comm_rank( _comm, &_rank );
        MPI_Comm_size( _comm, &_size );
        _rank_counts = Kokkos::View<int*, MemorySpace>(
            "beatnik_ff_comm_plan_rank_counts", _size );
        _rank_counts_host = Kokkos::View<int*, Kokkos::HostSpace>(
            "beatnik_ff_comm_plan_rank_counts_host", _size );
        _slot = Kokkos::View<int*, MemorySpace>( "beatnik_ff_comm_plan_slot",
                                                 _size );
        _slot_host = Kokkos::View<int*, Kokkos::HostSpace>(
            "beatnik_ff_comm_plan_slot_host", _size );
        _send_counts.assign( _size, 0 );
        _recv_counts.assign( _size, 0 );
    }

    /// Free the duplicated communicator, unless MPI is already finalized.
    ~FarFieldCommPlan()
    {
        int finalized = 0;
        MPI_Finalized( &finalized );
        if ( !finalized && _comm != MPI_COMM_NULL )
            MPI_Comm_free( &_comm );
    }

    FarFieldCommPlan( const FarFieldCommPlan& ) = delete;
    FarFieldCommPlan& operator=( const FarFieldCommPlan& ) = delete;

    /**
     * @brief Build the plan from one destination rank per local element.
     *
     * @param export_ranks `export_ranks( i )` is the rank element `i` goes
     *        to, or `-1` if it is not exported. Not retained.
     *
     * @note MPI. Collective: every rank must call it, including a rank with
     *       no elements. Its one collective is an `MPI_Alltoall`.
     *
     * @throws std::invalid_argument on **every** rank if any rank holds a
     *         destination outside `[-1, comm_size)`; the message names those
     *         ranks. The plan is then unbuilt until the next successful
     *         build.
     */
    void build( Kokkos::View<const int*, MemorySpace> export_ranks )
    {
        _built = false;
        const int size = _size;

        // 1. Validate, and count exports per destination rank.
        const int invalid = countExports( export_ranks );

        // 2. One collective. A rank with an invalid destination sends -1 to
        //    every rank, itself included, so every rank throws below.
        for ( int r = 0; r < size; ++r )
            _send_counts[r] = invalid > 0 ? -1 : _rank_counts_host( r );
        MPI_Alltoall( _send_counts.data(), 1, MPI_INT, _recv_counts.data(), 1,
                      MPI_INT, _comm );
        std::string offenders;
        for ( int r = 0; r < size; ++r )
            if ( _recv_counts[r] < 0 )
                offenders += ( offenders.empty() ? "" : ", " ) +
                             std::to_string( r );
        if ( !offenders.empty() )
            throw std::invalid_argument(
                "FarFieldCommPlan::build: rank(s) " + offenders +
                " hold an export destination outside [-1, " +
                std::to_string( size ) + ")" );

        // 3.-4. Neighbours and steering.
        finishBuild( export_ranks );
    }

    /**
     * @brief Build the plan that sends every element back along the route
     *        `reverse` brought it in, with no collective.
     *
     * `reverse` is a built plan on the same communicator size whose imports
     * this plan's elements answer: element `i` is exported to the rank whose
     * neighbour block of `reverse`'s imports held it. This plan then exports
     * `reverse.numImport( n )` elements to `reverse.neighborRank( n )` and
     * imports `reverse.numExport( n )` from it, so the counts `build()`
     * learns from its `MPI_Alltoall` are already known. The neighbour order,
     * the steering and the import layout are exactly those `build()` gives
     * for the same `export_ranks`.
     *
     * @param reverse The plan whose transpose this is; not `*this`.
     * @param export_ranks `export_ranks( i )` is the rank element `i` goes
     *        to, or `-1` if it is not exported. Not retained.
     *
     * @note MPI. None. A rank may call it alone. Every rank's result is
     *       consistent with its neighbours' only if each rank's counts match
     *       its own `reverse`; callers that need every rank to agree reduce
     *       the result themselves.
     *
     * @return `true` if every per-rank export count equals
     *         `reverse`'s import count from that rank (in particular, no
     *         destination is outside `reverse`'s neighbours or outside
     *         `[-1, comm_size)`). On `false` nothing throws and the plan is
     *         unbuilt until the next successful build, so a `migrate()`
     *         throws `std::logic_error`.
     */
    bool buildTransposed( const FarFieldCommPlan& reverse,
                          Kokkos::View<const int*, MemorySpace> export_ranks )
    {
        _built = false;
        if ( &reverse == this || !reverse._built || reverse._size != _size ||
             reverse._rank != _rank )
            return false;
        const int size = _size;

        if ( countExports( export_ranks ) > 0 )
            return false;

        // The forward counts are the reverse plan's, transposed.
        for ( int r = 0; r < size; ++r )
        {
            _send_counts[r] = 0;
            _recv_counts[r] = 0;
        }
        for ( int k = 0; k < reverse.numNeighbor(); ++k )
        {
            const int r = reverse._neighbors[k];
            _send_counts[r] = static_cast<int>( reverse._num_import[k] );
            _recv_counts[r] = static_cast<int>( reverse._num_export[k] );
        }
        for ( int r = 0; r < size; ++r )
            if ( _rank_counts_host( r ) != _send_counts[r] )
                return false;

        finishBuild( export_ranks );
        return true;
    }

    /**
     * @brief Send every exported element of `src` to its destination and
     *        place this rank's imports in `dst`.
     *
     * `dst` is resized to `totalNumImport()`; its storage is reused when it
     * is already large enough. Imports land in contiguous blocks in neighbour
     * order (see the file header). `src` and `dst` must not share storage.
     *
     * @note MPI. Point-to-point only; every rank that is a neighbour of
     *       another must call it, which every rank of a collective caller
     *       does.
     *
     * @throws std::logic_error before any message is posted if no `build()`
     *         or `buildTransposed()` has succeeded, or if `src.size()` is not
     *         the element count of the last build; after completing every
     *         request, if MPI
     *         reports a failure.
     */
    template <class AoSoA>
    void migrate( const AoSoA& src, AoSoA& dst )
    {
        if ( !_built )
            throw std::logic_error(
                "FarFieldCommPlan::migrate: called before a successful "
                "build() or buildTransposed()" );
        if ( static_cast<std::size_t>( src.size() ) != _num_export_element )
            throw std::logic_error(
                "FarFieldCommPlan::migrate: the source holds " +
                std::to_string( src.size() ) +
                " elements but the plan was built for " +
                std::to_string( _num_export_element ) );

        using tuple_type = typename AoSoA::tuple_type;
        using buffer_view =
            Kokkos::View<tuple_type*, MemorySpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

        const int num_n = numNeighbor();
        const std::size_t num_stay =
            ( num_n > 0 && _neighbors[0] == _rank ) ? _num_export[0] : 0;
        const std::size_t num_send = _total_num_export - num_stay;
        const std::size_t num_recv = _total_num_import;

        // The buffers are byte Views, grown on demand and reinterpreted as
        // tuples; a Kokkos allocation is aligned for any tuple type.
        growView( _send_bytes, "beatnik_ff_comm_plan_send",
                  num_send * sizeof( tuple_type ) );
        growView( _recv_bytes, "beatnik_ff_comm_plan_recv",
                  num_recv * sizeof( tuple_type ) );
        buffer_view send_buffer(
            reinterpret_cast<tuple_type*>( _send_bytes.data() ), num_send );
        buffer_view recv_buffer(
            reinterpret_cast<tuple_type*>( _recv_bytes.data() ), num_recv );

        // Gather: self-bound tuples straight into the receive buffer, whose
        // first block is self's; the rest into the send buffer.
        {
            auto steering = _steering;
            Kokkos::parallel_for(
                "beatnik_ff_comm_plan_gather",
                Kokkos::RangePolicy<ExecutionSpace>(
                    0, static_cast<int>( _total_num_export ) ),
                KOKKOS_LAMBDA( const int i ) {
                    const auto tpl = src.getTuple( steering( i ) );
                    if ( static_cast<std::size_t>( i ) < num_stay )
                        recv_buffer( i ) = tpl;
                    else
                        send_buffer( i - num_stay ) = tpl;
                } );
            ExecutionSpace().fence();
        }

        _requests.clear();
        std::size_t recv_offset = 0;
        for ( int n = 0; n < num_n; ++n )
        {
            if ( _neighbors[n] != _rank && _num_import[n] > 0 )
                postBytes( false,
                           reinterpret_cast<char*>( recv_buffer.data() +
                                                    recv_offset ),
                           _num_import[n] * sizeof( tuple_type ),
                           _neighbors[n] );
            recv_offset += _num_import[n];
        }
        std::size_t send_offset = 0;
        for ( int n = 0; n < num_n; ++n )
        {
            if ( _neighbors[n] != _rank && _num_export[n] > 0 )
            {
                postBytes( true,
                           reinterpret_cast<char*>( send_buffer.data() +
                                                    send_offset ),
                           _num_export[n] * sizeof( tuple_type ),
                           _neighbors[n] );
                send_offset += _num_export[n];
            }
        }
        const int ec =
            MPI_Waitall( static_cast<int>( _requests.size() ),
                         _requests.data(), MPI_STATUSES_IGNORE );
        if ( ec != MPI_SUCCESS )
            throw std::logic_error(
                "FarFieldCommPlan::migrate: MPI_Waitall failed" );

        dst.resize( num_recv );
        {
            auto out = dst;
            Kokkos::parallel_for(
                "beatnik_ff_comm_plan_scatter",
                Kokkos::RangePolicy<ExecutionSpace>(
                    0, static_cast<int>( num_recv ) ),
                KOKKOS_LAMBDA( const int i ) {
                    out.setTuple( i, recv_buffer( i ) );
                } );
            ExecutionSpace().fence();
        }
    }

    /// Number of ranks this rank exports to or imports from, self included.
    int numNeighbor() const { return static_cast<int>( _neighbors.size() ); }

    /// The rank of neighbour `n`; `n` in `[0, numNeighbor())`.
    int neighborRank( const int n ) const { return _neighbors[n]; }

    /// Elements this rank sends to neighbour `n`.
    std::size_t numExport( const int n ) const { return _num_export[n]; }

    /// Elements this rank receives from neighbour `n`.
    std::size_t numImport( const int n ) const { return _num_import[n]; }

    /// Elements this rank sends in all, self included; `-1` elements excluded.
    std::size_t totalNumExport() const { return _total_num_export; }

    /// Elements this rank receives in all, self included.
    std::size_t totalNumImport() const { return _total_num_import; }

  private:
    /// Elements per steering block: small enough that a block's serial walk
    /// is short, large enough that the (slot, block) table stays small.
    static constexpr int kBlock = 32;

    /// The plan's one MPI tag; it has its own communicator.
    static constexpr int kTag = 4721;

    /// Validate `export_ranks` and count its exports per destination rank
    /// into `_rank_counts` and `_rank_counts_host`. Returns the number of
    /// destinations outside `[-1, comm_size)`. The counts are sums, so the
    /// atomic order does not reach them.
    int countExports( Kokkos::View<const int*, MemorySpace> export_ranks )
    {
        const int n = static_cast<int>( export_ranks.extent( 0 ) );
        const int size = _size;
        auto counts = _rank_counts;
        Kokkos::deep_copy( ExecutionSpace(), counts, 0 );
        int invalid = 0;
        Kokkos::parallel_reduce(
            "beatnik_ff_comm_plan_count",
            Kokkos::RangePolicy<ExecutionSpace>( 0, n ),
            KOKKOS_LAMBDA( const int i, int& bad ) {
                const int d = export_ranks( i );
                if ( d < -1 || d >= size )
                    ++bad;
                else if ( d >= 0 )
                    Kokkos::atomic_add( &counts( d ), 1 );
            },
            invalid );
        ExecutionSpace().fence();
        Kokkos::deep_copy( _rank_counts_host, counts );
        return invalid;
    }

    /// From the per-rank `_send_counts` and `_recv_counts`, set the
    /// neighbours, the slots and the stable steering of `export_ranks`, and
    /// mark the plan built.
    void finishBuild( Kokkos::View<const int*, MemorySpace> export_ranks )
    {
        const int n = static_cast<int>( export_ranks.extent( 0 ) );
        const int size = _size;

        // 3. Neighbours: self first if present, then ascending rank.
        _neighbors.clear();
        _num_export.clear();
        _num_import.clear();
        auto add_neighbor = [&]( const int r ) {
            _neighbors.push_back( r );
            _num_export.push_back(
                static_cast<std::size_t>( _send_counts[r] ) );
            _num_import.push_back(
                static_cast<std::size_t>( _recv_counts[r] ) );
        };
        if ( _send_counts[_rank] > 0 || _recv_counts[_rank] > 0 )
            add_neighbor( _rank );
        for ( int r = 0; r < size; ++r )
            if ( r != _rank && ( _send_counts[r] > 0 || _recv_counts[r] > 0 ) )
                add_neighbor( r );

        // Each export neighbour's slot: its position among the neighbours
        // that receive anything, which is the order of the steering blocks.
        _total_num_export = 0;
        _total_num_import = 0;
        int num_slots = 0;
        for ( int r = 0; r < size; ++r )
            _slot_host( r ) = -1;
        for ( std::size_t k = 0; k < _neighbors.size(); ++k )
        {
            _total_num_export += _num_export[k];
            _total_num_import += _num_import[k];
            if ( _num_export[k] > 0 )
                _slot_host( _neighbors[k] ) = num_slots++;
        }
        Kokkos::deep_copy( _slot, _slot_host );

        // 4. Stable steering. Elements are cut into blocks of kBlock; each
        //    block counts its exports per slot, an exclusive scan over
        //    (slot, block) in slot-major order gives each (slot, block) its
        //    first position, and each block then walks its elements in
        //    ascending index.
        growView( _steering, "beatnik_ff_comm_plan_steering",
                  _total_num_export );
        const int num_blocks = ( n + kBlock - 1 ) / kBlock;
        const std::size_t num_cells =
            static_cast<std::size_t>( num_blocks ) * num_slots;
        growView( _block_offsets, "beatnik_ff_comm_plan_block_offsets",
                  num_cells );
        if ( num_cells > 0 )
        {
            auto slot = _slot;
            auto offsets = _block_offsets;
            auto steering = _steering;
            const int block = kBlock;
            Kokkos::parallel_for(
                "beatnik_ff_comm_plan_block_count",
                Kokkos::RangePolicy<ExecutionSpace>( 0, num_blocks ),
                KOKKOS_LAMBDA( const int b ) {
                    for ( int k = 0; k < num_slots; ++k )
                        offsets( k * num_blocks + b ) = 0;
                    const int end = ( b + 1 ) * block < n ? ( b + 1 ) * block
                                                          : n;
                    for ( int i = b * block; i < end; ++i )
                    {
                        const int d = export_ranks( i );
                        if ( d >= 0 )
                            ++offsets( slot( d ) * num_blocks + b );
                    }
                } );
            Kokkos::parallel_scan(
                "beatnik_ff_comm_plan_block_scan",
                Kokkos::RangePolicy<ExecutionSpace>(
                    0, static_cast<int>( num_cells ) ),
                KOKKOS_LAMBDA( const int j, int& update, const bool final ) {
                    const int v = offsets( j );
                    if ( final )
                        offsets( j ) = update;
                    update += v;
                } );
            Kokkos::parallel_for(
                "beatnik_ff_comm_plan_steer",
                Kokkos::RangePolicy<ExecutionSpace>( 0, num_blocks ),
                KOKKOS_LAMBDA( const int b ) {
                    const int end = ( b + 1 ) * block < n ? ( b + 1 ) * block
                                                          : n;
                    for ( int i = b * block; i < end; ++i )
                    {
                        const int d = export_ranks( i );
                        if ( d >= 0 )
                            steering( offsets( slot( d ) * num_blocks + b )++ ) =
                                i;
                    }
                } );
            ExecutionSpace().fence();
        }

        _num_export_element = static_cast<std::size_t>( n );
        _built = true;
    }

    /// Grow `v` to at least `n` entries, never shrinking it. The contents are
    /// not preserved.
    template <class ViewType>
    static void growView( ViewType& v, const char* label, const std::size_t n )
    {
        if ( v.extent( 0 ) >= n )
            return;
        v = ViewType( Kokkos::ViewAllocateWithoutInitializing( label ), n );
    }

    /// Post one non-blocking send or receive of `bytes` bytes, in pieces of
    /// at most `INT_MAX` bytes, onto `_requests`.
    void postBytes( const bool send, char* data, const std::size_t bytes,
                    const int peer )
    {
        std::size_t offset = 0;
        while ( offset < bytes )
        {
            const int chunk = static_cast<int>(
                std::min( static_cast<std::size_t>( INT_MAX ), bytes - offset ) );
            _requests.emplace_back();
            if ( send )
                MPI_Isend( data + offset, chunk, MPI_BYTE, peer, kTag, _comm,
                           &_requests.back() );
            else
                MPI_Irecv( data + offset, chunk, MPI_BYTE, peer, kTag, _comm,
                           &_requests.back() );
            offset += static_cast<std::size_t>( chunk );
        }
    }

    MPI_Comm _comm = MPI_COMM_NULL;
    int _rank = 0;
    int _size = 1;

    bool _built = false;
    std::size_t _num_export_element = 0;
    std::size_t _total_num_export = 0;
    std::size_t _total_num_import = 0;

    std::vector<int> _neighbors;
    std::vector<std::size_t> _num_export;
    std::vector<std::size_t> _num_import;
    std::vector<int> _send_counts;
    std::vector<int> _recv_counts;
    std::vector<MPI_Request> _requests;

    /// Exports per destination rank, length comm size, and its host copy.
    Kokkos::View<int*, MemorySpace> _rank_counts;
    Kokkos::View<int*, Kokkos::HostSpace> _rank_counts_host;
    /// Each rank's steering slot, `-1` if this rank exports nothing to it.
    Kokkos::View<int*, MemorySpace> _slot;
    Kokkos::View<int*, Kokkos::HostSpace> _slot_host;
    /// `(slot, block)` export counts, then their exclusive scan.
    Kokkos::View<int*, MemorySpace> _block_offsets;
    /// Local index of the element at each send position.
    Kokkos::View<int*, MemorySpace> _steering;
    Kokkos::View<char*, MemorySpace> _send_bytes;
    Kokkos::View<char*, MemorySpace> _recv_bytes;
};

} // namespace Beatnik

#endif // BEATNIK_FARFIELDCOMMPLAN_HPP
