# Rejected Optimizations

Optimizations that were implemented, measured, and not kept because they gave
no speedup. Check this list before proposing or implementing an optimization.
Each entry names the task where it was tried and the measurement that
rejected it.

- **Index the far-field adapter's near-field pair count.** Resolve every owned
  leaf's and near-field neighbour's key to its position in Canopy's
  `TreeBuilder::cells()` once, store the positions as a host CSR, and read
  `global_count` through them, reusing the index across `Migrate` evaluations
  and rebuilding it on every other. Tried in ff-evaluate-overheads T3 (rebuild
  by `std::lower_bound` over the `CellInfo` records) and T3a (rebuild by a
  key-to-position hash map, or by binary search over a flat key copy).
  `ff_diag_pair_count` median at icosphere level 5 np 1, HIP, `ncrit 8`:
  16.630 ms (`lower_bound`), 11.216 ms (hash rebuild), 18.561 ms (flat-key
  rebuild), against 5.992 ms for the per-evaluation key-to-count hash map
  (ff-evaluate-overheads T2). Most evaluations on the probe are `Rebalance`
  and rebuild the index, and even the hash rebuild costs about 2x the direct
  count there, so `Migrate` reuse cannot pay it back.
- **Thread the near-field pair count's lookups over the host threads.**
  `FmmParams::parallel_p2p_pair_count` ran the per-evaluation map's lookups
  in a `Kokkos::parallel_reduce` on the host execution space. It made the
  diagnostics phase slower (canopy_profiling O6), and ff-evaluate-overheads
  T3 deleted it.
