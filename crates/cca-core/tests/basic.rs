//! Core caching behaviour: rounding, pools, splitting, reuse, statistics and
//! snapshots. Expected values follow `CUDACachingAllocator.cpp`.

mod common;
use common::*;

use cca_core::testing::Harness;

#[test]
fn zero_size_returns_null_and_free_of_null_is_noop() {
    let h = harness();
    assert_eq!(h.allocator.malloc(0, 0, S0).unwrap(), 0);
    h.allocator.free(0).unwrap();
    assert_eq!(h.backend.counts().malloc, 0);
}

#[test]
fn small_allocation_rounds_to_512_and_takes_a_2mb_segment() {
    let h = harness();
    let p = h.alloc(1);
    let v = h.stats();
    assert_eq!(cur(&v.s.allocated_bytes), [512, 512, 0]);
    assert_eq!(cur(&v.s.requested_bytes), [1, 1, 0]);
    assert_eq!(cur(&v.s.reserved_bytes), [2 * MB as i64, 2 * MB as i64, 0]);
    assert_eq!(cur(&v.s.segment), [1, 1, 0]);
    assert_eq!(cur(&v.s.allocation), [1, 1, 0]);
    assert_eq!(cur(&v.s.active), [1, 1, 0]);
    // The rest of the segment is an inactive split block.
    assert_eq!(cur(&v.s.inactive_split), [1, 1, 0]);
    assert_eq!(v.inactive_split_bytes(), (2 * MB - 512) as i64);
    assert_eq!(v.s.num_device_alloc, 1);

    let snap = h.snapshot();
    assert_eq!(snap.len(), 1);
    assert_eq!(snap[0].address, p);
    assert!(!snap[0].is_large);
    assert_eq!(layout(&snap[0]), vec![(512, true), (2 * MB - 512, false)]);
    assert_eq!(snap[0].requested_size, 1);
    assert_eq!(snap[0].allocated_size, 512);
    assert_eq!(snap[0].active_size, 512);
}

#[test]
fn allocations_are_carved_from_the_same_small_segment() {
    let h = harness();
    let a = h.alloc(1000);
    let b = h.alloc(2000);
    assert_eq!(b, a + 1024, "1000 rounds to 1024");
    let c = h.alloc(512);
    assert_eq!(c, b + 2048);
    assert_eq!(h.backend.counts().malloc, 1);
    assert_eq!(h.stats().inactive_split(), 1);
    let snap = h.snapshot();
    assert_eq!(layout(&snap[0]), vec![(1024, true), (2048, true), (512, true), (2 * MB - 3584, false)]);
}

#[test]
fn freed_block_is_reused_and_neighbours_merge() {
    let h = harness();
    let a = h.alloc(1024);
    let b = h.alloc(1024);
    let c = h.alloc(1024);
    h.free(b);
    // b is an inactive split block between two allocations.
    assert_eq!(h.stats().inactive_split(), 2);
    assert_eq!(h.alloc(1000), b, "best fit picks the freed hole");
    h.free(b);
    h.free(a);
    // a and b merged.
    assert_eq!(layout(&h.snapshot()[0])[0], (2048, false));
    h.free(c);
    // The whole segment is one free block again.
    let snap = h.snapshot();
    assert_eq!(layout(&snap[0]), vec![(2 * MB, false)]);
    let v = h.stats();
    assert_eq!(v.inactive_split(), 0);
    assert_eq!(v.inactive_split_bytes(), 0);
    assert_eq!(v.allocated_bytes(), 0);
    assert_eq!(v.reserved_bytes(), 2 * MB as i64);
}

#[test]
fn best_fit_prefers_smallest_sufficient_block() {
    let h = harness();
    let ptrs: Vec<usize> = (0..6).map(|i| h.alloc(if i % 2 == 0 { 4096 } else { 512 })).collect();
    // Free the 4 KiB blocks at 0 and 4 and the 512 B block at 3: holes of
    // 4096 (0), 512+4096 = 4608 merged (3,4) and 4096+... keep it simple.
    h.free(ptrs[0]);
    h.free(ptrs[4]);
    // Holes: 4096 at ptrs[0], 4096 at ptrs[4]. Equal size: the lower
    // address wins, as the size key orders by pointer last.
    assert_eq!(h.alloc(4096), ptrs[0]);
    assert_eq!(h.alloc(4000), ptrs[4]);
}

#[test]
fn large_allocation_uses_20mb_segment_and_splits() {
    let h = harness();
    let p = h.alloc(MB + 1);
    let v = h.stats();
    let rounded = MB + 512;
    assert_eq!(cur(&v.s.allocated_bytes), [rounded as i64, 0, rounded as i64]);
    assert_eq!(cur(&v.s.reserved_bytes), [20 * MB as i64, 0, 20 * MB as i64]);
    let snap = h.snapshot();
    assert!(snap[0].is_large);
    assert_eq!(layout(&snap[0]), vec![(rounded, true), (20 * MB - rounded, false)]);
    // A second large allocation reuses the remainder.
    let q = h.alloc(2 * MB);
    assert_eq!(q, p + rounded);
    assert_eq!(h.backend.counts().malloc, 1);
}

#[test]
fn small_and_large_pools_are_separate() {
    let h = harness();
    h.alloc(MB); // exactly kSmallSize: small pool
    h.alloc(MB + 512); // large pool
    let v = h.stats();
    assert_eq!(cur(&v.s.segment), [2, 1, 1]);
    assert_eq!(cur(&v.s.reserved_bytes), [22 * MB as i64, 2 * MB as i64, 20 * MB as i64]);
}

#[test]
fn allocation_sizes_follow_cpp_rules() {
    // (request, expected segment size)
    let cases = [
        (1, 2 * MB),
        (MB, 2 * MB),
        (MB + 1, 20 * MB),
        (10 * MB - 1, 10 * MB), // rounds up to 10 MiB first
        (10 * MB - 513, 20 * MB),
        (10 * MB, 10 * MB),
        (10 * MB + 1, 12 * MB),
        (11 * MB, 12 * MB),
        (100 * MB + 3, 102 * MB),
    ];
    for (size, segment) in cases {
        let h = harness();
        h.alloc(size);
        assert_eq!(h.stats().reserved_bytes(), segment as i64, "request {size}");
    }
}

#[test]
fn remainder_of_one_mb_or_less_is_not_split_in_large_pool() {
    let h = harness();
    // 11 MiB -> 12 MiB segment, remainder exactly 1 MiB: not > kSmallSize.
    h.alloc(11 * MB);
    let snap = h.snapshot();
    assert_eq!(layout(&snap[0]), vec![(12 * MB, true)]);
    let v = h.stats();
    assert_eq!(v.allocated_bytes(), 12 * MB as i64, "the whole block is allocated");
    assert_eq!(v.requested_bytes(), 11 * MB as i64);
    assert_eq!(v.inactive_split(), 0);
}

#[test]
fn blocks_are_reused_only_on_their_own_stream() {
    let h = harness();
    let a = h.alloc_on(4096, S1);
    h.free(a);
    let b = h.alloc_on(4096, S2);
    assert_ne!(a, b);
    assert_eq!(h.backend.counts().malloc, 2, "each stream gets its own segment");
    assert_eq!(h.alloc_on(4096, S1), a);
}

#[test]
fn empty_cache_releases_only_unsplit_free_segments() {
    let h = harness();
    let a = h.alloc(4096);
    let big = h.alloc(30 * MB);
    h.free(big);
    assert_eq!(h.stats().reserved_bytes(), (2 + 30) as i64 * MB as i64);
    h.empty_cache();
    // The small segment still holds `a`.
    assert_eq!(h.stats().reserved_bytes(), 2 * MB as i64);
    assert_eq!(h.stats().s.num_device_free, 1);
    h.free(a);
    h.empty_cache();
    let v = h.stats();
    assert_eq!(v.reserved_bytes(), 0);
    assert_eq!(v.segments(), 0);
    assert_eq!(h.backend.live_mallocs(), 0);
    assert!(h.snapshot().is_empty());
}

#[test]
fn peak_and_reset_stats() {
    let h = harness();
    let a = h.alloc(MB);
    let b = h.alloc(MB);
    h.free(a);
    h.free(b);
    let v = h.stats();
    assert_eq!(v.s.allocated_bytes[0].peak, 2 * MB as i64);
    assert_eq!(v.s.allocated_bytes[0].allocated, 2 * MB as i64);
    assert_eq!(v.s.allocated_bytes[0].freed, 2 * MB as i64);
    assert_eq!(v.s.allocation[0].allocated, 2);
    h.allocator.reset_peak_stats(0).unwrap();
    assert_eq!(h.stats().s.allocated_bytes[0].peak, 0);
    assert_eq!(h.stats().s.reserved_bytes[0].peak, 2 * MB as i64, "peak resets to current");
    h.allocator.reset_accumulated_stats(0).unwrap();
    let v = h.stats();
    assert_eq!(v.s.allocated_bytes[0].allocated, 0);
    assert_eq!(v.s.allocated_bytes[0].freed, 0);
    assert_eq!(v.s.num_device_alloc, 0);
}

#[test]
fn free_of_unknown_pointer_is_an_error() {
    let h = harness();
    let p = h.alloc(512);
    assert!(h.allocator.free(p + 512).is_err());
    h.free(p);
    let err = h.allocator.free(p).unwrap_err().to_string();
    assert!(err.contains("invalid device pointer"), "{err}");
}

#[test]
fn snapshot_is_sorted_by_address_and_has_segment_metadata() {
    let h = harness();
    let mut ptrs = vec![];
    for size in [30 * MB, 512, 5 * MB, 25 * MB] {
        ptrs.push(h.alloc(size));
    }
    let snap = h.snapshot();
    assert_eq!(snap.len(), 4);
    assert!(snap.windows(2).all(|w| w[0].address < w[1].address));
    for seg in &snap {
        assert_eq!(seg.device, 0);
        assert_eq!(seg.stream, S0);
        assert_eq!(seg.total_size, seg.blocks.iter().map(|b| b.size).sum::<usize>());
        assert!(!seg.is_expandable);
    }
    let total: usize = snap.iter().map(|s| s.total_size).sum();
    assert_eq!(total as i64, h.stats().reserved_bytes());
    // Registration counters increase in segment creation order.
    let mut by_counter: Vec<_> = snap.iter().map(|s| (s.registration_counter, s.address)).collect();
    by_counter.sort();
    let addrs: Vec<usize> = by_counter.iter().map(|x| x.1).collect();
    let seg_of = |p: usize| snap.iter().find(|s| s.address <= p && p < s.address + s.total_size).unwrap().address;
    assert_eq!(addrs, ptrs.iter().map(|&p| seg_of(p)).collect::<Vec<_>>());
}

#[test]
fn cache_info_reports_largest_free_block() {
    let h = harness();
    let a = h.alloc(30 * MB);
    let b = h.alloc(4096);
    assert_eq!(h.allocator.cache_info(0, 1).unwrap(), 2 * MB - 4096);
    h.free(a);
    assert_eq!(h.allocator.cache_info(0, 1).unwrap(), 30 * MB);
    h.free(b);
    // Starting from 0, the free device memory is the initial guess.
    assert_eq!(h.allocator.cache_info(0, 0).unwrap(), 8 * GB - 32 * MB);
}

#[test]
fn base_allocation_spans_the_whole_segment() {
    let h = harness();
    let a = h.alloc(512);
    let b = h.alloc(512);
    assert_eq!(h.allocator.base_allocation(b).unwrap(), (a, 2 * MB));
}

#[test]
fn multiple_devices_are_independent() {
    let h = Harness::new(2, 8 * GB);
    let a = h.allocator.malloc(0, 4096, S0).unwrap();
    let b = h.allocator.malloc(1, 4096, S0).unwrap();
    assert_ne!(a, b);
    assert_eq!(h.allocator.device_stats(0).unwrap().allocated_bytes[0].current, 4096);
    assert_eq!(h.allocator.device_stats(1).unwrap().allocated_bytes[0].current, 4096);
    h.allocator.free(b).unwrap();
    assert_eq!(h.allocator.device_stats(1).unwrap().allocated_bytes[0].current, 0);
    assert_eq!(h.allocator.device_stats(0).unwrap().allocated_bytes[0].current, 4096);
    assert!(h.allocator.malloc(2, 1, S0).is_err());
    h.check();
}

#[test]
fn requested_size_is_tracked_separately_from_rounded_size() {
    let h = harness();
    let p = h.alloc(1500);
    assert_eq!(h.allocator.allocation_sizes(p).unwrap(), (1500, 1536));
    let v = h.stats();
    assert_eq!(v.requested_bytes(), 1500);
    assert_eq!(v.allocated_bytes(), 1536);
    assert_eq!(v.active_bytes(), 1536);
}

#[test]
fn profiler_usage_is_reported_per_alloc_and_free() {
    let h = harness();
    let p = h.alloc(512);
    h.free(p);
    assert_eq!(h.hooks.usage_reports.load(std::sync::atomic::Ordering::Relaxed), 2);
}
