//! Private pool checkpoints (`_cuda_getCheckpointState` /
//! `_cuda_setCheckpointPoolState`), `mallocWithAddress`, restoring
//! expandable segments, and IPC handles.

mod common;
use common::*;

use cca_core::testing::Harness;
use cca_core::types::{MempoolId, ShareableHandleType};

fn graph_with_allocations(h: &Harness, sizes: &[usize]) -> (Graph, Vec<usize>) {
    let g = Graph::capture_begin(h, S1, 7, None);
    let ptrs = sizes.iter().map(|&s| h.alloc_on(s, S1)).collect();
    g.capture_end(h);
    (g, ptrs)
}

#[test]
fn checkpoint_records_the_pool_layout() {
    let h = harness();
    let (g, p) = graph_with_allocations(&h, &[1000, 4096, 30 * MB]);
    h.free(p[1]);
    let state = h.allocator.checkpoint_state(0, g.pool).unwrap();
    assert_eq!(state.owner_id, g.pool);
    let mut segs: Vec<_> = state
        .segments
        .iter()
        .map(|s| (s.is_small, s.blocks.iter().map(|b| (b.size, b.allocated)).collect::<Vec<_>>()))
        .collect();
    segs.sort();
    assert_eq!(
        segs,
        vec![
            (false, vec![(30 * MB, true)]),
            // The freed block merged with the free remainder.
            (true, vec![(1024, true), (2 * MB - 1024, false)]),
        ]
    );
    assert!(h.allocator.checkpoint_state(0, MempoolId(0, 99)).is_err());
    h.free(p[0]);
    h.free(p[2]);
    g.reset(&h);
}

#[test]
fn restoring_a_checkpoint_frees_and_recreates_allocations() {
    let h = harness();
    let (g, p) = graph_with_allocations(&h, &[1000, 4096]);
    let state = h.allocator.checkpoint_state(0, g.pool).unwrap();

    // Diverge: free one allocation, make another in its place and one more.
    h.free(p[1]);
    let g2 = Graph::capture_begin(&h, S1, 8, Some(g.pool));
    let x = h.alloc_on(2048, S1);
    let y = h.alloc_on(512, S1);
    g2.capture_end(&h);
    let before = h.stats();

    let mut delta = h.allocator.set_checkpoint_state(0, &state).unwrap();
    delta.ptrs_freed.sort();
    let mut expect_freed = vec![p[0], x, y];
    expect_freed.sort();
    assert_eq!(delta.ptrs_freed, expect_freed);
    let mut created = delta.ptrs_allocated.clone();
    created.sort();
    assert_eq!(created, vec![p[0], p[1]]);
    h.allocator.check_invariants().unwrap();

    // The pool looks exactly like the checkpoint again.
    assert_eq!(h.allocator.checkpoint_state(0, g.pool).unwrap(), state);
    let after = h.stats();
    assert_eq!(after.allocations(), 2);
    assert_eq!(after.allocated_bytes(), 1024 + 4096);
    assert_eq!(after.reserved_bytes(), before.reserved_bytes());
    // Restored allocations are live in the pointer map.
    assert_eq!(h.allocator.allocation_sizes(p[1]).unwrap().1, 4096);
    assert!(!h.allocator.owns(x) || created.contains(&x));
    h.free(p[0]);
    h.free(p[1]);
    g2.reset(&h);
    g.reset(&h);
}

#[test]
fn checkpoint_of_a_freeable_pool_cannot_be_restored() {
    let h = harness();
    let (g, p) = graph_with_allocations(&h, &[4096]);
    let state = h.allocator.checkpoint_state(0, g.pool).unwrap();
    g.reset(&h);
    // The pool is freeable but kept alive by the live allocation.
    assert!(h.allocator.set_checkpoint_state(0, &state).is_err());
    h.free(p[0]);
}

#[test]
fn malloc_with_address_carves_the_requested_range() {
    let h = harness();
    let seg = h.alloc(30 * MB);
    h.free(seg);
    let addr = seg + 8 * MB;
    let p = h.allocator.malloc_with_address(0, 4 * MB, S0, addr).unwrap();
    assert_eq!(p, addr);
    h.allocator.check_invariants().unwrap();
    // The synthetic prefix allocation is freed again.
    let v = h.stats();
    assert_eq!((v.allocations(), v.allocated_bytes()), (1, 4 * MB as i64));
    let snap = h.snapshot();
    assert_eq!(layout(&snap[0]), vec![(8 * MB, false), (4 * MB, true), (18 * MB, false)]);
    h.free(p);
    assert_eq!(layout(&h.snapshot()[0]), vec![(30 * MB, false)]);
}

#[test]
fn malloc_with_address_at_a_block_start_and_failures() {
    let h = harness();
    let seg = h.alloc(30 * MB);
    h.free(seg);
    let p = h.allocator.malloc_with_address(0, 30 * MB, S0, seg).unwrap();
    assert_eq!(p, seg);
    // The range is taken now.
    let err = h.allocator.malloc_with_address(0, 512, S0, seg + 4 * MB).unwrap_err();
    assert_eq!(err.to_string(), format!("Could not allocate CUDA storage at exact address {:#x}", seg + 4 * MB));
    // Unaligned addresses are rejected.
    assert!(h.allocator.malloc_with_address(0, 512, S0, seg + 3).is_err());
    h.free(p);
    // No cached memory on another stream.
    assert!(h.allocator.malloc_with_address(0, 512, S1, seg).is_err());
    h.check();
}

#[test]
fn malloc_with_address_trace_is_tagged() {
    let h = harness();
    h.allocator.record_history(true, None, 100, cca_core::types::RecordContext::Never, false, &[]).unwrap();
    let seg = h.alloc(30 * MB);
    h.free(seg);
    h.allocator.malloc_with_address(0, 4 * MB, S0, seg + 2 * MB).unwrap();
    let trace = h.allocator.snapshot(MempoolId::DEFAULT, true).device_traces.remove(0);
    let tagged: Vec<_> =
        trace.iter().filter(|e| e.internal_metadata == "mallocWithAddress").map(|e| (e.action, e.size)).collect();
    use cca_core::trace::TraceAction::*;
    // The prefix's synthetic malloc/free pair and the requested allocation.
    assert_eq!(tagged, vec![(Alloc, 2 * MB), (Alloc, 4 * MB), (FreeRequested, 2 * MB), (FreeCompleted, 2 * MB)]);
    assert!(trace.iter().all(|e| e.user_metadata.is_empty()));
}

/// The reservation of a large-pool expandable segment on an 8 GiB device:
/// 9/8 of the memory, rounded up to whole 20 MiB segments.
const RESERVE: usize = (9 * GB).div_ceil(20 * MB) * 20 * MB;

fn expandable() -> Harness {
    Harness::with_config(1, 8 * GB, |s| s.expandable_segments = true)
}

#[test]
fn restore_expandable_segment_recreates_mapped_ranges() {
    let h = expandable();
    let reserve = RESERVE;
    let addr = 0x7000_0000_0000;
    h.backend.script_reserve_addresses([addr]);
    h.allocator
        .restore_expandable_segment(
            0,
            S0,
            MempoolId::DEFAULT,
            false,
            addr,
            reserve,
            20 * MB,
            ShareableHandleType::Unspecified,
            &[(0, 40 * MB), (100 * MB, 20 * MB)],
        )
        .unwrap();
    h.allocator.check_invariants().unwrap();
    assert_eq!(h.stats().reserved_bytes(), 60 * MB as i64);
    assert!(h.allocator.has_allocated_expandable_segments(0).unwrap());
    // Restored ranges are free cached memory: an allocation lands in them.
    let p = h.alloc(40 * MB);
    assert_eq!(p, addr);
    let q = h.alloc(20 * MB);
    assert_eq!(q, addr + 100 * MB);
    h.free(p);
    h.free(q);
    h.empty_cache();
    assert_eq!(h.backend.live_physical_handles(), 0);
}

#[test]
fn restore_expandable_segment_validates_its_arguments() {
    let h = expandable();
    let r = |pool, small, seg_size, ranges: &[(usize, usize)]| {
        h.allocator
            .restore_expandable_segment(
                0,
                S0,
                pool,
                small,
                0x7000_0000_0000,
                RESERVE,
                seg_size,
                ShareableHandleType::Unspecified,
                ranges,
            )
            .unwrap_err()
            .to_string()
    };
    assert!(r(MempoolId(0, 5), false, 20 * MB, &[(0, 20 * MB)]).contains("no live memory pool"));
    assert!(r(MempoolId::DEFAULT, true, 20 * MB, &[(0, 2 * MB)]).contains("small-pool expandable segment"));
    assert!(r(MempoolId::DEFAULT, false, 20 * MB, &[]).contains("at least one mapped range"));
    assert!(r(MempoolId::DEFAULT, false, 20 * MB, &[(0, 10 * MB)]).contains("not aligned"));
    assert!(r(MempoolId::DEFAULT, false, 20 * MB, &[(0, 20 * MB), (20 * MB, 20 * MB)]).contains("non-adjacent"));
    assert!(r(MempoolId::DEFAULT, false, 7 * MB, &[(0, 7 * MB)]).contains("cannot be made of"));
    let shared = h
        .allocator
        .restore_expandable_segment(
            0,
            S0,
            MempoolId::DEFAULT,
            false,
            0x7000_0000_0000,
            RESERVE,
            20 * MB,
            ShareableHandleType::PosixFd,
            &[(0, 20 * MB)],
        )
        .unwrap_err()
        .to_string();
    assert!(shared.contains("TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC"), "{shared}");
    // Nothing leaked from the failed attempts.
    assert_eq!(h.backend.live_reservations(), 0);
    let plain = harness();
    assert!(plain
        .allocator
        .restore_expandable_segment(
            0,
            S0,
            MempoolId::DEFAULT,
            false,
            0x7000_0000_0000,
            RESERVE,
            20 * MB,
            ShareableHandleType::Unspecified,
            &[(0, 20 * MB)]
        )
        .is_err());
}

#[test]
fn ipc_handle_of_a_cuda_malloc_segment() {
    let h = harness();
    let a = h.alloc(1000);
    let b = h.alloc(4096);
    let handle = h.allocator.share_ipc_handle(b).unwrap();
    assert_eq!(handle.offset, b - a, "offset from the segment base");
    assert_eq!(handle.handle.len(), 2 + 64);
    assert_eq!(&handle.handle[..2], &[3, b'c']);

    let m1 = h.allocator.ipc_dev_ptr(0, &handle.handle).unwrap();
    let m2 = h.allocator.ipc_dev_ptr(0, &handle.handle).unwrap();
    assert_eq!(m1.ptr(), m2.ptr());
    assert_eq!(h.backend.counts().ipc_open, 1, "mappings of one handle are shared");
    drop(m1);
    assert_eq!(h.backend.counts().ipc_close, 0);
    drop(m2);
    assert_eq!(h.backend.counts().ipc_close, 1);
    // A legacy bare 64-byte handle is accepted too.
    let m3 = h.allocator.ipc_dev_ptr(0, &handle.handle[2..]).unwrap();
    drop(m3);
    assert_eq!(h.backend.counts().ipc_close, 2);
    h.free(a);
    h.free(b);
}

#[test]
fn ipc_rejects_malformed_and_future_handles() {
    let h = harness();
    assert!(h.allocator.ipc_dev_ptr(0, &[3]).is_err());
    let err = h.allocator.ipc_dev_ptr(0, &[9, b'c']).unwrap_err().to_string();
    assert!(err.contains("future version of torch"), "{err}");
    assert!(h.allocator.ipc_dev_ptr(0, &[3, b'x', 0, 0]).is_err());
    assert!(h.allocator.ipc_dev_ptr(0, &[3, b'c', 0, 0]).is_err());
}

#[test]
fn ipc_handle_of_an_expandable_segment() {
    let h = expandable();
    h.backend.set_handle_type(ShareableHandleType::PosixFd);
    let a = h.alloc(30 * MB);
    let b = h.alloc(10 * MB);
    let handle = h.allocator.share_ipc_handle(b).unwrap();
    assert_eq!(&handle.handle[..2], &[3, b'e']);
    let handles_before = h.backend.live_physical_handles();
    let m = h.allocator.ipc_dev_ptr(0, &handle.handle).unwrap();
    assert_ne!(m.ptr(), 0);
    // Only the pages covering b are shared: [20 MiB, 40 MiB) of the segment.
    assert_eq!(handle.offset, 10 * MB);
    assert_eq!(h.backend.live_physical_handles(), handles_before + 1);
    drop(m);
    assert_eq!(h.backend.live_physical_handles(), handles_before);
    h.free(a);
    h.free(b);
    h.empty_cache();
    assert_eq!(h.backend.live_physical_handles(), 0);
    assert_eq!(h.backend.live_reservations(), 0);
}

#[test]
fn sharing_an_expandable_segment_needs_shareable_handles() {
    let h = expandable();
    let a = h.alloc(30 * MB);
    assert!(h.allocator.share_ipc_handle(a).is_err());
    h.free(a);
}
