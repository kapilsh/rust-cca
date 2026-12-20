//! CUDA graph capture: private pools, frees deferred by capture, stream
//! reuse inside a capture and conditional (child) captures.

mod common;
use common::*;

use std::sync::Arc;

use cca_core::backend::{Backend, CaptureStatus};
use cca_core::capture::CaptureRegistration;
use cca_core::testing::Harness;
use cca_core::types::{GraphNode, MempoolId, StreamHandle};

fn pool_reserved(h: &Harness, pool: MempoolId) -> i64 {
    h.allocator.device_stats(0).unwrap().reserved_bytes_by_private_pools.get(&pool).map_or(0, |a| a[0].current)
}

#[test]
fn capture_allocates_from_a_private_pool() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    let p = h.alloc_on(4096, S1);
    // An eager allocation on a stream outside the capture uses the default pool.
    let q = h.alloc_on(4096, S2);
    assert_eq!(g.capture_end(&h), 0);

    let snap = h.snapshot();
    let seg_of = |ptr: usize| snap.iter().find(|s| s.address <= ptr && ptr < s.address + s.total_size).unwrap();
    assert_eq!(seg_of(p).owner_private_pool_id, g.pool);
    assert_eq!(seg_of(q).owner_private_pool_id, MempoolId::DEFAULT);
    assert_eq!(pool_reserved(&h, g.pool), 2 * MB as i64);
    // cudaMalloc runs in relaxed capture mode whenever the *current* stream
    // captures, as in C++: both segments here.
    assert_eq!(h.backend.counts().relaxed_capture, 2);
    // A pool snapshot shows only the pool's segments.
    let pool_snap = h.allocator.snapshot(g.pool, false).segments;
    assert_eq!(pool_snap.len(), 1);
    assert_eq!(pool_snap[0].address, seg_of(p).address);
    h.free(q);
    h.free(p);
}

#[test]
fn private_pool_memory_is_not_used_eagerly_and_is_released_after_reset() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    let p = h.alloc_on(30 * MB, S1);
    h.free(p);
    g.capture_end(&h);

    // The freed block stays in the graph's pool.
    let q = h.alloc_on(30 * MB, S1);
    assert_ne!(q, p);
    h.free(q);
    h.empty_cache();
    assert_eq!(pool_reserved(&h, g.pool), 30 * MB as i64, "a live graph keeps its pool");
    assert_eq!(h.allocator.pool_use_count(0, g.pool).unwrap(), 1);

    g.reset(&h);
    assert_eq!(h.allocator.pool_use_count(0, g.pool).unwrap(), 0);
    h.empty_cache();
    assert_eq!(pool_reserved(&h, g.pool), 0);
    assert!(h.allocator.pool_use_count(0, g.pool).is_err(), "the pool is deleted once empty");
    assert_eq!(h.stats().reserved_bytes(), 0);
}

#[test]
fn outputs_alive_after_reset_keep_the_pool() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    let out = h.alloc_on(4096, S1);
    g.capture_end(&h);
    g.reset(&h);
    h.empty_cache();
    assert_eq!(pool_reserved(&h, g.pool), 2 * MB as i64, "the segment holds a live output");
    assert_eq!(h.allocator.pool_use_count(0, g.pool).unwrap(), 0);
    h.free(out);
    h.empty_cache();
    assert!(h.allocator.pool_use_count(0, g.pool).is_err());
}

#[test]
fn graphs_can_share_a_pool() {
    let h = harness();
    let g1 = Graph::capture_begin(&h, S1, 7, None);
    let a = h.alloc_on(4096, S1);
    h.free(a);
    g1.capture_end(&h);

    let g2 = Graph::capture_begin(&h, S1, 8, Some(g1.pool));
    assert_eq!(h.allocator.pool_use_count(0, g1.pool).unwrap(), 2);
    // The second capture reuses the first one's freed block.
    assert_eq!(h.alloc_on(4096, S1), a);
    h.free(a);
    g2.capture_end(&h);
    g1.reset(&h);
    h.empty_cache();
    assert_eq!(pool_reserved(&h, g1.pool), 2 * MB as i64, "still used by g2");
    g2.reset(&h);
    h.empty_cache();
    assert_eq!(pool_reserved(&h, g1.pool), 0);
}

#[test]
fn free_with_stream_uses_is_deferred_until_capture_ends() {
    let h = harness();
    let p = h.alloc_on(4096, S1);
    // A use on S2 recorded before the capture.
    h.backend.launch(stream(S2));
    h.allocator.record_stream(p, stream(S2)).unwrap();

    let g = Graph::capture_begin(&h, S1, 7, None);
    h.free(p);
    // No events can be recorded during capture: the free is deferred.
    assert_eq!(h.backend.counts().event_record, 0);
    assert_eq!(h.stats().active_bytes(), 4096);
    g.capture_end(&h);

    // The next eager allocation inserts events for the pre-capture use.
    h.alloc_on(512, S0);
    assert_eq!(h.backend.counts().event_record, 1);
    assert_eq!(h.stats().active_bytes(), 4096 + 512);
    h.backend.complete(stream(S2));
    h.alloc_on(512, S0);
    assert_eq!(h.stats().active_bytes(), 1024);
    g.reset(&h);
}

#[test]
fn stream_uses_recorded_during_capture_need_no_events() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    let p = h.alloc_on(4096, S1);
    h.allocator.record_stream(p, stream(S2)).unwrap();
    h.free(p);
    g.capture_end(&h);
    // Capture-time uses are complete once the capture ends.
    h.alloc_on(512, S0);
    assert_eq!(h.backend.counts().event_record, 0);
    assert_eq!(h.stats().active_bytes(), 512);
    g.reset(&h);
}

#[test]
fn record_stream_reuse_frees_blocks_the_graph_orders_after() {
    let h = Harness::with_config(1, 8 * GB, |s| s.graph_capture_record_stream_reuse = true);
    let g = Graph::capture_begin(&h, S1, 7, None);
    // S2 joins the capture (forked from S1).
    h.backend.begin_capture(0, S2, 7, cca_core::types::GraphHandle(7));
    h.backend.add_node(0, S1, GraphNode(1), &[]);
    h.backend.add_node(0, S2, GraphNode(2), &[GraphNode(1)]);

    let p = h.alloc_on(4096, S1);
    h.allocator.record_stream(p, stream(S2)).unwrap();
    h.free(p);
    // Free markers are the terminals of S1 and S2: nodes 1 and 2.
    // Before the graph joins S2 back into S1, the block cannot be reused.
    let q = h.alloc_on(4096, S1);
    assert_ne!(q, p);
    h.free(q);

    // Join: a node on S1 depending on both markers.
    h.backend.add_node(0, S1, GraphNode(3), &[GraphNode(1), GraphNode(2)]);
    let r = h.alloc_on(4096, S1);
    assert_eq!(r, p, "the graph orders all later work after the block's last uses");
    h.free(r);
    h.backend.end_capture(0, S2);
    g.capture_end(&h);
    g.reset(&h);
}

#[test]
fn without_record_stream_reuse_capture_frees_wait_for_capture_end() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    h.backend.begin_capture(0, S2, 7, cca_core::types::GraphHandle(7));
    let p = h.alloc_on(4096, S1);
    h.allocator.record_stream(p, stream(S2)).unwrap();
    h.free(p);
    h.backend.add_node(0, S1, GraphNode(3), &[]);
    assert_ne!(h.alloc_on(4096, S1), p);
    h.backend.end_capture(0, S2);
    g.capture_end(&h);
    g.reset(&h);
}

/// A conditional child capture as `begin_capture_to_conditional_node` sets
/// it up: the pool is re-routed to the child capture.
fn begin_child(h: &Harness, g: &Graph, child: StreamHandle, child_id: u64) {
    h.allocator.end_allocate_to_pool(0, g.pool).unwrap();
    let backend = h.backend.clone();
    let filter = Arc::new(move |s: StreamHandle| {
        let info = backend.stream_capture_info(0, s).unwrap();
        info.status == CaptureStatus::Active && info.id == child_id
    });
    h.allocator.begin_allocate_to_pool(0, g.pool, filter).unwrap();
    h.allocator.release_pool(0, g.pool).unwrap();
    h.backend.begin_capture(0, child, child_id, cca_core::types::GraphHandle(child_id as usize));
    h.hooks.set_current_stream(0, child);
    let reg = CaptureRegistration {
        capture_id: child_id,
        parent_capture_id: Some(g.capture_id),
        primary_stream: child,
        parent_dependency_stream: g.stream,
    };
    h.allocator.mark_capture_begin(0, Some(&reg)).unwrap();
}

/// `end_capture_to_conditional_node`, routing the pool back to the parent.
fn end_child(h: &Harness, g: &Graph, child: StreamHandle, child_id: u64) -> usize {
    h.backend.end_capture(0, child);
    let invalid = h.allocator.mark_capture_end(0, Some(child_id)).unwrap();
    h.allocator.end_allocate_to_pool(0, g.pool).unwrap();
    let backend = h.backend.clone();
    let parent_id = g.capture_id;
    let filter = Arc::new(move |s: StreamHandle| {
        let info = backend.stream_capture_info(0, s).unwrap();
        info.status == CaptureStatus::Active && info.id == parent_id
    });
    h.allocator.begin_allocate_to_pool(0, g.pool, filter).unwrap();
    h.allocator.release_pool(0, g.pool).unwrap();
    h.hooks.set_current_stream(0, g.stream);
    invalid
}

#[test]
fn child_capture_reuses_parent_stream_blocks() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    let p = h.alloc_on(4096, S1);
    h.free(p);
    begin_child(&h, &g, S2, 8);
    // The child's stream aliases the parent's stream for block reuse.
    let q = h.alloc_on(4096, S2);
    assert_eq!(q, p);
    h.free(q);
    assert_eq!(end_child(&h, &g, S2, 8), 0);
    assert_eq!(h.allocator.pool_use_count(0, g.pool).unwrap(), 1, "re-routing takes no extra reference");
    assert_eq!(g.capture_end(&h), 0);
    g.reset(&h);
}

#[test]
fn freeing_a_parent_allocation_in_a_child_capture_is_invalid() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    let parent_alloc = h.alloc_on(4096, S1);
    begin_child(&h, &g, S2, 8);
    let child_alloc = h.alloc_on(4096, S2);
    h.free(parent_alloc); // freed while the child (current stream S2) captures
    let invalid = end_child(&h, &g, S2, 8);
    assert_eq!(invalid, 1);
    // A child allocation freed by the parent is fine: it now belongs to it.
    h.free(child_alloc);
    // The child's count was added to the parent's.
    assert_eq!(g.capture_end(&h), 1);
    g.reset(&h);
}

#[test]
fn is_capture_context_follows_the_current_stream() {
    let h = harness();
    assert!(!h.allocator.is_capture_context(0).unwrap());
    let g = Graph::capture_begin(&h, S1, 7, None);
    assert!(h.allocator.is_capture_context(0).unwrap());
    h.hooks.set_current_stream(0, S2);
    assert!(!h.allocator.is_capture_context(0).unwrap());
    h.hooks.set_current_stream(0, S1);
    g.capture_end(&h);
    assert!(!h.allocator.is_capture_context(0).unwrap());
    g.reset(&h);
}

#[test]
fn allocation_stream_info_reports_capture() {
    let h = harness();
    let g = Graph::capture_begin(&h, S1, 7, None);
    let p = h.alloc_on(4096, S1);
    g.capture_end(&h);
    let q = h.alloc_on(4096, S2);
    let info = h.allocator.allocation_stream_info(p).unwrap();
    assert_eq!((info.stream, info.capture_id, info.is_private_pool), (S1, 7, true));
    let info = h.allocator.allocation_stream_info(q).unwrap();
    assert_eq!((info.stream, info.capture_id, info.is_private_pool), (S2, 0, false));
    assert!(h.allocator.allocation_stream_info(0).is_none());
    h.free(p);
    h.free(q);
    g.reset(&h);
}

#[test]
fn empty_cache_during_capture_leaves_default_pool_alone() {
    let h = harness();
    let a = h.alloc_on(30 * MB, S0);
    h.free(a);
    let g = Graph::capture_begin(&h, S1, 7, None);
    h.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    assert_eq!(h.stats().reserved_bytes(), 30 * MB as i64, "no cudaFree during capture");
    g.capture_end(&h);
    h.empty_cache();
    assert_eq!(h.stats().reserved_bytes(), 0);
    g.reset(&h);
}

#[test]
fn oom_during_capture_does_not_free_cached_blocks() {
    let h = Harness::new(1, 64 * MB);
    let a = h.alloc_on(40 * MB, S0);
    h.free(a);
    let g = Graph::capture_begin(&h, S1, 7, None);
    let err = h.allocator.malloc(0, 40 * MB, S1).unwrap_err();
    assert!(err.oom().is_some());
    assert_eq!(h.stats().reserved_bytes(), 40 * MB as i64);
    g.capture_end(&h);
    g.reset(&h);
    h.check();
}
