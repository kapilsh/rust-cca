//! Cross-stream use (`recordStream`) and the events that delay frees.

mod common;
use common::*;

use cca_core::types::MempoolId;

#[test]
fn free_waits_for_recorded_stream() {
    let h = harness();
    let p = h.alloc_on(4096, S1);
    h.backend.launch(stream(S2));
    h.allocator.record_stream(p, stream(S2)).unwrap();
    h.free(p);

    // Freed by the client, but in use by S2: allocated drops, active stays.
    let v = h.stats();
    assert_eq!(v.allocated_bytes(), 0);
    assert_eq!(v.allocations(), 0);
    assert_eq!(v.active_bytes(), 4096);
    assert_eq!(h.allocator.device(0).unwrap().pending_events(), 1);
    let snap = h.snapshot();
    assert!(!snap[0].blocks[0].allocated && snap[0].blocks[0].active);
    assert_eq!(snap[0].active_size, 4096);

    // While S2 is busy the block cannot be handed out again.
    let q = h.alloc_on(4096, S1);
    assert_ne!(q, p);
    h.free(q);

    // Once S2's work completes, the next allocation reclaims the block.
    h.backend.complete(stream(S2));
    let r = h.alloc_on(4096, S1);
    assert_eq!(r, p);
    assert_eq!(h.allocator.device(0).unwrap().pending_events(), 0);
    assert_eq!(h.allocator.cached_events(0), 1, "the event went back to the pool");
}

#[test]
fn use_on_the_allocation_stream_needs_no_event() {
    let h = harness();
    let p = h.alloc_on(4096, S1);
    h.allocator.record_stream(p, stream(S1)).unwrap();
    h.free(p);
    assert_eq!(h.allocator.device(0).unwrap().pending_events(), 0);
    assert_eq!(h.backend.counts().event_record, 0);
    assert_eq!(h.alloc_on(4096, S1), p);
}

#[test]
fn block_is_freed_only_when_all_streams_complete() {
    let h = harness();
    let p = h.alloc_on(4096, S0);
    for s in [S1, S2] {
        h.backend.launch(stream(s));
        h.allocator.record_stream(p, stream(s)).unwrap();
    }
    h.free(p);
    assert_eq!(h.allocator.device(0).unwrap().pending_events(), 2);
    h.backend.complete(stream(S1));
    h.alloc_on(512, S1); // any allocation processes events
    assert_eq!(h.allocator.device(0).unwrap().pending_events(), 1);
    assert_eq!(h.stats().active_bytes(), 4096 + 512);
    h.backend.complete(stream(S2));
    h.alloc_on(512, S1);
    assert_eq!(h.allocator.device(0).unwrap().pending_events(), 0);
    assert_eq!(h.stats().active_bytes(), 1024);
    h.check();
}

#[test]
fn empty_cache_synchronizes_pending_events() {
    let h = harness();
    let p = h.alloc_on(30 * MB, S0);
    h.backend.launch(stream(S1));
    h.allocator.record_stream(p, stream(S1)).unwrap();
    h.free(p);
    let before = h.stats().s.num_sync_all_streams;
    h.empty_cache();
    let v = h.stats();
    assert_eq!(v.s.num_sync_all_streams, before + 1);
    assert_eq!(h.backend.counts().event_synchronize, 1);
    assert_eq!(v.reserved_bytes(), 0, "the block was freed and its segment released");
}

#[test]
fn streams_are_processed_independently() {
    let h = harness();
    let a = h.alloc_on(4096, S0);
    let b = h.alloc_on(8192, S0);
    h.backend.launch(stream(S1));
    h.backend.launch(stream(S2));
    h.allocator.record_stream(a, stream(S1)).unwrap();
    h.allocator.record_stream(b, stream(S2)).unwrap();
    h.free(a);
    h.free(b);
    h.backend.complete(stream(S2));
    // S1 is still busy; that must not hold up S2's block.
    // b merged with the free tail, so the next allocation lands on it.
    assert_eq!(h.alloc_on(512, S0), b);
    assert_eq!(h.allocator.device(0).unwrap().pending_events(), 1);
    assert_eq!(h.stats().active_bytes(), 4096 + 512);
    assert_eq!(layout(&h.snapshot()[0])[..2], [(4096, false), (512, true)]);
}

#[test]
fn oom_recovery_synchronizes_and_frees_pending_blocks() {
    let h = cca_core::testing::Harness::new(1, 64 * MB);
    let p = h.alloc_on(40 * MB, S0);
    h.backend.launch(stream(S1));
    h.allocator.record_stream(p, stream(S1)).unwrap();
    h.free(p);
    // 40 MiB cached but pending; a 40 MiB request on another stream cannot
    // fit next to it, so the allocator releases cached memory and retries.
    let q = h.allocator.malloc(0, 40 * MB, S2).unwrap();
    let v = h.stats();
    assert_eq!(v.s.num_alloc_retries, 1);
    assert_eq!(v.s.num_sync_all_streams, 1);
    assert_eq!(v.reserved_bytes(), 40 * MB as i64);
    h.allocator.free(q).unwrap();
    h.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    h.check();
}

#[test]
fn record_stream_of_null_pointer_is_ignored() {
    let h = harness();
    h.allocator.record_stream(0, stream(S1)).unwrap();
}
