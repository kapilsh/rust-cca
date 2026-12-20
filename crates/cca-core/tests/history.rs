//! Trace history (`_record_memory_history`), contexts, metadata, trace
//! trackers and annotations.

mod common;
use common::*;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cca_core::testing::Harness;
use cca_core::trace::{ThreadTraceState, TraceAction, TraceEntry};
use cca_core::types::{Context, ContextRecorder, MempoolId, RecordContext};

fn trace(h: &Harness) -> Vec<TraceEntry> {
    h.allocator.snapshot(MempoolId::DEFAULT, true).device_traces.remove(0)
}

fn actions(h: &Harness) -> Vec<TraceAction> {
    trace(h).iter().map(|e| e.action).collect()
}

/// A recorder returning increasing integers, counting its calls.
fn counting_recorder() -> (ContextRecorder, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let rec: ContextRecorder = Arc::new(move || {
        let n = c.fetch_add(1, Ordering::Relaxed);
        Some(Arc::new(n) as Context)
    });
    (rec, calls)
}

fn ctx_value(c: &Option<Context>) -> Option<usize> {
    c.as_ref().map(|c| *c.downcast_ref::<usize>().unwrap())
}

#[test]
fn history_is_off_by_default() {
    let h = harness();
    let p = h.alloc(512);
    h.free(p);
    assert!(trace(&h).is_empty());
    assert!(!h.allocator.is_history_enabled(0).unwrap());
}

#[test]
fn records_alloc_free_and_segment_events() {
    let h = harness();
    h.allocator.record_history(true, None, 100, RecordContext::Never, false, &[]).unwrap();
    let p = h.alloc(1000);
    h.free(p);
    h.empty_cache();
    use TraceAction::*;
    assert_eq!(actions(&h), vec![SegmentAlloc, Alloc, FreeRequested, FreeCompleted, SegmentFree]);
    let t = trace(&h);
    assert_eq!((t[0].addr, t[0].size), (p, 2 * MB));
    // Alloc and free entries carry the requested size.
    assert_eq!((t[1].addr, t[1].size), (p, 1000));
    assert_eq!(t[2].size, 1000);
    assert_eq!(t[3].size, 1000);
    assert_eq!(t[4].size, 2 * MB);
    assert!(t.iter().all(|e| e.device == 0 && e.time_us > 0 && e.compile_context == "N/A"));
}

#[test]
fn snapshot_records_a_snapshot_entry_with_total_active() {
    let h = harness();
    h.allocator.record_history(true, None, 100, RecordContext::Never, false, &[]).unwrap();
    let _p = h.alloc(4096);
    h.allocator.snapshot(MempoolId::DEFAULT, false);
    let t = trace(&h);
    let snap = t.last().unwrap();
    assert_eq!(snap.action, TraceAction::Snapshot);
    assert_eq!((snap.addr, snap.size, snap.stream), (0, 4096, S0));
}

#[test]
fn ring_buffer_keeps_the_latest_entries() {
    let h = harness();
    h.allocator.record_history(true, None, 4, RecordContext::Never, false, &[]).unwrap();
    for _ in 0..3 {
        let p = h.alloc(512);
        h.free(p);
    }
    use TraceAction::*;
    // 1 segment alloc + 3 * (alloc, free requested, free completed); last 4.
    assert_eq!(actions(&h), vec![FreeCompleted, Alloc, FreeRequested, FreeCompleted]);
}

#[test]
fn skip_actions_are_not_recorded_but_trackers_still_see_them() {
    let h = harness();
    let seen = Arc::new(Mutex::new(vec![]));
    let s = seen.clone();
    h.allocator.attach_trace_tracker(Arc::new(move |e: &TraceEntry| s.lock().unwrap().push(e.action)));
    let skip = vec!["free_requested".to_string(), "segment_alloc".to_string()];
    h.allocator.record_history(true, None, 100, RecordContext::Never, false, &skip).unwrap();
    let p = h.alloc(512);
    h.free(p);
    use TraceAction::*;
    assert_eq!(*seen.lock().unwrap(), vec![SegmentAlloc, Alloc, FreeRequested, FreeCompleted]);
    assert_eq!(actions(&h), vec![Alloc, FreeCompleted]);
}

#[test]
fn unknown_skip_action_is_rejected() {
    let h = harness();
    let err = h.allocator.record_history(true, None, 10, RecordContext::Never, false, &["bogus".into()]);
    assert!(err.unwrap_err().to_string().contains("Unknown TraceEntry action: bogus"));
}

#[test]
fn trackers_work_without_history() {
    let h = harness();
    let n = Arc::new(AtomicUsize::new(0));
    let c = n.clone();
    h.allocator.attach_trace_tracker(Arc::new(move |_| {
        c.fetch_add(1, Ordering::Relaxed);
    }));
    let p = h.alloc(512);
    h.free(p);
    assert_eq!(n.load(Ordering::Relaxed), 4);
    assert!(trace(&h).is_empty());
}

#[test]
fn disabling_clears_history_and_clear_flag_clears_it() {
    let h = harness();
    h.allocator.record_history(true, None, 100, RecordContext::Never, false, &[]).unwrap();
    h.alloc(512);
    assert!(!trace(&h).is_empty());
    h.allocator.record_history(true, None, 100, RecordContext::Never, true, &[]).unwrap();
    assert!(trace(&h).is_empty());
    h.alloc(512);
    h.allocator.record_history(false, None, 100, RecordContext::Never, false, &[]).unwrap();
    assert!(trace(&h).is_empty());
}

#[test]
fn context_levels_control_when_the_recorder_runs() {
    // State: allocations only; their trace entries do not carry it.
    let h = harness();
    let (rec, calls) = counting_recorder();
    h.allocator.record_history(true, Some(rec), 100, RecordContext::State, false, &[]).unwrap();
    let p = h.alloc(512);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(ctx_value(&h.allocator.context_for_pointer(p)), Some(0));
    h.free(p);
    assert_eq!(calls.load(Ordering::Relaxed), 1, "frees gather nothing at State");
    assert!(trace(&h).iter().all(|e| e.context.is_none()));

    // Alloc: trace entries carry the allocation's context, frees reuse it.
    let h = harness();
    let (rec, calls) = counting_recorder();
    h.allocator.record_history(true, Some(rec), 100, RecordContext::Alloc, false, &[]).unwrap();
    let p = h.alloc(512);
    h.free(p);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let t = trace(&h);
    assert!(t.iter().all(|e| ctx_value(&e.context) == Some(0)), "segment, alloc and frees share it");

    // All: frees gather their own.
    let h = harness();
    let (rec, calls) = counting_recorder();
    h.allocator.record_history(true, Some(rec), 100, RecordContext::All, false, &[]).unwrap();
    let p = h.alloc(512);
    h.free(p);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    let t = trace(&h);
    let ctxs: Vec<_> = t.iter().map(|e| ctx_value(&e.context)).collect();
    assert_eq!(ctxs, vec![Some(0), Some(0), Some(1), Some(1)]);
}

#[test]
fn recorder_is_required_unless_never() {
    let h = harness();
    assert!(h.allocator.record_history(true, None, 10, RecordContext::State, false, &[]).is_err());
}

#[test]
fn snapshot_blocks_carry_allocation_contexts() {
    let h = harness();
    let (rec, _) = counting_recorder();
    h.allocator.record_history(true, Some(rec), 100, RecordContext::State, false, &[]).unwrap();
    let a = h.alloc(512);
    let b = h.alloc(512);
    h.free(a);
    let snap = h.snapshot();
    let blocks = &snap[0].blocks;
    // a's context is dropped once it is freed.
    assert_eq!(ctx_value(&blocks[0].context_when_allocated), None);
    assert_eq!(ctx_value(&blocks[1].context_when_allocated), Some(1));
    // As in C++ (and visible as empty segment frames in PyTorch snapshots):
    // splitting the head block moves the allocation into a new head block,
    // which does not inherit the segment's context.
    assert_eq!(ctx_value(&snap[0].context_when_allocated), None);
    h.free(b);
    // An allocation that takes its whole segment keeps it.
    let big = h.alloc(11 * MB);
    let snap = h.snapshot();
    let seg = snap.iter().find(|s| s.address == big).unwrap();
    assert_eq!(ctx_value(&seg.context_when_allocated), Some(2));
}

#[test]
fn compile_context_and_user_metadata_are_per_thread() {
    let h = harness();
    h.allocator.record_history(true, None, 100, RecordContext::Never, false, &[]).unwrap();
    ThreadTraceState::push_compile_context("graph_1".into());
    ThreadTraceState::set_user_metadata("step=3");
    h.alloc(512);
    let t = trace(&h);
    assert_eq!(t[1].compile_context, "graph_1");
    assert_eq!(t[1].user_metadata, "step=3");

    let h2 = std::thread::scope(|s| {
        s.spawn(|| {
            h.alloc(512);
            trace(&h)
        })
        .join()
        .unwrap()
    });
    let last = h2.last().unwrap();
    assert_eq!((last.compile_context.as_str(), last.user_metadata.as_str()), ("N/A", ""));
    ThreadTraceState::pop_compile_context();
    ThreadTraceState::set_user_metadata("");
}

#[test]
fn annotate_memory_records_an_annotate_entry() {
    let h = harness();
    h.allocator.record_history(true, None, 100, RecordContext::Never, false, &[]).unwrap();
    let p = h.alloc(1000);
    h.allocator.annotate_memory(p, "weights").unwrap();
    let e = trace(&h).pop().unwrap();
    assert_eq!(e.action, TraceAction::Annotate);
    assert_eq!((e.addr, e.size, e.user_metadata.as_str()), (p, 1000, "weights"));
}

#[test]
fn external_annotations_are_recorded_only_with_history() {
    let h = harness();
    let md = vec![("stage".to_string(), "forward".to_string())];
    h.allocator.record_annotation(0, &md);
    assert!(h.allocator.snapshot(MempoolId::DEFAULT, true).external_annotations.is_empty());
    h.allocator.record_history(true, None, 2, RecordContext::Never, false, &[]).unwrap();
    for i in 0..3 {
        h.allocator.record_annotation(0, &[("i".to_string(), i.to_string())]);
    }
    let ann = h.allocator.snapshot(MempoolId::DEFAULT, true).external_annotations;
    assert_eq!(ann.len(), 2);
    assert_eq!(ann[0].metadata["i"], "1");
    assert_eq!(ann[1].metadata["i"], "2");
    assert!(h.allocator.snapshot(MempoolId::DEFAULT, false).external_annotations.is_empty());
}

#[test]
fn oom_is_traced_with_free_device_memory() {
    let h = Harness::new(1, 64 * MB);
    h.allocator.record_history(true, None, 100, RecordContext::Never, false, &[]).unwrap();
    assert!(h.allocator.malloc(0, 100 * MB, S0).is_err());
    let e = trace(&h).pop().unwrap();
    assert_eq!(e.action, TraceAction::Oom);
    assert_eq!((e.addr, e.size), (64 * MB, 100 * MB));
}
