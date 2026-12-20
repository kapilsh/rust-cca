//! Random operation sequences under several configurations. After every
//! operation the allocator's invariants must hold, reserved memory must
//! match device usage, and live allocations must match a simple model:
//! disjoint ranges whose rounded sizes sum to the allocated bytes.

mod common;
use common::*;

use std::collections::BTreeMap;

use proptest::prelude::*;

use cca_core::config::AllocatorSettings;
use cca_core::testing::Harness;
use cca_core::types::{MempoolId, StreamHandle};

const STREAMS: [StreamHandle; 3] = [S0, S1, S2];

#[derive(Clone, Debug)]
enum Op {
    Alloc { size: usize, stream: usize },
    Free(usize),
    RecordStream { alloc: usize, stream: usize },
    Complete(usize),
    EmptyCache,
    ResetPeaks,
}

fn size() -> impl Strategy<Value = usize> {
    prop_oneof![
        3 => 1usize..=4096,
        3 => 4097usize..=(1 << 20),
        2 => (1usize << 20)..=(10 << 20),
        2 => (10usize << 20)..=(40 << 20),
        1 => Just(0usize),
    ]
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        6 => (size(), 0..3usize).prop_map(|(size, stream)| Op::Alloc { size, stream }),
        5 => any::<prop::sample::Index>().prop_map(|i| Op::Free(i.index(usize::MAX))),
        2 => (any::<prop::sample::Index>(), 0..3usize)
            .prop_map(|(i, stream)| Op::RecordStream { alloc: i.index(usize::MAX), stream }),
        2 => (0..3usize).prop_map(Op::Complete),
        1 => Just(Op::EmptyCache),
        1 => Just(Op::ResetPeaks),
    ]
}

type Configure = fn(&mut AllocatorSettings);

const CONFIGS: [(&str, Configure); 6] = [
    ("default", |_| {}),
    ("max_split", |s| s.max_split_size = 20 << 20),
    ("roundup", |s| s.roundup_power2_divisions = [4; cca_core::constants::ROUNDUP_POWER2_INTERVALS]),
    ("gc", |s| {
        s.per_process_memory_fraction = 0.75;
        s.garbage_collection_threshold = 0.5;
        s.max_split_size = 20 << 20;
    }),
    ("expandable", |s| s.expandable_segments = true),
    ("expandable_fraction", |s| {
        s.expandable_segments = true;
        s.per_process_memory_fraction = 0.6;
    }),
];

fn run(config: Configure, ops: &[Op]) {
    // Small enough that OOM and cache flushing paths are exercised.
    let h = Harness::with_config(1, 160 * MB, config);
    // ptr -> (rounded size, requested size)
    let mut live: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for op in ops {
        match *op {
            Op::Alloc { size, stream } => match h.allocator.malloc(0, size, STREAMS[stream]) {
                Ok(0) => assert_eq!(size, 0),
                Ok(ptr) => {
                    let (requested, block) = h.allocator.allocation_sizes(ptr).unwrap();
                    assert_eq!(requested, size);
                    assert!(block >= size);
                    assert!(live.insert(ptr, (block, size)).is_none(), "pointer handed out twice");
                }
                Err(e) => assert!(e.oom().is_some(), "unexpected error: {e}"),
            },
            Op::Free(i) => {
                if live.is_empty() {
                    continue;
                }
                let ptr = *live.keys().nth(i % live.len()).unwrap();
                live.remove(&ptr);
                h.allocator.free(ptr).unwrap();
            }
            Op::RecordStream { alloc, stream } => {
                if live.is_empty() {
                    continue;
                }
                let ptr = *live.keys().nth(alloc % live.len()).unwrap();
                h.backend.launch(common::stream(STREAMS[stream]));
                h.allocator.record_stream(ptr, common::stream(STREAMS[stream])).unwrap();
            }
            Op::Complete(s) => h.backend.complete(common::stream(STREAMS[s])),
            Op::EmptyCache => h.allocator.empty_cache(MempoolId::DEFAULT).unwrap(),
            Op::ResetPeaks => h.allocator.reset_peak_stats(0).unwrap(),
        }
        h.check();

        // Live ranges are disjoint.
        let mut end = 0;
        for (&ptr, &(block, _)) in &live {
            assert!(ptr >= end, "overlapping allocations at {ptr:#x}");
            end = ptr + block;
        }
        let v = h.stats();
        assert_eq!(v.allocations(), live.len() as i64);
        assert_eq!(v.allocated_bytes(), live.values().map(|v| v.0).sum::<usize>() as i64);
        // As in C++, requested bytes are released only once a freed block's
        // stream uses complete, so blocks waiting on events still count.
        assert!(v.requested_bytes() >= live.values().map(|v| v.1).sum::<usize>() as i64);
        assert!(v.requested_bytes() <= v.active_bytes());
        assert!(v.s.allocated_bytes[0].peak >= v.allocated_bytes());
        assert_eq!(h.allocator.live_allocations(), live.len());
    }

    // Draining everything returns all device memory.
    for ptr in std::mem::take(&mut live).into_keys() {
        h.allocator.free(ptr).unwrap();
    }
    h.backend.complete_all();
    h.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    h.check();
    assert_eq!(h.stats().reserved_bytes(), 0);
    assert_eq!(h.backend.live_mallocs(), 0);
    assert_eq!(h.backend.live_physical_handles(), 0);
}

proptest! {
    #[test]
    fn random_ops(config in 0..CONFIGS.len(), ops in prop::collection::vec(op(), 1..120)) {
        let (_name, configure) = CONFIGS[config];
        run(configure, &ops);
    }
}
