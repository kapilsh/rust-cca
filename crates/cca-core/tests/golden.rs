//! Differential tests against PyTorch's C++ allocator.
//!
//! `tools/golden/gen_golden.py` ran each scenario through the native
//! allocator on a real GPU and recorded, after every operation, the full
//! statistics and memory snapshot, and at the end the trace history. Here
//! the same operations run on the simulated backend, which returns the same
//! cudaMalloc addresses, and everything must match exactly.

use std::collections::HashMap;
use std::io::Read;

use cca_core::snapshot::SegmentInfo;
use cca_core::stats::DeviceStats;
use cca_core::testing::Harness;
use cca_core::types::{MempoolId, RecordContext, Stream, StreamHandle};
use serde_json::Value;

const GOLDEN_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden");

fn flat_stats(s: &DeviceStats) -> Vec<i64> {
    let mut out = vec![];
    for arr in [
        &s.allocation,
        &s.segment,
        &s.active,
        &s.inactive_split,
        &s.allocated_bytes,
        &s.reserved_bytes,
        &s.active_bytes,
        &s.inactive_split_bytes,
        &s.requested_bytes,
    ] {
        for stat in arr {
            out.extend([stat.current, stat.peak, stat.allocated, stat.freed]);
        }
    }
    for stat in [&s.oversize_allocations, &s.oversize_segments] {
        out.extend([stat.current, stat.peak, stat.allocated, stat.freed]);
    }
    out.extend([
        s.num_alloc_retries,
        s.num_ooms,
        s.num_sync_all_streams,
        s.num_device_alloc,
        s.num_device_free,
        s.num_oom_rejections,
    ]);
    out
}

const STAT_NAMES: [&str; 9] = [
    "allocation",
    "segment",
    "active",
    "inactive_split",
    "allocated_bytes",
    "reserved_bytes",
    "active_bytes",
    "inactive_split_bytes",
    "requested_bytes",
];

fn stat_name(i: usize) -> String {
    let fields = ["current", "peak", "allocated", "freed"];
    let pools = ["all", "small_pool", "large_pool"];
    if i < 9 * 12 {
        format!("{}.{}.{}", STAT_NAMES[i / 12], pools[(i % 12) / 4], fields[i % 4])
    } else if i < 9 * 12 + 8 {
        let j = i - 108;
        format!("{}.{}", ["oversize_allocations", "oversize_segments"][j / 4], fields[j % 4])
    } else {
        [
            "num_alloc_retries",
            "num_ooms",
            "num_sync_all_streams",
            "num_device_alloc",
            "num_device_free",
            "num_oom_rejections",
        ][i - 116]
            .to_string()
    }
}

fn snapshot_json(segs: &[SegmentInfo], stream_index: &HashMap<StreamHandle, u64>) -> Value {
    Value::Array(
        segs.iter()
            .map(|s| {
                let blocks: Vec<Value> = s
                    .blocks
                    .iter()
                    .map(|b| {
                        let state = if b.allocated {
                            "active_allocated"
                        } else if b.active {
                            "active_pending_free"
                        } else {
                            "inactive"
                        };
                        serde_json::json!([b.size, b.requested_size, state])
                    })
                    .collect();
                serde_json::json!([
                    s.address,
                    s.total_size,
                    s.allocated_size,
                    s.active_size,
                    s.requested_size,
                    stream_index[&s.stream],
                    s.is_large,
                    [s.owner_private_pool_id.0, s.owner_private_pool_id.1],
                    blocks
                ])
            })
            .collect(),
    )
}

fn load(path: &std::path::Path) -> Value {
    let mut text = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_string(&mut text).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn replay(path: &std::path::Path) {
    let data = load(path);
    let name = data["name"].as_str().unwrap().to_string();
    let total = data["total_memory"].as_u64().unwrap() as usize;
    let h = Harness::new(1, total);
    h.config.parse(data["conf"].as_str().unwrap()).unwrap();
    if let Some(f) = data["fraction"].as_f64() {
        h.allocator.set_memory_fraction(f, 0).unwrap();
    }
    h.allocator.record_history(true, None, 10_000_000, RecordContext::Never, false, &[]).unwrap();

    // The real cudaStream_t values: free blocks are ordered by stream.
    let handles: Vec<StreamHandle> =
        data["stream_handles"].as_array().unwrap().iter().map(|v| StreamHandle(v.as_u64().unwrap() as usize)).collect();
    let stream_handle = |i: u64| handles[i as usize];
    let stream_index: HashMap<StreamHandle, u64> = handles.iter().enumerate().map(|(i, h)| (*h, i as u64)).collect();
    let trace = data["trace"].as_array().unwrap();
    h.backend.script_malloc_addresses(
        trace.iter().filter(|e| e[0] == "segment_alloc").map(|e| e[1].as_u64().unwrap() as usize),
    );

    h.backend.script_reserve_addresses(
        data["reservations"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize),
    );
    let mut pools: std::collections::BTreeMap<u64, MempoolId> = Default::default();

    let ops = data["ops"].as_array().unwrap();
    let results = data["results"].as_array().unwrap();
    let mut ptrs: HashMap<u64, Option<usize>> = HashMap::new();
    for (i, (op, want)) in ops.iter().zip(results).enumerate() {
        let ctx = || format!("{name}: op {i} {op}");
        let kind = op[0].as_str().unwrap();
        let mut outcome = "ok";
        match kind {
            "alloc" => {
                let (id, size, si) = (op[1].as_u64().unwrap(), op[2].as_u64().unwrap(), op[3].as_u64().unwrap());
                match h.allocator.malloc(0, size as usize, stream_handle(si)) {
                    Ok(p) => {
                        ptrs.insert(id, Some(p));
                    }
                    Err(e) if e.oom().is_some() => {
                        outcome = "oom";
                        ptrs.insert(id, None);
                    }
                    Err(e) => panic!("{}: {e}", ctx()),
                }
            }
            "free" => {
                if let Some(p) = ptrs.remove(&op[1].as_u64().unwrap()).unwrap() {
                    h.allocator.free(p).unwrap();
                }
            }
            "record_stream" => {
                if let Some(p) = ptrs[&op[1].as_u64().unwrap()] {
                    let s = Stream { handle: stream_handle(op[2].as_u64().unwrap()), device: 0 };
                    h.allocator.record_stream(p, s).unwrap();
                }
            }
            "empty_cache" => h.allocator.empty_cache(MempoolId::DEFAULT).unwrap(),
            "reset_peak" => h.allocator.reset_peak_stats(0).unwrap(),
            "reset_accumulated" => h.allocator.reset_accumulated_stats(0).unwrap(),
            // MemPool(use_on_oom, no_split)
            "pool_create" => {
                let id = MempoolId(op[4][0].as_u64().unwrap(), op[4][1].as_u64().unwrap());
                h.allocator.create_or_incref_pool(0, id, None).unwrap();
                if op[2].as_bool().unwrap() {
                    h.allocator.set_use_on_oom(0, id, true).unwrap();
                }
                if op[3].as_bool().unwrap() {
                    h.allocator.set_no_split(0, id).unwrap();
                }
                pools.insert(op[1].as_u64().unwrap(), id);
            }
            // use_mem_pool(pool).__enter__ / __exit__
            "pool_enter" => {
                let id = pools[&op[1].as_u64().unwrap()];
                h.allocator.begin_allocate_to_pool(0, id, std::sync::Arc::new(|_| true)).unwrap();
            }
            "pool_exit" => {
                let id = pools[&op[1].as_u64().unwrap()];
                h.allocator.end_allocate_to_pool(0, id).unwrap();
                h.allocator.release_pool(0, id).unwrap();
            }
            // MemPool::~MemPool
            "pool_delete" => {
                let id = pools.remove(&op[1].as_u64().unwrap()).unwrap();
                h.allocator.set_use_on_oom(0, id, false).unwrap();
                h.allocator.release_pool(0, id).unwrap();
                h.allocator.empty_cache(id).unwrap();
            }
            other => panic!("unknown op {other}"),
        }
        assert_eq!(outcome, want["outcome"].as_str().unwrap(), "{}", ctx());
        if let Err(e) = h.allocator.check_invariants() {
            panic!("{}: invariant violated: {e}", ctx());
        }

        let got = flat_stats(&h.allocator.device_stats(0).unwrap());
        let expected: Vec<i64> = want["stats"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let diffs: Vec<String> = got
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (g, e))| g != e)
            .map(|(k, (g, e))| format!("{} = {g}, C++ {e}", stat_name(k)))
            .collect();
        assert!(diffs.is_empty(), "{}: stats differ:\n  {}", ctx(), diffs.join("\n  "));

        let snap = h.allocator.snapshot(MempoolId::DEFAULT, false).segments;
        let got = snapshot_json(&snap, &stream_index);
        assert_eq!(got, want["snapshot"], "{}: snapshot differs", ctx());
        for (k, id) in &pools {
            let snap = h.allocator.snapshot(*id, false).segments;
            let got = snapshot_json(&snap, &stream_index);
            assert_eq!(got, want["pool_snapshots"][k.to_string()], "{}: snapshot of pool {k} differs", ctx());
        }
        // The generator takes one more snapshot to find new reservations.
        h.allocator.snapshot(MempoolId::DEFAULT, false);
    }

    // The trace, including the device-free byte counts of OOM entries, which
    // depend on the device's state; those are compared without the value.
    let got: Vec<Value> = h.allocator.snapshot(MempoolId::DEFAULT, true).device_traces[0]
        .iter()
        .map(|e| serde_json::json!([e.action.name(), e.addr, e.size, stream_index[&e.stream]]))
        .collect();
    assert_eq!(got.len(), trace.len(), "{name}: trace length");
    // One process_events call completes frees stream by stream in hash map
    // order in C++; compare each run of free_completed entries as a set.
    let (got, want) = (sort_free_runs(got), sort_free_runs(trace.clone()));
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        if w[0] == "oom" {
            assert_eq!((&g[0], &g[2], &g[3]), (&w[0], &w[2], &w[3]), "{name}: trace entry {k}");
        } else {
            assert_eq!(g, w, "{name}: trace entry {k}");
        }
    }
    assert_eq!(h.backend.live_mallocs(), 0, "{name}: everything is released at the end");
}

/// Sorts each run of consecutive `free_completed`, `segment_free` or
/// `segment_unmap` entries.
/// C++ completes events stream by stream, and releases freeable private
/// pools pool by pool, in hash map order.
fn sort_free_runs(mut entries: Vec<Value>) -> Vec<Value> {
    let key = |v: &Value| (v[1].as_u64().unwrap(), v[2].as_u64().unwrap(), v[3].as_u64().unwrap());
    let mut i = 0;
    while i < entries.len() {
        let action = entries[i][0].clone();
        let start = i;
        if action == "free_completed" || action == "segment_free" || action == "segment_unmap" {
            while i < entries.len() && entries[i][0] == action {
                i += 1;
            }
            entries[start..i].sort_by_key(key);
        } else {
            i += 1;
        }
    }
    entries
}

fn golden_files(prefix: &str) -> Vec<std::path::PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(GOLDEN_DIR)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            let name = p.file_name().unwrap().to_str().unwrap();
            name.strip_prefix(prefix)
                .and_then(|rest| rest.strip_suffix(".json.gz"))
                .is_some_and(|seed| seed.chars().all(|c| c.is_ascii_digit()))
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no golden files for {prefix}");
    files
}

macro_rules! golden_test {
    ($name:ident, $prefix:expr) => {
        #[test]
        fn $name() {
            for f in golden_files($prefix) {
                replay(&f);
            }
        }
    };
}

golden_test!(small_only, "small_only_");
golden_test!(mixed_default, "mixed_default_");
golden_test!(mixed_streams, "mixed_streams_");
golden_test!(large_only, "large_only_");
golden_test!(max_split_128, "max_split_128_");
golden_test!(max_split_40_rounding, "max_split_40_rounding_");
golden_test!(roundup_4, "roundup_4_");
golden_test!(roundup_list, "roundup_list_");
golden_test!(oom_fraction, "oom_fraction_");
golden_test!(oom_fraction_split, "oom_fraction_split_");
golden_test!(gc_threshold, "gc_threshold_");
golden_test!(gc_threshold_split, "gc_threshold_split_");
golden_test!(expandable, "expandable_");
golden_test!(expandable_oom, "expandable_oom_");
golden_test!(expandable_small, "expandable_small_");
golden_test!(mempool, "mempool_");
golden_test!(mempool_oom, "mempool_oom_");
golden_test!(mempool_expandable, "mempool_expandable_");
