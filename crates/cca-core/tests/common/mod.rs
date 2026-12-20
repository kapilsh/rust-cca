//! Helpers shared by the integration tests.
#![allow(dead_code)]

use cca_core::snapshot::SegmentInfo;
use cca_core::stats::{DeviceStats, StatArray};
use cca_core::testing::Harness;
use cca_core::types::{MempoolId, Stream, StreamHandle};

pub const KB: usize = 1 << 10;
pub const MB: usize = 1 << 20;
pub const GB: usize = 1 << 30;

pub const S0: StreamHandle = StreamHandle(0);
pub const S1: StreamHandle = StreamHandle(0x1000);
pub const S2: StreamHandle = StreamHandle(0x2000);

pub fn stream(h: StreamHandle) -> Stream {
    Stream { handle: h, device: 0 }
}

/// `[aggregate, small, large]` current values.
pub fn cur(arr: &StatArray) -> [i64; 3] {
    [arr[0].current, arr[1].current, arr[2].current]
}

pub fn peak(arr: &StatArray) -> [i64; 3] {
    [arr[0].peak, arr[1].peak, arr[2].peak]
}

/// Current stats, small and large summed into an aggregate triple.
pub struct View {
    pub s: DeviceStats,
}

impl View {
    pub fn allocated_bytes(&self) -> i64 {
        self.s.allocated_bytes[0].current
    }
    pub fn reserved_bytes(&self) -> i64 {
        self.s.reserved_bytes[0].current
    }
    pub fn active_bytes(&self) -> i64 {
        self.s.active_bytes[0].current
    }
    pub fn requested_bytes(&self) -> i64 {
        self.s.requested_bytes[0].current
    }
    pub fn segments(&self) -> i64 {
        self.s.segment[0].current
    }
    pub fn allocations(&self) -> i64 {
        self.s.allocation[0].current
    }
    pub fn inactive_split(&self) -> i64 {
        self.s.inactive_split[0].current
    }
    pub fn inactive_split_bytes(&self) -> i64 {
        self.s.inactive_split_bytes[0].current
    }
}

pub trait HarnessExt {
    fn stats(&self) -> View;
    fn alloc(&self, size: usize) -> usize;
    fn alloc_on(&self, size: usize, stream: StreamHandle) -> usize;
    fn free(&self, ptr: usize);
    fn snapshot(&self) -> Vec<SegmentInfo>;
    fn empty_cache(&self);
}

impl HarnessExt for Harness {
    fn stats(&self) -> View {
        View { s: self.allocator.device_stats(0).unwrap() }
    }

    fn alloc(&self, size: usize) -> usize {
        self.alloc_on(size, S0)
    }

    fn alloc_on(&self, size: usize, stream: StreamHandle) -> usize {
        let p = self.allocator.malloc(0, size, stream).unwrap_or_else(|e| panic!("malloc({size}) failed: {e}"));
        self.check();
        p
    }

    fn free(&self, ptr: usize) {
        self.allocator.free(ptr).unwrap();
        self.check();
    }

    fn snapshot(&self) -> Vec<SegmentInfo> {
        self.allocator.snapshot(MempoolId::DEFAULT, false).segments
    }

    fn empty_cache(&self) {
        self.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
        self.check();
    }
}

/// Block layout of a segment as `(size, allocated)` pairs.
pub fn layout(seg: &SegmentInfo) -> Vec<(usize, bool)> {
    seg.blocks.iter().map(|b| (b.size, b.allocated)).collect()
}

pub fn harness() -> Harness {
    Harness::new(1, 8 * GB)
}

/// Drives the allocator like `at::cuda::CUDAGraph` does around a capture on
/// device 0.
pub struct Graph {
    pub pool: MempoolId,
    pub stream: StreamHandle,
    pub capture_id: u64,
}

static NEXT_GRAPH_POOL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1000);

impl Graph {
    /// `CUDAGraph::capture_begin(pool)` on `stream`, which becomes the
    /// current stream.
    pub fn capture_begin(h: &Harness, stream: StreamHandle, capture_id: u64, pool: Option<MempoolId>) -> Graph {
        use cca_core::backend::{Backend, CaptureStatus};
        let pool =
            pool.unwrap_or_else(|| MempoolId(NEXT_GRAPH_POOL.fetch_add(1, std::sync::atomic::Ordering::Relaxed), 0));
        let backend = h.backend.clone();
        // create_allocate_filter: streams actively capturing this capture.
        let filter = std::sync::Arc::new(move |s: StreamHandle| {
            let info = backend.stream_capture_info(0, s).unwrap();
            info.status == CaptureStatus::Active && info.id == capture_id
        });
        h.allocator.begin_allocate_to_pool(0, pool, filter).unwrap();
        h.backend.begin_capture(0, stream, capture_id, cca_core::types::GraphHandle(capture_id as usize));
        h.hooks.set_current_stream(0, stream);
        let reg = cca_core::capture::CaptureRegistration { capture_id, ..Default::default() };
        h.allocator.mark_capture_begin(0, Some(&reg)).unwrap();
        Graph { pool, stream, capture_id }
    }

    /// `capture_end_pre`: returns the invalid frees seen during capture.
    pub fn capture_end(&self, h: &Harness) -> usize {
        h.backend.end_capture(0, self.stream);
        let invalid = h.allocator.mark_capture_end(0, Some(self.capture_id)).unwrap();
        h.allocator.end_allocate_to_pool(0, self.pool).unwrap();
        h.hooks.set_current_stream(0, S0);
        invalid
    }

    /// `CUDAGraph::reset`: releases the graph's pool.
    pub fn reset(&self, h: &Harness) {
        h.allocator.release_pool(0, self.pool).unwrap();
    }
}
