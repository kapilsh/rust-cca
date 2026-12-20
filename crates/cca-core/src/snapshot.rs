//! Memory snapshot types (`SegmentInfo`, `BlockInfo`, `SnapshotInfo`).

use crate::trace::{AnnotationEntry, TraceEntry};
use crate::types::{Context, DeviceIndex, MempoolId, ShareableHandleType, StreamHandle};

/// One block within a segment.
#[derive(Clone, Default)]
pub struct BlockInfo {
    pub size: usize,
    pub requested_size: usize,
    pub allocated: bool,
    /// Allocated, or freed while another stream still uses it.
    pub active: bool,
    pub context_when_allocated: Option<Context>,
}

/// One segment: a cudaMalloc'd range, or a contiguous mapped run of an
/// expandable segment.
#[derive(Clone, Default)]
pub struct SegmentInfo {
    pub device: DeviceIndex,
    pub registration_counter: i32,
    pub address: usize,
    pub total_size: usize,
    /// Sum of requested sizes of active blocks.
    pub requested_size: usize,
    pub allocated_size: usize,
    pub active_size: usize,
    pub stream: StreamHandle,
    pub is_large: bool,
    pub is_expandable: bool,
    /// For expandable segments: base and size of the whole reservation and
    /// the granularity it maps in, so another process can recreate it.
    pub expandable_segment_base: usize,
    pub expandable_reservation_size: usize,
    pub expandable_segment_size: usize,
    pub expandable_segment_handle_type: ShareableHandleType,
    pub owner_private_pool_id: MempoolId,
    pub blocks: Vec<BlockInfo>,
    pub context_when_allocated: Option<Context>,
}

impl std::fmt::Debug for SegmentInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentInfo")
            .field("device", &self.device)
            .field("address", &format_args!("{:#x}", self.address))
            .field("total_size", &self.total_size)
            .field("allocated_size", &self.allocated_size)
            .field("active_size", &self.active_size)
            .field("is_large", &self.is_large)
            .field("is_expandable", &self.is_expandable)
            .field("pool", &self.owner_private_pool_id)
            .field("blocks", &self.blocks.iter().map(|b| (b.size, b.allocated, b.active)).collect::<Vec<_>>())
            .finish()
    }
}

/// Everything `torch.cuda.memory._snapshot()` reports from the allocator.
#[derive(Clone, Default, Debug)]
pub struct SnapshotInfo {
    pub segments: Vec<SegmentInfo>,
    /// Trace history per device.
    pub device_traces: Vec<Vec<TraceEntry>>,
    pub external_annotations: Vec<AnnotationEntry>,
}
