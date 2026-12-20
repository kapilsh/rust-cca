//! Segment snapshots of one device.

use crate::block::BlockId;
use crate::device::state::DeviceState;
use crate::snapshot::{BlockInfo, SegmentInfo};
use crate::trace::TraceAction;
use crate::types::{MempoolId, ShareableHandleType, StreamHandle};

impl DeviceState {
    /// Every mapped block: free blocks of all pools, then active blocks.
    pub fn all_blocks(&self) -> Vec<BlockId> {
        let mut out: Vec<BlockId> = self.pools.all().flat_map(|p| p.free_block_ids()).collect();
        out.extend(self.active_blocks.iter().copied());
        out
    }

    /// One entry per segment, or per contiguous mapped run of an expandable
    /// segment, sorted by address. A non-default `mempool_id` restricts the
    /// result to that pool.
    pub fn snapshot(&mut self, mempool_id: MempoolId) -> Vec<SegmentInfo> {
        let blocks: Vec<BlockId> = if mempool_id.is_default() {
            self.all_blocks()
        } else if self.pools.private.contains_key(&mempool_id) {
            self.all_blocks().into_iter().filter(|&b| self.blocks[b].pool.mempool == mempool_id).collect()
        } else {
            Vec::new()
        };

        let mut total_active = 0;
        let mut result = Vec::new();
        for head in blocks {
            let h = &self.blocks[head];
            if h.prev.is_some_and(|p| self.blocks[p].mapped) {
                continue;
            }
            let mut seg = SegmentInfo {
                device: h.device,
                address: h.ptr,
                stream: h.stream,
                is_large: !h.pool.small,
                is_expandable: h.expandable_segment.is_some(),
                context_when_allocated: h.context_when_segment_allocated.clone(),
                registration_counter: h.registration_counter,
                ..Default::default()
            };
            if let Some(es) = h.expandable_segment.map(|s| self.segment(s)) {
                seg.expandable_segment_base = es.ptr();
                seg.expandable_reservation_size = es.size();
                seg.expandable_segment_size = es.segment_size();
                seg.expandable_segment_handle_type = es.handle_type();
            } else {
                seg.expandable_segment_handle_type = ShareableHandleType::Unspecified;
            }
            let owner = h.pool.mempool;
            if mempool_id.is_default() || owner == mempool_id {
                seg.owner_private_pool_id = owner;
            }
            let mut cur = Some(head);
            while let Some(c) = cur {
                let b = &self.blocks[c];
                if !b.mapped {
                    break;
                }
                let active = b.allocated || b.event_count > 0 || !b.stream_uses.is_empty();
                seg.total_size += b.size;
                if b.allocated {
                    seg.allocated_size += b.size;
                }
                if active {
                    seg.active_size += b.size;
                    seg.requested_size += b.requested_size;
                }
                seg.blocks.push(BlockInfo {
                    size: b.size,
                    requested_size: b.requested_size,
                    allocated: b.allocated,
                    active,
                    context_when_allocated: b.context_when_allocated.clone(),
                });
                cur = b.next;
            }
            total_active += seg.active_size;
            result.push(seg);
        }
        result.sort_by_key(|s| s.address);
        // Device 0 and the null stream, as in PyTorch.
        self.record_trace(TraceAction::Snapshot, 0, total_active, StreamHandle(0), 0, mempool_id, None, None);
        result
    }
}
