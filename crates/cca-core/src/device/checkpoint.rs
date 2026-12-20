//! Checkpointing private pools (see "Note [Checkpointing
//! PrivatePoolState]" in `CUDACachingAllocator.cpp`).
//!
//! CUDA graph trees replay graphs that share one pool. To record a new
//! graph after replaying earlier ones, the pool must be put back into the
//! state it had after those recordings: which blocks exist and which are
//! allocated.

use crate::block::BlockId;
use crate::device::state::DeviceState;
use crate::error::{check, ensure, Result};
use crate::hash::{HashMap, HashSet};
use crate::types::{Context, DeviceIndex, MempoolId, Stream, StreamHandle};

/// A block as recorded in a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockState {
    pub device: DeviceIndex,
    pub stream: StreamHandle,
    pub stream_uses: HashSet<Stream>,
    pub size: usize,
    pub ptr: usize,
    pub allocated: bool,
    pub gc_count_base: i64,
}

/// One segment as a list of its blocks in address order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentState {
    pub blocks: Vec<BlockState>,
    pub is_small: bool,
}

/// The state of a private pool (`PrivatePoolState`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrivatePoolState {
    pub owner_id: MempoolId,
    pub segments: Vec<SegmentState>,
}

/// What restoring a checkpoint changed.
#[derive(Debug, Default)]
pub struct RestoreResult {
    /// Pointers that were allocated and are now free.
    pub allocations_freed: Vec<usize>,
    /// Blocks allocated in the checkpoint, now allocated again.
    pub allocations_created: Vec<BlockId>,
}

impl DeviceState {
    pub fn checkpoint_state(&mut self, id: MempoolId, context: &Option<Context>) -> Result<PrivatePoolState> {
        self.insert_events_deferred_until_no_capture(context)?;
        check!(self.pools.private.contains_key(&id), "Could not find pool of id");
        let mut segments = Vec::new();
        for head in self.private_pool_head_blocks(id) {
            let mut blocks = Vec::new();
            let mut cur = Some(head);
            while let Some(c) = cur {
                let b = &self.blocks[c];
                check!(b.event_count == 0, "Events should have synchronized when checkpointing block");
                blocks.push(BlockState {
                    device: b.device,
                    stream: b.stream,
                    stream_uses: b.stream_uses.clone(),
                    size: b.size,
                    ptr: b.ptr,
                    allocated: b.allocated,
                    gc_count_base: b.gc_count_base,
                });
                cur = b.next;
            }
            segments.push(SegmentState { blocks, is_small: self.blocks[head].pool.small });
        }
        Ok(PrivatePoolState { owner_id: id, segments })
    }

    /// Frees every allocation of the pool and re-creates the checkpointed
    /// layout: all checkpointed blocks are allocated, then the ones free in
    /// the checkpoint are freed again.
    pub fn set_checkpoint_state(&mut self, pps: &PrivatePoolState, context: &Option<Context>) -> Result<RestoreResult> {
        check!(!self.graph_pools_freeable.contains(&pps.owner_id), "Not expected to checkpoint freeable graph");
        check!(self.pools.private.contains_key(&pps.owner_id), "Could not find private pool id");
        let mut rr = RestoreResult::default();
        self.free_blocks_allocated_to_pool(pps.owner_id, context, &mut rr)?;

        let pp = &self.pools.private[&pps.owner_id];
        let mut by_ptr: HashMap<usize, BlockId> = HashMap::default();
        for pool in [&pp.small, &pp.large] {
            for id in pool.free_block_ids() {
                by_ptr.insert(self.blocks[id].ptr, id);
            }
        }
        for segment in &pps.segments {
            let ptr = segment.blocks[0].ptr;
            let Some(&block) = by_ptr.get(&ptr) else {
                return Err(crate::error::AllocError::InvalidArgument(format!(" could not find {ptr:#x}")));
            };
            self.set_segment_state_to_checkpoint(block, segment, context, &mut rr)?;
        }
        Ok(rr)
    }

    fn free_blocks_allocated_to_pool(
        &mut self,
        id: MempoolId,
        context: &Option<Context>,
        rr: &mut RestoreResult,
    ) -> Result<()> {
        for head in self.private_pool_head_blocks(id) {
            // Heads may have merged into a previous head's segment walk; skip
            // ids that no longer exist or are no longer heads.
            if !self.blocks.contains(head) || self.blocks[head].prev.is_some() {
                continue;
            }
            let mut cur = Some(head);
            while let Some(c) = cur {
                if self.blocks[c].allocated {
                    check!(
                        self.blocks[c].event_count == 0,
                        "Events should have synchronized when setting checkpointed block"
                    );
                    rr.allocations_freed.push(self.blocks[c].ptr);
                    self.free_locked(c, context)?;
                    ensure!(!self.blocks[c].allocated, "block still allocated after free");
                }
                cur = self.blocks[c].next;
            }
        }
        for head in self.private_pool_head_blocks(id) {
            let mut cur = Some(head);
            while let Some(c) = cur {
                ensure!(!self.blocks[c].allocated, "pool block still allocated after freeing the pool");
                cur = self.blocks[c].next;
            }
        }
        Ok(())
    }

    fn is_unmapped_tail(&self, id: BlockId) -> bool {
        let b = &self.blocks[id];
        b.next.is_none() && !b.mapped && !b.allocated
    }

    /// See "Note [Last block when restoring checkpoint state]": the last
    /// checkpointed block of an expandable segment is its unmapped tail,
    /// possibly preceded by memory mapped since the checkpoint.
    fn valid_expandable_tail(&self, id: BlockId) -> bool {
        let b = &self.blocks[id];
        self.is_unmapped_tail(id) || (b.mapped && !b.allocated && b.next.is_some_and(|n| self.is_unmapped_tail(n)))
    }

    fn set_segment_state_to_checkpoint(
        &mut self,
        block: BlockId,
        segment: &SegmentState,
        context: &Option<Context>,
        rr: &mut RestoreResult,
    ) -> Result<()> {
        let pool = self.blocks[block].pool;
        let len = segment.blocks.len();
        let mut cur = Some(block);
        let mut last = block;

        // Allocate every block of the segment.
        for (i, bs) in segment.blocks.iter().enumerate() {
            let c = cur.expect("segment shorter than checkpoint");
            if i == len - 1 && self.blocks[c].expandable_segment.is_some() {
                check!(self.valid_expandable_tail(c), "Invalid expandable segment structure during checkpoint restore");
                continue;
            }
            let mut params = self.alloc_params(pool, bs.size, bs.stream, bs.size);
            params.is_expandable_segments_active = self.blocks[c].expandable_segment.is_some();
            self.erase_free(c);
            params.block = Some(c);
            // max_split_size may have changed since the checkpoint; the block
            // already has its checkpointed start, so split off any excess.
            let split = self.blocks[c].size > bs.size;
            let allocated = self.alloc_found_block(&params, bs.size, context.clone(), split)?;
            check!(self.blocks[allocated].ptr == bs.ptr, "checkpointed block moved");
            check!(self.blocks[allocated].size == bs.size, "checkpointed block resized");
            last = allocated;
            cur = self.blocks[allocated].next;
            check!(cur.is_some() == (i + 1 < len), "segment layout differs from checkpoint");
        }

        while let Some(p) = self.blocks[last].prev {
            last = p;
        }

        // Free what the checkpoint has free.
        let mut cur = Some(last);
        for (i, bs) in segment.blocks.iter().enumerate() {
            let c = cur.expect("segment shorter than checkpoint");
            if i == len - 1 && self.blocks[c].expandable_segment.is_some() {
                check!(self.valid_expandable_tail(c), "Invalid expandable segment structure during checkpoint restore");
                cur = self.blocks[c].next;
                continue;
            }
            if bs.allocated {
                rr.allocations_created.push(c);
                cur = self.blocks[c].next;
                continue;
            }
            self.free_locked(c, context)?;
            let b = &self.blocks[c];
            check!(b.ptr == bs.ptr && b.allocated == bs.allocated, "checkpoint restore mismatch");
            // The last mapped block may have merged with memory mapped since
            // the checkpoint.
            let is_last_mapped = i + 2 == len && b.expandable_segment.is_some();
            check!(b.size == bs.size || (is_last_mapped && b.size >= bs.size), "checkpoint restore size mismatch");
            cur = b.next;
        }
        Ok(())
    }
}
