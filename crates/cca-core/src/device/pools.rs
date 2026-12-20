//! Private pools: CUDA graph capture and `MemPool` routing
//! (see "Note [Interaction with CUDA graph capture]").

use std::sync::Arc;

use crate::backend::CaptureStatus;
use crate::block::BlockId;
use crate::device::state::DeviceState;
use crate::error::{check, ensure, Result};
use crate::hooks::PoolAllocator;
use crate::pool::PrivatePool;
use crate::types::{Context, MempoolId};

impl DeviceState {
    /// Creates the pool with a use count of 1, or adds a use to it.
    pub fn create_or_incref_pool(&mut self, id: MempoolId, allocator: Option<Arc<dyn PoolAllocator>>) -> Result<()> {
        ensure!(!id.is_default(), "the default pool is not a private pool");
        match self.pools.private.get_mut(&id) {
            None => {
                self.pools.private.insert(id, PrivatePool::new(id, allocator));
            }
            Some(pp) => {
                // The pool is live: at least one other user references it.
                ensure!(pp.use_count > 0, "pool {id:?} is no longer in use");
                ensure!(allocator.is_none(), "an existing pool cannot change its allocator");
                pp.use_count += 1;
            }
        }
        Ok(())
    }

    /// Drops a use. At zero, the pool's cached memory becomes releasable,
    /// and the pool is deleted once its memory is gone.
    pub fn release_pool(&mut self, id: MempoolId) -> Result<()> {
        let pp = self.pools.private.get_mut(&id);
        let Some(pp) = pp else {
            return Err(crate::error::AllocError::Internal(format!("no private pool {id:?}")));
        };
        pp.use_count -= 1;
        ensure!(pp.use_count >= 0, "pool {id:?} released too often");
        if pp.use_count == 0 {
            ensure!(self.graph_pools_freeable.insert(id), "pool {id:?} was already freeable");
            self.no_split_pools.remove(&id);
        }
        Ok(())
    }

    pub fn pool_use_count(&self, id: MempoolId) -> Result<i32> {
        match self.pools.private.get(&id) {
            Some(pp) => Ok(pp.use_count),
            None => Err(crate::error::AllocError::Internal(format!("no private pool {id:?}"))),
        }
    }

    /// Ends the routing scope of `id`. With graph_capture_record_stream_reuse,
    /// also settles the frees the capture deferred.
    pub fn end_allocate_to_pool(&mut self, id: MempoolId) -> Result<()> {
        self.end_allocate_to_pool_with_context(id, &None)
    }

    pub fn end_allocate_to_pool_with_context(&mut self, id: MempoolId, context: &Option<Context>) -> Result<()> {
        if self.config.graph_capture_record_stream_reuse() {
            if let Some(capture_id) = self.mempool_to_capture_id.remove(&id) {
                if let Some(reuse) = self.graph_reuse_context.remove(&capture_id) {
                    for stream in reuse.visited.keys() {
                        let status = self.backend.stream_capture_info(self.device, *stream)?.status;
                        ensure!(
                            status == CaptureStatus::None,
                            "This stream should not be capturing when the capture is ended"
                        );
                    }
                }
            }
            if !self.deferred_blocks.is_empty() && self.pools.private.contains_key(&id) {
                // The capture ended, so the uses it recorded are complete.
                let ours: Vec<BlockId> =
                    self.deferred_blocks.keys().copied().filter(|b| self.blocks[*b].pool.mempool == id).collect();
                for b in ours {
                    self.remove_cudagraph_stream_uses(b);
                    if self.blocks[b].stream_uses.is_empty() {
                        self.free_block(b, context);
                    } else {
                        // Uses from before the capture remain.
                        self.insert_events(b)?;
                        if self.blocks[b].event_count == 0 {
                            self.free_block(b, context);
                        }
                    }
                    self.deferred_blocks.remove(&b);
                }
            }
        }
        match self.allocation_scopes.iter().position(|(pid, _)| *pid == id) {
            Some(i) => {
                self.allocation_scopes.remove(i);
                Ok(())
            }
            None => Err(crate::error::AllocError::InvalidArgument(
                "endAllocatePool: not currently recording to mempool_id".into(),
            )),
        }
    }

    pub fn begin_allocate_to_pool_no_grow(&mut self, id: MempoolId, filter: crate::hooks::StreamFilter) -> Result<()> {
        check!(
            !self.capture_tracker.has_active_captures(),
            "beginAllocateToPoolNoGrow: not supported while a CUDA graph is being captured on the device"
        );
        check!(
            self.pools.private.get(&id).is_none_or(|p| p.allocator.is_none()),
            "beginAllocateToPoolNoGrow: not supported for a pool with a custom allocator"
        );
        self.begin_allocate_to_pool(id, filter, true)
    }

    /// Head blocks (first block of each segment) of a private pool.
    pub fn private_pool_head_blocks(&self, id: MempoolId) -> Vec<BlockId> {
        let mut heads: Vec<BlockId> = self
            .active_blocks
            .iter()
            .copied()
            .filter(|&b| self.blocks[b].pool.mempool == id && self.blocks[b].prev.is_none())
            .collect();
        if let Some(pp) = self.pools.private.get(&id) {
            for pool in [&pp.small, &pp.large] {
                heads.extend(pool.free_block_ids().into_iter().filter(|&b| self.blocks[b].prev.is_none()));
            }
        }
        heads
    }
}
