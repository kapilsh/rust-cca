//! Returning cached memory to the device.

use crate::block::BlockId;
use crate::device::state::{AllocParams, DeviceState};
use crate::device::{ReclaimCandidate, ReclaimContext};
use crate::error::{ensure, Result};
use crate::expandable::SegmentRange;
use crate::pool::PoolId;
use crate::trace::TraceAction;
use crate::types::{Context, MempoolId};

impl DeviceState {
    /// `release_cached_blocks`. For the default pool (outside capture):
    /// waits for outstanding events and frees every unsplit cached segment
    /// of the default pools. In every case, frees the cached segments of
    /// pools no longer in use (only `mempool_id`'s if it names one) and
    /// deletes those pools once empty.
    pub fn release_cached_blocks(&mut self, context: &Option<Context>, mempool_id: MempoolId) -> Result<()> {
        if mempool_id.is_default() && !self.is_capture_context()? {
            self.synchronize_and_free_events(context, None)?;
            self.release_blocks(PoolId { mempool: MempoolId::DEFAULT, small: false }, context)?;
            self.release_blocks(PoolId { mempool: MempoolId::DEFAULT, small: true }, context)?;
        }
        let freeable: Vec<MempoolId> = self.graph_pools_freeable.iter().copied().collect();
        for id in freeable {
            if !mempool_id.is_default() {
                if id != mempool_id {
                    continue;
                }
                self.synchronize_and_free_events(context, Some(id))?;
            }
            ensure!(self.pools.private[&id].use_count == 0, "freeable pool {id:?} is still in use");
            self.release_blocks(PoolId { mempool: id, small: true }, context)?;
            self.release_blocks(PoolId { mempool: id, small: false }, context)?;
            if self.pools.private[&id].cuda_malloc_count == 0 {
                self.pools.private.remove(&id);
                self.graph_pools_freeable.remove(&id);
            }
        }
        Ok(())
    }

    /// Frees every unsplit free segment of a pool and unmaps the free pages
    /// of its expandable segments.
    pub fn release_blocks(&mut self, pool: PoolId, context: &Option<Context>) -> Result<()> {
        let mut to_unmap = Vec::new();
        for id in self.pools.get(pool).free_block_ids() {
            let b = &self.blocks[id];
            if b.expandable_segment.is_some() {
                to_unmap.push(id);
            } else if !b.is_split() {
                self.release_block(id, context)?;
            }
        }
        for id in to_unmap {
            self.unmap_block(id, context)?;
            if !self.blocks[id].is_split() {
                self.release_expandable_segment(id)?;
            }
        }
        Ok(())
    }

    /// cudaFree's a whole free segment.
    pub fn release_block(&mut self, id: BlockId, context: &Option<Context>) -> Result<()> {
        let b = &self.blocks[id];
        assert!(b.expandable_segment.is_none() && !b.is_split());
        let (ptr, size, pool, stream, oversize) = (b.ptr, b.size, b.pool, b.stream, b.oversize_segment);
        let ctx = context.clone().or_else(|| b.context_when_segment_allocated.clone());
        self.stats.num_device_free += 1;
        self.trace_block(TraceAction::SegmentFree, id, size, ctx);
        match self.pools.custom_allocator(pool) {
            // User allocators may take other locks (e.g. the GIL), so their
            // frees run after the device lock is released.
            Some(alloc) => self.deferred_custom_frees.push((alloc, ptr, stream)),
            None => self.backend.free(self.device, ptr)?,
        }
        self.total_allocated_memory -= size;
        if let Some(pp) = self.pools.owner_mut(pool) {
            ensure!(pp.cuda_malloc_count > 0, "cudaMalloc_count of pool {:?} underflows", pool.mempool);
            pp.cuda_malloc_count -= 1;
        }
        Self::stat_types(pool).decrease(&mut self.stats.segment, 1);
        self.decrease_reserved(pool, size);
        if oversize {
            self.stats.oversize_segments.decrease(1);
        }
        self.erase_free(id);
        self.blocks.remove(id);
        Ok(())
    }

    /// Unmaps the whole pages inside free expandable block `id`; the block
    /// becomes unmapped, with free mapped remainders before and after.
    pub fn unmap_block(&mut self, id: BlockId, context: &Option<Context>) -> Result<()> {
        let (ptr, size, seg) = {
            let b = &self.blocks[id];
            (b.ptr, b.size, b.expandable_segment.expect("expandable block"))
        };
        let unmapped = self.segment_mut(seg).unmap(SegmentRange::new(ptr, size))?;
        if unmapped.size == 0 {
            return Ok(());
        }
        self.erase_free(id);
        let before_size = unmapped.ptr - ptr;
        if before_size > 0 {
            let before = self.sibling_block(id, before_size, ptr);
            let before_id = self.blocks.insert(before);
            let prev = self.blocks[id].prev;
            self.splice(before_id, prev, Some(id));
            self.insert_free(before_id);
        }
        let after_size = size - (before_size + unmapped.size);
        if after_size > 0 {
            let after = self.sibling_block(id, after_size, unmapped.ptr + unmapped.size);
            let after_id = self.blocks.insert(after);
            let next = self.blocks[id].next;
            self.splice(after_id, Some(id), next);
            self.insert_free(after_id);
        }
        {
            let b = &mut self.blocks[id];
            b.ptr = unmapped.ptr;
            b.size = unmapped.size;
            b.mapped = false;
        }
        let (prev, next) = (self.blocks[id].prev, self.blocks[id].next);
        self.try_merge_blocks(id, prev);
        self.try_merge_blocks(id, next);
        self.insert_unmapped(id);

        let b = &self.blocks[id];
        let (pool, stream) = (b.pool, b.stream);
        let ctx = context.clone().or_else(|| b.context_when_segment_allocated.clone());
        self.total_allocated_memory -= unmapped.size;
        self.decrease_reserved(pool, unmapped.size);
        if let Some(pp) = self.pools.owner_mut(pool) {
            ensure!(pp.cuda_malloc_count > 0, "cudaMalloc_count of pool {:?} underflows", pool.mempool);
            pp.cuda_malloc_count -= 1;
        }
        self.stats.num_device_free += 1;
        self.record_trace(
            TraceAction::SegmentUnmap,
            unmapped.ptr,
            unmapped.size,
            stream,
            self.device,
            pool.mempool,
            ctx,
            None,
        );
        Ok(())
    }

    /// Frees the address reservation of an expandable segment once it is a
    /// single unmapped block.
    pub fn release_expandable_segment(&mut self, id: BlockId) -> Result<()> {
        let seg = self.blocks[id].expandable_segment.expect("expandable block");
        ensure!(self.blocks[id].size == self.segment(seg).size(), "block disagrees with segment");
        ensure!(!self.blocks[id].mapped, "releasing a mapped expandable segment");
        let mut segment = self.segments.remove(&seg).expect("live segment");
        self.erase_unmapped(id);
        self.blocks.remove(id);
        segment.release()
    }

    /// Frees oversize cached segments of the request's pool and stream:
    /// one large enough if possible, else the largest until enough is free.
    pub fn release_available_cached_blocks(&mut self, p: &AllocParams, context: &Option<Context>) -> Result<bool> {
        let max_split = self.config.max_split_size();
        if max_split == usize::MAX {
            return Ok(false);
        }
        // Not during capture: the pool is the capture's private pool.
        if self.is_capture_context()? {
            return Ok(false);
        }
        let key_size = p.size.max(max_split);
        let pool = self.pools.get(p.pool);
        let first = pool.best_fit_from(p.stream, key_size).next().map(|k| k.4);
        let single = first.filter(|&id| {
            let b = &self.blocks[id];
            b.expandable_segment.is_none() && !b.is_split()
        });
        // If no single block fits: walk down from the largest smaller blocks.
        let search_key = (p.stream, key_size, i32::MIN, 0usize, BlockId::MIN);
        let candidates: Vec<(BlockId, usize)> = pool
            .blocks
            .range(..search_key)
            .rev()
            .take_while(|k| k.1 >= max_split && k.0 == p.stream)
            .map(|k| (k.4, k.1))
            .collect();
        if let Some(id) = single {
            self.release_block(id, context)?;
            return Ok(true);
        }
        let mut released = 0;
        for (id, size) in candidates {
            if released >= key_size {
                break;
            }
            let b = &self.blocks[id];
            if b.expandable_segment.is_none() && !b.is_split() {
                released += size;
                self.release_block(id, context)?;
            }
        }
        Ok(released >= key_size)
    }

    fn collect_reclaim_candidates(&self, pool: PoolId, ids: &mut Vec<BlockId>, out: &mut Vec<ReclaimCandidate>) {
        for id in self.pools.get(pool).free_block_ids() {
            let b = &self.blocks[id];
            let reclaimable = match b.expandable_segment {
                Some(seg) => self.segment(seg).unmappable_bytes(SegmentRange::new(b.ptr, b.size)),
                None if !b.is_split() => b.size,
                None => 0,
            };
            if reclaimable == 0 {
                continue;
            }
            let whole = match b.expandable_segment {
                Some(seg) => self.segment(seg).mapped_size() == reclaimable,
                None => true,
            };
            out.push(ReclaimCandidate {
                id: ids.len(),
                stream: b.stream,
                size: b.size,
                reclaimable_bytes: reclaimable,
                age: (self.free_clock - b.free_tick) as usize,
                is_expandable: b.expandable_segment.is_some(),
                is_small_pool: pool.small,
                is_whole_segment: whole,
            });
            ids.push(id);
        }
    }

    /// Lets the alloc-fail reclaim hook pick default-pool blocks to release.
    /// Returns whether memory was freed.
    pub fn run_alloc_fail_reclaim_hook(&mut self, p: &AllocParams, context: &Option<Context>) -> Result<bool> {
        let Some(hook) = self.alloc_fail_reclaim_hook.clone() else { return Ok(false) };
        let mut ids = Vec::new();
        let mut candidates = Vec::new();
        self.collect_reclaim_candidates(
            PoolId { mempool: MempoolId::DEFAULT, small: false },
            &mut ids,
            &mut candidates,
        );
        self.collect_reclaim_candidates(PoolId { mempool: MempoolId::DEFAULT, small: true }, &mut ids, &mut candidates);
        if candidates.is_empty() {
            return Ok(false);
        }
        self.stats.max_split_size = self.config.max_split_size() as i64;
        let rc = ReclaimContext {
            device: self.device,
            stream: p.stream,
            requested_size: p.size,
            alloc_size: p.alloc_size,
            total_reserved: self.total_allocated_memory,
            allowed_memory_maximum: self.allowed_memory_maximum,
            stats: &self.stats,
            device_total_memory: self.total_memory,
            is_small_pool: p.pool.small,
            is_expandable_segments_active: p.is_expandable_segments_active,
        };
        let chosen =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| hook(&rc, &candidates))).unwrap_or_else(|_| {
                crate::log::warning("Alloc-fail reclaim hook threw; falling back to the full cache release.");
                Vec::new()
            });
        let mut released = vec![false; ids.len()];
        let before = self.total_allocated_memory;
        for idx in chosen {
            if idx >= ids.len() || released[idx] {
                continue;
            }
            released[idx] = true;
            let id = ids[idx];
            if self.blocks[id].expandable_segment.is_none() {
                self.release_block(id, context)?;
            } else {
                self.unmap_block(id, context)?;
                if !self.blocks[id].is_split() {
                    self.release_expandable_segment(id)?;
                }
            }
        }
        Ok(self.total_allocated_memory < before)
    }
}
