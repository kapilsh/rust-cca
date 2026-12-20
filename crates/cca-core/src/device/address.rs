//! Exact-address allocation and restoring expandable segments recorded by
//! another process, which together let a serialized CUDA graph get its
//! memory back at the addresses baked into it.

use crate::block::{Block, BlockId};
use crate::capture::AllocationContext;
use crate::constants::{MIN_BLOCK_SIZE, SMALL_BUFFER};
use crate::device::state::{next_registration_counter, DeviceState};
use crate::error::{check, AllocError, Result};
use crate::expandable::ExpandableSegment;
use crate::pool::PoolId;
use crate::sizing::{allocation_size, round_size};
use crate::types::{Context, MempoolId, ShareableHandleType, StreamHandle};

impl DeviceState {
    /// The free block of `pool` on `stream` containing
    /// `[addr, addr + size)`, removed from the pool.
    fn take_free_block_containing(
        &mut self,
        pool: PoolId,
        size: usize,
        stream: StreamHandle,
        addr: usize,
    ) -> Option<BlockId> {
        let id = self.pools.get(pool).free_block_at_or_before(stream, addr)?;
        let b = &self.blocks[id];
        if addr < b.ptr {
            return None;
        }
        let offset = addr - b.ptr;
        if offset > b.size || size > b.size - offset {
            return None;
        }
        self.erase_free(id);
        Some(id)
    }

    /// Allocates `orig_size` bytes starting exactly at `addr`, carved out of
    /// a free cached block. `None` if no free block covers the range.
    pub fn malloc_with_address_locked(
        &mut self,
        orig_size: usize,
        stream: StreamHandle,
        addr: usize,
        context: Option<Context>,
    ) -> Result<Option<BlockId>> {
        check!(
            addr % MIN_BLOCK_SIZE == 0,
            "mallocWithAddress: addr must be aligned to kMinBlockSize ({MIN_BLOCK_SIZE} bytes), got {addr:#x}"
        );
        let capturing = self.capture_tracker.has_active_captures();
        let alloc_ctx = if capturing {
            let backend = self.backend.clone();
            self.capture_tracker.allocation_context(&*backend, self.device, stream)?
        } else {
            AllocationContext::default()
        };
        self.prepare_for_malloc(&context, stream, capturing)?;
        let size = round_size(&*self.config, orig_size);
        let reuse_stream = if capturing { self.capture_tracker.reuse_stream(stream) } else { stream };
        // The prefix may be much larger than the request when small blocks
        // coalesced, but both come from the request's pool.
        let pool = self.pool_for(size, stream);
        let Some(containing) = self.take_free_block_containing(pool, size, reuse_stream, addr) else {
            return Ok(None);
        };

        // The prefix gets a synthetic malloc/free pair, tagged for
        // visualization without touching the user's metadata.
        self.internal_metadata_tag = "mallocWithAddress".to_string();
        let result = (|| {
            let prefix_size = addr - self.blocks[containing].ptr;
            let mut prefix = None;
            let mut source = containing;
            if prefix_size > 0 {
                let mut params =
                    self.alloc_params(pool, prefix_size, reuse_stream, allocation_size(&*self.config, prefix_size));
                params.block = Some(containing);
                let p = self.alloc_found_block(&params, prefix_size, context.clone(), true)?;
                source = self.blocks[p].next.expect("prefix was split off");
                // alloc_found_block returned the remainder to the pool.
                self.erase_free(source);
                prefix = Some(p);
            }
            let mut params = self.alloc_params(pool, size, reuse_stream, allocation_size(&*self.config, size));
            params.block = Some(source);
            let split = self.should_split(source, size, params.is_expandable_segments_active);
            let block = self.alloc_found_block(&params, orig_size, context.clone(), split)?;
            if let Some(p) = prefix {
                self.free_locked(p, &None)?;
            }
            Ok::<_, AllocError>(block)
        })();
        self.internal_metadata_tag.clear();
        let block = result?;
        if capturing {
            self.capture_tracker.record_allocation(block, &alloc_ctx);
        }
        Ok(Some(block))
    }

    /// Re-creates an expandable segment at `address` with the recorded
    /// reservation and page size, mapping `mapped_ranges` (offset, length)
    /// as free blocks of `mempool_id`'s pool.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_expandable_segment(
        &mut self,
        stream: StreamHandle,
        mempool_id: MempoolId,
        is_small: bool,
        address: usize,
        reserve_size: usize,
        segment_size: usize,
        handle_type: ShareableHandleType,
        mapped_ranges: &[(usize, usize)],
    ) -> Result<()> {
        check!(
            self.config.expandable_segments(),
            "restoring expandable segments requires PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
        );
        let pool = PoolId { mempool: mempool_id, small: is_small };
        if !mempool_id.is_default() {
            check!(
                self.pools.private.contains_key(&mempool_id),
                "no live memory pool with id ({}, {}); create it first (e.g. torch.cuda.MemPool) so it outlives the restored segment",
                mempool_id.0,
                mempool_id.1
            );
            check!(
                self.pools.private[&mempool_id].allocator.is_none(),
                "cannot restore an expandable segment into a memory pool with a custom allocator"
            );
        }
        check!(
            !is_small || segment_size == SMALL_BUFFER,
            "a small-pool expandable segment must use {SMALL_BUFFER} byte segments, not {segment_size}"
        );
        check!(
            segment_size > 0 && reserve_size > 0 && reserve_size % segment_size == 0,
            "a {reserve_size} byte expandable reservation cannot be made of {segment_size} byte segments"
        );
        check!(!mapped_ranges.is_empty(), "restoring an expandable segment needs at least one mapped range");
        let mut prev_end: Option<usize> = None;
        for &(offset, length) in mapped_ranges {
            check!(
                offset % segment_size == 0 && length % segment_size == 0,
                "mapped range ({offset}, {length}) is not aligned to the {segment_size} byte segment size"
            );
            check!(
                length > 0
                    && prev_end.is_none_or(|e| offset > e)
                    && length <= reserve_size
                    && offset <= reserve_size - length,
                "mapped ranges must be non-empty, sorted, non-adjacent and fit in a {reserve_size} byte expandable segment; got ({offset}, {length})"
            );
            prev_end = Some(offset + length);
        }
        if handle_type != ShareableHandleType::Unspecified {
            check!(
                self.backend.shareable_handle_type(self.device) != ShareableHandleType::Unspecified,
                "the expandable segment at {address} was saved with shareable handles, but this process creates none; set TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC=1"
            );
        }
        if handle_type == ShareableHandleType::Fabric {
            check!(
                self.backend.shareable_handle_type(self.device) == ShareableHandleType::Fabric,
                "the expandable segment at {address} was saved with fabric handles, but device {} has no fabric access here",
                self.device
            );
        }

        let segment = ExpandableSegment::new(
            self.backend.clone(),
            self.device,
            Some(stream),
            segment_size,
            reserve_size / segment_size,
            self.devices_with_peer_access.clone(),
            Some(address),
        )?;
        let (base, size) = (segment.ptr(), segment.size());
        let seg = self.add_segment(segment);
        let mut whole = Block::new(self.device, stream, size, pool, base);
        whole.mapped = false;
        whole.expandable_segment = Some(seg);
        whole.registration_counter = next_registration_counter();
        let whole = self.blocks.insert(whole);
        self.insert_unmapped(whole);

        let result = (|| {
            for &(offset, length) in mapped_ranges {
                // Look the block up by address each time: mapping merges
                // neighbours, which deletes blocks.
                let containing = self
                    .pools
                    .get(pool)
                    .unmapped_at_or_before(stream, base + offset)
                    .expect("restored range lies in the reservation");
                let start = self.blocks[containing].ptr;
                assert!(start <= base + offset && base + offset + length <= start + self.blocks[containing].size);
                let target = self.split_unmapped_block(containing, base + offset - start);
                if !self.map_block(target, length, &None)? {
                    return Err(AllocError::OutOfMemory(crate::error::OutOfMemory {
                        message: format!(
                            "failed to map {length} bytes at offset {offset} of a restored expandable segment"
                        ),
                        device: self.device,
                        alloc_size: length,
                    }));
                }
                // Each mapped run is released by one unmap, which counts down.
                if let Some(pp) = self.pools.owner_mut(pool) {
                    pp.cuda_malloc_count += 1;
                    pp.used_expandable = true;
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            self.undo_restore(pool, seg)?;
            return Err(e);
        }
        Ok(())
    }

    /// Unmaps and releases a partly restored segment so the address can be
    /// reserved again.
    fn undo_restore(&mut self, pool: PoolId, seg: crate::block::SegmentId) -> Result<()> {
        let mapped: Vec<BlockId> = self
            .pools
            .get(pool)
            .free_block_ids()
            .into_iter()
            .filter(|&b| self.blocks[b].expandable_segment == Some(seg))
            .collect();
        for b in mapped {
            self.unmap_block(b, &None)?;
        }
        let head = self
            .pools
            .get(pool)
            .unmapped
            .iter()
            .map(|k| k.2)
            .find(|&b| self.blocks[b].expandable_segment == Some(seg) && self.blocks[b].prev.is_none())
            .expect("restored segment head");
        while let Some(next) = self.blocks[head].next {
            self.try_merge_blocks(head, Some(next));
        }
        self.release_expandable_segment(head)
    }
}
