//! Allocation: finding a free block, splitting it, and obtaining new
//! segments from the device.

use std::sync::Arc;

use parking_lot::MutexGuard;

use crate::block::{Block, BlockId};
use crate::capture::AllocationContext;
use crate::constants::{MIN_BLOCK_SIZE, SMALL_BUFFER, SMALL_SIZE};
use crate::device::state::{next_registration_counter, AllocParams, AllocationScope, DeviceState, OomRejection};
use crate::error::{BackendError, Result};
use crate::expandable::{ExpandableSegment, SegmentRange};
use crate::pool::PoolId;
use crate::sizing::{allocation_size, round_size};
use crate::trace::TraceAction;
use crate::types::{Context, MempoolId, StreamHandle};

/// Result of the locked part of an allocation.
pub(crate) enum MallocOutcome {
    Allocated(BlockId),
    /// Rejected by the `throw_on_cudamalloc_oom` policy.
    Rejected(OomRejection),
    /// Out of memory; `message` is the full error text.
    OutOfMemory {
        message: String,
        alloc_size: usize,
        allowed_or_total: usize,
        device_free: usize,
    },
}

impl DeviceState {
    pub fn alloc_params(&self, pool: PoolId, size: usize, stream: StreamHandle, alloc_size: usize) -> AllocParams {
        let user_pool = self.pools.custom_allocator(pool).is_some();
        AllocParams {
            size,
            stream,
            pool,
            alloc_size,
            // Expandable segments are never used for pools with their own allocator.
            is_expandable_segments_active: self.config.expandable_segments() && !user_pool,
            block: None,
            stat_types: Self::stat_types(pool),
            custom_allocator_failed: false,
            oom_rejection: None,
        }
    }

    /// Before searching for a block: reclaim blocks whose cross-stream uses
    /// finished. During capture event queries are illegal, so instead, if
    /// enabled, free blocks the capture graph proves safe.
    pub fn prepare_for_malloc(
        &mut self,
        context: &Option<Context>,
        stream: StreamHandle,
        capturing: bool,
    ) -> Result<()> {
        if !capturing {
            self.process_events(context)
        } else if self.config.graph_capture_record_stream_reuse() {
            self.free_safe_blocks_in_capture(context, stream)
        } else {
            Ok(())
        }
    }

    /// The locked body of `malloc`. May release the lock around device
    /// allocation and callbacks.
    pub fn malloc_locked(
        g: &mut MutexGuard<'_, DeviceState>,
        orig_size: usize,
        stream: StreamHandle,
        context: Option<Context>,
    ) -> Result<MallocOutcome> {
        let capturing = g.capture_tracker.has_active_captures();
        let (alloc_ctx, reuse_stream) = if capturing {
            let backend = g.backend.clone();
            (g.capture_tracker.allocation_context(&*backend, g.device, stream)?, g.capture_tracker.reuse_stream(stream))
        } else {
            (AllocationContext::default(), stream)
        };
        g.prepare_for_malloc(&context, stream, capturing)?;

        let size = round_size(&*g.config, orig_size);
        let alloc_size = allocation_size(&*g.config, size);
        let mut route = g.route_allocation(size, stream, isize::MAX);
        let mut params = g.alloc_params(route.pool, size, reuse_stream, alloc_size);

        let mut found = g.get_free_block(&mut params);
        // A no_grow pool that misses falls back to the enclosing scope.
        while !found && route.no_grow {
            route = g.route_allocation(size, stream, route.scope);
            params = g.alloc_params(route.pool, size, reuse_stream, alloc_size);
            found = g.get_free_block(&mut params);
        }
        if !found {
            let hooks = g.hooks.clone();
            found = DeviceState::unlocked(g, || hooks.free_memory_callbacks()) && g.get_free_block(&mut params);
        }

        if !found {
            // Garbage collection, but not during capture: cudaFree would
            // invalidate it.
            if g.allowed_memory_maximum.is_some()
                && g.config.garbage_collection_threshold() > 0.0
                && !g.is_capture_context()?
            {
                g.garbage_collect_cached_blocks(&context)?;
                DeviceState::drain_deferred_custom_frees(g);
            }
            found = Self::alloc_block(g, &mut params, false, &context)?;
            if !found && params.oom_rejection.is_none() {
                found = g.try_mempool_fallback(&mut params, size, stream, alloc_size)?;
                if !found {
                    let released = g.release_available_cached_blocks(&params, &context);
                    DeviceState::drain_deferred_custom_frees(g);
                    if released? {
                        found = Self::alloc_block(g, &mut params, false, &context)?;
                    }
                }
                let mut hook_retried = false;
                if !found && g.alloc_fail_reclaim_hook.is_some() && !g.is_capture_context()? {
                    let freed = g.run_alloc_fail_reclaim_hook(&params, &context);
                    DeviceState::drain_deferred_custom_frees(g);
                    if freed? {
                        hook_retried = true;
                        found = Self::alloc_block(g, &mut params, true, &context)?;
                    }
                }
                // Release every cached block and retry; skipped only during a
                // real capture, not for user pools.
                if !found && !g.is_capture_context()? {
                    let released = g.release_cached_blocks(&context, MempoolId::DEFAULT);
                    DeviceState::drain_deferred_custom_frees(g);
                    released?;
                    found = Self::alloc_block(g, &mut params, !hook_retried, &context)?;
                }
            }
        }

        if !found {
            if let Some(rejection) = params.oom_rejection {
                return Ok(MallocOutcome::Rejected(rejection));
            }
            return g.out_of_memory(&params, stream, context);
        }

        let block = params.block.expect("found block");
        let split = g.should_split(block, params.size, params.is_expandable_segments_active);
        let block = g.alloc_found_block(&params, orig_size, context, split)?;
        if capturing {
            g.capture_tracker.record_allocation(block, &alloc_ctx);
        }
        Ok(MallocOutcome::Allocated(block))
    }

    /// Builds the out-of-memory report after every recovery step failed.
    fn out_of_memory(
        &mut self,
        params: &AllocParams,
        stream: StreamHandle,
        context: Option<Context>,
    ) -> Result<MallocOutcome> {
        use crate::sizing::format_size;
        let (device_free, device_total) = self.backend.mem_get_info(self.device)?;
        let allowed_info =
            self.allowed_memory_maximum.map(|m| format!("{} allowed; ", format_size(m as u64))).unwrap_or_default();
        let proc_info = self.backend.process_memory_report(self.device);
        self.record_trace(
            TraceAction::Oom,
            device_free,
            params.size,
            params.stream,
            self.device,
            params.pool.mempool,
            context,
            None,
        );
        self.stats.num_ooms += 1;
        let allocated = self.aggregate_allocated();
        let reserved = self.aggregate_reserved();
        self.hooks.report_out_of_memory(params.size, allocated, reserved, self.device);

        let in_private_pools: usize =
            self.pools.private.values().map(|p| p.large.total_free_bytes() + p.small.total_free_bytes()).sum();
        let private_pool_msg = if in_private_pools > 0 {
            format!("with {} allocated in private pools (e.g., CUDA Graphs), ", format_size(in_private_pools as u64))
        } else {
            String::new()
        };
        let expandable = self.config.expandable_segments();
        let mut reserve_msg = String::new();
        if expandable && params.alloc_size <= self.total_memory {
            let total = self.total_memory;
            let reserve = self.config.expandable_segment_reserve(Some(stream), total, total + total / 8);
            if reserve < params.alloc_size {
                let class = self.config.expandable_segment_reserve_class(stream);
                let whose = if class.is_empty() {
                    " for this stream".to_string()
                } else {
                    format!(" for stream reserve class '{class}'")
                };
                reserve_msg = format!(
                    " This allocation exceeds the expandable-segment reserve of {}{whose}, and a single \
                     allocation cannot span expandable segments. Raise PYTORCH_CUDA_ALLOC_CONF \
                     expandable_segments_reserve or expandable_segments_reserve_by_class (or unset it) so that a \
                     segment is at least {}.",
                    format_size(reserve as u64),
                    format_size(params.alloc_size as u64)
                );
            }
        }
        let advice = if expandable {
            if reserve_msg.is_empty() {
                " expandable_segments is enabled. If instead the process is running out of virtual address space \
                 (VSZ), expandable segments may be over-reserving VA (each segment reserves ~9/8 of device memory, \
                 times the number of streams); reduce it via PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve / \
                 expandable_segments_reserve_by_class."
            } else {
                ""
            }
        } else {
            " If reserved but unallocated memory is large try setting \
             PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory \
             Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)"
        };
        let custom_msg = if params.custom_allocator_failed {
            " The custom allocator backing this MemPool returned nullptr. Check preceding allocator warnings or logs \
             for the underlying cause. This can indicate an allocator-specific error or memory constraint, even when \
             device-wide free memory is available."
        } else {
            ""
        };
        let message = format!(
            "CUDA out of memory. Tried to allocate {}. GPU {} has a total capacity of {} of which {} is free. \
             {proc_info}{allowed_info}Of the allocated memory {} is allocated by PyTorch, {private_pool_msg}and {} \
             is reserved by PyTorch but unallocated.{advice}{reserve_msg}{custom_msg}",
            format_size(params.alloc_size as u64),
            self.device,
            format_size(device_total as u64),
            format_size(device_free as u64),
            format_size((allocated + in_private_pools) as u64),
            format_size(reserved.saturating_sub(allocated + in_private_pools) as u64),
        );
        Ok(MallocOutcome::OutOfMemory {
            message,
            alloc_size: params.alloc_size,
            allowed_or_total: self.allowed_memory_maximum.unwrap_or(device_total),
            device_free,
        })
    }

    /// Best-fit search of `params.pool` for a free block on `params.stream`.
    /// On success the block is removed from the pool and stored in
    /// `params.block`.
    pub fn get_free_block(&mut self, p: &mut AllocParams) -> bool {
        let gc_enabled = self.allowed_memory_maximum.is_some() && self.config.garbage_collection_threshold() > 0.0;
        let max_split = self.config.max_split_size();
        let max_rounding = self.config.max_non_split_rounding_size();
        if gc_enabled {
            // Ages for garbage collection count get_free_block calls.
            self.pools.get_mut(p.pool).get_free_blocks_call_count += 1;
        }
        let Some(found) = self.best_fit_candidate(p) else { return false };
        let blocks = &self.blocks;
        let size = blocks[found].size;
        // Do not hand out an oversize block for a smaller request...
        if p.size < max_split && size >= max_split {
            return false;
        }
        // ...and round oversize requests up only within a limit.
        if p.size >= max_split && size >= p.size.saturating_add(max_rounding) {
            return false;
        }
        let erased = self.erase_free(found);
        debug_assert!(erased);
        p.block = Some(found);
        true
    }

    /// The best-fit free block for `p`, honouring expandable segments.
    fn best_fit_candidate(&self, p: &AllocParams) -> Option<BlockId> {
        let blocks = &self.blocks;
        let pool = self.pools.get(p.pool);
        let mut it = pool.best_fit_from(p.stream, p.size).map(|k| k.4).peekable();
        let mut found = it.next()?;
        if blocks[found].expandable_segment.is_none() {
            return Some(found);
        }
        if p.is_expandable_segments_active {
            // The best fit inside an expandable segment counts the unmapped
            // space it can grow into.
            let expandable_size = |id: BlockId| {
                let b = &blocks[id];
                b.size + b.next.map(|n| &blocks[n]).filter(|n| !n.mapped).map_or(0, |n| n.size)
            };
            while blocks[found].expandable_segment.is_some() {
                match it.peek() {
                    Some(&next) if expandable_size(next) < expandable_size(found) => {
                        found = next;
                        it.next();
                    }
                    _ => break,
                }
            }
            Some(found)
        } else {
            // Expandable segments were turned off after some were created
            // (e.g. to allocate IPC-shareable memory): only use regular
            // segments.
            std::iter::once(found).chain(it).find(|&id| blocks[id].expandable_segment.is_none())
        }
    }

    pub fn should_split(&self, block: BlockId, size: usize, expandable_active: bool) -> bool {
        let b = &self.blocks[block];
        if self.no_split_pools.contains(&b.pool.mempool) {
            return false;
        }
        let remaining = b.size - size;
        if b.pool.small || expandable_active {
            remaining >= MIN_BLOCK_SIZE
        } else {
            size < self.config.max_split_size() && remaining > SMALL_SIZE
        }
    }

    /// Turns the block found by `params` into an allocation of `orig_size`
    /// bytes, splitting off the remainder if `split`.
    pub fn alloc_found_block(
        &mut self,
        p: &AllocParams,
        orig_size: usize,
        context: Option<Context>,
        split: bool,
    ) -> Result<BlockId> {
        let mut id = p.block.expect("alloc_found_block needs a block");
        assert!(self.blocks[id].ptr != 0);
        let already_split = self.blocks[id].is_split();
        let expandable = self.blocks[id].expandable_segment.is_some();
        if split {
            let remaining = id;
            let (ptr, prev) = (self.blocks[remaining].ptr, self.blocks[remaining].prev);
            let mut nb = self.sibling_block(remaining, p.size, ptr);
            // The new block takes the stream and pool of the request.
            nb.stream = p.stream;
            nb.pool = p.pool;
            nb.prev = prev;
            nb.next = Some(remaining);
            let new_id = self.blocks.insert(nb);
            if let Some(prev) = prev {
                self.blocks[prev].next = Some(new_id);
            }
            {
                let r = &mut self.blocks[remaining];
                r.prev = Some(new_id);
                r.ptr += p.size;
                r.size -= p.size;
            }
            self.insert_free(remaining);
            if !expandable {
                if already_split {
                    // An inactive split block shrinks by p.size.
                    p.stat_types.decrease(&mut self.stats.inactive_split_bytes, p.size);
                } else {
                    // A new inactive split block appears.
                    let rsize = self.blocks[remaining].size;
                    p.stat_types.increase(&mut self.stats.inactive_split_bytes, rsize);
                    p.stat_types.increase(&mut self.stats.inactive_split, 1);
                }
            }
            id = new_id;
        } else if already_split && !expandable {
            let size = self.blocks[id].size;
            p.stat_types.decrease(&mut self.stats.inactive_split_bytes, size);
            p.stat_types.decrease(&mut self.stats.inactive_split, 1);
        }

        let capture_id =
            if self.capture_tracker.has_active_captures() { self.capture_id_of(p.stream)?.unwrap_or(0) } else { 0 };
        let max_split = self.config.max_split_size();
        let b = &mut self.blocks[id];
        b.allocated = true;
        b.requested_size = orig_size;
        b.capture_id = capture_id;
        b.context_when_allocated = context.clone();
        b.oversize_allocation = b.size >= max_split;
        let (size, ptr, oversize) = (b.size, b.ptr, b.oversize_allocation);
        self.trace_block(TraceAction::Alloc, id, orig_size, context);
        let inserted = self.active_blocks.insert(id);
        debug_assert!(inserted);
        let s = &mut self.stats;
        p.stat_types.increase(&mut s.allocation, 1);
        p.stat_types.increase(&mut s.allocated_bytes, size);
        p.stat_types.increase(&mut s.active, 1);
        p.stat_types.increase(&mut s.active_bytes, size);
        p.stat_types.increase(&mut s.requested_bytes, orig_size);
        if oversize {
            s.oversize_allocations.increase(1);
        }
        self.report_usage(ptr, size as i64);
        Ok(id)
    }

    /// Obtains a new segment (or grows an expandable one) for `params`.
    /// Returns false when the device or a configured limit is out of memory.
    pub fn alloc_block(
        g: &mut MutexGuard<'_, DeviceState>,
        p: &mut AllocParams,
        is_retry: bool,
        ctx: &Option<Context>,
    ) -> Result<bool> {
        let size = p.alloc_size;
        if is_retry {
            g.stats.num_alloc_retries += 1;
        }
        if let Some(max) = g.allowed_memory_maximum {
            if g.total_allocated_memory + size > max {
                return Ok(false);
            }
        }
        if g.config.throw_on_cudamalloc_oom() {
            let device_total = g.total_memory;
            let max_allowed = (g.config.per_process_memory_fraction() * device_total as f64) as usize;
            if g.total_allocated_memory + size > max_allowed {
                g.stats.num_oom_rejections += 1;
                p.oom_rejection =
                    Some(OomRejection { alloc_size: size, total_allocated: g.total_allocated_memory, device_total });
                return Ok(false);
            }
        }

        if p.is_expandable_segments_active {
            p.block = g.try_allocate_expandable_block(p.stream, p.pool, p.size, ctx)?;
            if p.block.is_some() {
                if let Some(pp) = g.pools.owner_mut(p.pool) {
                    pp.cuda_malloc_count += 1;
                    pp.used_expandable = true;
                }
            }
            return Ok(p.block.is_some());
        }

        let custom = g.pools.custom_allocator(p.pool);
        let release_lock = g.config.release_lock_on_cudamalloc() || custom.is_some();
        let backend = g.backend.clone();
        let device = g.device;
        let stream = p.stream;
        let current = g.hooks.current_stream(device);
        let capturing = backend.stream_capture_info(device, current)?.status != crate::backend::CaptureStatus::None;
        let allocate = move || -> std::result::Result<usize, BackendError> {
            let primitive = || match &custom {
                Some(a) => match a.alloc(size, device, stream) {
                    0 => Err(BackendError::OutOfMemory),
                    ptr => Ok(ptr),
                },
                None => backend.malloc(device, size),
            };
            if capturing {
                // Allocating during capture is fine as long as the memory is
                // not freed before replay.
                let mut out = Err(BackendError::OutOfMemory);
                backend.with_relaxed_capture_mode(&mut || out = primitive())?;
                out
            } else {
                primitive()
            }
        };
        let is_custom = g.pools.custom_allocator(p.pool).is_some();
        let result = if release_lock { DeviceState::unlocked(g, allocate) } else { allocate() };
        let ptr = match result {
            Ok(ptr) => ptr,
            Err(BackendError::OutOfMemory) => {
                // Every failed attempt, including ones the retry recovers;
                // info, so that only TORCH_CPP_LOG_LEVEL=INFO shows it.
                let (device_free, device_total) = g.backend.mem_get_info(device).unwrap_or((0, 0));
                crate::log::info(&format!(
                    "memory allocation failed with OOM on device {device} while trying to allocate {size} bytes \
                     (free: {device_free}, total: {device_total})."
                ));
                p.custom_allocator_failed = is_custom;
                return Ok(false);
            }
            Err(e) => return Err(e.into()),
        };

        if let Some(pp) = g.pools.owner_mut(p.pool) {
            pp.cuda_malloc_count += 1;
        }
        g.total_allocated_memory += size;
        let mut block = Block::new(device, p.stream, size, p.pool, ptr);
        block.registration_counter = next_registration_counter();
        block.oversize_segment = size >= g.config.max_split_size();
        block.context_when_segment_allocated = ctx.clone();
        let oversize = block.oversize_segment;
        let id = g.blocks.insert(block);
        p.stat_types.increase(&mut g.stats.segment, 1);
        g.increase_reserved(p.pool, size);
        if oversize {
            g.stats.oversize_segments.increase(1);
        }
        g.stats.num_device_alloc += 1;
        g.trace_block(TraceAction::SegmentAlloc, id, size, ctx.clone());
        p.block = Some(id);
        Ok(true)
    }

    /// Serves `params` from a pool that opted in with `set_use_on_oom`,
    /// before freeing cached memory.
    pub fn try_mempool_fallback(
        &mut self,
        params: &mut AllocParams,
        size: usize,
        stream: StreamHandle,
        alloc_size: usize,
    ) -> Result<bool> {
        if params.pool.is_private() {
            return Ok(false);
        }
        let candidates: Vec<MempoolId> = self.use_on_oom_pools.iter().copied().collect();
        for id in candidates {
            // A no_grow pool's miss lands here after it was searched.
            if self.allocation_scopes.iter().any(|(pid, s)| *pid == id && s.no_grow) {
                continue;
            }
            let tid = std::thread::current().id();
            let filter: crate::hooks::StreamFilter = Arc::new(move |_| std::thread::current().id() == tid);
            self.begin_allocate_to_pool(id, filter, false)?;
            let pool = self.pool_for(size, stream);
            let mut mp = self.alloc_params(pool, size, stream, alloc_size);
            mp.is_expandable_segments_active = false;
            let found = self.get_free_block(&mut mp);
            self.end_allocate_to_pool(id)?;
            self.release_pool(id)?;
            if found {
                *params = mp;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn begin_allocate_to_pool(
        &mut self,
        id: MempoolId,
        filter: crate::hooks::StreamFilter,
        no_grow: bool,
    ) -> Result<()> {
        self.create_or_incref_pool(id, None)?;
        crate::error::check!(
            !self.allocation_scopes.iter().any(|(pid, _)| *pid == id),
            "beginAllocateToPool: already recording to mempool_id"
        );
        self.allocation_scopes.push((id, AllocationScope { filter, no_grow }));
        Ok(())
    }

    /// Frees cached default-pool blocks that have gone unused the longest,
    /// once usage exceeds `garbage_collection_threshold` of the memory cap.
    pub fn garbage_collect_cached_blocks(&mut self, context: &Option<Context>) -> Result<()> {
        let Some(max) = self.allowed_memory_maximum else { return Ok(()) };
        let threshold = (self.config.garbage_collection_threshold() * max as f64) as usize;
        if self.total_allocated_memory <= threshold {
            return Ok(());
        }
        let target = self.total_allocated_memory - threshold;
        let gc_count =
            |s: &DeviceState, id: BlockId| s.pools.large.get_free_blocks_call_count - s.blocks[id].gc_count_base;

        let mut total_age: i64 = 0;
        let mut freeable: i64 = 0;
        for id in self.pools.large.free_block_ids() {
            if !self.blocks[id].is_split() {
                total_age += gc_count(self, id);
                freeable += 1;
            }
        }
        if freeable == 0 {
            return Ok(());
        }
        let mut reclaimed = 0usize;
        let mut block_freed = true;
        while reclaimed < target && block_freed && freeable > 0 {
            let age_threshold = total_age as f64 / freeable as f64;
            block_freed = false;
            for id in self.pools.large.free_block_ids() {
                let b = &self.blocks[id];
                if !b.is_split() && b.expandable_segment.is_none() && gc_count(self, id) as f64 >= age_threshold {
                    block_freed = true;
                    reclaimed += b.size;
                    total_age -= gc_count(self, id);
                    freeable -= 1;
                    self.release_block(id, context)?;
                }
            }
        }
        Ok(())
    }

    // ---- expandable segments ----

    /// The lowest-addressed run of free and unmapped blocks of `stream` that
    /// can hold `size` bytes, creating a new segment if none can. `None`
    /// when no segment could ever be large enough.
    fn find_expandable_block(&mut self, stream: StreamHandle, pool: PoolId, size: usize) -> Result<Option<BlockId>> {
        let blocks = &self.blocks;
        let allocatable = |id: Option<BlockId>| id.map(|i| &blocks[i]).is_some_and(Block::is_reusable);
        let has_space = |mut id: Option<BlockId>| {
            let mut bytes = 0;
            while bytes < size && allocatable(id) {
                let b = &blocks[id.unwrap()];
                bytes += b.size;
                id = b.next;
            }
            bytes >= size
        };
        for c in self.pools.get(pool).unmapped_of_stream(stream) {
            // There may be a free mapped block right before the gap.
            let candidate = match blocks[c].prev {
                Some(prev) if allocatable(Some(prev)) => prev,
                _ => c,
            };
            if has_space(Some(candidate)) {
                return Ok(Some(candidate));
            }
        }

        let segment_size = if pool.small { SMALL_BUFFER } else { self.config.large_segment_size() };
        let total = self.total_memory;
        let reserve = self.config.expandable_segment_reserve(Some(stream), total, total + total / 8);
        let max_handles = reserve.div_ceil(segment_size).max(1);
        let segment = ExpandableSegment::new(
            self.backend.clone(),
            self.device,
            Some(stream),
            segment_size,
            max_handles,
            self.devices_with_peer_access.clone(),
            None,
        )?;
        // One allocation cannot span segments.
        if segment.size() < size {
            return Ok(None);
        }
        let mut block = Block::new(self.device, stream, segment.size(), pool, segment.ptr());
        block.mapped = false;
        block.registration_counter = next_registration_counter();
        block.expandable_segment = Some(self.add_segment(segment));
        let id = self.blocks.insert(block);
        self.insert_unmapped(id);
        Ok(Some(id))
    }

    /// Maps `size` bytes at the start of unmapped block `to_map`, merging
    /// the result with free neighbours. False if the device is full.
    pub fn map_block(&mut self, to_map: BlockId, size: usize, ctx: &Option<Context>) -> Result<bool> {
        let (ptr, seg, block_size) = {
            let b = &self.blocks[to_map];
            assert!(!b.mapped && size <= b.size);
            assert!(b.context_when_allocated.is_none(), "unmapped blocks keep no history");
            (b.ptr, b.expandable_segment.expect("expandable block"), b.size)
        };
        let mapped = self.segment_mut(seg).map(SegmentRange::new(ptr, size))?;
        if mapped.size == 0 {
            return Ok(false);
        }
        assert!(mapped.ptr == ptr && mapped.size >= size);
        self.erase_unmapped(to_map);
        self.blocks[to_map].mapped = true;
        if mapped.size < block_size {
            let mut rest = self.sibling_block(to_map, block_size - mapped.size, ptr + mapped.size);
            rest.mapped = false;
            let rest_id = self.blocks.insert(rest);
            let next = self.blocks[to_map].next;
            self.splice(rest_id, Some(to_map), next);
            self.insert_unmapped(rest_id);
            self.blocks[to_map].size = mapped.size;
        }
        let (prev, next) = (self.blocks[to_map].prev, self.blocks[to_map].next);
        self.try_merge_blocks(to_map, prev);
        self.try_merge_blocks(to_map, next);
        self.insert_free(to_map);

        let pool = self.blocks[to_map].pool;
        self.total_allocated_memory += mapped.size;
        self.increase_reserved(pool, mapped.size);
        self.stats.num_device_alloc += 1;
        let (stream, mempool) = (self.blocks[to_map].stream, pool.mempool);
        self.record_trace(
            TraceAction::SegmentMap,
            mapped.ptr,
            mapped.size,
            stream,
            self.device,
            mempool,
            ctx.clone(),
            None,
        );
        let b = &mut self.blocks[to_map];
        if b.prev.is_none() && b.context_when_segment_allocated.is_none() {
            b.context_when_segment_allocated = ctx.clone();
        }
        Ok(true)
    }

    /// Splits unmapped `block` so that a block starts `offset` bytes in;
    /// returns that block.
    pub fn split_unmapped_block(&mut self, block: BlockId, offset: usize) -> BlockId {
        let (mapped, size, ptr) = {
            let b = &self.blocks[block];
            (b.mapped, b.size, b.ptr)
        };
        assert!(!mapped && offset < size);
        if offset == 0 {
            return block;
        }
        self.erase_unmapped(block);
        let mut tail = self.sibling_block(block, size - offset, ptr + offset);
        tail.mapped = false;
        let tail_id = self.blocks.insert(tail);
        self.blocks[block].size = offset;
        let next = self.blocks[block].next;
        self.splice(tail_id, Some(block), next);
        self.insert_unmapped(block);
        self.insert_unmapped(tail_id);
        tail_id
    }

    fn try_allocate_expandable_block(
        &mut self,
        stream: StreamHandle,
        pool: PoolId,
        size: usize,
        ctx: &Option<Context>,
    ) -> Result<Option<BlockId>> {
        let Some(mut candidate) = self.find_expandable_block(stream, pool, size)? else {
            return Ok(None);
        };
        // candidate is one of: unmapped -> none, unmapped -> free -> ...,
        // free -> unmapped -> ...
        if !self.blocks[candidate].mapped {
            let to_map = self.blocks[candidate].size.min(size);
            if !self.map_block(candidate, to_map, ctx)? {
                return Ok(None);
            }
        }
        assert!(self.blocks[candidate].mapped);
        while self.blocks[candidate].size < size {
            // free -> unmapped: map part of the gap; it merges with candidate.
            let remaining = size - self.blocks[candidate].size;
            let next = self.blocks[candidate].next.expect("room checked by find_expandable_block");
            let to_map = remaining.min(self.blocks[next].size);
            if !self.map_block(next, to_map, ctx)? {
                return Ok(None);
            }
            candidate = next;
        }
        self.erase_free(candidate);
        Ok(Some(candidate))
    }

    /// Merges free neighbour `src` into `dst`. Returns the bytes subsumed,
    /// 0 if `src` is absent, busy or differently mapped.
    pub fn try_merge_blocks(&mut self, dst: BlockId, src: Option<BlockId>) -> usize {
        let Some(src) = src else { return 0 };
        {
            let (s, d) = (&self.blocks[src], &self.blocks[dst]);
            if !s.is_reusable() || d.mapped != s.mapped {
                return 0;
            }
            assert!(d.is_split() && s.is_split());
        }
        let src_mapped = self.blocks[src].mapped;
        let erased = if src_mapped { self.erase_free(src) } else { self.erase_unmapped(src) };
        debug_assert!(erased);
        let s = self.blocks.remove(src);
        let before = self.blocks[dst].prev == Some(src);
        // Set keys derive from ptr and size, so dst must be out of the best-fit
        // set; an unmapped dst may stay in its address set when it keeps its
        // start address.
        debug_assert!(
            self.blocks[dst].membership == crate::block::Membership::None
                || (!before && self.blocks[dst].membership == crate::block::Membership::Unmapped)
        );
        if before {
            // [src dst]
            let d = &mut self.blocks[dst];
            d.ptr = s.ptr;
            d.prev = s.prev;
            d.context_when_segment_allocated = s.context_when_segment_allocated;
            if let Some(p) = s.prev {
                self.blocks[p].next = Some(dst);
            }
        } else {
            // [dst src]
            self.blocks[dst].next = s.next;
            if let Some(n) = s.next {
                self.blocks[n].prev = Some(dst);
            }
        }
        let d = &mut self.blocks[dst];
        d.oversize_segment |= s.oversize_segment;
        d.size += s.size;
        s.size
    }
}
