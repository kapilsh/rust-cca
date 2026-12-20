//! The caching allocator of one device (`DeviceCachingAllocator`).
//!
//! [`DeviceAllocator`] is the public face: each method takes the device lock,
//! gathers a context (outside the lock: recorders may take other locks), and
//! calls into [`state::DeviceState`], whose methods are split by topic:
//!
//! - `alloc`: block search, splitting, new segments, expandable growth, GC
//! - `free`: frees, cross-stream events, frees deferred by graph capture
//! - `release`: returning cached memory (empty_cache, OOM recovery)
//! - `pools`: private pools and allocation routing scopes
//! - `checkpoint`: private-pool checkpoints for CUDA graph trees
//! - `snapshot`: memory snapshots
//! - `address`: exact-address allocation and segment restoration
//! - `invariants`: full consistency check for tests

mod address;
mod alloc;
mod checkpoint;
mod free;
mod invariants;
mod pools;
mod release;
mod snapshot;
pub(crate) mod state;

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, MutexGuard, RwLock};

pub use checkpoint::{BlockState, PrivatePoolState, SegmentState};

use self::state::run_custom_frees;
use crate::backend::Backend;
use crate::block::BlockId;
use crate::capture::CaptureRegistration;
use crate::config::ConfigSource;
use crate::constants::{CUDA_IPC_HANDLE_SIZE, SMALL_BUFFER};
use crate::error::{check, AllocError, OutOfMemory, Result};
use crate::events::EventPool;
use crate::expandable::SegmentRange;
use crate::hash::HashSet;
use crate::hooks::{Hooks, PoolAllocator, StreamFilter};
use crate::snapshot::SegmentInfo;
use crate::stats::DeviceStats;
use crate::trace::{TraceAction, TraceEntry};
use crate::types::{
    CaptureId, Context, ContextRecorder, DeviceIndex, MempoolId, RecordContext, ShareableHandleType, Stream,
    StreamHandle,
};
use alloc::MallocOutcome;
use state::DeviceState;

/// Called after an out-of-memory error with
/// `(device, alloc_size, allowed_or_total_memory, device_free)`.
pub type OomObserver = Arc<dyn Fn(i64, usize, usize, usize) + Send + Sync>;
/// Called (on a separate thread) when the `throw_on_cudamalloc_oom` policy
/// rejects an allocation, with `(device, alloc_size, total_allocated,
/// device_total)`.
pub type OomRejectionObserver = Arc<dyn Fn(i64, usize, usize, usize) + Send + Sync>;
/// Sees every trace event, whether or not history is recorded. Runs under
/// the device lock: it must not call back into the allocator.
pub type TraceTracker = Arc<dyn Fn(&TraceEntry) + Send + Sync>;
/// Picks which candidates to release when an allocation fails; returns
/// their ids. Runs under the device lock.
pub type ReclaimHook = Arc<dyn Fn(&ReclaimContext<'_>, &[ReclaimCandidate]) -> Vec<usize> + Send + Sync>;

/// The failed allocation a [`ReclaimHook`] gets.
#[derive(Debug)]
pub struct ReclaimContext<'a> {
    pub device: DeviceIndex,
    pub stream: StreamHandle,
    /// Requested size after rounding.
    pub requested_size: usize,
    /// Bytes the allocator tried to reserve.
    pub alloc_size: usize,
    /// Bytes reserved on the device, all pools included.
    pub total_reserved: usize,
    pub allowed_memory_maximum: Option<usize>,
    pub stats: &'a DeviceStats,
    pub device_total_memory: usize,
    pub is_small_pool: bool,
    pub is_expandable_segments_active: bool,
}

/// A free default-pool block the reclaim hook may ask to release.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReclaimCandidate {
    pub id: usize,
    pub stream: StreamHandle,
    pub size: usize,
    /// Bytes released: whole pages for expandable segments, else `size`.
    pub reclaimable_bytes: usize,
    /// Blocks freed into the device's default pools since this one.
    pub age: usize,
    pub is_expandable: bool,
    pub is_small_pool: bool,
    pub is_whole_segment: bool,
}

/// Mapped bytes of one expandable segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSegmentSize {
    pub stream: StreamHandle,
    pub is_small_pool: bool,
    pub total_size: usize,
}

/// An IPC handle for an allocation and its offset into the shared range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareableHandle {
    pub offset: usize,
    pub handle: Vec<u8>,
}

/// Version byte of serialized IPC handles.
pub const SHAREABLE_HANDLE_VERSION: u8 = 3;
/// Handle type byte: a cudaMalloc'd segment followed by a cudaIpcMemHandle.
pub const SHAREABLE_CUDA_MALLOC: u8 = b'c';
/// Handle type byte: an expandable segment range.
pub const SHAREABLE_CUDA_EXPANDABLE_SEGMENT: u8 = b'e';

/// A block handed to the client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub ptr: usize,
    pub block: BlockId,
}

/// Restoring a checkpoint: pointers freed, and allocations re-created.
#[derive(Debug, Default)]
pub struct CheckpointRestore {
    pub allocations_freed: Vec<usize>,
    pub allocations_created: Vec<Allocation>,
}

pub struct DeviceAllocator {
    device: DeviceIndex,
    state: Mutex<DeviceState>,
    /// Copy of the state's record_context, readable without the lock.
    record_context: AtomicU8,
    context_recorder: RwLock<Option<ContextRecorder>>,
}

impl DeviceAllocator {
    pub(crate) fn new(
        device: DeviceIndex,
        backend: Arc<dyn Backend>,
        hooks: Arc<dyn Hooks>,
        config: Arc<dyn ConfigSource>,
        event_pool: Arc<EventPool>,
    ) -> Result<Self> {
        Ok(DeviceAllocator {
            device,
            state: Mutex::new(DeviceState::new(device, backend, hooks, config, event_pool)?),
            record_context: AtomicU8::new(RecordContext::Never as u8),
            context_recorder: RwLock::new(None),
        })
    }

    pub fn device(&self) -> DeviceIndex {
        self.device
    }

    /// Context of the caller if recording at `level` or above. Must be
    /// called without the device lock.
    fn gather_context(&self, level: RecordContext) -> Option<Context> {
        if (self.record_context.load(Ordering::Relaxed)) < level as u8 {
            return None;
        }
        let recorder = self.context_recorder.read().clone();
        recorder.and_then(|r| r())
    }

    fn lock(&self) -> MutexGuard<'_, DeviceState> {
        self.state.lock()
    }

    /// Runs `f` under the lock, then makes the user-allocator frees it
    /// queued, also when `f` fails. Free failures are logged.
    fn with_lock<R>(&self, f: impl FnOnce(&mut MutexGuard<'_, DeviceState>) -> Result<R>) -> Result<R> {
        let mut g = self.lock();
        let r = f(&mut g);
        let frees = std::mem::take(&mut g.deferred_custom_frees);
        drop(g);
        run_custom_frees(frees, self.device, false)?;
        r
    }

    // ---- allocation ----

    /// Allocates `size` bytes for use on `stream`. `Ok(None)` when the
    /// `throw_on_cudamalloc_oom` policy rejects the request.
    pub fn malloc(&self, size: usize, stream: StreamHandle) -> Result<Option<Allocation>> {
        let context = self.gather_context(RecordContext::State);
        let mut g = self.lock();
        let outcome = DeviceState::malloc_locked(&mut g, size, stream, context);
        let frees = std::mem::take(&mut g.deferred_custom_frees);
        let (oom_observers, rejection_observers) = match &outcome {
            Ok(MallocOutcome::OutOfMemory { .. }) => (g.oom_observers.clone(), Vec::new()),
            Ok(MallocOutcome::Rejected(_)) => (Vec::new(), g.oom_rejection_observers.clone()),
            _ => (Vec::new(), Vec::new()),
        };
        let allocation = match &outcome {
            Ok(MallocOutcome::Allocated(b)) => Some(Allocation { ptr: g.blocks[*b].ptr, block: *b }),
            _ => None,
        };
        drop(g);
        run_custom_frees(frees, self.device, false)?;
        let device = self.device as i64;
        match outcome? {
            MallocOutcome::Allocated(_) => Ok(allocation),
            MallocOutcome::Rejected(r) => {
                if !rejection_observers.is_empty() {
                    // Off the allocating thread, to keep the rejection fast.
                    std::thread::spawn(move || {
                        for obs in rejection_observers {
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                obs(device, r.alloc_size, r.total_allocated, r.device_total)
                            }));
                        }
                    });
                }
                Ok(None)
            }
            MallocOutcome::OutOfMemory { message, alloc_size, allowed_or_total, device_free } => {
                for obs in oom_observers {
                    obs(device, alloc_size, allowed_or_total, device_free);
                }
                Err(AllocError::OutOfMemory(OutOfMemory { message, device: self.device, alloc_size }))
            }
        }
    }

    /// Allocates `size` bytes at exactly `addr`, which must lie in a free
    /// cached block of the request's pool and stream.
    pub fn malloc_with_address(&self, size: usize, stream: StreamHandle, addr: usize) -> Result<Option<Allocation>> {
        let context = self.gather_context(RecordContext::State);
        self.with_lock(|g| {
            Ok(g.malloc_with_address_locked(size, stream, addr, context)?
                .map(|b| Allocation { ptr: g.blocks[b].ptr, block: b }))
        })
    }

    pub fn free(&self, block: BlockId) -> Result<()> {
        let context = self.gather_context(RecordContext::All);
        self.with_lock(|g| g.free_locked(block, &context))
    }

    /// Context recorded when the block was allocated.
    pub fn block_context(&self, block: BlockId) -> Option<Context> {
        self.lock().blocks[block].context_when_allocated.clone()
    }

    /// Allocation stream, capture id (0 outside capture) and whether the
    /// block belongs to a private pool.
    pub fn allocation_stream_info(&self, block: BlockId) -> (StreamHandle, CaptureId, bool) {
        let g = self.lock();
        let b = &g.blocks[block];
        (b.stream, b.capture_id, b.pool.is_private())
    }

    /// Whether this allocator obtained the block's memory itself, rather than
    /// a pool's user allocator.
    pub fn mapped_by_self(&self, block: BlockId) -> bool {
        let g = self.lock();
        let pool = g.blocks[block].pool;
        g.pools.custom_allocator(pool).is_none()
    }

    /// Size the client asked for and the block's size.
    pub fn block_sizes(&self, block: BlockId) -> (usize, usize) {
        let g = self.lock();
        let b = &g.blocks[block];
        (b.requested_size, b.size)
    }

    pub fn record_stream(&self, block: BlockId, stream: Stream) -> Result<()> {
        let mut g = self.lock();
        if stream.handle == g.blocks[block].stream {
            // Uses on the allocation stream need no synchronization.
            return Ok(());
        }
        if g.capture_tracker.has_active_captures()
            && g.capture_tracker.reuse_stream(stream.handle) == g.blocks[block].stream
        {
            return Ok(());
        }
        g.blocks[block].stream_uses.insert(stream);
        if g.is_capture_context()? {
            g.block_to_cudagraph_stream_uses.entry(block).or_default().insert(stream);
        }
        Ok(())
    }

    /// Start and total size of the segment holding `block`.
    pub fn base_allocation(&self, block: BlockId) -> Result<(usize, usize)> {
        let g = self.lock();
        check!(
            g.blocks[block].expandable_segment.is_none(),
            "Tensors allocated with expandable_segments:True cannot be shared between processes. Consider using \
             expandable_segments:False in data loading workers via \
             torch.cuda.memory._set_allocator_settings('expandable_segments:False')"
        );
        let mut head = block;
        while let Some(p) = g.blocks[head].prev {
            head = p;
        }
        let base = g.blocks[head].ptr;
        let mut size = 0;
        let mut cur = Some(head);
        while let Some(c) = cur {
            size += g.blocks[c].size;
            cur = g.blocks[c].next;
        }
        Ok((base, size))
    }

    pub fn share_ipc_handle(&self, block: BlockId) -> Result<ShareableHandle> {
        let mut g = self.lock();
        let mut out = vec![SHAREABLE_HANDLE_VERSION];
        let (ptr, size, seg) = {
            let b = &g.blocks[block];
            (b.ptr, b.size, b.expandable_segment)
        };
        let offset = match seg {
            None => {
                out.push(SHAREABLE_CUDA_MALLOC);
                let mut head = block;
                while let Some(p) = g.blocks[head].prev {
                    head = p;
                }
                let base = g.blocks[head].ptr;
                let handle = g.backend.ipc_get_mem_handle(g.device, base)?;
                debug_assert_eq!(handle.len(), CUDA_IPC_HANDLE_SIZE);
                out.extend_from_slice(&handle);
                ptr - base
            }
            Some(seg) => {
                out.push(SHAREABLE_CUDA_EXPANDABLE_SEGMENT);
                let full = g.segment_mut(seg).share(SegmentRange::new(ptr, size), &mut out)?;
                ptr - full.ptr
            }
        };
        Ok(ShareableHandle { offset, handle: out })
    }

    /// Records an `Annotate` trace entry for an allocation.
    pub fn annotate(&self, block: BlockId, metadata: &str) {
        let context = self.gather_context(RecordContext::Alloc);
        let mut g = self.lock();
        let b = &g.blocks[block];
        let (ptr, size, stream, mempool) = (b.ptr, b.requested_size, b.stream, b.pool.mempool);
        let device = g.device;
        g.record_trace(TraceAction::Annotate, ptr, size, stream, device, mempool, context, Some(metadata.to_string()));
    }

    // ---- memory limits and cache ----

    pub fn memory_fraction(&self) -> f64 {
        let g = self.lock();
        match g.allowed_memory_maximum {
            None => 1.0,
            Some(m) => m as f64 / g.total_memory as f64,
        }
    }

    pub fn set_memory_fraction(&self, fraction: f64) -> Result<()> {
        self.lock().set_memory_fraction(fraction)
    }

    pub fn expandable_segment_sizes(&self) -> Vec<StreamSegmentSize> {
        let g = self.lock();
        g.segments
            .values()
            .filter_map(|s| {
                s.stream().map(|stream| StreamSegmentSize {
                    stream,
                    is_small_pool: s.segment_size() == SMALL_BUFFER,
                    total_size: s.mapped_size(),
                })
            })
            .collect()
    }

    /// Returns cached memory to the device: the default pools' and unused
    /// pools' if `mempool` is the default, else only that pool's.
    pub fn empty_cache(&self, mempool: MempoolId) -> Result<()> {
        let context = self.gather_context(RecordContext::All);
        let mut g = self.lock();
        let released = g.release_cached_blocks(&context, mempool);
        let frees = std::mem::take(&mut g.deferred_custom_frees);
        drop(g);
        // As in PyTorch, a failed free is raised unless the release itself
        // failed, which wins.
        let freed = run_custom_frees(frees, self.device, released.is_ok());
        released.and(freed)
    }

    /// Largest cached free block, starting from `largest` (or, if 0, the
    /// device's free memory).
    pub fn cache_info(&self, mut largest: usize) -> Result<usize> {
        let g = self.lock();
        if largest == 0 {
            largest = g.backend.mem_get_info(g.device)?.0;
        }
        for pool in g.pools.all() {
            for key in &pool.blocks {
                largest = largest.max(key.1);
            }
        }
        Ok(largest)
    }

    // ---- statistics ----

    pub fn stats(&self) -> DeviceStats {
        let g = self.lock();
        let mut s = g.stats.clone();
        s.max_split_size = g.config.max_split_size() as i64;
        s
    }

    pub fn reset_accumulated_stats(&self) {
        self.lock().stats.reset_accumulated();
    }

    pub fn reset_peak_stats(&self) {
        self.lock().stats.reset_peak();
    }

    // ---- snapshots and history ----

    pub fn snapshot(&self, mempool: MempoolId) -> Vec<SegmentInfo> {
        self.lock().snapshot(mempool)
    }

    pub fn trace(&self) -> Vec<TraceEntry> {
        self.lock().alloc_buffer.entries()
    }

    pub fn record_history(
        &self,
        enabled: bool,
        recorder: Option<ContextRecorder>,
        max_entries: usize,
        when: RecordContext,
        clear_history: bool,
        skip_actions: &[String],
    ) -> Result<()> {
        check!(when == RecordContext::Never || recorder.is_some(), "a context recorder is required");
        let skip: HashSet<TraceAction> = skip_actions.iter().map(|a| TraceAction::parse(a)).collect::<Result<_>>()?;
        let mut g = self.lock();
        g.record_history = enabled;
        g.skip_actions = skip;
        *self.context_recorder.write() = if enabled { recorder } else { None };
        g.alloc_buffer.set_max_entries(max_entries);
        g.record_context = if enabled { when } else { RecordContext::Never };
        self.record_context.store(g.record_context as u8, Ordering::Relaxed);
        if !enabled || clear_history {
            g.alloc_buffer.clear();
        }
        Ok(())
    }

    pub fn is_history_enabled(&self) -> bool {
        self.lock().record_history
    }

    pub fn attach_oom_observer(&self, observer: OomObserver) {
        self.lock().oom_observers.push(observer);
    }

    pub fn attach_oom_rejection_observer(&self, observer: OomRejectionObserver) {
        self.lock().oom_rejection_observers.push(observer);
    }

    pub fn exchange_reclaim_hook(&self, hook: Option<ReclaimHook>) -> Option<ReclaimHook> {
        std::mem::replace(&mut self.lock().alloc_fail_reclaim_hook, hook)
    }

    pub fn attach_trace_tracker(&self, tracker: TraceTracker) {
        self.lock().trace_trackers.push(tracker);
    }

    // ---- private pools and capture ----

    pub fn create_or_incref_pool(&self, id: MempoolId, allocator: Option<Arc<dyn PoolAllocator>>) -> Result<()> {
        self.lock().create_or_incref_pool(id, allocator)
    }

    pub fn set_use_on_oom(&self, id: MempoolId, use_on_oom: bool) {
        let mut g = self.lock();
        if use_on_oom {
            g.use_on_oom_pools.insert(id);
        } else {
            g.use_on_oom_pools.remove(&id);
        }
    }

    pub fn set_no_split(&self, id: MempoolId) {
        self.lock().no_split_pools.insert(id);
    }

    pub fn begin_allocate_to_pool(&self, id: MempoolId, filter: StreamFilter) -> Result<()> {
        self.lock().begin_allocate_to_pool(id, filter, false)
    }

    pub fn begin_allocate_to_pool_no_grow(&self, id: MempoolId, filter: StreamFilter) -> Result<()> {
        self.lock().begin_allocate_to_pool_no_grow(id, filter)
    }

    pub fn end_allocate_to_pool(&self, id: MempoolId) -> Result<()> {
        let context = self.gather_context(RecordContext::All);
        self.lock().end_allocate_to_pool_with_context(id, &context)
    }

    pub fn release_pool(&self, id: MempoolId) -> Result<()> {
        self.lock().release_pool(id)
    }

    pub fn pool_use_count(&self, id: MempoolId) -> Result<i32> {
        self.lock().pool_use_count(id)
    }

    /// A stream capture began on this device. With a registration, frees
    /// are checked against the capture tree.
    pub fn mark_capture_begin(&self, registration: Option<&CaptureRegistration>) {
        let mut g = self.lock();
        match registration {
            Some(r) => g.capture_tracker.capture_begin_registered(r),
            None => g.capture_tracker.capture_begin(),
        }
    }

    /// A stream capture ended. With a capture id, returns the number of
    /// invalid frees seen during it.
    pub fn mark_capture_end(&self, capture_id: Option<CaptureId>) -> usize {
        let mut g = self.lock();
        match capture_id {
            Some(id) => g.capture_tracker.capture_end_registered(id),
            None => {
                g.capture_tracker.capture_end();
                0
            }
        }
    }

    pub fn is_capture_context(&self) -> Result<bool> {
        self.lock().is_capture_context()
    }

    /// Whether exactly `expected` (and nothing else) is live in the pool.
    pub fn check_pool_live_allocations(
        &self,
        id: MempoolId,
        expected: &std::collections::HashSet<usize>,
        include_in_flight: bool,
    ) -> Result<bool> {
        let context = if include_in_flight { self.gather_context(RecordContext::State) } else { None };
        let mut g = self.lock();
        if include_in_flight && !g.capture_tracker.has_active_captures() {
            g.process_events(&context)?;
        }
        check!(g.pools.private.contains_key(&id), "Could not find pool of id");
        let mut count = 0;
        for &b in &g.active_blocks {
            let blk = &g.blocks[b];
            let live = blk.allocated || (include_in_flight && (blk.event_count > 0 || !blk.stream_uses.is_empty()));
            if live && blk.pool.mempool == id {
                if !expected.contains(&blk.ptr) {
                    return Ok(false);
                }
                count += 1;
            }
        }
        Ok(count == expected.len())
    }

    pub fn checkpoint_state(&self, id: MempoolId) -> Result<PrivatePoolState> {
        let context = self.gather_context(RecordContext::All);
        self.lock().checkpoint_state(id, &context)
    }

    pub fn set_checkpoint_state(&self, state: &PrivatePoolState) -> Result<CheckpointRestore> {
        let context = self.gather_context(RecordContext::All);
        self.with_lock(|g| {
            let rr = g.set_checkpoint_state(state, &context)?;
            Ok(CheckpointRestore {
                allocations_freed: rr.allocations_freed,
                allocations_created: rr
                    .allocations_created
                    .into_iter()
                    .map(|b| Allocation { ptr: g.blocks[b].ptr, block: b })
                    .collect(),
            })
        })
    }

    pub fn add_peer_access(&self, device: DeviceIndex) -> Result<()> {
        let mut g = self.lock();
        if g.devices_with_peer_access.contains(&device) {
            return Ok(());
        }
        g.devices_with_peer_access.push(device);
        for seg in g.segments.values_mut() {
            seg.add_peer(device)?;
        }
        Ok(())
    }

    pub fn peers(&self) -> Vec<DeviceIndex> {
        self.lock().devices_with_peer_access.clone()
    }

    pub fn has_allocated_expandable_segments(&self) -> bool {
        !self.lock().segments.is_empty()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_expandable_segment(
        &self,
        stream: StreamHandle,
        mempool: MempoolId,
        is_small: bool,
        address: usize,
        reserve_size: usize,
        segment_size: usize,
        handle_type: ShareableHandleType,
        mapped_ranges: &[(usize, usize)],
    ) -> Result<()> {
        self.lock().restore_expandable_segment(
            stream,
            mempool,
            is_small,
            address,
            reserve_size,
            segment_size,
            handle_type,
            mapped_ranges,
        )
    }

    /// Recomputes all statistics from the blocks and checks structural
    /// invariants. Slow; for tests.
    pub fn check_invariants(&self) -> std::result::Result<(), String> {
        self.lock().check_invariants()
    }

    /// Bytes obtained from the device.
    pub fn total_reserved(&self) -> usize {
        self.lock().total_allocated_memory
    }

    /// Live blocks (allocated, free and unmapped).
    pub fn block_count(&self) -> usize {
        self.lock().blocks.len()
    }

    /// Outstanding cross-stream events.
    pub fn pending_events(&self) -> usize {
        self.lock().cuda_events.values().map(|q| q.len()).sum()
    }
}
