//! The lock-protected state of one device allocator and its basic helpers.
//!
//! Methods on [`DeviceState`] expect the device lock to be held (they take
//! `&mut self`). Operations that must drop the lock for a while (calling a
//! user allocator, cudaMalloc with `release_lock_on_cudamalloc`, free-memory
//! callbacks) are associated functions taking the `MutexGuard` instead.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use parking_lot::MutexGuard;

use crate::backend::{Backend, CaptureStatus};
use crate::block::{Block, BlockArena, BlockId, SegmentId};
use crate::capture::CaptureTracker;
use crate::config::ConfigSource;
use crate::constants::SMALL_SIZE;
use crate::device::{OomObserver, OomRejectionObserver, ReclaimHook, TraceTracker};
use crate::error::{AllocError, Result};
use crate::events::{EventPool, PooledEvent};
use crate::expandable::ExpandableSegment;
use crate::hash::{HashMap, HashSet};
use crate::hooks::{Hooks, PoolAllocator, StreamFilter};
use crate::pool::{PoolId, Pools};
use crate::stats::{DeviceStats, StatTypes};
use crate::trace::{now_us, RingBuffer, ThreadTraceState, TraceAction, TraceEntry};
use crate::types::{CaptureId, Context, DeviceIndex, GraphNode, MempoolId, RecordContext, Stream, StreamHandle};

/// Order in which segments were registered, process wide (the C++
/// `registration_counter_global`).
static REGISTRATION_COUNTER: AtomicI32 = AtomicI32::new(-1);

pub(crate) fn next_registration_counter() -> i32 {
    REGISTRATION_COUNTER.fetch_add(1, Ordering::Relaxed) + 1
}

/// A `beginAllocateToPool` routing scope.
pub(crate) struct AllocationScope {
    pub filter: StreamFilter,
    /// On a miss, fall back to the enclosing scope instead of growing.
    pub no_grow: bool,
}

/// Graph nodes already known to precede a capture's current terminals,
/// per stream (graph_capture_record_stream_reuse).
#[derive(Default)]
pub(crate) struct GraphReuseContext {
    pub visited: HashMap<StreamHandle, HashSet<GraphNode>>,
}

/// Where an allocation goes: the pool of the innermost matching scope, or
/// the default pool (`scope == -1`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Route {
    pub pool: PoolId,
    pub scope: isize,
    pub no_grow: bool,
}

/// Why an allocation could not get memory, for the OOM path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OomRejection {
    pub alloc_size: usize,
    pub total_allocated: usize,
    pub device_total: usize,
}

/// Inputs and outputs of one attempt to find or create a block.
#[derive(Clone, Debug)]
pub(crate) struct AllocParams {
    pub size: usize,
    /// Stream whose free blocks may be reused (the request stream, or its
    /// alias inside a conditional capture).
    pub stream: StreamHandle,
    pub pool: PoolId,
    /// Bytes to obtain from the device if a new segment is needed.
    pub alloc_size: usize,
    pub is_expandable_segments_active: bool,
    pub block: Option<BlockId>,
    pub stat_types: StatTypes,
    pub custom_allocator_failed: bool,
    pub oom_rejection: Option<OomRejection>,
}

pub(crate) struct DeviceState {
    pub device: DeviceIndex,
    pub backend: Arc<dyn Backend>,
    pub hooks: Arc<dyn Hooks>,
    pub config: Arc<dyn ConfigSource>,
    pub event_pool: Arc<EventPool>,

    pub blocks: BlockArena,
    pub pools: Pools,
    /// Allocated blocks and blocks still used by other streams, whichever
    /// pool they came from.
    pub active_blocks: HashSet<BlockId>,
    pub stats: DeviceStats,

    /// Active `beginAllocateToPool` scopes, innermost last. Not the same as
    /// an active capture: see `capture_tracker`.
    pub allocation_scopes: Vec<(MempoolId, AllocationScope)>,
    pub capture_tracker: CaptureTracker,
    /// Pools that may serve allocations before reporting out of memory.
    pub use_on_oom_pools: BTreeSet<MempoolId>,
    /// Pools whose segments are never split.
    pub no_split_pools: HashSet<MempoolId>,
    /// Blocks freed during capture whose release waits for it to end; the
    /// value lists the graph nodes that mark their last use, if known.
    pub deferred_blocks: BTreeMap<BlockId, Vec<GraphNode>>,
    pub mempool_to_capture_id: HashMap<MempoolId, CaptureId>,
    pub graph_reuse_context: HashMap<CaptureId, GraphReuseContext>,
    /// Streams used during capture, per block, as opposed to before it.
    pub block_to_cudagraph_stream_uses: HashMap<BlockId, HashSet<Stream>>,
    /// Outstanding events per stream, oldest first.
    /// Ordered by stream so that event processing order is deterministic.
    pub cuda_events: BTreeMap<Stream, VecDeque<(PooledEvent, BlockId)>>,
    /// Pools no graph or MemPool uses any more; their memory can go back.
    pub graph_pools_freeable: BTreeSet<MempoolId>,

    /// Bytes obtained from the device (cudaMalloc + mapped pages).
    pub total_allocated_memory: usize,
    pub total_memory: usize,
    /// Cap from `set_memory_fraction`, when below 1.
    pub allowed_memory_maximum: Option<usize>,
    /// Live expandable segments, in creation order.
    pub segments: BTreeMap<SegmentId, ExpandableSegment>,
    pub next_segment_id: u64,
    pub devices_with_peer_access: Vec<DeviceIndex>,

    pub record_history: bool,
    pub record_context: RecordContext,
    pub skip_actions: HashSet<TraceAction>,
    pub alloc_buffer: RingBuffer<TraceEntry>,
    pub trace_trackers: Vec<TraceTracker>,
    /// Tag recorded as `internal_metadata` while set.
    pub internal_metadata_tag: String,

    pub oom_observers: Vec<OomObserver>,
    pub oom_rejection_observers: Vec<OomRejectionObserver>,
    pub alloc_fail_reclaim_hook: Option<ReclaimHook>,
    /// Advances each time a block is freed into a default pool.
    pub free_clock: i64,
    /// Frees for user pool allocators, run once the lock is released.
    pub deferred_custom_frees: Vec<DeferredCustomFree>,
}

impl DeviceState {
    pub fn new(
        device: DeviceIndex,
        backend: Arc<dyn Backend>,
        hooks: Arc<dyn Hooks>,
        config: Arc<dyn ConfigSource>,
        event_pool: Arc<EventPool>,
    ) -> Result<Self> {
        let total_memory = backend.device_properties(device)?.total_memory;
        let mut s = DeviceState {
            device,
            backend,
            hooks,
            config,
            event_pool,
            blocks: BlockArena::default(),
            pools: Pools::default(),
            active_blocks: HashSet::default(),
            stats: DeviceStats::default(),
            allocation_scopes: Vec::new(),
            capture_tracker: CaptureTracker::default(),
            use_on_oom_pools: BTreeSet::new(),
            no_split_pools: HashSet::default(),
            deferred_blocks: BTreeMap::new(),
            mempool_to_capture_id: HashMap::default(),
            graph_reuse_context: HashMap::default(),
            block_to_cudagraph_stream_uses: HashMap::default(),
            cuda_events: BTreeMap::new(),
            graph_pools_freeable: BTreeSet::new(),
            total_allocated_memory: 0,
            total_memory,
            allowed_memory_maximum: None,
            segments: BTreeMap::new(),
            next_segment_id: 0,
            devices_with_peer_access: Vec::new(),
            record_history: false,
            record_context: RecordContext::Never,
            skip_actions: HashSet::default(),
            alloc_buffer: RingBuffer::default(),
            trace_trackers: Vec::new(),
            internal_metadata_tag: String::new(),
            oom_observers: Vec::new(),
            oom_rejection_observers: Vec::new(),
            alloc_fail_reclaim_hook: None,
            free_clock: 0,
            deferred_custom_frees: Vec::new(),
        };
        let fraction = s.config.per_process_memory_fraction();
        s.set_memory_fraction(fraction)?;
        Ok(s)
    }

    pub fn set_memory_fraction(&mut self, fraction: f64) -> Result<()> {
        crate::error::check!((0.0..=1.0).contains(&fraction), "invalid fraction:{fraction}. Please set within [0, 1].");
        self.allowed_memory_maximum = (fraction < 1.0).then(|| (fraction * self.total_memory as f64).round() as usize);
        Ok(())
    }

    pub fn stat_types(pool: PoolId) -> StatTypes {
        StatTypes::for_pool(pool.small)
    }

    pub fn aggregate_allocated(&self) -> usize {
        DeviceStats::aggregate(&self.stats.allocated_bytes).current as usize
    }

    pub fn aggregate_reserved(&self) -> usize {
        DeviceStats::aggregate(&self.stats.reserved_bytes).current as usize
    }

    /// Adds to `reserved_bytes` (and the private pool's share).
    pub fn increase_reserved(&mut self, pool: PoolId, bytes: usize) {
        let types = Self::stat_types(pool);
        types.increase(&mut self.stats.reserved_bytes, bytes);
        if pool.is_private() {
            let arr = self.stats.reserved_bytes_by_private_pools.entry(pool.mempool).or_default();
            types.increase(arr, bytes);
        }
    }

    pub fn decrease_reserved(&mut self, pool: PoolId, bytes: usize) {
        let types = Self::stat_types(pool);
        types.decrease(&mut self.stats.reserved_bytes, bytes);
        if pool.is_private() {
            let arr = self.stats.reserved_bytes_by_private_pools.entry(pool.mempool).or_default();
            types.decrease(arr, bytes);
        }
    }

    /// Where an allocation of `size` on `stream` goes, searching the scopes
    /// below index `below` innermost first.
    pub fn route_allocation(&self, size: usize, stream: StreamHandle, below: isize) -> Route {
        let small = size <= SMALL_SIZE;
        let mut i = below.min(self.allocation_scopes.len() as isize);
        while i > 0 {
            i -= 1;
            let (pool_id, scope) = &self.allocation_scopes[i as usize];
            if (scope.filter)(stream) {
                assert!(self.pools.private.contains_key(pool_id), "scope pool {pool_id:?} missing");
                return Route { pool: PoolId { mempool: *pool_id, small }, scope: i, no_grow: scope.no_grow };
            }
        }
        Route { pool: PoolId { mempool: MempoolId::DEFAULT, small }, scope: -1, no_grow: false }
    }

    pub fn pool_for(&self, size: usize, stream: StreamHandle) -> PoolId {
        self.route_allocation(size, stream, isize::MAX).pool
    }

    /// Whether the calling thread's current stream is being captured. Only
    /// queries the driver while some capture is active on the device.
    pub fn is_capture_context(&self) -> Result<bool> {
        if !self.capture_tracker.has_active_captures() {
            return Ok(false);
        }
        let stream = self.hooks.current_stream(self.device);
        Ok(self.backend.stream_capture_info(self.device, stream)?.status != CaptureStatus::None)
    }

    /// Capture id of `stream` if it is actively capturing.
    pub fn capture_id_of(&self, stream: StreamHandle) -> Result<Option<CaptureId>> {
        let info = self.backend.stream_capture_info(self.device, stream)?;
        Ok((info.status == CaptureStatus::Active).then_some(info.id))
    }

    /// Links `id` between `before` and `after` (`Block::splice`).
    pub fn splice(&mut self, id: BlockId, before: Option<BlockId>, after: Option<BlockId>) {
        if let Some(b) = before {
            assert_eq!(self.blocks[b].next, after);
            self.blocks[b].next = Some(id);
        }
        if let Some(a) = after {
            assert_eq!(self.blocks[a].prev, before);
            self.blocks[a].prev = Some(id);
        }
        let blk = &mut self.blocks[id];
        blk.prev = before;
        blk.next = after;
    }

    /// A new block next to `template` in the same segment and pool.
    pub fn sibling_block(&self, template: BlockId, size: usize, ptr: usize) -> Block {
        let t = &self.blocks[template];
        let mut b = Block::new(t.device, t.stream, size, t.pool, ptr);
        b.expandable_segment = t.expandable_segment;
        b.registration_counter = t.registration_counter;
        b
    }

    pub fn insert_free(&mut self, id: BlockId) {
        let pool = self.blocks[id].pool;
        let inserted = self.pools.get_mut(pool).insert_free(id, &mut self.blocks[id], &mut self.free_clock);
        assert!(inserted, "block {id:?} was already free");
    }

    pub fn erase_free(&mut self, id: BlockId) -> bool {
        let pool = self.blocks[id].pool;
        self.pools.get_mut(pool).erase_free(id, &mut self.blocks[id])
    }

    pub fn insert_unmapped(&mut self, id: BlockId) {
        let pool = self.blocks[id].pool;
        let inserted = self.pools.get_mut(pool).insert_unmapped(id, &mut self.blocks[id]);
        assert!(inserted);
    }

    pub fn erase_unmapped(&mut self, id: BlockId) -> bool {
        let pool = self.blocks[id].pool;
        self.pools.get_mut(pool).erase_unmapped(id, &mut self.blocks[id])
    }

    pub fn segment(&self, id: SegmentId) -> &ExpandableSegment {
        self.segments.get(&id).expect("live expandable segment")
    }

    pub fn segment_mut(&mut self, id: SegmentId) -> &mut ExpandableSegment {
        self.segments.get_mut(&id).expect("live expandable segment")
    }

    pub fn add_segment(&mut self, segment: ExpandableSegment) -> SegmentId {
        let id = SegmentId(self.next_segment_id);
        self.next_segment_id += 1;
        self.segments.insert(id, segment);
        id
    }

    /// Records a history entry and notifies trace trackers. Entries record
    /// `context` only at `RecordContext::Alloc` or above.
    #[allow(clippy::too_many_arguments)]
    pub fn record_trace(
        &mut self,
        action: TraceAction,
        addr: usize,
        size: usize,
        stream: StreamHandle,
        device: DeviceIndex,
        mempool: MempoolId,
        context: Option<Context>,
        metadata_override: Option<String>,
    ) {
        if !self.record_history && self.trace_trackers.is_empty() {
            return;
        }
        let entry = TraceEntry {
            action,
            device,
            addr,
            size,
            stream,
            mempool,
            time_us: now_us(),
            context: if self.record_context >= RecordContext::Alloc { context } else { None },
            compile_context: ThreadTraceState::compile_context(),
            user_metadata: metadata_override.unwrap_or_else(ThreadTraceState::user_metadata),
            internal_metadata: self.internal_metadata_tag.clone(),
        };
        for tracker in &self.trace_trackers {
            tracker(&entry);
        }
        if self.record_history && !self.skip_actions.contains(&action) {
            self.alloc_buffer.insert(entry);
        }
    }

    /// Shorthand for an entry about block `id` on this device.
    pub fn trace_block(&mut self, action: TraceAction, id: BlockId, size: usize, context: Option<Context>) {
        let b = &self.blocks[id];
        let (ptr, stream, mempool) = (b.ptr, b.stream, b.pool.mempool);
        self.record_trace(action, ptr, size, stream, self.device, mempool, context, None);
    }

    pub fn report_usage(&self, ptr: usize, delta: i64) {
        self.hooks.report_memory_usage(ptr, delta, self.aggregate_allocated(), self.aggregate_reserved(), self.device);
    }

    /// Runs `f` with the device lock released.
    pub fn unlocked<R>(guard: &mut MutexGuard<'_, DeviceState>, f: impl FnOnce() -> R) -> R {
        MutexGuard::unlocked(guard, f)
    }

    /// Calls the frees queued for user pool allocators without the lock,
    /// logging failures (see [`run_custom_frees`]).
    pub fn drain_deferred_custom_frees(guard: &mut MutexGuard<'_, DeviceState>) {
        if guard.deferred_custom_frees.is_empty() {
            return;
        }
        let frees = std::mem::take(&mut guard.deferred_custom_frees);
        let device = guard.device;
        Self::unlocked(guard, || run_custom_frees(frees, device, false)).ok();
    }
}

/// A free queued for a pool's user allocator, made once the lock is dropped.
pub type DeferredCustomFree = (Arc<dyn PoolAllocator>, usize, StreamHandle);

/// Makes every queued user-allocator free. As in PyTorch, a failure is only
/// logged, except for `emptyCache` (`propagate`), which returns the first.
pub fn run_custom_frees(frees: Vec<DeferredCustomFree>, device: DeviceIndex, propagate: bool) -> Result<()> {
    let mut first = None;
    for (allocator, ptr, stream) in frees {
        if let Err(e) = allocator.free(ptr, device, stream) {
            if !propagate {
                crate::log::error(&format!("Exception while releasing a custom CUDA MemPool: {e}"));
            }
            first.get_or_insert(e);
        }
    }
    match first {
        Some(e) if propagate => Err(AllocError::UserAllocator(e)),
        _ => Ok(()),
    }
}
