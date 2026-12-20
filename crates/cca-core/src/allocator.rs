//! The multi-device allocator (`NativeCachingAllocator`): one
//! [`DeviceAllocator`] per device plus the pointer-to-block map, history
//! annotations and the cache of IPC handles opened from other processes.

use std::sync::{Arc, Weak};

use parking_lot::{Mutex, RwLock};

use crate::backend::Backend;
use crate::block::BlockId;
use crate::capture::CaptureRegistration;
use crate::config::ConfigSource;
use crate::constants::CUDA_IPC_HANDLE_SIZE;
use crate::device::{
    Allocation, DeviceAllocator, OomObserver, OomRejectionObserver, PrivatePoolState, ReclaimHook, ShareableHandle,
    StreamSegmentSize, TraceTracker, SHAREABLE_CUDA_EXPANDABLE_SEGMENT, SHAREABLE_CUDA_MALLOC,
    SHAREABLE_HANDLE_VERSION,
};
use crate::error::{check, AllocError, OutOfMemory, Result};
use crate::events::EventPool;
use crate::expandable::ExpandableSegment;
use crate::hash::HashMap;
use crate::hooks::{Hooks, PoolAllocator, StreamFilter};
use crate::sizing::format_size;
use crate::snapshot::SnapshotInfo;
use crate::stats::DeviceStats;
use crate::trace::{now_us, AnnotationEntry, RingBuffer};
use crate::types::{CaptureId, Context, ContextRecorder, DeviceIndex, MempoolId, RecordContext, Stream, StreamHandle};

/// Number of independently locked shards of the pointer map.
const NUM_SHARDS: usize = 67;

#[repr(align(128))]
#[derive(Default)]
struct Shard(Mutex<HashMap<usize, (DeviceIndex, BlockId)>>);

fn shard_of(ptr: usize) -> usize {
    // twang_mix64, as in folly / c10.
    let mut key = ptr as u64;
    key = (!key).wrapping_add(key << 21);
    key ^= key >> 24;
    key = key.wrapping_add(key << 3).wrapping_add(key << 8);
    key ^= key >> 14;
    key = key.wrapping_add(key << 2).wrapping_add(key << 4);
    key ^= key >> 28;
    key = key.wrapping_add(key << 31);
    (key % NUM_SHARDS as u64) as usize
}

/// Where a pointer was allocated and how (`AllocationStreamInfo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationStreamInfo {
    pub stream: StreamHandle,
    pub device: DeviceIndex,
    pub capture_id: CaptureId,
    pub is_private_pool: bool,
}

/// Pointers freed and allocations created by a checkpoint restore.
#[derive(Debug, Default)]
pub struct CheckpointDelta {
    pub ptrs_freed: Vec<usize>,
    pub ptrs_allocated: Vec<usize>,
}

enum IpcResource {
    Malloc(usize),
    Segment(ExpandableSegment),
}

type IpcKey = (DeviceIndex, Vec<u8>);
type IpcCache = Mutex<HashMap<IpcKey, Weak<IpcMapping>>>;

/// Memory of another process mapped here. Unmapped when the last
/// reference drops.
pub struct IpcMapping {
    cache: Arc<IpcCache>,
    key: IpcKey,
    ptr: usize,
    backend: Arc<dyn Backend>,
    resource: Mutex<Option<IpcResource>>,
}

impl std::fmt::Debug for IpcMapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IpcMapping")
            .field("device", &self.key.0)
            .field("ptr", &format_args!("{:#x}", self.ptr))
            .finish()
    }
}

impl IpcMapping {
    pub fn ptr(&self) -> usize {
        self.ptr
    }

    pub fn device(&self) -> DeviceIndex {
        self.key.0
    }
}

impl Drop for IpcMapping {
    fn drop(&mut self) {
        {
            let mut cache = self.cache.lock();
            // A new mapping may already have replaced this one.
            if cache.get(&self.key).is_some_and(|w| std::ptr::eq(w.as_ptr(), self)) {
                cache.remove(&self.key);
            }
        }
        // Released outside the cache lock: unmapping synchronizes.
        match self.resource.get_mut().take() {
            Some(IpcResource::Malloc(ptr)) => {
                if let Err(e) = self.backend.ipc_close_mem_handle(self.key.0, ptr) {
                    crate::log::error(&format!("rust-cca: closing an IPC memory handle failed: {e}"));
                }
            }
            Some(IpcResource::Segment(mut seg)) => {
                if let Err(e) = seg.release() {
                    crate::log::error(&format!("rust-cca: releasing an imported expandable segment failed: {e}"));
                }
            }
            None => {}
        }
    }
}

pub struct CachingAllocator {
    backend: Arc<dyn Backend>,
    hooks: Arc<dyn Hooks>,
    config: Arc<dyn ConfigSource>,
    event_pool: Arc<EventPool>,
    devices: RwLock<Vec<Arc<DeviceAllocator>>>,
    shards: Box<[Shard]>,
    reclaim_hook: Mutex<Option<ReclaimHook>>,
    record_history: std::sync::atomic::AtomicBool,
    annotations: Mutex<RingBuffer<AnnotationEntry>>,
    ipc_cache: Arc<IpcCache>,
}

impl CachingAllocator {
    pub fn new(backend: Arc<dyn Backend>, hooks: Arc<dyn Hooks>, config: Arc<dyn ConfigSource>) -> Result<Self> {
        let count = backend.device_count()?;
        Ok(CachingAllocator {
            event_pool: Arc::new(EventPool::new(backend.clone(), count)),
            backend,
            hooks,
            config,
            devices: RwLock::new(Vec::new()),
            shards: (0..NUM_SHARDS).map(|_| Shard::default()).collect(),
            reclaim_hook: Mutex::new(None),
            record_history: Default::default(),
            annotations: Mutex::new(RingBuffer::default()),
            ipc_cache: Arc::new(Mutex::new(HashMap::default())),
        })
    }

    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.backend
    }

    pub fn config(&self) -> &Arc<dyn ConfigSource> {
        &self.config
    }

    /// Creates the allocators of devices `[0, device_count)` not yet created.
    pub fn init(&self, device_count: usize) -> Result<()> {
        let hook = self.reclaim_hook.lock();
        let mut devices = self.devices.write();
        for d in devices.len()..device_count {
            let da = DeviceAllocator::new(
                d as DeviceIndex,
                self.backend.clone(),
                self.hooks.clone(),
                self.config.clone(),
                self.event_pool.clone(),
            )?;
            if hook.is_some() {
                da.exchange_reclaim_hook(hook.clone());
            }
            devices.push(Arc::new(da));
        }
        Ok(())
    }

    pub fn initialized(&self) -> bool {
        !self.devices.read().is_empty()
    }

    pub fn device_count(&self) -> usize {
        self.devices.read().len()
    }

    /// The allocator of `device`.
    pub fn device(&self, device: DeviceIndex) -> Result<Arc<DeviceAllocator>> {
        let devices = self.devices.read();
        match usize::try_from(device).ok().and_then(|d| devices.get(d)) {
            Some(d) => Ok(d.clone()),
            None => Err(AllocError::InvalidArgument(format!(
                "Invalid device argument {device}: did you call init? (device count is {})",
                devices.len()
            ))),
        }
    }

    fn all_devices(&self) -> Vec<Arc<DeviceAllocator>> {
        self.devices.read().clone()
    }

    fn add_allocated(&self, device: DeviceIndex, a: Allocation) {
        self.shards[shard_of(a.ptr)].0.lock().insert(a.ptr, (device, a.block));
    }

    fn lookup(&self, ptr: usize) -> Option<(DeviceIndex, BlockId)> {
        self.shards[shard_of(ptr)].0.lock().get(&ptr).copied()
    }

    fn take(&self, ptr: usize) -> Option<(DeviceIndex, BlockId)> {
        self.shards[shard_of(ptr)].0.lock().remove(&ptr)
    }

    fn lookup_or_err(&self, ptr: usize) -> Result<(Arc<DeviceAllocator>, BlockId)> {
        match self.lookup(ptr) {
            Some((d, b)) => Ok((self.device(d)?, b)),
            None => Err(AllocError::InvalidArgument(format!("invalid device pointer: {ptr:#x}"))),
        }
    }

    /// Allocates `size` bytes on `device` for `stream`. A zero size gives a
    /// null pointer.
    pub fn malloc(&self, device: DeviceIndex, size: usize, stream: StreamHandle) -> Result<usize> {
        const ONE_EXABYTE: usize = 1 << 60;
        if size >= ONE_EXABYTE {
            return Err(AllocError::OutOfMemory(OutOfMemory {
                message: "CUDA out of memory. Tried to allocate more than 1EB memory.".into(),
                device,
                alloc_size: size,
            }));
        }
        if size == 0 {
            return Ok(0);
        }
        match self.device(device)?.malloc(size, stream)? {
            Some(a) => {
                self.add_allocated(device, a);
                Ok(a.ptr)
            }
            None => Err(AllocError::OutOfMemory(OutOfMemory {
                message: format!(
                    "CUDA out of memory. Allocation was preemptively rejected because it would exceed \
                     per_process_memory_fraction limit. Requested size: {}",
                    format_size(size as u64)
                ),
                device,
                alloc_size: size,
            })),
        }
    }

    /// Allocates at exactly `addr`. A zero size gives a null pointer.
    pub fn malloc_with_address(
        &self,
        device: DeviceIndex,
        size: usize,
        stream: StreamHandle,
        addr: usize,
    ) -> Result<usize> {
        if size == 0 {
            return Ok(0);
        }
        match self.device(device)?.malloc_with_address(size, stream, addr)? {
            Some(a) => {
                self.add_allocated(device, a);
                Ok(a.ptr)
            }
            None => {
                Err(AllocError::InvalidArgument(format!("Could not allocate CUDA storage at exact address {addr:#x}")))
            }
        }
    }

    pub fn free(&self, ptr: usize) -> Result<()> {
        if ptr == 0 {
            return Ok(());
        }
        let Some((device, block)) = self.take(ptr) else {
            return Err(AllocError::InvalidArgument(format!("invalid device pointer: {ptr:#x}")));
        };
        self.device(device)?.free(block)
    }

    /// Whether `ptr` is a live allocation of this allocator.
    pub fn owns(&self, ptr: usize) -> bool {
        self.lookup(ptr).is_some()
    }

    /// Requested and block size of a live allocation.
    pub fn allocation_sizes(&self, ptr: usize) -> Result<(usize, usize)> {
        let (d, b) = self.lookup_or_err(ptr)?;
        Ok(d.block_sizes(b))
    }

    pub fn record_stream(&self, ptr: usize, stream: Stream) -> Result<()> {
        if ptr == 0 {
            return Ok(());
        }
        let (d, b) = self.lookup_or_err(ptr)?;
        d.record_stream(b, stream)
    }

    pub fn base_allocation(&self, ptr: usize) -> Result<(usize, usize)> {
        let (d, b) = self.lookup_or_err(ptr)?;
        d.base_allocation(b)
    }

    pub fn share_ipc_handle(&self, ptr: usize) -> Result<ShareableHandle> {
        let (d, b) = self.lookup_or_err(ptr)?;
        d.share_ipc_handle(b)
    }

    /// Whether `ptr` is live here and its memory was not obtained from a
    /// pool's user allocator (`isMappedByNativeAllocator`).
    pub fn mapped_by_self(&self, ptr: usize) -> bool {
        match self.lookup(ptr) {
            Some((d, b)) => self.device(d).is_ok_and(|d| d.mapped_by_self(b)),
            None => false,
        }
    }

    pub fn context_for_pointer(&self, ptr: usize) -> Option<Context> {
        let (d, b) = self.lookup(ptr)?;
        self.device(d).ok()?.block_context(b)
    }

    pub fn allocation_stream_info(&self, ptr: usize) -> Option<AllocationStreamInfo> {
        if ptr == 0 {
            return None;
        }
        let (device, b) = self.lookup(ptr)?;
        let (stream, capture_id, is_private_pool) = self.device(device).ok()?.allocation_stream_info(b);
        Some(AllocationStreamInfo { stream, device, capture_id, is_private_pool })
    }

    pub fn annotate_memory(&self, ptr: usize, metadata: &str) -> Result<()> {
        let Some((d, b)) = self.lookup(ptr) else {
            return Err(AllocError::InvalidArgument(format!(
                "annotateMemory: no live allocation found at pointer {ptr:#x}"
            )));
        };
        self.device(d)?.annotate(b, metadata);
        Ok(())
    }

    // ---- per-device settings and stats ----

    pub fn memory_fraction(&self, device: DeviceIndex) -> Result<f64> {
        Ok(self.device(device)?.memory_fraction())
    }

    pub fn set_memory_fraction(&self, fraction: f64, device: DeviceIndex) -> Result<()> {
        self.device(device)?.set_memory_fraction(fraction)
    }

    pub fn expandable_segment_sizes(&self, device: DeviceIndex) -> Result<Vec<StreamSegmentSize>> {
        Ok(self.device(device)?.expandable_segment_sizes())
    }

    pub fn cache_info(&self, device: DeviceIndex, largest: usize) -> Result<usize> {
        self.device(device)?.cache_info(largest)
    }

    pub fn device_stats(&self, device: DeviceIndex) -> Result<DeviceStats> {
        Ok(self.device(device)?.stats())
    }

    pub fn reset_accumulated_stats(&self, device: DeviceIndex) -> Result<()> {
        self.device(device)?.reset_accumulated_stats();
        Ok(())
    }

    pub fn reset_peak_stats(&self, device: DeviceIndex) -> Result<()> {
        self.device(device)?.reset_peak_stats();
        Ok(())
    }

    pub fn empty_cache(&self, mempool: MempoolId) -> Result<()> {
        for d in self.all_devices() {
            d.empty_cache(mempool)?;
        }
        Ok(())
    }

    // ---- history and snapshots ----

    pub fn record_history(
        &self,
        enabled: bool,
        recorder: Option<ContextRecorder>,
        max_entries: usize,
        when: RecordContext,
        clear_history: bool,
        skip_actions: &[String],
    ) -> Result<()> {
        self.record_history.store(enabled, std::sync::atomic::Ordering::Relaxed);
        {
            let mut ann = self.annotations.lock();
            ann.set_max_entries(max_entries);
            if !enabled || clear_history {
                ann.clear();
            }
        }
        for d in self.all_devices() {
            d.record_history(enabled, recorder.clone(), max_entries, when, clear_history, skip_actions)?;
        }
        Ok(())
    }

    /// Whether `device` records history (the current device in PyTorch).
    pub fn is_history_enabled(&self, device: DeviceIndex) -> Result<bool> {
        Ok(self.device(device)?.is_history_enabled())
    }

    /// Records user annotations (e.g. profiler ranges) while history is on.
    pub fn record_annotation(&self, device: DeviceIndex, metadata: &[(String, String)]) {
        if !self.record_history.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let entry = AnnotationEntry { device, time_us: now_us(), metadata: metadata.iter().cloned().collect() };
        self.annotations.lock().insert(entry);
    }

    pub fn snapshot(&self, mempool: MempoolId, include_traces: bool) -> SnapshotInfo {
        let mut result = SnapshotInfo::default();
        if include_traces {
            result.external_annotations = self.annotations.lock().entries();
        }
        for d in self.all_devices() {
            if include_traces {
                result.device_traces.push(d.trace());
            }
            result.segments.extend(d.snapshot(mempool));
        }
        result
    }

    pub fn attach_oom_observer(&self, observer: OomObserver) {
        for d in self.all_devices() {
            d.attach_oom_observer(observer.clone());
        }
    }

    pub fn attach_oom_rejection_observer(&self, observer: OomRejectionObserver) {
        for d in self.all_devices() {
            d.attach_oom_rejection_observer(observer.clone());
        }
    }

    /// Installs (or with `None` removes) the alloc-fail reclaim hook on all
    /// devices, including ones initialized later.
    pub fn set_reclaim_hook(&self, hook: Option<ReclaimHook>) {
        let previous: Vec<Option<ReclaimHook>> = {
            let mut h = self.reclaim_hook.lock();
            let mut prev = vec![std::mem::replace(&mut *h, hook.clone())];
            for d in self.all_devices() {
                prev.push(d.exchange_reclaim_hook(hook.clone()));
            }
            prev
        };
        // Dropped outside the lock: a hook may own objects whose destructors
        // call back into the allocator.
        drop(previous);
    }

    pub fn attach_trace_tracker(&self, tracker: TraceTracker) {
        for d in self.all_devices() {
            d.attach_trace_tracker(tracker.clone());
        }
    }

    // ---- private pools ----

    pub fn create_or_incref_pool(
        &self,
        device: DeviceIndex,
        id: MempoolId,
        allocator: Option<Arc<dyn PoolAllocator>>,
    ) -> Result<()> {
        self.device(device)?.create_or_incref_pool(id, allocator)
    }

    pub fn set_use_on_oom(&self, device: DeviceIndex, id: MempoolId, use_on_oom: bool) -> Result<()> {
        self.device(device)?.set_use_on_oom(id, use_on_oom);
        Ok(())
    }

    pub fn set_no_split(&self, device: DeviceIndex, id: MempoolId) -> Result<()> {
        self.device(device)?.set_no_split(id);
        Ok(())
    }

    pub fn begin_allocate_to_pool(&self, device: DeviceIndex, id: MempoolId, filter: StreamFilter) -> Result<()> {
        self.device(device)?.begin_allocate_to_pool(id, filter)
    }

    pub fn begin_allocate_to_pool_no_grow(
        &self,
        device: DeviceIndex,
        id: MempoolId,
        filter: StreamFilter,
    ) -> Result<()> {
        self.device(device)?.begin_allocate_to_pool_no_grow(id, filter)
    }

    pub fn end_allocate_to_pool(&self, device: DeviceIndex, id: MempoolId) -> Result<()> {
        self.device(device)?.end_allocate_to_pool(id)
    }

    pub fn release_pool(&self, device: DeviceIndex, id: MempoolId) -> Result<()> {
        self.device(device)?.release_pool(id)
    }

    pub fn pool_use_count(&self, device: DeviceIndex, id: MempoolId) -> Result<i32> {
        self.device(device)?.pool_use_count(id)
    }

    pub fn mark_capture_begin(&self, device: DeviceIndex, registration: Option<&CaptureRegistration>) -> Result<()> {
        self.device(device)?.mark_capture_begin(registration);
        Ok(())
    }

    pub fn mark_capture_end(&self, device: DeviceIndex, capture_id: Option<CaptureId>) -> Result<usize> {
        Ok(self.device(device)?.mark_capture_end(capture_id))
    }

    pub fn is_capture_context(&self, device: DeviceIndex) -> Result<bool> {
        self.device(device)?.is_capture_context()
    }

    pub fn check_pool_live_allocations(
        &self,
        device: DeviceIndex,
        id: MempoolId,
        expected: &std::collections::HashSet<usize>,
        include_in_flight: bool,
    ) -> Result<bool> {
        self.device(device)?.check_pool_live_allocations(id, expected, include_in_flight)
    }

    pub fn checkpoint_state(&self, device: DeviceIndex, id: MempoolId) -> Result<PrivatePoolState> {
        self.device(device)?.checkpoint_state(id)
    }

    pub fn set_checkpoint_state(&self, device: DeviceIndex, state: &PrivatePoolState) -> Result<CheckpointDelta> {
        let restore = self.device(device)?.set_checkpoint_state(state)?;
        let mut delta = CheckpointDelta::default();
        for ptr in restore.allocations_freed {
            self.take(ptr);
            delta.ptrs_freed.push(ptr);
        }
        for a in restore.allocations_created {
            self.add_allocated(device, a);
            delta.ptrs_allocated.push(a.ptr);
        }
        Ok(delta)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_expandable_segment(
        &self,
        device: DeviceIndex,
        stream: StreamHandle,
        mempool: MempoolId,
        is_small: bool,
        address: usize,
        reserve_size: usize,
        segment_size: usize,
        handle_type: crate::types::ShareableHandleType,
        mapped_ranges: &[(usize, usize)],
    ) -> Result<()> {
        self.device(device)?.restore_expandable_segment(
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

    // ---- peers and IPC ----

    pub fn enable_peer_access(&self, device: DeviceIndex, peer: DeviceIndex) -> Result<()> {
        self.backend.enable_peer_access(device, peer)?;
        self.device(peer)?.add_peer_access(device)?;
        // Imported segments of `peer` must become accessible from `device` too.
        // Upgraded mappings drop after the cache lock: dropping the last
        // reference takes that lock.
        let mappings: Vec<Arc<IpcMapping>> = {
            let cache = self.ipc_cache.lock();
            cache.iter().filter(|((d, _), _)| *d == peer).filter_map(|(_, w)| w.upgrade()).collect()
        };
        for mapping in &mappings {
            if let Some(IpcResource::Segment(seg)) = mapping.resource.lock().as_mut() {
                seg.add_peer(device)?;
            }
        }
        Ok(())
    }

    /// Whether either device holds expandable segments, so device-to-device
    /// copies between them need the peer path.
    pub fn has_allocated_expandable_segments(&self, device: DeviceIndex) -> Result<bool> {
        Ok(self.device(device)?.has_allocated_expandable_segments())
    }

    /// Maps memory another process shared with
    /// [`share_ipc_handle`](Self::share_ipc_handle) into `device`. Mappings
    /// of the same handle are shared until the last one drops.
    pub fn ipc_dev_ptr(&self, device: DeviceIndex, handle: &[u8]) -> Result<Arc<IpcMapping>> {
        let key = (device, handle.to_vec());
        let mut cache = self.ipc_cache.lock();
        if let Some(existing) = cache.get(&key).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        // Handles from old versions are a bare cudaIpcMemHandle.
        let (kind, payload) = if handle.len() == CUDA_IPC_HANDLE_SIZE {
            (SHAREABLE_CUDA_MALLOC, handle)
        } else {
            check!(handle.len() >= 2, "unexpected or illformed shareable handle type");
            check!(
                handle[0] <= SHAREABLE_HANDLE_VERSION,
                "received sharable handle from a future version of torch that this version does not know how to handle"
            );
            (handle[1], &handle[2..])
        };
        let (ptr, resource) = match kind {
            SHAREABLE_CUDA_MALLOC => {
                check!(payload.len() >= CUDA_IPC_HANDLE_SIZE, "truncated IPC memory handle");
                let ptr = self.backend.ipc_open_mem_handle(device, &payload[..CUDA_IPC_HANDLE_SIZE])?;
                (ptr, IpcResource::Malloc(ptr))
            }
            SHAREABLE_CUDA_EXPANDABLE_SEGMENT => {
                let peers = self.device(device)?.peers();
                let (seg, _) = ExpandableSegment::from_shared(self.backend.clone(), device, peers, payload)?;
                (seg.ptr(), IpcResource::Segment(seg))
            }
            _ => return Err(AllocError::Internal("unexpected or illformed shareable handle type".into())),
        };
        let mapping = Arc::new(IpcMapping {
            cache: self.ipc_cache.clone(),
            key: key.clone(),
            ptr,
            backend: self.backend.clone(),
            resource: Mutex::new(Some(resource)),
        });
        cache.insert(key, Arc::downgrade(&mapping));
        Ok(mapping)
    }

    /// Releases cached events of all devices.
    pub fn empty_event_cache(&self) {
        self.event_pool.empty_cache();
    }

    /// Events cached for reuse on `device`.
    pub fn cached_events(&self, device: DeviceIndex) -> usize {
        self.event_pool.idle(device)
    }

    /// Runs the invariant checker on every device.
    pub fn check_invariants(&self) -> std::result::Result<(), String> {
        for d in self.all_devices() {
            d.check_invariants().map_err(|e| format!("device {}: {e}", d.device()))?;
        }
        Ok(())
    }

    /// Number of live allocations, all devices.
    pub fn live_allocations(&self) -> usize {
        self.shards.iter().map(|s| s.0.lock().len()).sum()
    }
}
