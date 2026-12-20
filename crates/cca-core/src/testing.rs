//! A simulated CUDA device for tests: memory capacity, streams with
//! controllable completion, graph capture state, virtual memory, IPC and
//! failure injection, with counters for every call.
//!
//! Nothing touches real memory: pointers are addresses in a simulated
//! address space.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::backend::{
    Backend, BackendResult, CaptureInfo, CaptureStatus, DeviceProperties, EventHandle, ExportedHandle, PhysicalHandle,
};
use crate::config::{AllocatorConfig, AllocatorSettings};
use crate::error::BackendError;
use crate::hooks::Hooks;
use crate::types::{CaptureId, DeviceIndex, GraphHandle, GraphNode, ShareableHandleType, Stream, StreamHandle};

/// Alignment of simulated cudaMalloc results.
const MALLOC_ALIGN: usize = 2 << 20;
/// Where simulated cudaMalloc addresses start, per device.
const MALLOC_BASE: usize = 0x7f00_0000_0000;
const DEVICE_STRIDE: usize = 0x10_0000_0000;
/// Where simulated virtual address reservations start.
const VA_BASE: usize = 0x6000_0000_0000;

#[derive(Default, Debug, Clone)]
pub struct CallCounts {
    pub malloc: usize,
    pub free: usize,
    pub mem_create: usize,
    pub mem_release: usize,
    pub mem_map: usize,
    pub mem_unmap: usize,
    pub address_reserve: usize,
    pub address_free: usize,
    pub event_create: usize,
    pub event_record: usize,
    pub event_query: usize,
    pub event_synchronize: usize,
    pub stream_synchronize: usize,
    pub device_synchronize: usize,
    pub relaxed_capture: usize,
    pub ipc_open: usize,
    pub ipc_close: usize,
}

#[derive(Default)]
struct StreamState {
    submitted: u64,
    completed: u64,
}

#[derive(Clone, Debug)]
struct CaptureState {
    id: CaptureId,
    graph: GraphHandle,
    status: CaptureStatus,
    terminals: Vec<GraphNode>,
}

struct PhysicalMem {
    device: DeviceIndex,
    size: usize,
    /// Physical handles imported from this one share its memory.
    imported_from: Option<u64>,
}

struct Reservation {
    size: usize,
    /// Mapped pages: start address -> (size, handle).
    mapped: BTreeMap<usize, (usize, u64)>,
}

#[derive(Default)]
struct MockState {
    capacity: Vec<usize>,
    used: Vec<usize>,
    next_malloc: Vec<usize>,
    allocations: HashMap<usize, (DeviceIndex, usize)>,
    next_va: usize,
    reservations: BTreeMap<usize, Reservation>,
    physical: HashMap<u64, PhysicalMem>,
    next_handle: u64,
    exported_fds: HashMap<i32, u64>,
    next_fd: i32,
    events: HashMap<usize, Option<(Stream, u64)>>,
    live_events: HashSet<usize>,
    next_event: usize,
    streams: HashMap<Stream, StreamState>,
    captures: HashMap<(DeviceIndex, StreamHandle), CaptureState>,
    graph_deps: HashMap<GraphNode, Vec<GraphNode>>,
    ipc_open: HashMap<usize, (DeviceIndex, usize)>,
    /// Remaining cudaMalloc calls to fail with OOM.
    fail_mallocs: usize,
    /// Remaining mem_create calls to fail with OOM.
    fail_mem_creates: usize,
    /// Addresses the next cudaMalloc calls return, oldest first.
    scripted_mallocs: std::collections::VecDeque<usize>,
    /// Addresses the next address reservations return, oldest first.
    scripted_reservations: std::collections::VecDeque<usize>,
    /// Fail every call with an error other than OOM.
    hard_error: Option<String>,
    handle_type: ShareableHandleType,
    counts: CallCounts,
}

/// The simulated backend. Cheap to clone via `Arc`.
pub struct MockBackend {
    state: Mutex<MockState>,
    /// Runs at the start of every cudaMalloc, outside the mock's lock.
    malloc_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl MockBackend {
    /// `devices` devices with `capacity` bytes each, VMM supported.
    pub fn new(devices: usize, capacity: usize) -> Arc<Self> {
        let state = MockState {
            capacity: vec![capacity; devices],
            used: vec![0; devices],
            next_malloc: (0..devices).map(|d| MALLOC_BASE + d * DEVICE_STRIDE).collect(),
            next_va: VA_BASE,
            next_handle: 1,
            next_fd: 100,
            next_event: 1,
            ..Default::default()
        };
        Arc::new(MockBackend { state: Mutex::new(state), malloc_hook: Mutex::new(None) })
    }

    pub fn counts(&self) -> CallCounts {
        self.state.lock().counts.clone()
    }

    /// Device bytes in use: cudaMalloc'd plus physical pages.
    pub fn used(&self, device: DeviceIndex) -> usize {
        self.state.lock().used[device as usize]
    }

    pub fn set_capacity(&self, device: DeviceIndex, capacity: usize) {
        self.state.lock().capacity[device as usize] = capacity;
    }

    /// Takes `bytes` of the device away, as another process would.
    pub fn consume(&self, device: DeviceIndex, bytes: usize) {
        self.state.lock().used[device as usize] += bytes;
    }

    pub fn release_consumed(&self, device: DeviceIndex, bytes: usize) {
        self.state.lock().used[device as usize] -= bytes;
    }

    pub fn live_mallocs(&self) -> usize {
        self.state.lock().allocations.len()
    }

    pub fn live_reservations(&self) -> usize {
        self.state.lock().reservations.len()
    }

    pub fn live_physical_handles(&self) -> usize {
        self.state.lock().physical.len()
    }

    pub fn live_events(&self) -> usize {
        self.state.lock().live_events.len()
    }

    /// Makes the next successful cudaMalloc calls return these addresses,
    /// to replay a trace recorded on a real device.
    pub fn script_malloc_addresses(&self, addrs: impl IntoIterator<Item = usize>) {
        self.state.lock().scripted_mallocs.extend(addrs);
    }

    /// Makes the next virtual address reservations (without a requested
    /// address) return these addresses.
    pub fn script_reserve_addresses(&self, addrs: impl IntoIterator<Item = usize>) {
        self.state.lock().scripted_reservations.extend(addrs);
    }

    /// Runs `f` at the start of every cudaMalloc.
    pub fn set_malloc_hook(&self, f: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.malloc_hook.lock() = f;
    }

    pub fn fail_next_mallocs(&self, n: usize) {
        self.state.lock().fail_mallocs = n;
    }

    pub fn fail_next_mem_creates(&self, n: usize) {
        self.state.lock().fail_mem_creates = n;
    }

    pub fn set_hard_error(&self, msg: Option<&str>) {
        self.state.lock().hard_error = msg.map(str::to_string);
    }

    pub fn set_handle_type(&self, ty: ShareableHandleType) {
        self.state.lock().handle_type = ty;
    }

    // ---- streams ----

    /// Queues work on `stream`: events recorded from now on stay pending
    /// until [`complete`](Self::complete).
    pub fn launch(&self, stream: Stream) {
        self.state.lock().streams.entry(stream).or_default().submitted += 1;
    }

    /// Completes all work queued on `stream`.
    pub fn complete(&self, stream: Stream) {
        let mut s = self.state.lock();
        let st = s.streams.entry(stream).or_default();
        st.completed = st.submitted;
    }

    pub fn complete_all(&self) {
        let mut s = self.state.lock();
        for st in s.streams.values_mut() {
            st.completed = st.submitted;
        }
    }

    // ---- capture ----

    pub fn begin_capture(&self, device: DeviceIndex, stream: StreamHandle, id: CaptureId, graph: GraphHandle) {
        self.state
            .lock()
            .captures
            .insert((device, stream), CaptureState { id, graph, status: CaptureStatus::Active, terminals: Vec::new() });
    }

    pub fn end_capture(&self, device: DeviceIndex, stream: StreamHandle) {
        self.state.lock().captures.remove(&(device, stream));
    }

    pub fn invalidate_capture(&self, device: DeviceIndex, stream: StreamHandle) {
        if let Some(c) = self.state.lock().captures.get_mut(&(device, stream)) {
            c.status = CaptureStatus::Invalidated;
        }
    }

    /// Adds a graph node with dependencies and makes it the stream's only
    /// terminal, as capturing a kernel would.
    pub fn add_node(&self, device: DeviceIndex, stream: StreamHandle, node: GraphNode, deps: &[GraphNode]) {
        let mut s = self.state.lock();
        s.graph_deps.insert(node, deps.to_vec());
        if let Some(c) = s.captures.get_mut(&(device, stream)) {
            c.terminals = vec![node];
        }
    }

    pub fn set_terminals(&self, device: DeviceIndex, stream: StreamHandle, terminals: &[GraphNode]) {
        if let Some(c) = self.state.lock().captures.get_mut(&(device, stream)) {
            c.terminals = terminals.to_vec();
        }
    }

    pub fn terminals(&self, device: DeviceIndex, stream: StreamHandle) -> Vec<GraphNode> {
        self.state.lock().captures.get(&(device, stream)).map(|c| c.terminals.clone()).unwrap_or_default()
    }

    fn check_hard(s: &MockState) -> BackendResult<()> {
        match &s.hard_error {
            Some(m) => Err(BackendError::Other { code: 999, message: m.clone() }),
            None => Ok(()),
        }
    }

    fn take_memory(s: &mut MockState, device: DeviceIndex, size: usize) -> bool {
        let d = device as usize;
        if s.used[d] + size > s.capacity[d] {
            return false;
        }
        s.used[d] += size;
        true
    }
}

impl Backend for MockBackend {
    fn device_count(&self) -> BackendResult<usize> {
        Ok(self.state.lock().capacity.len())
    }

    fn device_properties(&self, device: DeviceIndex) -> BackendResult<DeviceProperties> {
        Ok(DeviceProperties { total_memory: self.state.lock().capacity[device as usize] })
    }

    fn mem_get_info(&self, device: DeviceIndex) -> BackendResult<(usize, usize)> {
        let s = self.state.lock();
        let d = device as usize;
        Ok((s.capacity[d].saturating_sub(s.used[d]), s.capacity[d]))
    }

    fn malloc(&self, device: DeviceIndex, size: usize) -> BackendResult<usize> {
        let hook = self.malloc_hook.lock().clone();
        if let Some(hook) = hook {
            hook();
        }
        let mut s = self.state.lock();
        s.counts.malloc += 1;
        Self::check_hard(&s)?;
        if s.fail_mallocs > 0 {
            s.fail_mallocs -= 1;
            return Err(BackendError::OutOfMemory);
        }
        if !Self::take_memory(&mut s, device, size) {
            return Err(BackendError::OutOfMemory);
        }
        let d = device as usize;
        let ptr = match s.scripted_mallocs.pop_front() {
            Some(p) => p,
            None => {
                let p = s.next_malloc[d];
                s.next_malloc[d] += size.div_ceil(MALLOC_ALIGN).max(1) * MALLOC_ALIGN;
                p
            }
        };
        assert!(!s.allocations.contains_key(&ptr), "scripted address {ptr:#x} is in use");
        s.allocations.insert(ptr, (device, size));
        Ok(ptr)
    }

    fn free(&self, device: DeviceIndex, ptr: usize) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.free += 1;
        Self::check_hard(&s)?;
        match s.allocations.remove(&ptr) {
            Some((d, size)) if d == device => {
                s.used[d as usize] -= size;
                Ok(())
            }
            _ => Err(BackendError::Other { code: 1, message: format!("cudaFree of unknown pointer {ptr:#x}") }),
        }
    }

    fn with_relaxed_capture_mode(&self, f: &mut dyn FnMut()) -> BackendResult<()> {
        self.state.lock().counts.relaxed_capture += 1;
        f();
        Ok(())
    }

    fn event_create(&self, _device: DeviceIndex) -> BackendResult<EventHandle> {
        let mut s = self.state.lock();
        s.counts.event_create += 1;
        let id = s.next_event;
        s.next_event += 1;
        s.events.insert(id, None);
        s.live_events.insert(id);
        Ok(EventHandle(id))
    }

    fn event_destroy(&self, _device: DeviceIndex, event: EventHandle) {
        let mut s = self.state.lock();
        s.events.remove(&event.0);
        s.live_events.remove(&event.0);
    }

    fn event_record(&self, event: EventHandle, stream: Stream) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.event_record += 1;
        Self::check_hard(&s)?;
        let submitted = s.streams.entry(stream).or_default().submitted;
        match s.events.get_mut(&event.0) {
            Some(e) => {
                *e = Some((stream, submitted));
                Ok(())
            }
            None => Err(BackendError::Other { code: 400, message: "record of a destroyed event".into() }),
        }
    }

    fn event_query(&self, event: EventHandle) -> BackendResult<bool> {
        let mut s = self.state.lock();
        s.counts.event_query += 1;
        Self::check_hard(&s)?;
        let rec = *s.events.get(&event.0).expect("query of a destroyed event");
        Ok(match rec {
            None => true,
            Some((stream, mark)) => s.streams.get(&stream).is_none_or(|st| st.completed >= mark),
        })
    }

    fn event_synchronize(&self, event: EventHandle) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.event_synchronize += 1;
        Self::check_hard(&s)?;
        if let Some(Some((stream, mark))) = s.events.get(&event.0).copied() {
            let st = s.streams.entry(stream).or_default();
            st.completed = st.completed.max(mark);
        }
        Ok(())
    }

    fn stream_capture_info(&self, device: DeviceIndex, stream: StreamHandle) -> BackendResult<CaptureInfo> {
        let s = self.state.lock();
        Ok(match s.captures.get(&(device, stream)) {
            Some(c) => CaptureInfo { status: c.status, id: c.id, graph: c.graph, terminals: c.terminals.clone() },
            None => CaptureInfo { status: CaptureStatus::None, id: 0, graph: GraphHandle(0), terminals: Vec::new() },
        })
    }

    fn graph_node_dependencies(&self, node: GraphNode) -> BackendResult<Vec<GraphNode>> {
        Ok(self.state.lock().graph_deps.get(&node).cloned().unwrap_or_default())
    }

    fn stream_synchronize(&self, _device: DeviceIndex, stream: StreamHandle) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.stream_synchronize += 1;
        for (st, state) in s.streams.iter_mut() {
            if st.handle == stream {
                state.completed = state.submitted;
            }
        }
        Ok(())
    }

    fn device_synchronize(&self, device: DeviceIndex) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.device_synchronize += 1;
        for (st, state) in s.streams.iter_mut() {
            if st.device == device {
                state.completed = state.submitted;
            }
        }
        Ok(())
    }

    fn shareable_handle_type(&self, _device: DeviceIndex) -> ShareableHandleType {
        self.state.lock().handle_type
    }

    fn mem_address_reserve(&self, size: usize, requested: Option<usize>) -> BackendResult<usize> {
        let mut s = self.state.lock();
        s.counts.address_reserve += 1;
        Self::check_hard(&s)?;
        let overlaps = |s: &MockState, start: usize| {
            s.reservations.range(..start + size).next_back().is_some_and(|(&p, r)| p + r.size > start)
        };
        let ptr = match requested {
            Some(addr) if !overlaps(&s, addr) => addr,
            None if !s.scripted_reservations.is_empty() => {
                let addr = s.scripted_reservations.pop_front().unwrap();
                assert!(!overlaps(&s, addr), "scripted reservation {addr:#x} overlaps a live one");
                addr
            }
            _ => {
                let p = s.next_va;
                s.next_va += size.div_ceil(MALLOC_ALIGN) * MALLOC_ALIGN + MALLOC_ALIGN;
                p
            }
        };
        s.reservations.insert(ptr, Reservation { size, mapped: BTreeMap::new() });
        Ok(ptr)
    }

    fn mem_address_free(&self, ptr: usize, size: usize) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.address_free += 1;
        match s.reservations.remove(&ptr) {
            Some(r) if r.size == size && r.mapped.is_empty() => Ok(()),
            Some(r) => Err(BackendError::Other {
                code: 2,
                message: format!("address free of {ptr:#x}: size {size} vs {}, {} mapped", r.size, r.mapped.len()),
            }),
            None => Err(BackendError::Other { code: 2, message: format!("address free of unknown {ptr:#x}") }),
        }
    }

    fn mem_create(&self, device: DeviceIndex, size: usize, _ty: ShareableHandleType) -> BackendResult<PhysicalHandle> {
        let mut s = self.state.lock();
        s.counts.mem_create += 1;
        Self::check_hard(&s)?;
        if s.fail_mem_creates > 0 {
            s.fail_mem_creates -= 1;
            return Err(BackendError::OutOfMemory);
        }
        if !Self::take_memory(&mut s, device, size) {
            return Err(BackendError::OutOfMemory);
        }
        let h = s.next_handle;
        s.next_handle += 1;
        s.physical.insert(h, PhysicalMem { device, size, imported_from: None });
        Ok(PhysicalHandle(h))
    }

    fn mem_release(&self, handle: PhysicalHandle) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.mem_release += 1;
        let Some(p) = s.physical.remove(&handle.0) else {
            return Err(BackendError::Other { code: 3, message: "release of unknown handle".into() });
        };
        if p.imported_from.is_none() {
            s.used[p.device as usize] -= p.size;
        }
        Ok(())
    }

    fn mem_map(&self, ptr: usize, size: usize, handle: PhysicalHandle) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.mem_map += 1;
        Self::check_hard(&s)?;
        let psize = s.physical.get(&handle.0).map(|p| p.size);
        let Some((&base, r)) = s.reservations.range_mut(..=ptr).next_back() else {
            return Err(BackendError::Other { code: 4, message: "map outside any reservation".into() });
        };
        if ptr + size > base + r.size || psize != Some(size) {
            return Err(BackendError::Other { code: 4, message: "bad map range or handle".into() });
        }
        if r.mapped.range(..ptr + size).next_back().is_some_and(|(&p, &(sz, _))| p + sz > ptr) {
            return Err(BackendError::Other { code: 4, message: format!("double map at {ptr:#x}") });
        }
        r.mapped.insert(ptr, (size, handle.0));
        Ok(())
    }

    fn mem_unmap(&self, ptr: usize, size: usize) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.mem_unmap += 1;
        Self::check_hard(&s)?;
        let Some((_, r)) = s.reservations.range_mut(..=ptr).next_back() else {
            return Err(BackendError::Other { code: 5, message: "unmap outside any reservation".into() });
        };
        // Unmaps every mapping inside [ptr, ptr + size).
        let inside: Vec<usize> = r.mapped.range(ptr..ptr + size).map(|(&p, _)| p).collect();
        let total: usize = inside.iter().map(|p| r.mapped[p].0).sum();
        if total != size {
            return Err(BackendError::Other {
                code: 5,
                message: format!("unmap of {size} bytes covers {total} mapped"),
            });
        }
        for p in inside {
            r.mapped.remove(&p);
        }
        Ok(())
    }

    fn mem_set_access(&self, _ptr: usize, _size: usize, _device: DeviceIndex) -> BackendResult<()> {
        Self::check_hard(&self.state.lock())
    }

    fn mem_export(&self, handle: PhysicalHandle, ty: ShareableHandleType) -> BackendResult<ExportedHandle> {
        let mut s = self.state.lock();
        if !s.physical.contains_key(&handle.0) {
            return Err(BackendError::Other { code: 6, message: "export of unknown handle".into() });
        }
        match ty {
            ShareableHandleType::Fabric => {
                let mut bytes = vec![0u8; 64];
                bytes[..8].copy_from_slice(&handle.0.to_ne_bytes());
                Ok(ExportedHandle::Fabric(bytes))
            }
            _ => {
                let fd = s.next_fd;
                s.next_fd += 1;
                s.exported_fds.insert(fd, handle.0);
                Ok(ExportedHandle::PosixFd(fd))
            }
        }
    }

    fn release_exported(&self, handle: ExportedHandle) {
        if let ExportedHandle::PosixFd(fd) = handle {
            let removed = self.state.lock().exported_fds.remove(&fd);
            assert!(removed.is_some(), "release of an fd that was never exported");
        }
    }

    fn mem_import(&self, device: DeviceIndex, _pid: i32, handle: &ExportedHandle) -> BackendResult<PhysicalHandle> {
        let mut s = self.state.lock();
        let source = match handle {
            ExportedHandle::PosixFd(fd) => s.exported_fds.get(fd).copied(),
            ExportedHandle::Fabric(b) => Some(u64::from_ne_bytes(b[..8].try_into().unwrap())),
        };
        let Some(src) = source.filter(|h| s.physical.contains_key(h)) else {
            return Err(BackendError::Other { code: 7, message: "import of unknown handle".into() });
        };
        let size = s.physical[&src].size;
        let h = s.next_handle;
        s.next_handle += 1;
        s.physical.insert(h, PhysicalMem { device, size, imported_from: Some(src) });
        Ok(PhysicalHandle(h))
    }

    fn ipc_get_mem_handle(&self, _device: DeviceIndex, ptr: usize) -> BackendResult<Vec<u8>> {
        let s = self.state.lock();
        let Some(&(device, size)) = s.allocations.get(&ptr) else {
            return Err(BackendError::Other { code: 8, message: "ipc handle of a non-segment pointer".into() });
        };
        let mut h = vec![0u8; crate::constants::CUDA_IPC_HANDLE_SIZE];
        h[..8].copy_from_slice(&(ptr as u64).to_ne_bytes());
        h[8..16].copy_from_slice(&(size as u64).to_ne_bytes());
        h[16] = device as u8;
        Ok(h)
    }

    fn ipc_open_mem_handle(&self, device: DeviceIndex, handle: &[u8]) -> BackendResult<usize> {
        let mut s = self.state.lock();
        s.counts.ipc_open += 1;
        let size = u64::from_ne_bytes(handle[8..16].try_into().unwrap()) as usize;
        let ptr = s.next_va;
        s.next_va += size.div_ceil(MALLOC_ALIGN).max(1) * MALLOC_ALIGN;
        s.ipc_open.insert(ptr, (device, size));
        Ok(ptr)
    }

    fn ipc_close_mem_handle(&self, _device: DeviceIndex, ptr: usize) -> BackendResult<()> {
        let mut s = self.state.lock();
        s.counts.ipc_close += 1;
        s.ipc_open.remove(&ptr).map(|_| ()).ok_or(BackendError::Other { code: 9, message: "close of unknown".into() })
    }

    fn enable_peer_access(&self, _device: DeviceIndex, _peer: DeviceIndex) -> BackendResult<()> {
        Ok(())
    }
}

/// Hooks with a settable current stream per device and a counter of
/// free-memory callback calls.
#[derive(Default)]
pub struct MockHooks {
    current: Mutex<HashMap<DeviceIndex, StreamHandle>>,
    callback: Mutex<Option<Box<dyn Fn() -> bool + Send + Sync>>>,
    pub callback_calls: AtomicUsize,
    pub usage_reports: AtomicUsize,
    pub oom_reports: AtomicUsize,
}

impl MockHooks {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn set_current_stream(&self, device: DeviceIndex, stream: StreamHandle) {
        self.current.lock().insert(device, stream);
    }

    pub fn set_free_memory_callback(&self, f: impl Fn() -> bool + Send + Sync + 'static) {
        *self.callback.lock() = Some(Box::new(f));
    }
}

impl Hooks for MockHooks {
    fn current_stream(&self, device: DeviceIndex) -> StreamHandle {
        self.current.lock().get(&device).copied().unwrap_or_default()
    }

    fn free_memory_callbacks(&self) -> bool {
        self.callback_calls.fetch_add(1, Ordering::Relaxed);
        self.callback.lock().as_ref().is_some_and(|f| f())
    }

    fn report_memory_usage(&self, _ptr: usize, _delta: i64, _alloc: usize, _reserved: usize, _device: DeviceIndex) {
        self.usage_reports.fetch_add(1, Ordering::Relaxed);
    }

    fn report_out_of_memory(&self, _size: usize, _alloc: usize, _reserved: usize, _device: DeviceIndex) {
        self.oom_reports.fetch_add(1, Ordering::Relaxed);
    }
}

/// A config with default settings that tests can change.
pub fn config() -> Arc<AllocatorConfig> {
    Arc::new(AllocatorConfig::new(AllocatorSettings::default()))
}

/// Everything a test needs, wired together.
pub struct Harness {
    pub backend: Arc<MockBackend>,
    pub hooks: Arc<MockHooks>,
    pub config: Arc<AllocatorConfig>,
    pub allocator: crate::allocator::CachingAllocator,
}

impl Harness {
    pub fn new(devices: usize, capacity: usize) -> Self {
        Self::with_config(devices, capacity, |_| {})
    }

    pub fn with_config(devices: usize, capacity: usize, f: impl FnOnce(&mut AllocatorSettings)) -> Self {
        let backend = MockBackend::new(devices, capacity);
        let hooks = MockHooks::new();
        let config = config();
        config.update(f);
        let allocator =
            crate::allocator::CachingAllocator::new(backend.clone(), hooks.clone(), config.clone()).expect("allocator");
        allocator.init(devices).expect("init");
        Harness { backend, hooks, config, allocator }
    }

    /// Checks allocator invariants and that the backend agrees on reserved
    /// memory.
    pub fn check(&self) {
        if let Err(e) = self.allocator.check_invariants() {
            panic!("invariant violated: {e}");
        }
        for d in 0..self.allocator.device_count() {
            let d = d as DeviceIndex;
            let stats = self.allocator.device_stats(d).unwrap();
            let reserved = crate::stats::DeviceStats::aggregate(&stats.reserved_bytes).current as usize;
            assert_eq!(reserved, self.backend.used(d), "reserved bytes vs device usage on device {d}");
        }
    }
}
