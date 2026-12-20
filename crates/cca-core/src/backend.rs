//! The device interface the allocator is written against.
//!
//! Every CUDA call the C++ allocator makes goes through [`Backend`]. The
//! `cca-cuda` crate implements it with the CUDA runtime and driver; the
//! [`testing`](crate::testing) module implements it with a simulated device
//! so the allocator logic can be tested exhaustively without a GPU.
//!
//! Implementations select the right device themselves: every call names the
//! device it is about.

use crate::error::BackendError;
use crate::types::{CaptureId, DeviceIndex, GraphHandle, GraphNode, ShareableHandleType, Stream, StreamHandle};

pub type BackendResult<T> = std::result::Result<T, BackendError>;

/// `cudaStreamCaptureStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CaptureStatus {
    #[default]
    None,
    Active,
    Invalidated,
}

/// `cudaStreamGetCaptureInfo` output.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CaptureInfo {
    pub status: CaptureStatus,
    pub id: CaptureId,
    pub graph: GraphHandle,
    /// The capture's current dependency set: the nodes new work would
    /// depend on.
    pub terminals: Vec<GraphNode>,
}

/// Raw `cudaEvent_t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EventHandle(pub usize);

/// Raw `CUmemGenericAllocationHandle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhysicalHandle(pub u64);

/// A physical allocation exported for another process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExportedHandle {
    /// A POSIX file descriptor owned by the exporting process.
    PosixFd(i32),
    /// A `CUmemFabricHandle` (64 opaque bytes).
    Fabric(Vec<u8>),
}

/// Device-wide properties the allocator needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceProperties {
    /// `cudaDeviceProp::totalGlobalMem`.
    pub total_memory: usize,
}

/// All device operations used by the caching allocator.
///
/// Methods that the C++ allocator only uses with expandable segments or IPC
/// have defaults returning [`BackendError::Unsupported`].
pub trait Backend: Send + Sync {
    fn device_count(&self) -> BackendResult<usize>;
    fn device_properties(&self, device: DeviceIndex) -> BackendResult<DeviceProperties>;
    /// `cudaMemGetInfo`: (free, total) bytes.
    fn mem_get_info(&self, device: DeviceIndex) -> BackendResult<(usize, usize)>;

    /// `cudaMalloc`.
    fn malloc(&self, device: DeviceIndex, size: usize) -> BackendResult<usize>;
    /// `cudaFree`.
    fn free(&self, device: DeviceIndex, ptr: usize) -> BackendResult<()>;

    /// Runs `f` with the calling thread's stream capture mode set to
    /// relaxed (`CUDAStreamCaptureModeGuard`), so that memory can be
    /// allocated while a graph is being captured.
    fn with_relaxed_capture_mode(&self, f: &mut dyn FnMut()) -> BackendResult<()> {
        f();
        Ok(())
    }

    // Events. Events are created on, and recorded for, a stream's device.
    fn event_create(&self, device: DeviceIndex) -> BackendResult<EventHandle>;
    fn event_destroy(&self, device: DeviceIndex, event: EventHandle);
    fn event_record(&self, event: EventHandle, stream: Stream) -> BackendResult<()>;
    /// `cudaEventQuery`: true when the event has completed.
    fn event_query(&self, event: EventHandle) -> BackendResult<bool>;
    fn event_synchronize(&self, event: EventHandle) -> BackendResult<()>;

    // Streams and graph capture.
    fn stream_capture_info(&self, device: DeviceIndex, stream: StreamHandle) -> BackendResult<CaptureInfo>;
    fn graph_node_dependencies(&self, node: GraphNode) -> BackendResult<Vec<GraphNode>>;
    fn stream_synchronize(&self, device: DeviceIndex, stream: StreamHandle) -> BackendResult<()>;
    fn device_synchronize(&self, device: DeviceIndex) -> BackendResult<()>;

    /// Human-readable per-process memory usage for out-of-memory messages
    /// (from NVML in the CUDA backend). Empty when unavailable.
    fn process_memory_report(&self, _device: DeviceIndex) -> String {
        String::new()
    }

    // Virtual memory management, for expandable segments.

    /// Whether new physical memory should be created shareable as
    /// `PosixFd`/`Fabric` (`TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC`), and which.
    fn shareable_handle_type(&self, _device: DeviceIndex) -> ShareableHandleType {
        ShareableHandleType::Unspecified
    }
    /// `cuMemAddressReserve`. `requested` is only a placement hint, as for
    /// the driver: the caller checks where the reservation landed.
    fn mem_address_reserve(&self, _size: usize, _requested: Option<usize>) -> BackendResult<usize> {
        Err(unsupported("mem_address_reserve"))
    }
    fn mem_address_free(&self, _ptr: usize, _size: usize) -> BackendResult<()> {
        Err(unsupported("mem_address_free"))
    }
    /// `cuMemCreate`. Returns `OutOfMemory` when the device is full.
    fn mem_create(
        &self,
        _device: DeviceIndex,
        _size: usize,
        _handle_type: ShareableHandleType,
    ) -> BackendResult<PhysicalHandle> {
        Err(unsupported("mem_create"))
    }
    fn mem_release(&self, _handle: PhysicalHandle) -> BackendResult<()> {
        Err(unsupported("mem_release"))
    }
    fn mem_map(&self, _ptr: usize, _size: usize, _handle: PhysicalHandle) -> BackendResult<()> {
        Err(unsupported("mem_map"))
    }
    fn mem_unmap(&self, _ptr: usize, _size: usize) -> BackendResult<()> {
        Err(unsupported("mem_unmap"))
    }
    /// `cuMemSetAccess` granting `device` read/write access.
    fn mem_set_access(&self, _ptr: usize, _size: usize, _device: DeviceIndex) -> BackendResult<()> {
        Err(unsupported("mem_set_access"))
    }
    fn mem_export(&self, _handle: PhysicalHandle, _ty: ShareableHandleType) -> BackendResult<ExportedHandle> {
        Err(unsupported("mem_export"))
    }
    /// Releases what [`mem_export`](Self::mem_export) created in this
    /// process (closes the POSIX fd). Called when the physical memory is
    /// released.
    fn release_exported(&self, _handle: ExportedHandle) {}
    /// Imports a handle exported by process `pid`.
    fn mem_import(&self, _device: DeviceIndex, _pid: i32, _handle: &ExportedHandle) -> BackendResult<PhysicalHandle> {
        Err(unsupported("mem_import"))
    }

    // Legacy IPC for cudaMalloc'd memory.
    fn ipc_get_mem_handle(&self, _device: DeviceIndex, _ptr: usize) -> BackendResult<Vec<u8>> {
        Err(unsupported("ipc_get_mem_handle"))
    }
    fn ipc_open_mem_handle(&self, _device: DeviceIndex, _handle: &[u8]) -> BackendResult<usize> {
        Err(unsupported("ipc_open_mem_handle"))
    }
    fn ipc_close_mem_handle(&self, _device: DeviceIndex, _ptr: usize) -> BackendResult<()> {
        Err(unsupported("ipc_close_mem_handle"))
    }

    /// `cudaDeviceEnablePeerAccess(peer)` on `device`; already-enabled is
    /// not an error.
    fn enable_peer_access(&self, _device: DeviceIndex, _peer: DeviceIndex) -> BackendResult<()> {
        Err(unsupported("enable_peer_access"))
    }
}

fn unsupported(what: &str) -> BackendError {
    BackendError::Unsupported(what.to_string())
}
