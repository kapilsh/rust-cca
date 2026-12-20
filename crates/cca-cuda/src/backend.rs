//! [`Backend`] over the CUDA driver API.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

use cca_core::backend::{
    Backend, BackendResult, CaptureInfo, CaptureStatus, DeviceProperties, EventHandle, ExportedHandle, PhysicalHandle,
};
use cca_core::error::BackendError;
use cca_core::sizing::format_size;
use cca_core::types::{DeviceIndex, GraphHandle, GraphNode, ShareableHandleType, Stream, StreamHandle};

use crate::driver::*;
use crate::nvml::{nvml, PciLocation};

/// Per-device state, created on first use. Creating it creates the device's
/// primary context.
struct DeviceInfo {
    /// The primary context, which the CUDA runtime uses too. Retained for
    /// the life of the process.
    ctx: CUcontext,
    dev: CUdevice,
    pci: PciLocation,
    rdma_with_vmm: bool,
    handle_type: OnceLock<ShareableHandleType>,
}

// SAFETY: a CUcontext may be used from any thread.
unsafe impl Send for DeviceInfo {}
unsafe impl Sync for DeviceInfo {}

/// The CUDA driver backend.
///
/// Every call that concerns a device makes that device's primary context
/// current for its duration and restores the caller's context afterwards,
/// as `c10::cuda::CUDAGuard` does around the C++ allocator's runtime calls.
pub struct CudaBackend {
    d: &'static Driver,
    devices: Vec<OnceLock<DeviceInfo>>,
    /// `TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC`: create physical memory that
    /// can be shared with other processes.
    ipc_enabled: bool,
}

/// Makes a context current until dropped.
struct CtxGuard<'a> {
    d: &'a Driver,
    pushed: bool,
}

impl Drop for CtxGuard<'_> {
    fn drop(&mut self) {
        if self.pushed {
            let mut prev: CUcontext = std::ptr::null_mut();
            // SAFETY: we pushed a context in `CudaBackend::guard`.
            unsafe { (self.d.cuCtxPopCurrent())(&mut prev) };
        }
    }
}

/// Restores the thread's stream capture mode when dropped.
struct CaptureModeGuard<'a> {
    d: &'a Driver,
    mode: c_int,
}

impl Drop for CaptureModeGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: valid out pointer.
        unsafe { (self.d.cuThreadExchangeStreamCaptureMode())(&mut self.mode) };
    }
}

impl CudaBackend {
    /// Loads and initializes the driver. IPC handle types for expandable
    /// segments follow `TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC` (default on, as
    /// in non-fbcode PyTorch builds).
    pub fn new() -> Result<Self, String> {
        let d = driver()?;
        let mut n: c_int = 0;
        // SAFETY: valid out pointer.
        check_init(d, unsafe { (d.cuDeviceGetCount())(&mut n) })?;
        let ipc_enabled = match std::env::var("TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => true,
        };
        Ok(CudaBackend { d, devices: (0..n).map(|_| OnceLock::new()).collect(), ipc_enabled })
    }

    fn err(&self, rc: CUresult) -> BackendError {
        if rc == CUDA_ERROR_OUT_OF_MEMORY {
            return BackendError::OutOfMemory;
        }
        BackendError::Other { code: rc, message: format!("CUDA driver error: {}", error_string(self.d, rc)) }
    }

    fn check(&self, rc: CUresult) -> BackendResult<()> {
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(self.err(rc))
        }
    }

    fn device(&self, device: DeviceIndex) -> BackendResult<&DeviceInfo> {
        let slot = self.devices.get(device as usize).ok_or_else(|| BackendError::Other {
            code: 101,
            message: format!("CUDA driver error: invalid device ordinal {device}"),
        })?;
        if let Some(info) = slot.get() {
            return Ok(info);
        }
        let d = self.d;
        let mut dev: CUdevice = 0;
        let mut ctx: CUcontext = std::ptr::null_mut();
        // SAFETY: valid out pointers.
        unsafe {
            self.check((d.cuDeviceGet())(&mut dev, device as c_int))?;
            self.check((d.cuDevicePrimaryCtxRetain())(&mut ctx, dev))?;
        }
        let attr = |a| -> BackendResult<c_int> {
            let mut v = 0;
            // SAFETY: valid out pointer.
            self.check(unsafe { (d.cuDeviceGetAttribute())(&mut v, a, dev) })?;
            Ok(v)
        };
        let info = DeviceInfo {
            ctx,
            dev,
            pci: PciLocation {
                domain: attr(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)?,
                bus: attr(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)?,
                device: attr(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?,
            },
            rdma_with_vmm: attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED)? != 0,
            handle_type: OnceLock::new(),
        };
        // A racing thread may have won; its retain is balanced by the
        // primary context's process lifetime either way.
        Ok(slot.get_or_init(|| info))
    }

    /// Makes `device`'s primary context current.
    fn guard(&self, device: DeviceIndex) -> BackendResult<CtxGuard<'_>> {
        let ctx = self.device(device)?.ctx;
        self.push(ctx)
    }

    fn push(&self, ctx: CUcontext) -> BackendResult<CtxGuard<'_>> {
        let mut cur: CUcontext = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        self.check(unsafe { (self.d.cuCtxGetCurrent())(&mut cur) })?;
        if cur == ctx {
            return Ok(CtxGuard { d: self.d, pushed: false });
        }
        // SAFETY: a retained primary context.
        self.check(unsafe { (self.d.cuCtxPushCurrent())(ctx) })?;
        Ok(CtxGuard { d: self.d, pushed: true })
    }

    /// For calls that need some context but no particular device (address
    /// reservations): the caller's, or device 0's.
    fn any_context(&self) -> BackendResult<CtxGuard<'_>> {
        let mut cur: CUcontext = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        self.check(unsafe { (self.d.cuCtxGetCurrent())(&mut cur) })?;
        if !cur.is_null() {
            return Ok(CtxGuard { d: self.d, pushed: false });
        }
        self.guard(0)
    }

    /// `c10::cuda::get_fabric_access`: the GPU is registered with a fabric
    /// and a fabric handle survives an allocate/export/import round trip.
    fn fabric_supported(&self, device: DeviceIndex) -> bool {
        let Ok(info) = self.device(device) else { return false };
        if !nvml().is_some_and(|n| n.fabric_registered(info.pci)) {
            return false;
        }
        let Ok(_g) = self.guard(device) else { return false };
        let d = self.d;
        let mut prop = alloc_prop(CU_MEM_HANDLE_TYPE_FABRIC, info.dev, false);
        prop.location.id = 0;
        let mut granularity = 0usize;
        let mut handle = 0;
        // SAFETY: valid pointers; every created handle is released.
        unsafe {
            if (d.cuMemGetAllocationGranularity())(&mut granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
                != CUDA_SUCCESS
                || (d.cuMemCreate())(&mut handle, granularity, &prop, 0) != CUDA_SUCCESS
            {
                return false;
            }
            let mut shared = CUmemFabricHandle { data: [0; 64] };
            let ok = (d.cuMemExportToShareableHandle())(
                (&mut shared as *mut CUmemFabricHandle).cast(),
                handle,
                CU_MEM_HANDLE_TYPE_FABRIC,
                0,
            ) == CUDA_SUCCESS;
            let mut imported = 0;
            let ok = ok
                && (d.cuMemImportFromShareableHandle())(
                    &mut imported,
                    (&mut shared as *mut CUmemFabricHandle).cast(),
                    CU_MEM_HANDLE_TYPE_FABRIC,
                ) == CUDA_SUCCESS;
            if ok {
                (d.cuMemRelease())(imported);
            }
            (d.cuMemRelease())(handle);
            ok
        }
    }
}

fn check_init(d: &Driver, rc: CUresult) -> Result<(), String> {
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA driver error: {}", error_string(d, rc)))
    }
}

fn alloc_prop(handle_types: c_int, dev: CUdevice, rdma: bool) -> CUmemAllocationProp {
    CUmemAllocationProp {
        type_: CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: handle_types,
        location: CUmemLocation { type_: CU_MEM_LOCATION_TYPE_DEVICE, id: dev },
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: CUmemAllocFlags { gpuDirectRDMACapable: rdma as u8, ..Default::default() },
    }
}

fn os_error(what: &str, err: std::io::Error) -> BackendError {
    BackendError::Other { code: err.raw_os_error().unwrap_or(-1), message: format!("{what}: {err}") }
}

fn stream_ptr(s: StreamHandle) -> CUstream {
    s.0 as CUstream
}

impl Backend for CudaBackend {
    fn device_count(&self) -> BackendResult<usize> {
        Ok(self.devices.len())
    }

    fn device_properties(&self, device: DeviceIndex) -> BackendResult<DeviceProperties> {
        // Called for every device at init, so this must not create a context
        // (`Self::device` does): a process may use only some of the GPUs.
        let mut dev: CUdevice = 0;
        let mut total = 0usize;
        // SAFETY: valid out pointers.
        unsafe {
            self.check((self.d.cuDeviceGet())(&mut dev, device as c_int))?;
            self.check((self.d.cuDeviceTotalMem())(&mut total, dev))?;
        }
        Ok(DeviceProperties { total_memory: total })
    }

    fn mem_get_info(&self, device: DeviceIndex) -> BackendResult<(usize, usize)> {
        let _g = self.guard(device)?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: valid out pointers.
        self.check(unsafe { (self.d.cuMemGetInfo())(&mut free, &mut total) })?;
        Ok((free, total))
    }

    fn malloc(&self, device: DeviceIndex, size: usize) -> BackendResult<usize> {
        let _g = self.guard(device)?;
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: valid out pointer.
        self.check(unsafe { (self.d.cuMemAlloc())(&mut ptr, size) })?;
        Ok(ptr as usize)
    }

    fn free(&self, device: DeviceIndex, ptr: usize) -> BackendResult<()> {
        let _g = self.guard(device)?;
        // SAFETY: the allocator only frees what it allocated.
        self.check(unsafe { (self.d.cuMemFree())(ptr as CUdeviceptr) })
    }

    fn with_relaxed_capture_mode(&self, f: &mut dyn FnMut()) -> BackendResult<()> {
        let mut mode = CU_STREAM_CAPTURE_MODE_RELAXED;
        // SAFETY: valid in/out pointer.
        self.check(unsafe { (self.d.cuThreadExchangeStreamCaptureMode())(&mut mode) })?;
        let _restore = CaptureModeGuard { d: self.d, mode };
        f();
        Ok(())
    }

    fn event_create(&self, device: DeviceIndex) -> BackendResult<EventHandle> {
        let _g = self.guard(device)?;
        let mut ev: CUevent = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        self.check(unsafe { (self.d.cuEventCreate())(&mut ev, CU_EVENT_DISABLE_TIMING) })?;
        Ok(EventHandle(ev as usize))
    }

    fn event_destroy(&self, device: DeviceIndex, event: EventHandle) {
        if let Ok(_g) = self.guard(device) {
            // SAFETY: an event created by event_create.
            unsafe { (self.d.cuEventDestroy())(event.0 as CUevent) };
        }
    }

    fn event_record(&self, event: EventHandle, stream: Stream) -> BackendResult<()> {
        let _g = self.guard(stream.device)?;
        // SAFETY: handles from the caller.
        self.check(unsafe { (self.d.cuEventRecord())(event.0 as CUevent, stream_ptr(stream.handle)) })
    }

    fn event_query(&self, event: EventHandle) -> BackendResult<bool> {
        // SAFETY: an event created by event_create.
        match unsafe { (self.d.cuEventQuery())(event.0 as CUevent) } {
            CUDA_SUCCESS => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            rc => Err(self.err(rc)),
        }
    }

    fn event_synchronize(&self, event: EventHandle) -> BackendResult<()> {
        // SAFETY: an event created by event_create.
        self.check(unsafe { (self.d.cuEventSynchronize())(event.0 as CUevent) })
    }

    fn stream_capture_info(&self, device: DeviceIndex, stream: StreamHandle) -> BackendResult<CaptureInfo> {
        let _g = self.guard(device)?;
        let mut status: c_int = 0;
        let mut id: u64 = 0;
        let mut graph: CUgraph = std::ptr::null_mut();
        let mut deps: *const CUgraphNode = std::ptr::null();
        let mut n = 0usize;
        // SAFETY: valid out pointers.
        self.check(unsafe {
            (self.d.cuStreamGetCaptureInfo())(stream_ptr(stream), &mut status, &mut id, &mut graph, &mut deps, &mut n)
        })?;
        let status = match status {
            CU_STREAM_CAPTURE_STATUS_NONE => CaptureStatus::None,
            CU_STREAM_CAPTURE_STATUS_ACTIVE => CaptureStatus::Active,
            _ => CaptureStatus::Invalidated,
        };
        let terminals = if deps.is_null() || n == 0 {
            Vec::new()
        } else {
            // SAFETY: the driver returned `n` nodes, valid until the next
            // call on this stream.
            unsafe { std::slice::from_raw_parts(deps, n) }.iter().map(|&p| GraphNode(p as usize)).collect()
        };
        Ok(CaptureInfo { status, id, graph: GraphHandle(graph as usize), terminals })
    }

    fn graph_node_dependencies(&self, node: GraphNode) -> BackendResult<Vec<GraphNode>> {
        let mut n = 0usize;
        // SAFETY: a null array queries the count.
        self.check(unsafe {
            (self.d.cuGraphNodeGetDependencies())(node.0 as CUgraphNode, std::ptr::null_mut(), &mut n)
        })?;
        let mut deps: Vec<CUgraphNode> = vec![std::ptr::null_mut(); n];
        if n > 0 {
            // SAFETY: `deps` holds `n` entries.
            self.check(unsafe {
                (self.d.cuGraphNodeGetDependencies())(node.0 as CUgraphNode, deps.as_mut_ptr(), &mut n)
            })?;
        }
        Ok(deps[..n].iter().map(|&p| GraphNode(p as usize)).collect())
    }

    fn stream_synchronize(&self, device: DeviceIndex, stream: StreamHandle) -> BackendResult<()> {
        let _g = self.guard(device)?;
        // SAFETY: a stream handle from the caller.
        self.check(unsafe { (self.d.cuStreamSynchronize())(stream_ptr(stream)) })
    }

    fn device_synchronize(&self, device: DeviceIndex) -> BackendResult<()> {
        let _g = self.guard(device)?;
        // SAFETY: plain call.
        self.check(unsafe { (self.d.cuCtxSynchronize())() })
    }

    /// `reportProcessMemoryInfo`.
    fn process_memory_report(&self, device: DeviceIndex) -> String {
        let (Some(nvml), Ok(info)) = (nvml(), self.device(device)) else {
            return String::new();
        };
        let Some(procs) = nvml.compute_processes(info.pci) else {
            return String::new();
        };
        let me = std::process::id();
        let mut out = String::new();
        for p in procs {
            if p.pid == me {
                out.push_str("Including non-PyTorch memory, this process");
            } else {
                out.push_str(&format!("Process {}", p.pid));
            }
            out.push_str(&format!(" has {} memory in use. ", format_size(p.used_gpu_memory)));
        }
        out
    }

    fn shareable_handle_type(&self, device: DeviceIndex) -> ShareableHandleType {
        if !self.ipc_enabled {
            return ShareableHandleType::Unspecified;
        }
        let Ok(info) = self.device(device) else { return ShareableHandleType::Unspecified };
        *info.handle_type.get_or_init(|| {
            if self.fabric_supported(device) {
                ShareableHandleType::Fabric
            } else {
                ShareableHandleType::PosixFd
            }
        })
    }

    fn mem_address_reserve(&self, size: usize, requested: Option<usize>) -> BackendResult<usize> {
        let _g = self.any_context()?;
        let mut ptr: CUdeviceptr = 0;
        let hint = requested.unwrap_or(0) as CUdeviceptr;
        // SAFETY: valid out pointer.
        self.check(unsafe { (self.d.cuMemAddressReserve())(&mut ptr, size, 0, hint, 0) })?;
        Ok(ptr as usize)
    }

    fn mem_address_free(&self, ptr: usize, size: usize) -> BackendResult<()> {
        let _g = self.any_context()?;
        // SAFETY: a reservation made by mem_address_reserve.
        self.check(unsafe { (self.d.cuMemAddressFree())(ptr as CUdeviceptr, size) })
    }

    fn mem_create(
        &self,
        device: DeviceIndex,
        size: usize,
        handle_type: ShareableHandleType,
    ) -> BackendResult<PhysicalHandle> {
        let info = self.device(device)?;
        let _g = self.guard(device)?;
        let types = match handle_type {
            ShareableHandleType::Unspecified => CU_MEM_HANDLE_TYPE_NONE,
            ShareableHandleType::PosixFd => CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            ShareableHandleType::Fabric => CU_MEM_HANDLE_TYPE_FABRIC,
        };
        let prop = alloc_prop(types, info.dev, info.rdma_with_vmm);
        let mut handle = 0;
        // SAFETY: valid pointers.
        self.check(unsafe { (self.d.cuMemCreate())(&mut handle, size, &prop, 0) })?;
        Ok(PhysicalHandle(handle))
    }

    fn mem_release(&self, handle: PhysicalHandle) -> BackendResult<()> {
        // SAFETY: a handle from mem_create or mem_import.
        self.check(unsafe { (self.d.cuMemRelease())(handle.0) })
    }

    fn mem_map(&self, ptr: usize, size: usize, handle: PhysicalHandle) -> BackendResult<()> {
        // SAFETY: a reserved range and a live handle.
        self.check(unsafe { (self.d.cuMemMap())(ptr as CUdeviceptr, size, 0, handle.0, 0) })
    }

    fn mem_unmap(&self, ptr: usize, size: usize) -> BackendResult<()> {
        // SAFETY: a mapped range.
        self.check(unsafe { (self.d.cuMemUnmap())(ptr as CUdeviceptr, size) })
    }

    fn mem_set_access(&self, ptr: usize, size: usize, device: DeviceIndex) -> BackendResult<()> {
        let dev = self.device(device)?.dev;
        let desc = CUmemAccessDesc {
            location: CUmemLocation { type_: CU_MEM_LOCATION_TYPE_DEVICE, id: dev },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: one valid descriptor.
        self.check(unsafe { (self.d.cuMemSetAccess())(ptr as CUdeviceptr, size, &desc, 1) })
    }

    fn mem_export(&self, handle: PhysicalHandle, ty: ShareableHandleType) -> BackendResult<ExportedHandle> {
        match ty {
            ShareableHandleType::Fabric => {
                let mut h = CUmemFabricHandle { data: [0; 64] };
                // SAFETY: a fabric handle buffer.
                self.check(unsafe {
                    (self.d.cuMemExportToShareableHandle())(
                        (&mut h as *mut CUmemFabricHandle).cast(),
                        handle.0,
                        CU_MEM_HANDLE_TYPE_FABRIC,
                        0,
                    )
                })?;
                Ok(ExportedHandle::Fabric(h.data.to_vec()))
            }
            _ => {
                let mut fd: c_int = -1;
                // SAFETY: an int out parameter, as cuda.h documents.
                self.check(unsafe {
                    (self.d.cuMemExportToShareableHandle())(
                        (&mut fd as *mut c_int).cast(),
                        handle.0,
                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                        0,
                    )
                })?;
                Ok(ExportedHandle::PosixFd(fd))
            }
        }
    }

    fn release_exported(&self, handle: ExportedHandle) {
        if let ExportedHandle::PosixFd(fd) = handle {
            // SAFETY: the fd was exported by mem_export and is owned here.
            unsafe { libc::close(fd) };
        }
    }

    fn mem_import(&self, device: DeviceIndex, pid: i32, handle: &ExportedHandle) -> BackendResult<PhysicalHandle> {
        let _g = self.guard(device)?;
        let mut out = 0;
        match handle {
            ExportedHandle::Fabric(bytes) => {
                let mut h = CUmemFabricHandle { data: [0; 64] };
                h.data.copy_from_slice(&bytes[..64]);
                // SAFETY: a fabric handle buffer.
                self.check(unsafe {
                    (self.d.cuMemImportFromShareableHandle())(
                        &mut out,
                        (&mut h as *mut CUmemFabricHandle).cast(),
                        CU_MEM_HANDLE_TYPE_FABRIC,
                    )
                })?;
            }
            ExportedHandle::PosixFd(fd) => {
                let myfd = duplicate_fd_of(pid, *fd)?;
                // SAFETY: the fd is passed by value, as cuda.h documents.
                let rc = unsafe {
                    (self.d.cuMemImportFromShareableHandle())(
                        &mut out,
                        myfd as usize as *mut c_void,
                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                    )
                };
                // SAFETY: our duplicate.
                unsafe { libc::close(myfd) };
                self.check(rc)?;
            }
        }
        Ok(PhysicalHandle(out))
    }

    fn ipc_get_mem_handle(&self, device: DeviceIndex, ptr: usize) -> BackendResult<Vec<u8>> {
        let _g = self.guard(device)?;
        let mut h = CUipcMemHandle { reserved: [0; CU_IPC_HANDLE_SIZE] };
        // SAFETY: valid out pointer.
        self.check(unsafe { (self.d.cuIpcGetMemHandle())(&mut h, ptr as CUdeviceptr) })?;
        Ok(h.reserved.to_vec())
    }

    fn ipc_open_mem_handle(&self, device: DeviceIndex, handle: &[u8]) -> BackendResult<usize> {
        let _g = self.guard(device)?;
        let mut h = CUipcMemHandle { reserved: [0; CU_IPC_HANDLE_SIZE] };
        h.reserved.copy_from_slice(&handle[..CU_IPC_HANDLE_SIZE]);
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: valid out pointer; the handle is passed by value.
        self.check(unsafe { (self.d.cuIpcOpenMemHandle())(&mut ptr, h, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) })?;
        Ok(ptr as usize)
    }

    fn ipc_close_mem_handle(&self, device: DeviceIndex, ptr: usize) -> BackendResult<()> {
        let _g = self.guard(device)?;
        // SAFETY: a pointer from ipc_open_mem_handle.
        self.check(unsafe { (self.d.cuIpcCloseMemHandle())(ptr as CUdeviceptr) })
    }

    fn enable_peer_access(&self, device: DeviceIndex, peer: DeviceIndex) -> BackendResult<()> {
        let peer_ctx = self.device(peer)?.ctx;
        let _g = self.guard(device)?;
        // SAFETY: a retained primary context.
        match unsafe { (self.d.cuCtxEnablePeerAccess())(peer_ctx, 0) } {
            CUDA_SUCCESS | CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => Ok(()),
            rc => Err(self.err(rc)),
        }
    }
}

/// Duplicates file descriptor `fd` of process `pid` into this process
/// (`pidfd_open` + `pidfd_getfd`), with PyTorch's error messages.
fn duplicate_fd_of(pid: i32, fd: i32) -> BackendResult<c_int> {
    const HINT: &str = "Consider using expandable_segments:False via \
        torch.cuda.memory._set_allocator_settings('expandable_segments:False') for this allocation.";
    // SAFETY: plain syscalls; the pidfd is closed below.
    let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if pidfd == -1 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOSYS) {
            return Err(BackendError::Other {
                code: libc::ENOSYS,
                message: format!(
                    "The kernel on this machine does not support the pidfd_open syscall needed to use IPC for CUDA tensors when expandable_segments:True is set. {HINT}"
                ),
            });
        }
        return Err(os_error("pidfd_open", err));
    }
    // SAFETY: as above.
    let myfd = unsafe { libc::syscall(libc::SYS_pidfd_getfd, pidfd, fd, 0) };
    let err = std::io::Error::last_os_error();
    // SAFETY: our pidfd.
    unsafe { libc::close(pidfd as c_int) };
    if myfd == -1 {
        if err.raw_os_error() == Some(libc::ENOSYS) {
            return Err(BackendError::Other {
                code: libc::ENOSYS,
                message: format!(
                    "The kernel on this machine does not support the pidfd_getfd syscall needed to use IPC for CUDA tensors when expandable_segments:True is set. {HINT}"
                ),
            });
        }
        return Err(os_error("pidfd_getfd", err));
    }
    Ok(myfd as c_int)
}
