//! The CUDA driver API entry points the backend uses, loaded at runtime.
//!
//! `libcuda.so.1` is loaded with dlopen, so the crate builds without the
//! CUDA toolkit, and is the same library instance any CUDA runtime in the
//! process uses. Entry points are resolved with `cuGetProcAddress` at the
//! CUDA 12.0 ABI, so every symbol has the same signature on 12.x and 13.x
//! drivers (e.g. `cuStreamGetCaptureInfo` is the 12.0 `_v2` variant).

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::OnceLock;

use libloading::Library;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUmemGenericAllocationHandle = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CUresult = 704;

pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
pub const CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 0x1;

pub const CU_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
pub const CU_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED: c_int = 110;

pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 0x1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 0x1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 0x3;
pub const CU_MEM_HANDLE_TYPE_NONE: c_int = 0x0;
pub const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: c_int = 0x1;
pub const CU_MEM_HANDLE_TYPE_FABRIC: c_int = 0x8;
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 0x1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUmemLocation {
    pub type_: c_int,
    pub id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUmemAllocFlags {
    pub compressionType: u8,
    pub gpuDirectRDMACapable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUmemAllocationProp {
    pub type_: c_int,
    pub requestedHandleTypes: c_int,
    pub location: CUmemLocation,
    pub win32HandleMetaData: *mut c_void,
    pub allocFlags: CUmemAllocFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}

pub const CU_IPC_HANDLE_SIZE: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUipcMemHandle {
    pub reserved: [u8; CU_IPC_HANDLE_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUmemFabricHandle {
    pub data: [u8; 64],
}

type GetProcAddress = unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, u64, *mut c_int) -> CUresult;

macro_rules! driver_api {
    ($($name:ident: fn($($arg:ty),*);)*) => {
        /// Driver entry points. Each is the one this library resolved, unless
        /// an embedder bound it to a slot of its own driver table
        /// ([`Driver::bind`]).
        #[allow(non_snake_case)]
        pub struct Driver {
            _lib: Library,
            $($name: (unsafe extern "C" fn($($arg),*) -> CUresult, AtomicPtr<*const c_void>),)*
        }

        #[allow(non_snake_case)]
        impl Driver {
            fn load() -> Result<Driver, String> {
                // SAFETY: loading the CUDA driver runs no initialization
                // code that depends on our state.
                let lib = unsafe { Library::new("libcuda.so.1") }.map_err(|e| format!("could not load libcuda.so.1: {e}"))?;
                // SAFETY: the signature matches cuda.h.
                let get_proc: GetProcAddress = unsafe {
                    *lib.get::<GetProcAddress>(b"cuGetProcAddress_v2\0")
                        .map_err(|e| format!("libcuda.so.1 has no cuGetProcAddress_v2 (a CUDA 12+ driver is required): {e}"))?
                };
                $(
                    let $name = {
                        let mut pfn: *mut c_void = std::ptr::null_mut();
                        let mut status: c_int = 0;
                        let sym = concat!(stringify!($name), "\0");
                        // SAFETY: valid NUL-terminated symbol and out pointers.
                        let rc = unsafe { get_proc(sym.as_ptr().cast(), &mut pfn, ABI_VERSION, 0, &mut status) };
                        if rc != CUDA_SUCCESS || pfn.is_null() {
                            return Err(format!("the CUDA driver does not provide {}", stringify!($name)));
                        }
                        // SAFETY: the driver returned this entry point for
                        // the 12.0 ABI, whose signature is declared here.
                        let f = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CUresult>(pfn) };
                        (f, AtomicPtr::new(std::ptr::null_mut()))
                    };
                )*
                Ok(Driver { _lib: lib, $($name,)* })
            }

            $(
                pub fn $name(&self) -> unsafe extern "C" fn($($arg),*) -> CUresult {
                    let slot = self.$name.1.load(Ordering::Acquire);
                    // SAFETY: a bound slot stays valid and holds this entry
                    // point (or null), as `bind` requires; it is read on each
                    // call because its owner may replace the function.
                    let bound = if slot.is_null() { std::ptr::null() } else { unsafe { std::ptr::read_volatile(slot) } };
                    match bound.is_null() {
                        true => self.$name.0,
                        // SAFETY: see above.
                        false => unsafe { std::mem::transmute::<*const c_void, unsafe extern "C" fn($($arg),*) -> CUresult>(bound) },
                    }
                }
            )*

            /// Makes entry point `name` call through `slot`, a host's table
            /// entry for the same function at the 12.0 ABI, read on every
            /// call (a null value falls back to this library's own). Returns
            /// false for a name this library does not use.
            ///
            /// # Safety
            /// `slot` must stay valid for the life of the process.
            pub unsafe fn bind(&self, name: &str, slot: *const *const c_void) -> bool {
                match name {
                    $(stringify!($name) => self.$name.1.store(slot.cast_mut(), Ordering::Release),)*
                    _ => return false,
                }
                true
            }
        }
    };
}

/// CUDA ABI version the entry points are requested for.
const ABI_VERSION: c_int = 12000;

driver_api! {
    cuInit: fn(c_uint);
    cuGetErrorString: fn(CUresult, *mut *const c_char);
    cuDeviceGet: fn(*mut CUdevice, c_int);
    cuDeviceGetCount: fn(*mut c_int);
    cuDeviceGetAttribute: fn(*mut c_int, c_int, CUdevice);
    cuDeviceTotalMem: fn(*mut usize, CUdevice);
    cuDevicePrimaryCtxRetain: fn(*mut CUcontext, CUdevice);
    cuCtxGetCurrent: fn(*mut CUcontext);
    cuCtxPushCurrent: fn(CUcontext);
    cuCtxPopCurrent: fn(*mut CUcontext);
    cuCtxSynchronize: fn();
    cuCtxEnablePeerAccess: fn(CUcontext, c_uint);
    cuMemGetInfo: fn(*mut usize, *mut usize);
    cuMemAlloc: fn(*mut CUdeviceptr, usize);
    cuMemFree: fn(CUdeviceptr);
    cuEventCreate: fn(*mut CUevent, c_uint);
    cuEventDestroy: fn(CUevent);
    cuEventRecord: fn(CUevent, CUstream);
    cuEventQuery: fn(CUevent);
    cuEventSynchronize: fn(CUevent);
    cuStreamSynchronize: fn(CUstream);
    cuStreamGetCaptureInfo: fn(CUstream, *mut c_int, *mut u64, *mut CUgraph, *mut *const CUgraphNode, *mut usize);
    cuThreadExchangeStreamCaptureMode: fn(*mut c_int);
    cuGraphNodeGetDependencies: fn(CUgraphNode, *mut CUgraphNode, *mut usize);
    cuMemAddressReserve: fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64);
    cuMemAddressFree: fn(CUdeviceptr, usize);
    cuMemCreate: fn(*mut CUmemGenericAllocationHandle, usize, *const CUmemAllocationProp, u64);
    cuMemRelease: fn(CUmemGenericAllocationHandle);
    cuMemMap: fn(CUdeviceptr, usize, usize, CUmemGenericAllocationHandle, u64);
    cuMemUnmap: fn(CUdeviceptr, usize);
    cuMemSetAccess: fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize);
    cuMemGetAllocationGranularity: fn(*mut usize, *const CUmemAllocationProp, c_int);
    cuMemExportToShareableHandle: fn(*mut c_void, CUmemGenericAllocationHandle, c_int, u64);
    cuMemImportFromShareableHandle: fn(*mut CUmemGenericAllocationHandle, *mut c_void, c_int);
    cuIpcGetMemHandle: fn(*mut CUipcMemHandle, CUdeviceptr);
    cuIpcOpenMemHandle: fn(*mut CUdeviceptr, CUipcMemHandle, c_uint);
    cuIpcCloseMemHandle: fn(CUdeviceptr);
    // Not used by the backend; for tests and embedders.
    cuMemcpyHtoD: fn(CUdeviceptr, *const c_void, usize);
    cuMemcpyDtoH: fn(*mut c_void, CUdeviceptr, usize);
    cuMemsetD8Async: fn(CUdeviceptr, u8, usize, CUstream);
    cuStreamCreate: fn(*mut CUstream, c_uint);
    cuStreamDestroy: fn(CUstream);
    cuStreamBeginCapture: fn(CUstream, c_int);
    cuStreamEndCapture: fn(CUstream, *mut CUgraph);
    cuGraphDestroy: fn(CUgraph);
}

static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();

/// The process-wide driver, initialized with `cuInit(0)` on first use.
pub fn driver() -> Result<&'static Driver, String> {
    DRIVER
        .get_or_init(|| {
            let d = Driver::load()?;
            // SAFETY: plain call.
            let rc = unsafe { (d.cuInit())(0) };
            if rc != CUDA_SUCCESS {
                return Err(format!("cuInit failed: {}", error_string(&d, rc)));
            }
            Ok(d)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// `cuGetErrorString`, or "unknown error".
pub fn error_string(d: &Driver, rc: CUresult) -> String {
    let mut s: *const c_char = std::ptr::null();
    // SAFETY: out pointer is valid; the returned string is static.
    if unsafe { (d.cuGetErrorString())(rc, &mut s) } != CUDA_SUCCESS || s.is_null() {
        return "unknown error".into();
    }
    // SAFETY: NUL-terminated static string from the driver.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}
