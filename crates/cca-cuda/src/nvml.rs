//! The NVML queries the C++ allocator makes: per-process memory usage for
//! out-of-memory messages and GPU fabric registration. NVML is optional:
//! without `libnvidia-ml.so.1` both report nothing.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::OnceLock;

use libloading::Library;

type NvmlReturn = c_int;
type NvmlDevice = *mut c_void;
const NVML_SUCCESS: NvmlReturn = 0;
const NVML_ERROR_INSUFFICIENT_SIZE: NvmlReturn = 7;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ProcessInfoV1 {
    pub pid: c_uint,
    pub used_gpu_memory: u64,
}

/// `nvmlGpuFabricInfo_v2_t`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuFabricInfoV2 {
    version: c_uint,
    cluster_uuid: [u8; 16],
    status: NvmlReturn,
    clique_id: c_uint,
    state: u8,
    health_mask: c_uint,
}
const NVML_GPU_FABRIC_STATE_NOT_SUPPORTED: u8 = 0;
const GPU_FABRIC_INFO_V2: c_uint = std::mem::size_of::<GpuFabricInfoV2>() as c_uint | (2 << 24);

pub struct Nvml {
    _lib: Library,
    get_handle_by_pci_bus_id: unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn,
    get_compute_running_processes: unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut ProcessInfoV1) -> NvmlReturn,
    get_gpu_fabric_info: Option<unsafe extern "C" fn(NvmlDevice, *mut GpuFabricInfoV2) -> NvmlReturn>,
}

static NVML: OnceLock<Option<Nvml>> = OnceLock::new();

/// The process-wide NVML, initialized on first use; `None` when NVML is
/// unavailable or `nvmlInit_v2` fails.
pub fn nvml() -> Option<&'static Nvml> {
    NVML.get_or_init(load).as_ref()
}

fn load() -> Option<Nvml> {
    // SAFETY: NVML's initializers have no preconditions; the symbol
    // signatures match nvml.h (the unversioned process query is the v1 ABI,
    // as PyTorch's DriverAPI loads it).
    unsafe {
        let lib = Library::new("libnvidia-ml.so.1").ok()?;
        let init = *lib.get::<unsafe extern "C" fn() -> NvmlReturn>(b"nvmlInit_v2\0").ok()?;
        if init() != NVML_SUCCESS {
            eprintln!(
                "rust-cca: nvmlInit_v2 failed; omitting per-process memory info from CUDA out-of-memory messages."
            );
            return None;
        }
        Some(Nvml {
            get_handle_by_pci_bus_id: *lib.get(b"nvmlDeviceGetHandleByPciBusId_v2\0").ok()?,
            get_compute_running_processes: *lib.get(b"nvmlDeviceGetComputeRunningProcesses\0").ok()?,
            get_gpu_fabric_info: lib.get(b"nvmlDeviceGetGpuFabricInfoV\0").ok().map(|s| *s),
            _lib: lib,
        })
    }
}

/// PCI location of a device, as `cudaDeviceProp` reports it.
#[derive(Clone, Copy, Debug)]
pub struct PciLocation {
    pub domain: c_int,
    pub bus: c_int,
    pub device: c_int,
}

impl Nvml {
    fn device(&self, pci: PciLocation) -> Option<NvmlDevice> {
        // NVML_DEVICE_PCI_BUS_ID_FMT
        let id = CString::new(format!("{:08X}:{:02X}:{:02X}.0", pci.domain, pci.bus, pci.device)).ok()?;
        let mut dev: NvmlDevice = std::ptr::null_mut();
        // SAFETY: valid string and out pointer.
        (unsafe { (self.get_handle_by_pci_bus_id)(id.as_ptr(), &mut dev) } == NVML_SUCCESS).then_some(dev)
    }

    /// Processes using the device and their memory, or `None` if NVML
    /// cannot tell.
    pub fn compute_processes(&self, pci: PciLocation) -> Option<Vec<ProcessInfoV1>> {
        let dev = self.device(pci)?;
        let mut procs = vec![ProcessInfoV1::default(); 8];
        let mut n = procs.len() as c_uint;
        loop {
            // SAFETY: `procs` holds `n` entries.
            let r = unsafe { (self.get_compute_running_processes)(dev, &mut n, procs.as_mut_ptr()) };
            match r {
                NVML_ERROR_INSUFFICIENT_SIZE => procs.resize(n as usize, ProcessInfoV1::default()),
                NVML_SUCCESS => {
                    procs.truncate(n as usize);
                    return Some(procs);
                }
                _ => return None,
            }
        }
    }

    /// Whether the GPU is registered with a fabric (NVLink domain), the
    /// first step of `c10::cuda::get_fabric_access`.
    pub fn fabric_registered(&self, pci: PciLocation) -> bool {
        let (Some(get), Some(dev)) = (self.get_gpu_fabric_info, self.device(pci)) else {
            return false;
        };
        let mut info = GpuFabricInfoV2 { version: GPU_FABRIC_INFO_V2, ..Default::default() };
        // SAFETY: versioned struct of the declared size.
        if unsafe { get(dev, &mut info) } != NVML_SUCCESS {
            return false;
        }
        info.state != NVML_GPU_FABRIC_STATE_NOT_SUPPORTED
    }
}
