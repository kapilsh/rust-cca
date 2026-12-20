//! The allocator on a real GPU through the CUDA driver backend.
//!
//! Tests are skipped (pass with a note) when no CUDA device is available.
//! They run one at a time: several of them fill the device.

use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use cca_core::allocator::CachingAllocator;
use cca_core::backend::{Backend, CaptureStatus};
use cca_core::config::{AllocatorConfig, AllocatorSettings};
use cca_core::testing::MockHooks;
use cca_core::types::{MempoolId, Stream, StreamHandle};
use cca_cuda::driver::{
    driver, CUgraph, CUmemAllocationProp, CUmemGenericAllocationHandle, CUresult, CUstream, Driver,
    CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS,
};
use cca_cuda::CudaBackend;

const MB: usize = 1 << 20;

static GPU: Mutex<()> = Mutex::new(());

struct Gpu {
    _lock: MutexGuard<'static, ()>,
    d: &'static Driver,
    backend: Arc<CudaBackend>,
    hooks: Arc<MockHooks>,
    allocator: CachingAllocator,
}

fn gpu_with(configure: impl FnOnce(&mut AllocatorSettings)) -> Option<Gpu> {
    let lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let backend = match CudaBackend::new() {
        Ok(b) if b.device_count().unwrap() > 0 => Arc::new(b),
        Ok(_) => {
            eprintln!("skipped: no CUDA device");
            return None;
        }
        Err(e) => {
            eprintln!("skipped: {e}");
            return None;
        }
    };
    let mut settings = AllocatorSettings::default();
    configure(&mut settings);
    let hooks = MockHooks::new();
    let allocator =
        CachingAllocator::new(backend.clone(), hooks.clone(), Arc::new(AllocatorConfig::new(settings))).unwrap();
    allocator.init(1).unwrap();
    // Contexts are made current per call; tests copy memory directly.
    let _ = backend.mem_get_info(0).unwrap();
    Some(Gpu { _lock: lock, d: driver().unwrap(), backend, hooks, allocator })
}

fn gpu() -> Option<Gpu> {
    gpu_with(|_| {})
}

impl Gpu {
    fn ctx(&self) {
        // Leaves device 0's primary context current on this thread for the
        // raw driver calls the tests make.
        let mut ctx = std::ptr::null_mut();
        let mut dev = 0;
        unsafe {
            assert_eq!((self.d.cuDeviceGet())(&mut dev, 0), CUDA_SUCCESS);
            assert_eq!((self.d.cuDevicePrimaryCtxRetain())(&mut ctx, dev), CUDA_SUCCESS);
            let mut cur = std::ptr::null_mut();
            (self.d.cuCtxGetCurrent())(&mut cur);
            if cur != ctx {
                assert_eq!((self.d.cuCtxPushCurrent())(ctx), CUDA_SUCCESS);
            }
        }
    }

    fn write(&self, ptr: usize, data: &[u8]) {
        self.ctx();
        assert_eq!(unsafe { (self.d.cuMemcpyHtoD())(ptr as u64, data.as_ptr().cast(), data.len()) }, CUDA_SUCCESS);
    }

    fn read(&self, ptr: usize, len: usize) -> Vec<u8> {
        self.ctx();
        let mut out = vec![0u8; len];
        assert_eq!(
            unsafe { (self.d.cuMemcpyDtoH())(out.as_mut_ptr().cast::<c_void>(), ptr as u64, len) },
            CUDA_SUCCESS
        );
        out
    }

    fn stream(&self) -> StreamHandle {
        self.ctx();
        let mut s: CUstream = std::ptr::null_mut();
        assert_eq!(unsafe { (self.d.cuStreamCreate())(&mut s, 1) }, CUDA_SUCCESS);
        StreamHandle(s as usize)
    }

    fn check(&self) {
        self.allocator.check_invariants().unwrap();
    }

    fn reserved(&self) -> i64 {
        self.allocator.device_stats(0).unwrap().reserved_bytes[0].current
    }
}

fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

#[test]
fn allocations_are_usable_and_cached() {
    let Some(g) = gpu() else { return };
    let s = StreamHandle(0);
    let sizes = [1, 511, 512, 4096, MB, MB + 1, 3 * MB, 25 * MB];
    let ptrs: Vec<usize> = sizes.iter().map(|&n| g.allocator.malloc(0, n, s).unwrap()).collect();
    for (i, (&p, &n)) in ptrs.iter().zip(&sizes).enumerate() {
        assert_eq!(p % 512, 0);
        g.write(p, &pattern(n, i as u8));
    }
    for (i, (&p, &n)) in ptrs.iter().zip(&sizes).enumerate() {
        assert_eq!(g.read(p, n), pattern(n, i as u8), "allocation {i} was overwritten");
    }
    g.check();
    let reserved = g.reserved();
    for p in &ptrs {
        g.allocator.free(*p).unwrap();
    }
    assert_eq!(g.reserved(), reserved, "freed memory stays cached");
    // Cached blocks are reused.
    let again = g.allocator.malloc(0, 25 * MB, s).unwrap();
    assert_eq!(again, ptrs[7]);
    g.allocator.free(again).unwrap();

    let (free_before, _) = g.backend.mem_get_info(0).unwrap();
    g.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    let (free_after, _) = g.backend.mem_get_info(0).unwrap();
    assert_eq!(g.reserved(), 0);
    assert!(free_after >= free_before + reserved as usize - 2 * MB, "empty_cache returned memory to the device");
    g.check();
}

#[test]
fn out_of_memory_reports_the_device_and_processes() {
    let Some(g) = gpu() else { return };
    let total = g.backend.device_properties(0).unwrap().total_memory;
    let err = g.allocator.malloc(0, total * 2, StreamHandle(0)).unwrap_err();
    let msg = &err.oom().expect("an out-of-memory error").message;
    assert!(msg.starts_with("CUDA out of memory. Tried to allocate"), "{msg}");
    assert!(msg.contains("GPU 0 has a total capacity of"), "{msg}");
    // With NVML, the per-process report lists this process (it holds a
    // context on the device).
    if unsafe { libloading::Library::new("libnvidia-ml.so.1") }.is_ok() {
        assert!(msg.contains("Including non-PyTorch memory, this process has "), "{msg}");
    }
    let v = g.allocator.device_stats(0).unwrap();
    assert_eq!(v.num_ooms, 1);
    g.check();
}

#[test]
fn filling_the_device_recovers_through_the_cache() {
    let Some(g) = gpu() else { return };
    let s = StreamHandle(0);
    let chunk = 512 * MB;
    let mut held = vec![];
    while let Ok(p) = g.allocator.malloc(0, chunk, s) {
        held.push(p);
    }
    assert!(held.len() >= 2);
    let n = held.len();
    // Free everything on stream 0; a different-size request must release
    // cached segments to succeed.
    for p in held.drain(..) {
        g.allocator.free(p).unwrap();
    }
    let big = g.allocator.malloc(0, chunk * (n - 1) + MB, s).unwrap();
    g.write(big + chunk * (n - 1), &pattern(MB, 7));
    assert_eq!(g.read(big + chunk * (n - 1), MB), pattern(MB, 7));
    let v = g.allocator.device_stats(0).unwrap();
    assert!(v.num_alloc_retries >= 1 || v.num_device_free >= 1);
    g.allocator.free(big).unwrap();
    g.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    g.check();
}

#[test]
fn expandable_segments_grow_in_place() {
    let Some(g) = gpu_with(|s| s.expandable_segments = true) else { return };
    let s = StreamHandle(0);
    let a = g.allocator.malloc(0, 30 * MB, s).unwrap();
    let b = g.allocator.malloc(0, 30 * MB, s).unwrap();
    assert_eq!(b, a + 30 * MB, "the segment grew contiguously");
    // A copy across the boundary of the two mappings.
    let data = pattern(4 * MB, 3);
    g.write(a + 28 * MB, &data);
    assert_eq!(g.read(a + 28 * MB, 4 * MB), data);
    let snap = g.allocator.snapshot(MempoolId::DEFAULT, false);
    assert_eq!(snap.segments.len(), 1);
    assert!(snap.segments[0].is_expandable);
    g.allocator.free(a).unwrap();
    g.allocator.free(b).unwrap();
    g.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    assert_eq!(g.reserved(), 0);
    g.check();
}

/// A host's driver table entry for `cuMemCreate`, as PyTorch's
/// `DriverAPI::cuMemCreate_`.
static HOST_MEM_CREATE: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static INJECTED_FAILURES: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn mem_create_out_of_memory(
    _handle: *mut CUmemGenericAllocationHandle,
    _size: usize,
    _prop: *const CUmemAllocationProp,
    _flags: u64,
) -> CUresult {
    INJECTED_FAILURES.fetch_add(1, Ordering::Relaxed);
    CUDA_ERROR_OUT_OF_MEMORY
}

#[test]
fn bound_driver_entries_are_called_through_the_host_table() {
    let Some(g) = gpu_with(|s| s.expandable_segments = true) else { return };
    let slot = HOST_MEM_CREATE.as_ptr().cast::<*const c_void>().cast_const();
    // SAFETY: the slot is a static.
    assert!(unsafe { g.d.bind("cuMemCreate", slot) });
    assert!(!unsafe { g.d.bind("cuNotAnEntry", slot) });
    // An empty slot falls back to the library's own entry point.
    let p = g.allocator.malloc(0, 4 * MB, StreamHandle(0)).unwrap();
    g.allocator.free(p).unwrap();
    g.allocator.empty_cache(MempoolId::DEFAULT).unwrap();

    HOST_MEM_CREATE.store(mem_create_out_of_memory as *mut c_void, Ordering::Relaxed);
    let err = g.allocator.malloc(0, 4 * MB, StreamHandle(0)).unwrap_err();
    assert!(err.oom().is_some(), "{err}");
    assert!(INJECTED_FAILURES.load(Ordering::Relaxed) >= 1);

    // The host may swap the function back at any time.
    HOST_MEM_CREATE.store(std::ptr::null_mut(), Ordering::Relaxed);
    let p = g.allocator.malloc(0, 4 * MB, StreamHandle(0)).unwrap();
    g.allocator.free(p).unwrap();
    // SAFETY: unbinding.
    unsafe { g.d.bind("cuMemCreate", std::ptr::null()) };
}

#[test]
fn record_stream_waits_for_the_other_stream() {
    let Some(g) = gpu() else { return };
    let s0 = StreamHandle(0);
    let s1 = g.stream();
    let p = g.allocator.malloc(0, 64 * MB, s0).unwrap();
    // Queue work on s1 using the block, then free it.
    g.ctx();
    for _ in 0..20 {
        assert_eq!(unsafe { (g.d.cuMemsetD8Async())(p as u64, 1, 64 * MB, s1.0 as CUstream) }, CUDA_SUCCESS);
    }
    g.allocator.record_stream(p, Stream { handle: s1, device: 0 }).unwrap();
    g.allocator.free(p).unwrap();
    // The block is reusable only once s1's work is done; after a sync the
    // next allocation on s0 gets it back.
    g.backend.stream_synchronize(0, s1).unwrap();
    let q = g.allocator.malloc(0, 64 * MB, s0).unwrap();
    assert_eq!(q, p);
    assert_eq!(g.allocator.device_stats(0).unwrap().active_bytes[0].current, 64 * MB as i64);
    g.allocator.free(q).unwrap();
    unsafe { (g.d.cuStreamDestroy())(s1.0 as CUstream) };
    g.check();
}

#[test]
fn graph_capture_allocates_in_relaxed_mode_into_a_private_pool() {
    let Some(g) = gpu() else { return };
    let s = g.stream();
    // As CUDAGraph::capture_begin: begin_allocate_to_pool creates the pool
    // and holds the graph's reference until reset.
    let pool = MempoolId(1, 0);
    let backend = g.backend.clone();
    g.allocator
        .begin_allocate_to_pool(
            0,
            pool,
            Arc::new(move |st| {
                backend.stream_capture_info(0, st).map(|i| i.status == CaptureStatus::Active).unwrap_or(false)
            }),
        )
        .unwrap();
    g.ctx();
    // Global capture mode: an unrelaxed cuMemAlloc would invalidate it.
    assert_eq!(unsafe { (g.d.cuStreamBeginCapture())(s.0 as CUstream, 0) }, CUDA_SUCCESS);
    let info = g.backend.stream_capture_info(0, s).unwrap();
    assert_eq!(info.status, CaptureStatus::Active);
    g.hooks.set_current_stream(0, s);
    g.allocator.mark_capture_begin(0, None).unwrap();
    let p = g.allocator.malloc(0, 4 * MB, s).unwrap();
    g.ctx();
    assert_eq!(unsafe { (g.d.cuMemsetD8Async())(p as u64, 9, 4 * MB, s.0 as CUstream) }, CUDA_SUCCESS);
    let mut graph: CUgraph = std::ptr::null_mut();
    assert_eq!(
        unsafe { (g.d.cuStreamEndCapture())(s.0 as CUstream, &mut graph) },
        CUDA_SUCCESS,
        "capture stayed valid"
    );
    g.allocator.mark_capture_end(0, None).unwrap();
    g.hooks.set_current_stream(0, StreamHandle(0));
    g.allocator.end_allocate_to_pool(0, pool).unwrap();
    let snap = g.allocator.snapshot(pool, false);
    assert_eq!(snap.segments.len(), 1);
    assert_eq!(snap.segments[0].owner_private_pool_id, pool);
    g.allocator.free(p).unwrap();
    g.allocator.release_pool(0, pool).unwrap();
    g.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    assert_eq!(g.reserved(), 0);
    unsafe {
        (g.d.cuGraphDestroy())(graph);
        (g.d.cuStreamDestroy())(s.0 as CUstream);
    }
    g.check();
}

// ---- IPC across processes ----
//
// The child process exports and the parent imports: importing a POSIX fd
// takes it from the exporting process with pidfd_getfd, which Yama's
// default ptrace scope only allows from an ancestor.

const CHILD_ENV: &str = "CCA_IPC_CHILD";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// The exporting side: shares an allocation, prints the handle, waits for
/// the parent, then checks what the parent wrote.
fn child_export(expandable: bool) {
    use std::io::{BufRead, Write};
    let g = gpu_with(|s| s.expandable_segments = expandable).expect("the parent had a GPU");
    let s = StreamHandle(0);
    let a = g.allocator.malloc(0, 3 * MB, s).unwrap();
    let b = g.allocator.malloc(0, 5 * MB, s).unwrap();
    g.write(b, &pattern(5 * MB, 42));
    let shared = g.allocator.share_ipc_handle(b).unwrap();
    assert_eq!(shared.handle[1], if expandable { b'e' } else { b'c' });
    println!("HANDLE {}:{}:{}", hex(&shared.handle), shared.offset, 5 * MB);
    std::io::stdout().flush().unwrap();
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line).unwrap();
    assert_eq!(g.read(b, 5 * MB), pattern(5 * MB, 43), "the parent wrote through its mapping");
    g.allocator.free(a).unwrap();
    g.allocator.free(b).unwrap();
    g.allocator.empty_cache(MempoolId::DEFAULT).unwrap();
    g.check();
}

fn ipc_roundtrip(test: &str, expandable: bool) {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};
    if std::env::var_os(CHILD_ENV).is_some() {
        child_export(expandable);
        return;
    }
    let Some(g) = gpu_with(|s| s.expandable_segments = expandable) else { return };
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    let handle = loop {
        line.clear();
        assert!(stdout.read_line(&mut line).unwrap() > 0, "the child exited without sharing a handle");
        // libtest may have printed "test <name> ... " on the same line.
        if let Some(i) = line.find("HANDLE ") {
            break line[i + "HANDLE ".len()..].trim().to_string();
        }
    };
    let mut parts = handle.split(':');
    let bytes = unhex(parts.next().unwrap());
    let offset: usize = parts.next().unwrap().parse().unwrap();
    let len: usize = parts.next().unwrap().parse().unwrap();
    {
        let mapping = g.allocator.ipc_dev_ptr(0, &bytes).unwrap();
        // A second open of the same handle shares the mapping.
        let again = g.allocator.ipc_dev_ptr(0, &bytes).unwrap();
        assert_eq!(again.ptr(), mapping.ptr());
        assert_eq!(g.read(mapping.ptr() + offset, len), pattern(len, 42));
        g.write(mapping.ptr() + offset, &pattern(len, 43));
    }
    writeln!(child.stdin.take().unwrap(), "done").unwrap();
    let mut rest = String::new();
    while stdout.read_line(&mut rest).unwrap() > 0 {}
    let status = child.wait().unwrap();
    assert!(status.success(), "the child failed:\n{rest}");
    g.check();
}

#[test]
fn ipc_cuda_malloc_segment() {
    ipc_roundtrip("ipc_cuda_malloc_segment", false);
}

#[test]
fn ipc_expandable_segment() {
    ipc_roundtrip("ipc_expandable_segment", true);
}
