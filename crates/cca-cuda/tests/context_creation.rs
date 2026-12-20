//! A process that initializes the allocator must not create a CUDA context
//! on a GPU until it uses that GPU: contexts take memory, and init covers
//! every device. Alone in its test binary since contexts outlive allocators.

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;

use cca_core::allocator::CachingAllocator;
use cca_core::backend::Backend;
use cca_core::config::{AllocatorConfig, AllocatorSettings};
use cca_core::testing::MockHooks;
use cca_core::types::{DeviceIndex, MempoolId, StreamHandle};
use cca_cuda::driver::{driver, CUresult};
use cca_cuda::CudaBackend;

static RETAIN: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static RETAIN_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Stands in for `cuDevicePrimaryCtxRetain`; fails with CUDA_ERROR_UNKNOWN.
unsafe extern "C" fn counted_retain(_ctx: *mut *mut c_void, _dev: c_int) -> CUresult {
    RETAIN_CALLS.fetch_add(1, Ordering::Relaxed);
    999
}

#[test]
fn contexts_are_created_on_first_allocation() {
    let backend = match CudaBackend::new() {
        Ok(b) if b.device_count().unwrap() > 0 => Arc::new(b),
        _ => {
            eprintln!("skipped: no CUDA device");
            return;
        }
    };
    RETAIN.store(counted_retain as *mut c_void, Ordering::Relaxed);
    // SAFETY: the slot is a static.
    assert!(unsafe {
        driver().unwrap().bind("cuDevicePrimaryCtxRetain", RETAIN.as_ptr().cast::<*const c_void>().cast_const())
    });

    let n = backend.device_count().unwrap();
    let config = Arc::new(AllocatorConfig::new(AllocatorSettings::default()));
    let a = CachingAllocator::new(backend, MockHooks::new(), config).unwrap();
    a.init(n).unwrap();
    for d in 0..n as DeviceIndex {
        a.set_memory_fraction(0.5, d).unwrap();
        assert_eq!(a.device_stats(d).unwrap().num_device_alloc, 0);
    }
    a.empty_cache(MempoolId::DEFAULT).unwrap();
    assert!(a.snapshot(MempoolId::DEFAULT, true).segments.is_empty());
    assert_eq!(RETAIN_CALLS.load(Ordering::Relaxed), 0);

    a.malloc(0, 512, StreamHandle(0)).unwrap_err();
    assert!(RETAIN_CALLS.load(Ordering::Relaxed) > 0);
}
