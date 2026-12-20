//! The host's callbacks, adapted to cca-core's traits.

use std::ffi::{c_char, c_void, CStr};
use std::sync::Arc;

use cca_core::config::ConfigSource;
use cca_core::hooks::{Hooks, PoolAllocator, StreamFilter};
use cca_core::types::{Context, ContextRecorder, DeviceIndex, StreamHandle};

use crate::types::*;

/// The host table. Its `user` pointer is shared by every callback.
#[derive(Clone, Copy)]
pub struct Host(pub cca_host);

// SAFETY: the host promises its callbacks may be called from any thread.
unsafe impl Send for Host {}
unsafe impl Sync for Host {}

impl Hooks for Host {
    fn current_stream(&self, device: DeviceIndex) -> StreamHandle {
        // SAFETY: host callback.
        StreamHandle(unsafe { (self.0.current_stream)(self.0.user, device) })
    }

    fn free_memory_callbacks(&self) -> bool {
        // SAFETY: host callback.
        unsafe { (self.0.free_memory_callbacks)(self.0.user) }
    }

    fn report_memory_usage(
        &self,
        ptr: usize,
        delta: i64,
        total_allocated: usize,
        total_reserved: usize,
        device: DeviceIndex,
    ) {
        // SAFETY: host callback.
        unsafe { (self.0.report_memory_usage)(self.0.user, ptr, delta, total_allocated, total_reserved, device) }
    }

    fn report_out_of_memory(
        &self,
        alloc_size: usize,
        total_allocated: usize,
        total_reserved: usize,
        device: DeviceIndex,
    ) {
        // SAFETY: host callback.
        unsafe {
            (self.0.report_out_of_memory)(self.0.user, alloc_size as i64, total_allocated, total_reserved, device)
        }
    }
}

impl ConfigSource for Host {
    fn max_split_size(&self) -> usize {
        // SAFETY: host callbacks, here and below.
        unsafe { (self.0.max_split_size)(self.0.user) }
    }
    fn max_non_split_rounding_size(&self) -> usize {
        unsafe { (self.0.max_non_split_rounding_size)(self.0.user) }
    }
    fn roundup_power2_divisions(&self, size: usize) -> usize {
        unsafe { (self.0.roundup_power2_divisions)(self.0.user, size) }
    }
    fn garbage_collection_threshold(&self) -> f64 {
        unsafe { (self.0.garbage_collection_threshold)(self.0.user) }
    }
    fn large_segment_size(&self) -> usize {
        unsafe { (self.0.large_segment_size)(self.0.user) }
    }
    fn expandable_segments(&self) -> bool {
        unsafe { (self.0.expandable_segments)(self.0.user) }
    }
    fn release_lock_on_cudamalloc(&self) -> bool {
        unsafe { (self.0.release_lock_on_cudamalloc)(self.0.user) }
    }
    fn graph_capture_record_stream_reuse(&self) -> bool {
        unsafe { (self.0.graph_capture_record_stream_reuse)(self.0.user) }
    }
    fn throw_on_cudamalloc_oom(&self) -> bool {
        unsafe { (self.0.throw_on_cudamalloc_oom)(self.0.user) }
    }
    fn per_process_memory_fraction(&self) -> f64 {
        unsafe { (self.0.per_process_memory_fraction)(self.0.user) }
    }
    fn expandable_segment_reserve(
        &self,
        stream: Option<StreamHandle>,
        total_memory: usize,
        full_reserve: usize,
    ) -> usize {
        unsafe {
            (self.0.expandable_segment_reserve)(
                self.0.user,
                stream.is_some(),
                stream.map_or(0, |s| s.0),
                total_memory,
                full_reserve,
            )
        }
    }
    fn expandable_segment_reserve_class(&self, stream: StreamHandle) -> String {
        let mut buf = vec![0u8; 64];
        loop {
            // SAFETY: `buf` has room for `buf.len()` bytes.
            let n = unsafe {
                (self.0.expandable_segment_reserve_class)(
                    self.0.user,
                    stream.0,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                )
            };
            if n <= buf.len() {
                buf.truncate(n);
                return String::from_utf8_lossy(&buf).into_owned();
            }
            buf.resize(n, 0);
        }
    }
}

/// A context owned by the host, given back once the last reference drops.
pub struct HostContext {
    pub ptr: *mut c_void,
    host: Host,
}

// SAFETY: host contexts are reference-counted objects safe to share.
unsafe impl Send for HostContext {}
unsafe impl Sync for HostContext {}

impl Drop for HostContext {
    fn drop(&mut self) {
        // SAFETY: host callback; each context is given back exactly once.
        unsafe { (self.host.0.release_context)(self.host.0.user, self.ptr) }
    }
}

/// The host pointer of a context made by [`recorder`]; null otherwise.
pub fn context_ptr(c: &Option<Context>) -> *mut c_void {
    c.as_ref().and_then(|c| (**c).downcast_ref::<HostContext>()).map_or(std::ptr::null_mut(), |h| h.ptr)
}

/// Raw pointers in a closure, declared thread-safe by the host contract.
#[derive(Clone, Copy)]
pub struct UserPtr(pub *mut c_void);
// SAFETY: the host promises the callbacks taking it may be called from any
// thread.
unsafe impl Send for UserPtr {}
unsafe impl Sync for UserPtr {}

impl UserPtr {
    /// Closures call this rather than reading the field, so that they
    /// capture the (Send) wrapper.
    pub fn get(&self) -> *mut c_void {
        self.0
    }
}

pub fn recorder(host: Host, f: cca_context_recorder, user: *mut c_void) -> ContextRecorder {
    let user = UserPtr(user);
    Arc::new(move || {
        let user = user;
        // SAFETY: host callback.
        let ptr = unsafe { f(user.0) };
        (!ptr.is_null()).then(|| Arc::new(HostContext { ptr, host }) as Context)
    })
}

/// A user pointer released through its drop callback.
pub struct Owned {
    user: *mut c_void,
    drop: Option<cca_drop_fn>,
}

// SAFETY: see `UserPtr`.
unsafe impl Send for Owned {}
unsafe impl Sync for Owned {}

impl Owned {
    pub fn new(user: *mut c_void, drop: Option<cca_drop_fn>) -> Self {
        Owned { user, drop }
    }

    /// The user pointer. Closures call this rather than reading the field,
    /// so they capture (and keep alive) the whole `Owned`.
    pub fn user(&self) -> *mut c_void {
        self.user
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        if let Some(d) = self.drop {
            // SAFETY: host callback, called once.
            unsafe { d(self.user) }
        }
    }
}

pub fn stream_filter(f: cca_stream_filter, user: *mut c_void, drop: Option<cca_drop_fn>) -> StreamFilter {
    let owned = Owned::new(user, drop);
    // SAFETY: host callback.
    Arc::new(move |s: StreamHandle| unsafe { f(owned.user(), s.0) })
}

/// A MemPool's user allocator.
pub struct HostPoolAllocator {
    alloc: unsafe extern "C" fn(*mut c_void, usize, i8, usize) -> *mut c_void,
    free: unsafe extern "C" fn(*mut c_void, *mut c_void, i8, usize) -> *const c_char,
    owned: Owned,
}

impl HostPoolAllocator {
    pub fn new(a: &cca_pool_allocator) -> Self {
        HostPoolAllocator { alloc: a.alloc, free: a.free, owned: Owned::new(a.user, a.drop) }
    }
}

impl PoolAllocator for HostPoolAllocator {
    fn alloc(&self, size: usize, device: DeviceIndex, stream: StreamHandle) -> usize {
        // SAFETY: host callback.
        unsafe { (self.alloc)(self.owned.user(), size, device, stream.0) as usize }
    }
    fn free(&self, ptr: usize, device: DeviceIndex, stream: StreamHandle) -> Result<(), String> {
        // SAFETY: host callback; a non-null result is a C string the host
        // keeps alive until its next callback on this thread.
        unsafe {
            let err = (self.free)(self.owned.user(), ptr as *mut c_void, device, stream.0);
            match err.is_null() {
                true => Ok(()),
                false => Err(CStr::from_ptr(err).to_string_lossy().into_owned()),
            }
        }
    }
}
