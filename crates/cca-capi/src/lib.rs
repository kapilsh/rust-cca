//! C interface to rust-cca; see `include/cca.h` for the contract.
//!
//! Every entry point catches panics, so no unwinding crosses into C; errors
//! are reported as a status code plus a thread-local message.

#![allow(clippy::missing_safety_doc, non_camel_case_types)]

mod host;
pub mod types;

use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{c_char, c_int, c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cca_core::allocator::{CachingAllocator, IpcMapping};
use cca_core::backend::Backend;
use cca_core::capture::CaptureRegistration;
use cca_core::device::PrivatePoolState;
use cca_core::error::{AllocError, BackendError};
use cca_core::snapshot::SnapshotInfo;
use cca_core::stats::{DeviceStats, Stat, StatArray};
use cca_core::trace::{ThreadTraceState, TraceEntry};
use cca_core::types::{MempoolId, RecordContext, ShareableHandleType, Stream, StreamHandle};

use host::{context_ptr, Host, HostPoolAllocator, Owned, UserPtr};
use types::*;

// ---- errors ----

thread_local! {
    static LAST_ERROR: RefCell<(CString, i32)> = RefCell::new((CString::default(), 0));
}

fn set_error(message: &str, code: i32) {
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = (message, code));
}

fn status_of(e: &AllocError) -> cca_status {
    match e {
        AllocError::OutOfMemory(o) => {
            set_error(&o.message, 0);
            CCA_OUT_OF_MEMORY
        }
        AllocError::Backend(b) => {
            let code = match b {
                BackendError::OutOfMemory => 2,
                BackendError::Unsupported(_) => -1,
                BackendError::Other { code, .. } => *code,
            };
            let msg = match b {
                BackendError::OutOfMemory => "CUDA driver error: out of memory".to_string(),
                other => other.to_string(),
            };
            set_error(&msg, code);
            CCA_BACKEND_ERROR
        }
        AllocError::InvalidArgument(m) => {
            set_error(m, 0);
            CCA_INVALID_ARGUMENT
        }
        AllocError::Internal(m) => {
            set_error(&format!("rust-cca internal error: {m}"), 0);
            CCA_INTERNAL_ERROR
        }
        AllocError::UserAllocator(m) => {
            set_error(m, 0);
            CCA_CALLBACK_ERROR
        }
    }
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    let msg = p
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into());
    format!("rust-cca panicked: {msg}")
}

/// Runs `f`, turning errors and panics into a status.
fn call(f: impl FnOnce() -> cca_core::error::Result<()>) -> cca_status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => CCA_OK,
        Ok(Err(e)) => status_of(&e),
        Err(p) => {
            set_error(&panic_message(p), 0);
            CCA_INTERNAL_ERROR
        }
    }
}

/// Runs `f` where there is no status to return; panics become `default`.
fn guarded<T>(default: T, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(p) => {
            set_error(&panic_message(p), 0);
            eprintln!("{}", panic_message_ref());
            default
        }
    }
}

fn panic_message_ref() -> String {
    LAST_ERROR.with(|e| e.borrow().0.to_string_lossy().into_owned())
}

#[no_mangle]
pub extern "C" fn cca_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().0.as_ptr())
}

#[no_mangle]
pub extern "C" fn cca_last_error_code() -> i32 {
    LAST_ERROR.with(|e| e.borrow().1)
}

fn invalid(msg: &str) -> AllocError {
    AllocError::InvalidArgument(msg.to_string())
}

// ---- conversions ----

fn pool_id(p: cca_mempool_id) -> MempoolId {
    MempoolId(p.first, p.second)
}

fn c_pool_id(p: MempoolId) -> cca_mempool_id {
    cca_mempool_id { first: p.0, second: p.1 }
}

fn c_stat(s: &Stat) -> cca_stat {
    cca_stat { current: s.current, peak: s.peak, allocated: s.allocated, freed: s.freed }
}

fn c_stats3(a: &StatArray) -> [cca_stat; 3] {
    [c_stat(&a[0]), c_stat(&a[1]), c_stat(&a[2])]
}

/// Copies `items` into a `malloc`ed array the host releases with `free`.
fn malloc_array<T: Copy>(items: &[T]) -> *mut T {
    if items.is_empty() {
        return std::ptr::null_mut();
    }
    // SAFETY: the allocation is sized for `items`; T is Copy (no drop).
    unsafe {
        let p = libc::malloc(std::mem::size_of_val(items)).cast::<T>();
        assert!(!p.is_null(), "out of host memory");
        std::ptr::copy_nonoverlapping(items.as_ptr(), p, items.len());
        p
    }
}

fn c_device_stats(s: &DeviceStats) -> cca_device_stats {
    let mut pools: Vec<cca_pool_reserved> = s
        .reserved_bytes_by_private_pools
        .iter()
        .map(|(id, arr)| cca_pool_reserved { id: c_pool_id(*id), reserved_bytes: c_stats3(arr) })
        .collect();
    pools.sort_by_key(|p| (p.id.first, p.id.second));
    cca_device_stats {
        allocation: c_stats3(&s.allocation),
        segment: c_stats3(&s.segment),
        active: c_stats3(&s.active),
        inactive_split: c_stats3(&s.inactive_split),
        allocated_bytes: c_stats3(&s.allocated_bytes),
        reserved_bytes: c_stats3(&s.reserved_bytes),
        active_bytes: c_stats3(&s.active_bytes),
        inactive_split_bytes: c_stats3(&s.inactive_split_bytes),
        requested_bytes: c_stats3(&s.requested_bytes),
        num_alloc_retries: s.num_alloc_retries,
        num_ooms: s.num_ooms,
        oversize_allocations: c_stat(&s.oversize_allocations),
        oversize_segments: c_stat(&s.oversize_segments),
        num_sync_all_streams: s.num_sync_all_streams,
        num_device_alloc: s.num_device_alloc,
        num_device_free: s.num_device_free,
        num_oom_rejections: s.num_oom_rejections,
        max_split_size: s.max_split_size,
        num_pools: pools.len(),
        pools: malloc_array(&pools),
    }
}

/// A trace entry pointing into `e`.
fn c_trace_entry(e: &TraceEntry) -> cca_trace_entry {
    cca_trace_entry {
        action: e.action as c_int,
        device: e.device,
        addr: e.addr,
        size: e.size,
        stream: e.stream.0,
        mempool: c_pool_id(e.mempool),
        time_us: e.time_us,
        context: context_ptr(&e.context),
        compile_context: cca_str::of(&e.compile_context),
        user_metadata: cca_str::of(&e.user_metadata),
        internal_metadata: cca_str::of(&e.internal_metadata),
    }
}

unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 || p.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

// ---- the allocator ----

pub struct cca_allocator {
    inner: CachingAllocator,
    host: Host,
}

impl cca_allocator {
    unsafe fn get<'a>(a: *mut cca_allocator) -> &'a cca_allocator {
        assert!(!a.is_null(), "null allocator");
        &*a
    }
}

/// Creates an allocator over any backend (tests use the mock).
pub fn create_with_backend(host: &cca_host, backend: Arc<dyn Backend>) -> cca_core::error::Result<*mut cca_allocator> {
    let host = Host(*host);
    let (log, user) = (host.0.log, UserPtr(host.0.user));
    cca_core::log::set_sink(Some(Arc::new(move |level, message: &str| {
        let level = match level {
            cca_core::log::Level::Info => 0,
            cca_core::log::Level::Warning => 1,
            cca_core::log::Level::Error => 2,
        };
        // SAFETY: host callback; the user pointer outlives the process sink.
        unsafe { log(user.get(), level, cca_str::of(message)) }
    })));
    let inner = CachingAllocator::new(backend, Arc::new(host), Arc::new(host))?;
    Ok(Box::into_raw(Box::new(cca_allocator { inner, host })))
}

#[no_mangle]
pub unsafe extern "C" fn cca_bind_driver_entry(name: *const c_char, slot: *const *const c_void) -> bool {
    guarded(false, || {
        let (Ok(d), Ok(name)) = (cca_cuda::driver::driver(), std::ffi::CStr::from_ptr(name).to_str()) else {
            return false;
        };
        d.bind(name, slot)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_create(host: *const cca_host, out: *mut *mut cca_allocator) -> cca_status {
    call(|| {
        let host = host.as_ref().ok_or_else(|| invalid("null host"))?;
        let backend = cca_cuda::CudaBackend::new()
            .map_err(|m| AllocError::Backend(BackendError::Other { code: -1, message: m }))?;
        *out = create_with_backend(host, Arc::new(backend))?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_destroy(a: *mut cca_allocator) {
    if !a.is_null() {
        guarded((), || drop(Box::from_raw(a)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cca_init(a: *mut cca_allocator, device_count: c_int) -> cca_status {
    call(|| cca_allocator::get(a).inner.init(device_count.max(0) as usize))
}

#[no_mangle]
pub unsafe extern "C" fn cca_device_count(a: *mut cca_allocator) -> c_int {
    guarded(0, || cca_allocator::get(a).inner.device_count() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn cca_malloc(
    a: *mut cca_allocator,
    device: i8,
    size: usize,
    stream: usize,
    out: *mut *mut c_void,
) -> cca_status {
    call(|| {
        *out = cca_allocator::get(a).inner.malloc(device, size, StreamHandle(stream))? as *mut c_void;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_malloc_with_address(
    a: *mut cca_allocator,
    device: i8,
    size: usize,
    stream: usize,
    address: usize,
    out: *mut *mut c_void,
) -> cca_status {
    call(|| {
        *out = cca_allocator::get(a).inner.malloc_with_address(device, size, StreamHandle(stream), address)?
            as *mut c_void;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_free(a: *mut cca_allocator, ptr: *mut c_void) -> cca_status {
    call(|| {
        if ptr.is_null() {
            return Ok(());
        }
        cca_allocator::get(a).inner.free(ptr as usize)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_owns(a: *mut cca_allocator, ptr: *const c_void) -> bool {
    guarded(false, || cca_allocator::get(a).inner.owns(ptr as usize))
}

#[no_mangle]
pub unsafe extern "C" fn cca_mapped_by_self(a: *mut cca_allocator, ptr: *const c_void) -> bool {
    guarded(false, || cca_allocator::get(a).inner.mapped_by_self(ptr as usize))
}

#[no_mangle]
pub unsafe extern "C" fn cca_record_stream(
    a: *mut cca_allocator,
    ptr: *const c_void,
    stream: usize,
    stream_device: i8,
) -> cca_status {
    call(|| {
        cca_allocator::get(a)
            .inner
            .record_stream(ptr as usize, Stream { handle: StreamHandle(stream), device: stream_device })
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_base_allocation(
    a: *mut cca_allocator,
    ptr: *const c_void,
    base: *mut *mut c_void,
    size: *mut usize,
) -> cca_status {
    call(|| {
        let (b, s) = cca_allocator::get(a).inner.base_allocation(ptr as usize)?;
        *base = b as *mut c_void;
        *size = s;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_context_for_pointer(
    a: *mut cca_allocator,
    ptr: *const c_void,
    visit: unsafe extern "C" fn(*mut c_void, *mut c_void),
    user: *mut c_void,
) {
    guarded((), || {
        let ctx = cca_allocator::get(a).inner.context_for_pointer(ptr as usize);
        let p = context_ptr(&ctx);
        if !p.is_null() {
            visit(user, p);
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_allocation_stream_info(
    a: *mut cca_allocator,
    ptr: *const c_void,
    stream: *mut usize,
    device: *mut i8,
    capture_id: *mut u64,
    is_private_pool: *mut bool,
) -> bool {
    guarded(false, || match cca_allocator::get(a).inner.allocation_stream_info(ptr as usize) {
        Some(info) => {
            *stream = info.stream.0;
            *device = info.device;
            *capture_id = info.capture_id;
            *is_private_pool = info.is_private_pool;
            true
        }
        None => false,
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_annotate_memory(
    a: *mut cca_allocator,
    ptr: *const c_void,
    metadata: cca_str,
) -> cca_status {
    call(|| cca_allocator::get(a).inner.annotate_memory(ptr as usize, &metadata.to_string()))
}

// ---- limits and cache ----

#[no_mangle]
pub unsafe extern "C" fn cca_memory_fraction(a: *mut cca_allocator, device: i8, out: *mut f64) -> cca_status {
    call(|| {
        *out = cca_allocator::get(a).inner.memory_fraction(device)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_set_memory_fraction(a: *mut cca_allocator, fraction: f64, device: i8) -> cca_status {
    call(|| cca_allocator::get(a).inner.set_memory_fraction(fraction, device))
}

#[no_mangle]
pub unsafe extern "C" fn cca_expandable_segment_sizes(
    a: *mut cca_allocator,
    device: i8,
    out: *mut *mut cca_stream_segment_size,
    len: *mut usize,
) -> cca_status {
    call(|| {
        let sizes: Vec<cca_stream_segment_size> = cca_allocator::get(a)
            .inner
            .expandable_segment_sizes(device)?
            .iter()
            .map(|s| cca_stream_segment_size {
                stream: s.stream.0,
                is_small_pool: s.is_small_pool,
                total_size: s.total_size,
            })
            .collect();
        *len = sizes.len();
        *out = malloc_array(&sizes);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_cache_info(a: *mut cca_allocator, device: i8, largest: *mut usize) -> cca_status {
    call(|| {
        *largest = cca_allocator::get(a).inner.cache_info(device, *largest)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_empty_cache(a: *mut cca_allocator, pool: cca_mempool_id) -> cca_status {
    call(|| cca_allocator::get(a).inner.empty_cache(pool_id(pool)))
}

#[no_mangle]
pub unsafe extern "C" fn cca_enable_peer_access(a: *mut cca_allocator, device: i8, peer: i8) -> cca_status {
    call(|| cca_allocator::get(a).inner.enable_peer_access(device, peer))
}

#[no_mangle]
pub unsafe extern "C" fn cca_has_allocated_expandable_segments(
    a: *mut cca_allocator,
    device: i8,
    out: *mut bool,
) -> cca_status {
    call(|| {
        *out = cca_allocator::get(a).inner.has_allocated_expandable_segments(device)?;
        Ok(())
    })
}

// ---- statistics ----

#[no_mangle]
pub unsafe extern "C" fn cca_device_stats_get(
    a: *mut cca_allocator,
    device: i8,
    out: *mut cca_device_stats,
) -> cca_status {
    call(|| {
        *out = c_device_stats(&cca_allocator::get(a).inner.device_stats(device)?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_reset_accumulated_stats(a: *mut cca_allocator, device: i8) -> cca_status {
    call(|| cca_allocator::get(a).inner.reset_accumulated_stats(device))
}

#[no_mangle]
pub unsafe extern "C" fn cca_reset_peak_stats(a: *mut cca_allocator, device: i8) -> cca_status {
    call(|| cca_allocator::get(a).inner.reset_peak_stats(device))
}

// ---- history ----

#[no_mangle]
pub unsafe extern "C" fn cca_record_history(
    a: *mut cca_allocator,
    enabled: bool,
    recorder: Option<cca_context_recorder>,
    recorder_user: *mut c_void,
    max_entries: usize,
    when: c_int,
    clear_history: bool,
    skip_actions: *const cca_str,
    num_skip_actions: usize,
) -> cca_status {
    call(|| {
        let a = cca_allocator::get(a);
        let when = match when {
            0 => RecordContext::Never,
            1 => RecordContext::State,
            2 => RecordContext::Alloc,
            3 => RecordContext::All,
            _ => return Err(invalid("invalid RecordContext")),
        };
        let recorder = recorder.map(|f| host::recorder(a.host, f, recorder_user));
        let skip: Vec<String> = slice(skip_actions, num_skip_actions).iter().map(|s| s.to_string()).collect();
        a.inner.record_history(enabled, recorder, max_entries, when, clear_history, &skip)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_is_history_enabled(a: *mut cca_allocator, device: i8, out: *mut bool) -> cca_status {
    call(|| {
        *out = cca_allocator::get(a).inner.is_history_enabled(device)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_record_annotation(
    a: *mut cca_allocator,
    device: i8,
    metadata: *const cca_str_pair,
    len: usize,
) {
    guarded((), || {
        let md: Vec<(String, String)> =
            slice(metadata, len).iter().map(|p| (p.key.to_string(), p.value.to_string())).collect();
        cca_allocator::get(a).inner.record_annotation(device, &md);
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_push_compile_context(context: cca_str) {
    guarded((), || ThreadTraceState::push_compile_context(context.to_string()))
}

#[no_mangle]
pub extern "C" fn cca_pop_compile_context() {
    guarded((), ThreadTraceState::pop_compile_context)
}

#[no_mangle]
pub unsafe extern "C" fn cca_set_user_metadata(metadata: cca_str) {
    guarded((), || ThreadTraceState::set_user_metadata(&metadata.to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn cca_user_metadata(buf: *mut c_char, cap: usize) -> usize {
    guarded(0, || {
        let md = ThreadTraceState::user_metadata();
        if !buf.is_null() {
            std::ptr::copy_nonoverlapping(md.as_ptr(), buf.cast::<u8>(), md.len().min(cap));
        }
        md.len()
    })
}

// ---- snapshots ----

/// A snapshot and the C views of it. The views point into `info`, which is
/// never modified after construction.
pub struct cca_snapshot {
    info: SnapshotInfo,
    blocks: Vec<Vec<cca_block_info>>,
    segments: Vec<cca_segment_info>,
    traces: Vec<Vec<cca_trace_entry>>,
    annotation_items: Vec<Vec<cca_str_pair>>,
    annotations: Vec<cca_annotation>,
}

fn build_snapshot(info: SnapshotInfo) -> Box<cca_snapshot> {
    let mut s = Box::new(cca_snapshot {
        info,
        blocks: vec![],
        segments: vec![],
        traces: vec![],
        annotation_items: vec![],
        annotations: vec![],
    });
    let cs = &mut *s;
    cs.blocks = cs
        .info
        .segments
        .iter()
        .map(|seg| {
            seg.blocks
                .iter()
                .map(|b| cca_block_info {
                    size: b.size,
                    requested_size: b.requested_size,
                    allocated: b.allocated,
                    active: b.active,
                    context_when_allocated: context_ptr(&b.context_when_allocated),
                })
                .collect()
        })
        .collect();
    cs.segments = cs
        .info
        .segments
        .iter()
        .zip(&cs.blocks)
        .map(|(seg, blocks)| cca_segment_info {
            device: seg.device,
            registration_counter: seg.registration_counter,
            address: seg.address,
            total_size: seg.total_size,
            requested_size: seg.requested_size,
            allocated_size: seg.allocated_size,
            active_size: seg.active_size,
            stream: seg.stream.0,
            is_large: seg.is_large,
            is_expandable: seg.is_expandable,
            expandable_segment_base: seg.expandable_segment_base,
            expandable_reservation_size: seg.expandable_reservation_size,
            expandable_segment_size: seg.expandable_segment_size,
            expandable_segment_handle_type: seg.expandable_segment_handle_type as c_int,
            owner_private_pool_id: c_pool_id(seg.owner_private_pool_id),
            blocks: blocks.as_ptr(),
            num_blocks: blocks.len(),
            context_when_allocated: context_ptr(&seg.context_when_allocated),
        })
        .collect();
    cs.traces = cs.info.device_traces.iter().map(|t| t.iter().map(c_trace_entry).collect()).collect();
    cs.annotation_items = cs
        .info
        .external_annotations
        .iter()
        .map(|a| a.metadata.iter().map(|(k, v)| cca_str_pair { key: cca_str::of(k), value: cca_str::of(v) }).collect())
        .collect();
    cs.annotations = cs
        .info
        .external_annotations
        .iter()
        .zip(&cs.annotation_items)
        .map(|(a, items)| cca_annotation {
            device: a.device,
            time_us: a.time_us,
            metadata: items.as_ptr(),
            len: items.len(),
        })
        .collect();
    s
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_take(
    a: *mut cca_allocator,
    pool: cca_mempool_id,
    include_traces: bool,
) -> *mut cca_snapshot {
    guarded(std::ptr::null_mut(), || {
        Box::into_raw(build_snapshot(cca_allocator::get(a).inner.snapshot(pool_id(pool), include_traces)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_free(s: *mut cca_snapshot) {
    if !s.is_null() {
        guarded((), || drop(Box::from_raw(s)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_num_segments(s: *const cca_snapshot) -> usize {
    (&*s).segments.len()
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_segment(s: *const cca_snapshot, i: usize) -> *const cca_segment_info {
    (&*s).segments.get(i).map_or(std::ptr::null(), |x| x as *const _)
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_num_traces(s: *const cca_snapshot) -> usize {
    (&*s).traces.len()
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_trace_len(s: *const cca_snapshot, device: usize) -> usize {
    (&*s).traces.get(device).map_or(0, Vec::len)
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_trace_entry(
    s: *const cca_snapshot,
    device: usize,
    i: usize,
) -> *const cca_trace_entry {
    (&*s).traces.get(device).and_then(|t| t.get(i)).map_or(std::ptr::null(), |x| x as *const _)
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_num_annotations(s: *const cca_snapshot) -> usize {
    (&*s).annotations.len()
}

#[no_mangle]
pub unsafe extern "C" fn cca_snapshot_annotation(s: *const cca_snapshot, i: usize) -> *const cca_annotation {
    (&*s).annotations.get(i).map_or(std::ptr::null(), |x| x as *const _)
}

// ---- observers ----

#[no_mangle]
pub unsafe extern "C" fn cca_attach_oom_observer(
    a: *mut cca_allocator,
    observer: unsafe extern "C" fn(*mut c_void, i64, usize, usize, usize),
    user: *mut c_void,
    drop: Option<cca_drop_fn>,
) {
    guarded((), || {
        let owned = Owned::new(user, drop);
        cca_allocator::get(a).inner.attach_oom_observer(Arc::new(move |d, size, total, free| {
            observer(owned.user(), d, size, total, free);
        }));
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_attach_oom_rejection_observer(
    a: *mut cca_allocator,
    observer: unsafe extern "C" fn(*mut c_void, i64, usize, usize, usize),
    user: *mut c_void,
    drop: Option<cca_drop_fn>,
) {
    guarded((), || {
        let owned = Owned::new(user, drop);
        cca_allocator::get(a).inner.attach_oom_rejection_observer(Arc::new(move |d, size, allocated, total| {
            observer(owned.user(), d, size, allocated, total);
        }));
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_attach_trace_tracker(
    a: *mut cca_allocator,
    tracker: unsafe extern "C" fn(*mut c_void, *const cca_trace_entry),
    user: *mut c_void,
    drop: Option<cca_drop_fn>,
) {
    guarded((), || {
        let owned = Owned::new(user, drop);
        cca_allocator::get(a).inner.attach_trace_tracker(Arc::new(move |e: &TraceEntry| {
            let entry = c_trace_entry(e);
            tracker(owned.user(), &entry);
        }));
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_set_reclaim_hook(
    a: *mut cca_allocator,
    hook: Option<cca_reclaim_hook>,
    user: *mut c_void,
    drop: Option<cca_drop_fn>,
) {
    guarded((), || {
        let a = cca_allocator::get(a);
        let Some(hook) = hook else {
            if let Some(d) = drop {
                d(user);
            }
            a.inner.set_reclaim_hook(None);
            return;
        };
        let owned = Owned::new(user, drop);
        a.inner.set_reclaim_hook(Some(Arc::new(move |ctx: &cca_core::device::ReclaimContext<'_>, cands| {
            let stats = c_device_stats(ctx.stats);
            let c_ctx = cca_reclaim_context {
                device: ctx.device,
                stream: ctx.stream.0,
                requested_size: ctx.requested_size,
                alloc_size: ctx.alloc_size,
                total_reserved: ctx.total_reserved,
                has_allowed_memory_maximum: ctx.allowed_memory_maximum.is_some(),
                allowed_memory_maximum: ctx.allowed_memory_maximum.unwrap_or(0),
                stats: &stats,
                device_total_memory: ctx.device_total_memory,
                is_small_pool: ctx.is_small_pool,
                is_expandable_segments_active: ctx.is_expandable_segments_active,
            };
            let c_cands: Vec<cca_reclaim_candidate> = cands
                .iter()
                .map(|c| cca_reclaim_candidate {
                    id: c.id,
                    stream: c.stream.0,
                    size: c.size,
                    reclaimable_bytes: c.reclaimable_bytes,
                    age: c.age,
                    is_expandable: c.is_expandable,
                    is_small_pool: c.is_small_pool,
                    is_whole_segment: c.is_whole_segment,
                })
                .collect();
            let mut ids = vec![0usize; c_cands.len()];
            let mut n = 0usize;
            // SAFETY: host callback; `ids` has room for every candidate.
            unsafe { hook(owned.user(), &c_ctx, c_cands.as_ptr(), c_cands.len(), ids.as_mut_ptr(), &mut n) };
            // SAFETY: allocated by c_device_stats.
            unsafe { libc::free(stats.pools.cast()) };
            ids.truncate(n.min(c_cands.len()));
            ids
        })));
    })
}

// ---- private pools and capture ----

#[no_mangle]
pub unsafe extern "C" fn cca_create_or_incref_pool(
    a: *mut cca_allocator,
    device: i8,
    pool: cca_mempool_id,
    allocator: *const cca_pool_allocator,
) -> cca_status {
    call(|| {
        let user_alloc = allocator
            .as_ref()
            .map(|al| Arc::new(HostPoolAllocator::new(al)) as Arc<dyn cca_core::hooks::PoolAllocator>);
        cca_allocator::get(a).inner.create_or_incref_pool(device, pool_id(pool), user_alloc)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_release_pool(a: *mut cca_allocator, device: i8, pool: cca_mempool_id) -> cca_status {
    call(|| cca_allocator::get(a).inner.release_pool(device, pool_id(pool)))
}

#[no_mangle]
pub unsafe extern "C" fn cca_pool_use_count(
    a: *mut cca_allocator,
    device: i8,
    pool: cca_mempool_id,
    out: *mut c_int,
) -> cca_status {
    call(|| {
        *out = cca_allocator::get(a).inner.pool_use_count(device, pool_id(pool))?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_set_use_on_oom(
    a: *mut cca_allocator,
    device: i8,
    pool: cca_mempool_id,
    use_on_oom: bool,
) -> cca_status {
    call(|| cca_allocator::get(a).inner.set_use_on_oom(device, pool_id(pool), use_on_oom))
}

#[no_mangle]
pub unsafe extern "C" fn cca_set_no_split(a: *mut cca_allocator, device: i8, pool: cca_mempool_id) -> cca_status {
    call(|| cca_allocator::get(a).inner.set_no_split(device, pool_id(pool)))
}

#[no_mangle]
pub unsafe extern "C" fn cca_begin_allocate_to_pool(
    a: *mut cca_allocator,
    device: i8,
    pool: cca_mempool_id,
    filter: cca_stream_filter,
    user: *mut c_void,
    drop: Option<cca_drop_fn>,
    no_grow: bool,
) -> cca_status {
    call(|| {
        let f = host::stream_filter(filter, user, drop);
        let a = cca_allocator::get(a);
        if no_grow {
            a.inner.begin_allocate_to_pool_no_grow(device, pool_id(pool), f)
        } else {
            a.inner.begin_allocate_to_pool(device, pool_id(pool), f)
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_end_allocate_to_pool(
    a: *mut cca_allocator,
    device: i8,
    pool: cca_mempool_id,
) -> cca_status {
    call(|| cca_allocator::get(a).inner.end_allocate_to_pool(device, pool_id(pool)))
}

#[no_mangle]
pub unsafe extern "C" fn cca_mark_capture_begin(
    a: *mut cca_allocator,
    device: i8,
    registration: *const cca_capture_registration,
) -> cca_status {
    call(|| {
        let reg = registration.as_ref().map(|r| CaptureRegistration {
            capture_id: r.capture_id,
            parent_capture_id: r.has_parent.then_some(r.parent_capture_id),
            primary_stream: StreamHandle(r.primary_stream),
            parent_dependency_stream: StreamHandle(r.parent_dependency_stream),
        });
        cca_allocator::get(a).inner.mark_capture_begin(device, reg.as_ref())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_mark_capture_end(
    a: *mut cca_allocator,
    device: i8,
    has_capture_id: bool,
    capture_id: u64,
    invalid_free_count: *mut usize,
) -> cca_status {
    call(|| {
        let n = cca_allocator::get(a).inner.mark_capture_end(device, has_capture_id.then_some(capture_id))?;
        if !invalid_free_count.is_null() {
            *invalid_free_count = n;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_is_capture_context(a: *mut cca_allocator, device: i8, out: *mut bool) -> cca_status {
    call(|| {
        *out = cca_allocator::get(a).inner.is_capture_context(device)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_check_pool_live_allocations(
    a: *mut cca_allocator,
    device: i8,
    pool: cca_mempool_id,
    expected: *const usize,
    num_expected: usize,
    include_in_flight: bool,
    out: *mut bool,
) -> cca_status {
    call(|| {
        let set: HashSet<usize> = slice(expected, num_expected).iter().copied().collect();
        *out =
            cca_allocator::get(a).inner.check_pool_live_allocations(device, pool_id(pool), &set, include_in_flight)?;
        Ok(())
    })
}

pub struct cca_pool_state(PrivatePoolState);

#[no_mangle]
pub unsafe extern "C" fn cca_checkpoint_state(
    a: *mut cca_allocator,
    device: i8,
    pool: cca_mempool_id,
    out: *mut *mut cca_pool_state,
) -> cca_status {
    call(|| {
        let state = cca_allocator::get(a).inner.checkpoint_state(device, pool_id(pool))?;
        *out = Box::into_raw(Box::new(cca_pool_state(state)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_pool_state_free(s: *mut cca_pool_state) {
    if !s.is_null() {
        guarded((), || drop(Box::from_raw(s)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cca_set_checkpoint_state(
    a: *mut cca_allocator,
    device: i8,
    state: *const cca_pool_state,
    freed: *mut *mut *mut c_void,
    num_freed: *mut usize,
    allocated: *mut *mut *mut c_void,
    num_allocated: *mut usize,
) -> cca_status {
    call(|| {
        let state = state.as_ref().ok_or_else(|| invalid("Expected PrivatePoolState"))?;
        let delta = cca_allocator::get(a).inner.set_checkpoint_state(device, &state.0)?;
        let f: Vec<*mut c_void> = delta.ptrs_freed.iter().map(|&p| p as *mut c_void).collect();
        let al: Vec<*mut c_void> = delta.ptrs_allocated.iter().map(|&p| p as *mut c_void).collect();
        *num_freed = f.len();
        *freed = malloc_array(&f);
        *num_allocated = al.len();
        *allocated = malloc_array(&al);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_restore_expandable_segment(
    a: *mut cca_allocator,
    device: i8,
    stream: usize,
    pool: cca_mempool_id,
    is_small: bool,
    address: usize,
    reserve_size: usize,
    segment_size: usize,
    handle_type: c_int,
    mapped_ranges: *const usize,
    num_ranges: usize,
) -> cca_status {
    call(|| {
        let handle_type = match handle_type {
            0 => ShareableHandleType::Unspecified,
            1 => ShareableHandleType::PosixFd,
            2 => ShareableHandleType::Fabric,
            t => return Err(invalid(&format!("Unsupported expandable_segments IPC handle type {t}"))),
        };
        let ranges: Vec<(usize, usize)> =
            slice(mapped_ranges, num_ranges * 2).chunks(2).map(|c| (c[0], c[1])).collect();
        cca_allocator::get(a).inner.restore_expandable_segment(
            device,
            StreamHandle(stream),
            pool_id(pool),
            is_small,
            address,
            reserve_size,
            segment_size,
            handle_type,
            &ranges,
        )
    })
}

// ---- IPC ----

#[no_mangle]
pub unsafe extern "C" fn cca_share_ipc_handle(
    a: *mut cca_allocator,
    ptr: *const c_void,
    offset: *mut isize,
    handle: *mut *mut u8,
    handle_len: *mut usize,
) -> cca_status {
    call(|| {
        let h = cca_allocator::get(a).inner.share_ipc_handle(ptr as usize)?;
        *offset = h.offset as isize;
        *handle_len = h.handle.len();
        *handle = malloc_array(&h.handle);
        Ok(())
    })
}

/// Keeps the mapping alive until `cca_ipc_close`.
pub struct cca_ipc_mapping(#[allow(dead_code)] Arc<IpcMapping>);

#[no_mangle]
pub unsafe extern "C" fn cca_ipc_open(
    a: *mut cca_allocator,
    device: i8,
    handle: *const u8,
    len: usize,
    mapping: *mut *mut cca_ipc_mapping,
    ptr: *mut *mut c_void,
) -> cca_status {
    call(|| {
        let m = cca_allocator::get(a).inner.ipc_dev_ptr(device, slice(handle, len))?;
        *ptr = m.ptr() as *mut c_void;
        *mapping = Box::into_raw(Box::new(cca_ipc_mapping(m)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cca_ipc_close(mapping: *mut cca_ipc_mapping) {
    if !mapping.is_null() {
        guarded((), || drop(Box::from_raw(mapping)));
    }
}

#[no_mangle]
pub extern "C" fn cca_expandable_segments_reserved_bytes() -> usize {
    cca_core::expandable::expandable_segments_reserved_bytes()
}

#[no_mangle]
pub extern "C" fn cca_expandable_segments_count() -> usize {
    cca_core::expandable::expandable_segments_count()
}
