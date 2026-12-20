//! The C interface over the mock backend: errors, statistics, snapshots
//! with host contexts, observers, pools and checkpoints.

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cca_capi::types::*;
use cca_capi::*;
use cca_core::config::{AllocatorConfig, AllocatorSettings, ConfigSource};
use cca_core::testing::MockBackend;

const MB: usize = 1 << 20;
const DEFAULT: cca_mempool_id = cca_mempool_id { first: 0, second: 0 };

/// State behind the host callbacks.
#[derive(Default)]
struct TestHost {
    config: AllocatorConfig,
    current_stream: AtomicUsize,
    /// Contexts made and not yet given back.
    live_contexts: AtomicI64,
    next_context: AtomicUsize,
    usage_reports: AtomicUsize,
}

fn th<'a>(user: *mut c_void) -> &'a TestHost {
    unsafe { &*(user as *const TestHost) }
}

unsafe extern "C" fn current_stream(user: *mut c_void, _d: i8) -> usize {
    th(user).current_stream.load(Ordering::Relaxed)
}
unsafe extern "C" fn free_memory_callbacks(_user: *mut c_void) -> bool {
    false
}
unsafe extern "C" fn report_memory_usage(user: *mut c_void, _p: usize, _d: i64, _a: usize, _r: usize, _dev: i8) {
    th(user).usage_reports.fetch_add(1, Ordering::Relaxed);
}
unsafe extern "C" fn report_out_of_memory(_user: *mut c_void, _s: i64, _a: usize, _r: usize, _d: i8) {}
unsafe extern "C" fn release_context(user: *mut c_void, ctx: *mut c_void) {
    drop(Box::from_raw(ctx as *mut usize));
    th(user).live_contexts.fetch_sub(1, Ordering::Relaxed);
}
unsafe extern "C" fn max_split_size(user: *mut c_void) -> usize {
    th(user).config.max_split_size()
}
unsafe extern "C" fn max_non_split_rounding_size(user: *mut c_void) -> usize {
    th(user).config.max_non_split_rounding_size()
}
unsafe extern "C" fn roundup_power2_divisions(user: *mut c_void, size: usize) -> usize {
    th(user).config.roundup_power2_divisions(size)
}
unsafe extern "C" fn garbage_collection_threshold(user: *mut c_void) -> f64 {
    th(user).config.garbage_collection_threshold()
}
unsafe extern "C" fn large_segment_size(user: *mut c_void) -> usize {
    th(user).config.large_segment_size()
}
unsafe extern "C" fn expandable_segments(user: *mut c_void) -> bool {
    th(user).config.expandable_segments()
}
unsafe extern "C" fn release_lock_on_cudamalloc(user: *mut c_void) -> bool {
    th(user).config.release_lock_on_cudamalloc()
}
unsafe extern "C" fn graph_capture_record_stream_reuse(user: *mut c_void) -> bool {
    th(user).config.graph_capture_record_stream_reuse()
}
unsafe extern "C" fn throw_on_cudamalloc_oom(user: *mut c_void) -> bool {
    th(user).config.throw_on_cudamalloc_oom()
}
unsafe extern "C" fn per_process_memory_fraction(user: *mut c_void) -> f64 {
    th(user).config.per_process_memory_fraction()
}
unsafe extern "C" fn expandable_segment_reserve(_u: *mut c_void, _h: bool, _s: usize, _t: usize, full: usize) -> usize {
    full
}
unsafe extern "C" fn reserve_class(_u: *mut c_void, _s: usize, buf: *mut c_char, cap: usize) -> usize {
    let name = b"serving";
    std::ptr::copy_nonoverlapping(name.as_ptr(), buf.cast::<u8>(), name.len().min(cap));
    name.len()
}
/// The library's log is process-wide, so it is collected without `user`.
static LOGS: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

unsafe extern "C" fn log_message(_user: *mut c_void, level: i32, message: cca_str) {
    LOGS.lock().unwrap().push((level, message.to_string()));
}

unsafe extern "C" fn record_context(user: *mut c_void) -> *mut c_void {
    let t = th(user);
    t.live_contexts.fetch_add(1, Ordering::Relaxed);
    Box::into_raw(Box::new(t.next_context.fetch_add(1, Ordering::Relaxed))) as *mut c_void
}

struct Fixture {
    host: Box<TestHost>,
    backend: Arc<MockBackend>,
    a: *mut cca_allocator,
}

impl Fixture {
    fn new(capacity: usize, settings: AllocatorSettings) -> Fixture {
        let host = Box::new(TestHost { config: AllocatorConfig::new(settings), ..Default::default() });
        let table = cca_host {
            user: &*host as *const TestHost as *mut c_void,
            current_stream,
            free_memory_callbacks,
            report_memory_usage,
            report_out_of_memory,
            release_context,
            max_split_size,
            max_non_split_rounding_size,
            roundup_power2_divisions,
            garbage_collection_threshold,
            large_segment_size,
            expandable_segments,
            release_lock_on_cudamalloc,
            graph_capture_record_stream_reuse,
            throw_on_cudamalloc_oom,
            per_process_memory_fraction,
            expandable_segment_reserve,
            expandable_segment_reserve_class: reserve_class,
            log: log_message,
        };
        let backend = MockBackend::new(1, capacity);
        let a = create_with_backend(&table, backend.clone()).unwrap();
        assert_eq!(unsafe { cca_init(a, 1) }, CCA_OK);
        Fixture { host, backend, a }
    }

    fn malloc(&self, size: usize) -> *mut c_void {
        let mut p = std::ptr::null_mut();
        assert_eq!(unsafe { cca_malloc(self.a, 0, size, 0, &mut p) }, CCA_OK, "{}", last_error());
        p
    }

    fn free(&self, p: *mut c_void) {
        assert_eq!(unsafe { cca_free(self.a, p) }, CCA_OK, "{}", last_error());
    }

    fn stats(&self) -> cca_device_stats {
        let mut s = std::mem::MaybeUninit::<cca_device_stats>::uninit();
        assert_eq!(unsafe { cca_device_stats_get(self.a, 0, s.as_mut_ptr()) }, CCA_OK);
        unsafe { s.assume_init() }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe { cca_destroy(self.a) };
        if std::thread::panicking() {
            return;
        }
        assert_eq!(self.host.live_contexts.load(Ordering::Relaxed), 0, "every context was given back");
    }
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(cca_last_error()) }.to_string_lossy().into_owned()
}

fn fixture() -> Fixture {
    Fixture::new(1 << 30, AllocatorSettings::default())
}

#[test]
fn allocations_and_stats() {
    let f = fixture();
    let p = f.malloc(1000);
    let q = f.malloc(30 * MB);
    let s = f.stats();
    assert_eq!(s.allocation[0].current, 2);
    assert_eq!((s.allocated_bytes[1].current, s.allocated_bytes[2].current), (1024, 30 * MB as i64));
    assert_eq!(s.reserved_bytes[0].current, 32 * MB as i64);
    assert_eq!(s.num_pools, 0);
    assert!(unsafe { cca_owns(f.a, p) } && unsafe { cca_mapped_by_self(f.a, p) });
    let (mut base, mut size) = (std::ptr::null_mut(), 0);
    assert_eq!(unsafe { cca_base_allocation(f.a, p, &mut base, &mut size) }, CCA_OK);
    assert_eq!((base, size), (p, 2 * MB));
    f.free(p);
    f.free(q);
    assert!(!unsafe { cca_owns(f.a, p) });
    assert_eq!(unsafe { cca_empty_cache(f.a, DEFAULT) }, CCA_OK);
    assert_eq!(f.stats().reserved_bytes[0].current, 0);
    assert!(f.host.usage_reports.load(Ordering::Relaxed) >= 4);
    // A zero-size request and a null free.
    let mut z = std::ptr::dangling_mut::<c_void>();
    assert_eq!(unsafe { cca_malloc(f.a, 0, 0, 0, &mut z) }, CCA_OK);
    assert!(z.is_null());
    assert_eq!(unsafe { cca_free(f.a, std::ptr::null_mut()) }, CCA_OK);
}

#[test]
fn errors_carry_status_and_message() {
    let f = Fixture::new(64 * MB, AllocatorSettings::default());
    let mut p = std::ptr::null_mut();
    assert_eq!(unsafe { cca_malloc(f.a, 0, 100 * MB, 0, &mut p) }, CCA_OUT_OF_MEMORY);
    assert!(last_error().starts_with("CUDA out of memory. Tried to allocate 100.00 MiB."), "{}", last_error());
    // Each failed device allocation is logged at info level (attempt and retry).
    let marker = "memory allocation failed with OOM on device 0 while trying to allocate 104857600 bytes";
    let logs = LOGS.lock().unwrap();
    assert!(logs.iter().filter(|(level, m)| *level == 0 && m.starts_with(marker)).count() >= 2, "{logs:?}");
    drop(logs);
    assert_eq!(unsafe { cca_free(f.a, 0x1234 as *mut c_void) }, CCA_INVALID_ARGUMENT);
    assert_eq!(last_error(), "invalid device pointer: 0x1234");
    assert_eq!(unsafe { cca_malloc(f.a, 3, 512, 0, &mut p) }, CCA_INVALID_ARGUMENT);
    f.backend.set_hard_error(Some("CUDA driver error: an illegal memory access was encountered"));
    assert_eq!(unsafe { cca_malloc(f.a, 0, 512, 0, &mut p) }, CCA_BACKEND_ERROR);
    assert_eq!(last_error(), "CUDA driver error: an illegal memory access was encountered");
    f.backend.set_hard_error(None);
}

#[test]
fn snapshots_expose_host_contexts() {
    let f = fixture();
    let user = &*f.host as *const TestHost as *mut c_void;
    assert_eq!(
        unsafe { cca_record_history(f.a, true, Some(record_context), user, 100, 3, false, std::ptr::null(), 0) },
        CCA_OK
    );
    unsafe { cca_push_compile_context(cca_str::of("graph_7")) };
    unsafe { cca_set_user_metadata(cca_str::of("step=1")) };
    let p = f.malloc(1000);
    let q = f.malloc(3 * MB);
    f.free(q);
    cca_pop_compile_context();
    let mut buf = [0 as c_char; 16];
    assert_eq!(unsafe { cca_user_metadata(buf.as_mut_ptr(), buf.len()) }, 6);

    let s = unsafe { cca_snapshot_take(f.a, DEFAULT, true) };
    let n = unsafe { cca_snapshot_num_segments(s) };
    assert_eq!(n, 2);
    let small = unsafe { &*cca_snapshot_segment(s, 0) };
    let small = if small.is_large { unsafe { &*cca_snapshot_segment(s, 1) } } else { small };
    let blocks = unsafe { std::slice::from_raw_parts(small.blocks, small.num_blocks) };
    assert_eq!(blocks[0].size, 1024);
    assert!(blocks[0].allocated);
    assert_eq!(unsafe { *(blocks[0].context_when_allocated as *const usize) }, 0);

    assert_eq!(unsafe { cca_snapshot_num_traces(s) }, 1);
    let len = unsafe { cca_snapshot_trace_len(s, 0) };
    let entries: Vec<cca_trace_entry> = (0..len).map(|i| unsafe { *cca_snapshot_trace_entry(s, 0, i) }).collect();
    let actions: Vec<i32> = entries.iter().map(|e| e.action).collect();
    // segment_alloc, alloc, segment_alloc, alloc, free_requested,
    // free_completed. As in C++, the snapshot's own entry is recorded after
    // its trace was read.
    assert_eq!(actions, vec![3, 0, 3, 0, 1, 2]);
    let alloc = &entries[1];
    assert_eq!(unsafe { alloc.compile_context.to_string() }, "graph_7");
    assert_eq!(unsafe { alloc.user_metadata.to_string() }, "step=1");
    assert_eq!(unsafe { *(alloc.context as *const usize) }, 0);
    // Everything happened before the compile context was popped.
    assert!(entries.iter().all(|e| unsafe { e.compile_context.to_string() } == "graph_7"));

    // A context is visible for live pointers only.
    unsafe extern "C" fn visit(user: *mut c_void, ctx: *mut c_void) {
        *(user as *mut usize) = *(ctx as *const usize) + 100;
    }
    let mut seen = 0usize;
    unsafe { cca_context_for_pointer(f.a, p, visit, &mut seen as *mut usize as *mut c_void) };
    assert_eq!(seen, 100);
    unsafe { cca_snapshot_free(s) };
    f.free(p);
    unsafe { cca_set_user_metadata(cca_str::of("")) };
    // Turning history off drops the trace, and with it every context.
    assert_eq!(
        unsafe { cca_record_history(f.a, false, None, std::ptr::null_mut(), 0, 0, false, std::ptr::null(), 0) },
        CCA_OK
    );
    assert_eq!(f.host.live_contexts.load(Ordering::Relaxed), 0);
}

#[test]
fn record_history_rejects_unknown_actions() {
    let f = fixture();
    let skip = [cca_str::of("bogus")];
    let rc = unsafe { cca_record_history(f.a, true, None, std::ptr::null_mut(), 10, 0, false, skip.as_ptr(), 1) };
    assert_eq!(rc, CCA_INVALID_ARGUMENT);
    assert_eq!(last_error(), "Unknown TraceEntry action: bogus");
}

static FILTER_DROPS: AtomicUsize = AtomicUsize::new(0);
static TRACKED: AtomicUsize = AtomicUsize::new(0);

#[test]
fn pools_filters_and_trackers() {
    let f = fixture();
    unsafe extern "C" fn all(_u: *mut c_void, _s: usize) -> bool {
        true
    }
    unsafe extern "C" fn drop_filter(_u: *mut c_void) {
        FILTER_DROPS.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "C" fn tracker(_u: *mut c_void, e: *const cca_trace_entry) {
        if (*e).action == 0 {
            TRACKED.fetch_add(1, Ordering::Relaxed);
        }
    }
    unsafe { cca_attach_trace_tracker(f.a, tracker, std::ptr::null_mut(), None) };
    let pool = cca_mempool_id { first: 0, second: 1 };
    assert_eq!(unsafe { cca_create_or_incref_pool(f.a, 0, pool, std::ptr::null()) }, CCA_OK);
    assert_eq!(
        unsafe { cca_begin_allocate_to_pool(f.a, 0, pool, all, std::ptr::null_mut(), Some(drop_filter), false) },
        CCA_OK
    );
    let p = f.malloc(4096);
    assert_eq!(unsafe { cca_end_allocate_to_pool(f.a, 0, pool) }, CCA_OK);
    assert_eq!(FILTER_DROPS.load(Ordering::Relaxed), 1, "the filter is released when the scope ends");
    let mut count = 0;
    assert_eq!(unsafe { cca_pool_use_count(f.a, 0, pool, &mut count) }, CCA_OK);
    assert_eq!(count, 2);
    let s = f.stats();
    assert_eq!(s.num_pools, 1);
    let pools = unsafe { std::slice::from_raw_parts(s.pools, s.num_pools) };
    assert_eq!((pools[0].id, pools[0].reserved_bytes[0].current), (pool, 2 * MB as i64));
    unsafe { libc_free(s.pools.cast()) };

    let (mut stream, mut device, mut capture, mut private) = (0, 0, 0, false);
    assert!(unsafe { cca_allocation_stream_info(f.a, p, &mut stream, &mut device, &mut capture, &mut private) });
    assert!(private);

    // Checkpoint round trip.
    let mut state = std::ptr::null_mut();
    assert_eq!(unsafe { cca_checkpoint_state(f.a, 0, pool, &mut state) }, CCA_OK);
    f.free(p);
    let (mut freed, mut nf, mut alloc, mut na) = (std::ptr::null_mut(), 0, std::ptr::null_mut(), 0);
    assert_eq!(unsafe { cca_set_checkpoint_state(f.a, 0, state, &mut freed, &mut nf, &mut alloc, &mut na) }, CCA_OK);
    assert_eq!((nf, na), (0, 1));
    assert_eq!(unsafe { *alloc }, p);
    unsafe {
        libc_free(freed.cast());
        libc_free(alloc.cast());
        cca_pool_state_free(state);
    }
    f.free(p);
    // The allocation, then the restore, which allocates every block of the
    // checkpointed segment (the allocation and the free remainder) and frees
    // the blocks that were free in the checkpoint.
    assert_eq!(TRACKED.load(Ordering::Relaxed), 1 + 2);
    assert_eq!(unsafe { cca_release_pool(f.a, 0, pool) }, CCA_OK);
    assert_eq!(unsafe { cca_release_pool(f.a, 0, pool) }, CCA_OK);
    assert_eq!(unsafe { cca_empty_cache(f.a, DEFAULT) }, CCA_OK);
    assert_eq!(f.stats().reserved_bytes[0].current, 0);
}

static USER_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static USER_FREES: AtomicUsize = AtomicUsize::new(0);
static USER_DROPS: AtomicUsize = AtomicUsize::new(0);

#[test]
fn user_pool_allocator() {
    let f = fixture();
    unsafe extern "C" fn ua_alloc(_u: *mut c_void, size: usize, _d: i8, _s: usize) -> *mut c_void {
        USER_ALLOCS.fetch_add(1, Ordering::Relaxed);
        libc_malloc(size)
    }
    unsafe extern "C" fn ua_free(_u: *mut c_void, p: *mut c_void, _d: i8, _s: usize) -> *const c_char {
        USER_FREES.fetch_add(1, Ordering::Relaxed);
        libc_free(p);
        c"pool allocator failed".as_ptr()
    }
    unsafe extern "C" fn ua_drop(_u: *mut c_void) {
        USER_DROPS.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "C" fn all(_u: *mut c_void, _s: usize) -> bool {
        true
    }
    let ua = cca_pool_allocator { user: std::ptr::null_mut(), alloc: ua_alloc, free: ua_free, drop: Some(ua_drop) };
    let pool = cca_mempool_id { first: 0, second: 2 };
    assert_eq!(unsafe { cca_create_or_incref_pool(f.a, 0, pool, &ua) }, CCA_OK);
    assert_eq!(unsafe { cca_begin_allocate_to_pool(f.a, 0, pool, all, std::ptr::null_mut(), None, false) }, CCA_OK);
    let p = f.malloc(4096);
    assert_eq!(unsafe { cca_end_allocate_to_pool(f.a, 0, pool) }, CCA_OK);
    assert!(!unsafe { cca_mapped_by_self(f.a, p) });
    assert_eq!(USER_ALLOCS.load(Ordering::Relaxed), 1);
    f.free(p);
    assert_eq!(unsafe { cca_release_pool(f.a, 0, pool) }, CCA_OK);
    assert_eq!(unsafe { cca_release_pool(f.a, 0, pool) }, CCA_OK);
    // A failing free is raised by empty_cache, after the segment is gone.
    assert_eq!(unsafe { cca_empty_cache(f.a, pool) }, CCA_CALLBACK_ERROR);
    assert_eq!(last_error(), "pool allocator failed");
    assert_eq!(USER_FREES.load(Ordering::Relaxed), 1);
    assert_eq!(f.stats().reserved_bytes[0].current, 0);
    assert_eq!(USER_DROPS.load(Ordering::Relaxed), 1, "the pool released its allocator");
}

#[test]
fn reserve_class_reaches_oom_messages() {
    let settings = AllocatorSettings {
        expandable_segments: true,
        expandable_segments_reserve_fraction: Some(0.01),
        ..Default::default()
    };
    let f = Fixture::new(1 << 30, settings);
    // The host reports the full reserve, so only the message path uses the
    // class: an allocation larger than the device.
    let mut p = std::ptr::null_mut();
    assert_eq!(unsafe { cca_malloc(f.a, 0, 2 << 30, 0x1000, &mut p) }, CCA_OUT_OF_MEMORY);
    assert!(last_error().contains("expandable_segments is enabled"), "{}", last_error());
}

extern "C" {
    #[link_name = "malloc"]
    fn libc_malloc(n: usize) -> *mut c_void;
    #[link_name = "free"]
    fn libc_free(p: *mut c_void);
}
