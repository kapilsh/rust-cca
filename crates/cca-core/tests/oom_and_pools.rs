//! Out-of-memory handling and recovery, memory pools (MemPool), user pool
//! allocators, the alloc-fail reclaim hook and lock release around device
//! allocation.

mod common;
use common::*;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use cca_core::device::{ReclaimCandidate, ReclaimContext};
use cca_core::error::AllocError;
use cca_core::hooks::PoolAllocator;
use cca_core::testing::Harness;
use cca_core::types::{DeviceIndex, MempoolId, StreamHandle};

fn small_device() -> Harness {
    Harness::new(1, 64 * MB)
}

fn always() -> cca_core::hooks::StreamFilter {
    Arc::new(|_| true)
}

#[test]
fn oom_error_message_matches_pytorch() {
    let h = small_device();
    let err = h.allocator.malloc(0, 100 * MB, S0).unwrap_err();
    let oom = err.oom().expect("an OutOfMemory error");
    assert_eq!(oom.alloc_size, 100 * MB);
    assert_eq!(
        oom.message,
        "CUDA out of memory. Tried to allocate 100.00 MiB. GPU 0 has a total capacity of 64.00 MiB of which \
         64.00 MiB is free. Of the allocated memory 0 bytes is allocated by PyTorch, and 0 bytes is reserved by \
         PyTorch but unallocated. If reserved but unallocated memory is large try setting \
         PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory \
         Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)"
    );
    let v = h.stats();
    assert_eq!(v.s.num_ooms, 1);
    assert_eq!(v.s.num_alloc_retries, 1, "the retry after releasing the cache counts");
    assert_eq!(h.hooks.oom_reports.load(Ordering::Relaxed), 1);
}

#[test]
fn oom_message_reports_fraction_and_cached_memory() {
    let h = small_device();
    h.allocator.set_memory_fraction(0.5, 0).unwrap();
    assert_eq!(h.allocator.memory_fraction(0).unwrap(), 0.5);
    let a = h.alloc(512);
    let _b = h.alloc(4096);
    h.free(a);
    let err = h.allocator.malloc(0, 40 * MB, S0).unwrap_err();
    let msg = &err.oom().unwrap().message;
    assert!(msg.contains("of which 62.00 MiB is free. 32.00 MiB allowed; Of the allocated memory 4.00 KiB"), "{msg}");
    // 2 MiB - 4 KiB prints as 2.00 MiB (two decimals, rounded).
    assert!(msg.contains("and 2.00 MiB is reserved by PyTorch but unallocated."), "{msg}");
}

#[test]
fn oom_message_with_expandable_segments() {
    let h = Harness::with_config(1, 64 * MB, |s| s.expandable_segments = true);
    let msg = h.allocator.malloc(0, 100 * MB, S0).unwrap_err().oom().unwrap().message.clone();
    assert!(msg.ends_with(
        "is reserved by PyTorch but unallocated. expandable_segments is enabled. If instead the process is running \
         out of virtual address space (VSZ), expandable segments may be over-reserving VA (each segment reserves \
         ~9/8 of device memory, times the number of streams); reduce it via PYTORCH_CUDA_ALLOC_CONF \
         expandable_segments_reserve / expandable_segments_reserve_by_class."
    ), "{msg}");
}

#[test]
fn oom_observers_see_the_failed_request() {
    let h = small_device();
    let seen = Arc::new(Mutex::new(vec![]));
    let s = seen.clone();
    h.allocator
        .attach_oom_observer(Arc::new(move |dev, size, total, free| s.lock().unwrap().push((dev, size, total, free))));
    h.backend.consume(0, 10 * MB);
    assert!(h.allocator.malloc(0, 60 * MB, S0).is_err());
    assert_eq!(*seen.lock().unwrap(), vec![(0, 60 * MB, 64 * MB, 54 * MB)]);
}

#[test]
fn cached_blocks_are_released_to_satisfy_an_allocation() {
    let h = small_device();
    let a = h.alloc_on(40 * MB, S1);
    h.free(a);
    // 40 MiB cached for S1; S2 needs 40 MiB: the cache is flushed and retried.
    let b = h.alloc_on(40 * MB, S2);
    let v = h.stats();
    assert_eq!(v.s.num_alloc_retries, 1);
    assert_eq!(v.s.num_device_free, 1);
    assert_eq!(v.reserved_bytes(), 40 * MB as i64);
    h.free(b);
}

#[test]
fn oversize_blocks_are_released_before_flushing_everything() {
    let h = Harness::with_config(1, 128 * MB, |s| s.max_split_size = 20 * MB);
    let small = h.alloc_on(4096, S1);
    let a = h.alloc_on(100 * MB, S1);
    h.free(a);
    // 70 MiB may not take the cached 100 MiB block (more than
    // max_non_split_rounding larger), and the device is full, so
    // release_available_cached_blocks frees it.
    let b = h.alloc_on(70 * MB, S1);
    let v = h.stats();
    assert_eq!(v.s.num_alloc_retries, 0, "released without the full retry path");
    assert_eq!(v.s.num_device_free, 1);
    assert_eq!(v.s.oversize_segments.current, 1);
    h.free(b);
    h.free(small);
}

#[test]
fn free_memory_callbacks_run_before_allocating() {
    let h = Arc::new(small_device());
    let live = h.alloc(40 * MB);
    let weak: Weak<Harness> = Arc::downgrade(&h);
    let freed = Arc::new(AtomicUsize::new(0));
    let f = freed.clone();
    // Like CudaIPCCollect: frees memory held elsewhere. Runs without the lock.
    h.hooks.set_free_memory_callback(move || {
        if f.fetch_add(1, Ordering::Relaxed) == 0 {
            weak.upgrade().unwrap().allocator.free(live).unwrap();
            true
        } else {
            false
        }
    });
    let p = h.alloc(40 * MB);
    assert_eq!(p, live, "the freed block was found on the second search");
    assert_eq!(h.backend.counts().malloc, 1);
    h.hooks.set_free_memory_callback(|| false);
}

#[test]
fn throw_on_cudamalloc_oom_rejects_without_oom() {
    let h = Harness::with_config(1, 64 * MB, |s| s.throw_on_cudamalloc_oom = true);
    // Set after the device allocators exist, so the device cap stays unset.
    h.config.update(|s| s.per_process_memory_fraction = 0.5);
    let (tx, rx) = mpsc::channel();
    let tx = Mutex::new(tx);
    h.allocator.attach_oom_rejection_observer(Arc::new(move |dev, size, total, dev_total| {
        tx.lock().unwrap().send((dev, size, total, dev_total)).unwrap();
    }));
    let _a = h.alloc(20 * MB);
    let err = h.allocator.malloc(0, 20 * MB, S0).unwrap_err();
    let msg = &err.oom().unwrap().message;
    assert!(msg.starts_with("CUDA out of memory. Allocation was preemptively rejected"), "{msg}");
    assert!(msg.ends_with("Requested size: 20.00 MiB"), "{msg}");
    let v = h.stats();
    assert_eq!((v.s.num_oom_rejections, v.s.num_ooms), (1, 0));
    let got = rx.recv_timeout(Duration::from_secs(5)).expect("observer ran");
    assert_eq!(got, (0, 20 * MB, 20 * MB, 64 * MB));
}

/// A pool allocator handing out addresses from its own range.
struct UserAllocator {
    next: AtomicUsize,
    live: Mutex<Vec<usize>>,
    fail: std::sync::atomic::AtomicBool,
    /// Makes free() report an error (after freeing).
    fail_free: std::sync::atomic::AtomicBool,
    frees: AtomicUsize,
    /// Called from free(); proves the device lock is not held.
    on_free: OnceLock<Box<dyn Fn() + Send + Sync>>,
}

impl UserAllocator {
    fn new() -> Arc<Self> {
        Arc::new(UserAllocator {
            next: AtomicUsize::new(0x5000_0000_0000),
            live: Mutex::new(vec![]),
            fail: Default::default(),
            fail_free: Default::default(),
            frees: AtomicUsize::new(0),
            on_free: OnceLock::new(),
        })
    }
}

impl PoolAllocator for UserAllocator {
    fn alloc(&self, size: usize, _device: DeviceIndex, _stream: StreamHandle) -> usize {
        if self.fail.load(Ordering::Relaxed) {
            return 0;
        }
        let p = self.next.fetch_add(size.next_multiple_of(2 * MB), Ordering::Relaxed);
        self.live.lock().unwrap().push(p);
        p
    }
    fn free(&self, ptr: usize, _device: DeviceIndex, _stream: StreamHandle) -> Result<(), String> {
        self.live.lock().unwrap().retain(|&p| p != ptr);
        self.frees.fetch_add(1, Ordering::Relaxed);
        if let Some(f) = self.on_free.get() {
            f();
        }
        match self.fail_free.load(Ordering::Relaxed) {
            true => Err(format!("cannot free {ptr:#x}")),
            false => Ok(()),
        }
    }
}

#[test]
fn mempool_with_user_allocator() {
    let h = Arc::new(Harness::with_config(1, 8 * GB, |s| s.expandable_segments = true));
    let ua = UserAllocator::new();
    let weak = Arc::downgrade(&h);
    // Re-entering the allocator from free() would deadlock if the lock were held.
    let _ = ua.on_free.set(Box::new(move || {
        weak.upgrade().unwrap().allocator.device_stats(0).unwrap();
    }));
    let id = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, id, Some(ua.clone())).unwrap();
    h.allocator.begin_allocate_to_pool(0, id, always()).unwrap();
    // Not h.alloc: its check compares reserved bytes with device usage.
    let p = h.allocator.malloc(0, 3 * MB, S0).unwrap();
    h.allocator.end_allocate_to_pool(0, id).unwrap();
    h.allocator.release_pool(0, id).unwrap();

    assert_eq!(ua.live.lock().unwrap().len(), 1);
    assert_eq!(h.backend.counts().malloc, 0, "no cudaMalloc");
    assert!(!h.allocator.mapped_by_self(p), "memory from a user allocator");
    let snap = h.allocator.snapshot(id, false).segments;
    assert_eq!(snap.len(), 1);
    assert!(!snap[0].is_expandable, "expandable segments are never used with a user allocator");

    // ~MemPool: the cached segment goes back to the user allocator.
    h.allocator.free(p).unwrap();
    h.allocator.set_use_on_oom(0, id, false).unwrap();
    h.allocator.release_pool(0, id).unwrap();
    h.allocator.empty_cache(id).unwrap();
    assert_eq!(ua.frees.load(Ordering::Relaxed), 1);
    assert!(ua.live.lock().unwrap().is_empty());
    assert!(h.allocator.pool_use_count(0, id).is_err());
    h.allocator.check_invariants().unwrap();
}

/// A user pool whose 40 MiB segment is cached but dead, and whose
/// allocator fails to free.
fn dead_user_pool(h: &Harness) -> Arc<UserAllocator> {
    let ua = UserAllocator::new();
    ua.fail_free.store(true, Ordering::Relaxed);
    let id = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, id, Some(ua.clone())).unwrap();
    h.allocator.begin_allocate_to_pool(0, id, always()).unwrap();
    let p = h.allocator.malloc(0, 40 * MB, S0).unwrap();
    h.allocator.end_allocate_to_pool(0, id).unwrap();
    h.allocator.free(p).unwrap();
    h.allocator.release_pool(0, id).unwrap();
    h.allocator.release_pool(0, id).unwrap();
    ua
}

#[test]
fn failed_user_free_does_not_fail_malloc() {
    // PyTorch logs a free that fails while malloc reclaims memory, and
    // retries.
    let h = Harness::new(1, 100 * MB);
    h.allocator.set_memory_fraction(0.4, 0).unwrap();
    let ua = dead_user_pool(&h);
    let p = h.allocator.malloc(0, 40 * MB, S0).unwrap();
    assert_eq!(ua.frees.load(Ordering::Relaxed), 1);
    assert_eq!(h.allocator.device_stats(0).unwrap().allocated_bytes[0].current, 40 * MB as i64);
    h.allocator.free(p).unwrap();
    h.allocator.check_invariants().unwrap();
}

#[test]
fn failed_user_free_is_raised_by_empty_cache() {
    let h = Harness::new(1, 100 * MB);
    let ua = dead_user_pool(&h);
    let err = h.allocator.empty_cache(MempoolId(0, 1)).unwrap_err();
    assert_eq!(err, AllocError::UserAllocator(format!("cannot free {:#x}", 0x5000_0000_0000usize)));
    // The segment is gone all the same.
    assert_eq!(ua.frees.load(Ordering::Relaxed), 1);
    assert!(h.allocator.snapshot(MempoolId(0, 1), false).segments.is_empty());
    assert_eq!(h.allocator.device_stats(0).unwrap().reserved_bytes[0].current, 0);
    h.allocator.check_invariants().unwrap();
}

#[test]
fn user_allocator_failure_is_reported() {
    let h = small_device();
    let ua = UserAllocator::new();
    ua.fail.store(true, Ordering::Relaxed);
    let id = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, id, Some(ua)).unwrap();
    h.allocator.begin_allocate_to_pool(0, id, always()).unwrap();
    let err = h.allocator.malloc(0, 4096, S0).unwrap_err();
    assert!(err.oom().unwrap().message.ends_with(
        "The custom allocator backing this MemPool returned nullptr. Check preceding allocator warnings or logs for \
         the underlying cause. This can indicate an allocator-specific error or memory constraint, even when \
         device-wide free memory is available."
    ));
    h.allocator.end_allocate_to_pool(0, id).unwrap();
}

#[test]
fn mempool_routing_is_lifo_and_pools_are_reference_counted() {
    let h = harness();
    let (a, b) = (MempoolId(0, 1), MempoolId(0, 2));
    h.allocator.create_or_incref_pool(0, a, None).unwrap();
    h.allocator.create_or_incref_pool(0, b, None).unwrap();
    h.allocator.begin_allocate_to_pool(0, a, always()).unwrap();
    h.allocator.begin_allocate_to_pool(0, b, always()).unwrap();
    assert_eq!(h.allocator.pool_use_count(0, a).unwrap(), 2);
    let in_b = h.alloc(512);
    h.allocator.end_allocate_to_pool(0, b).unwrap();
    let in_a = h.alloc(512);
    h.allocator.end_allocate_to_pool(0, a).unwrap();
    let default = h.alloc(512);

    let owner = |p: usize| {
        h.snapshot().into_iter().find(|s| s.address <= p && p < s.address + s.total_size).unwrap().owner_private_pool_id
    };
    assert_eq!((owner(in_b), owner(in_a), owner(default)), (b, a, MempoolId::DEFAULT));
    assert!(h.allocator.begin_allocate_to_pool(0, MempoolId::DEFAULT, always()).is_err());
    let err = h.allocator.end_allocate_to_pool(0, a).unwrap_err().to_string();
    assert!(err.contains("not currently recording to mempool_id"), "{err}");
    for p in [in_a, in_b, default] {
        h.free(p);
    }
}

#[test]
fn begin_allocate_twice_to_the_same_pool_fails() {
    let h = harness();
    let a = MempoolId(0, 1);
    h.allocator.begin_allocate_to_pool(0, a, always()).unwrap();
    let err = h.allocator.begin_allocate_to_pool(0, a, always()).unwrap_err().to_string();
    assert!(err.contains("already recording to mempool_id"), "{err}");
}

#[test]
fn reserved_bytes_by_private_pool_tracks_each_pool() {
    let h = harness();
    let a = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, a, None).unwrap();
    h.allocator.begin_allocate_to_pool(0, a, always()).unwrap();
    let p = h.alloc(512);
    let q = h.alloc(30 * MB);
    h.allocator.end_allocate_to_pool(0, a).unwrap();
    let stats = h.allocator.device_stats(0).unwrap();
    assert_eq!(cur(&stats.reserved_bytes_by_private_pools[&a]), [32 * MB as i64, 2 * MB as i64, 30 * MB as i64]);
    h.free(p);
    h.free(q);
    h.allocator.release_pool(0, a).unwrap(); // the scope's reference
    h.empty_cache();
    let stats = h.allocator.device_stats(0).unwrap();
    assert_eq!(stats.reserved_bytes_by_private_pools[&a][0].current, 32 * MB as i64, "still referenced");
    h.allocator.release_pool(0, a).unwrap(); // the MemPool's
    h.empty_cache();
    let stats = h.allocator.device_stats(0).unwrap();
    assert_eq!(cur(&stats.reserved_bytes_by_private_pools[&a]), [0, 0, 0]);
    assert_eq!(stats.reserved_bytes_by_private_pools[&a][0].peak, 32 * MB as i64);
}

#[test]
fn no_grow_scope_falls_back_instead_of_growing() {
    let h = harness();
    let pool = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, pool, None).unwrap();
    h.allocator.begin_allocate_to_pool(0, pool, always()).unwrap();
    let cached = h.alloc(30 * MB);
    h.free(cached);
    h.allocator.end_allocate_to_pool(0, pool).unwrap();

    h.allocator.begin_allocate_to_pool_no_grow(0, pool, always()).unwrap();
    // Fits a cached block of the pool: served from it.
    assert_eq!(h.alloc(30 * MB), cached);
    // Does not: allocated from the default pool rather than growing the pool.
    let other = h.alloc(30 * MB);
    h.allocator.end_allocate_to_pool(0, pool).unwrap();
    let snap = h.snapshot();
    let owner = |p: usize| snap.iter().find(|s| s.address == p).unwrap().owner_private_pool_id;
    assert_eq!((owner(cached), owner(other)), (pool, MempoolId::DEFAULT));
    h.free(cached);
    h.free(other);
}

#[test]
fn no_grow_is_refused_during_capture_and_for_user_allocators() {
    let h = harness();
    let pool = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, pool, Some(UserAllocator::new())).unwrap();
    assert!(h.allocator.begin_allocate_to_pool_no_grow(0, pool, always()).is_err());
    let g = Graph::capture_begin(&h, S1, 3, None);
    let err = h.allocator.begin_allocate_to_pool_no_grow(0, MempoolId(0, 2), always()).unwrap_err();
    assert!(err.to_string().contains("not supported while a CUDA graph is being captured"));
    g.capture_end(&h);
}

#[test]
fn use_on_oom_pool_serves_default_allocations_when_out_of_memory() {
    let h = small_device();
    let pool = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, pool, None).unwrap();
    h.allocator.set_use_on_oom(0, pool, true).unwrap();
    h.allocator.begin_allocate_to_pool(0, pool, always()).unwrap();
    let cached = h.alloc(40 * MB);
    h.free(cached);
    h.allocator.end_allocate_to_pool(0, pool).unwrap();
    h.allocator.release_pool(0, pool).unwrap();

    // 24 MiB left on the device: the default pool borrows the pool's block.
    let p = h.alloc(40 * MB);
    assert_eq!(p, cached);
    assert_eq!(h.stats().s.num_ooms, 0);
    assert_eq!(h.allocator.pool_use_count(0, pool).unwrap(), 1, "the fallback's reference was dropped");
    h.free(p);

    h.allocator.set_use_on_oom(0, pool, false).unwrap();
    assert!(h.allocator.malloc(0, 40 * MB, S1).is_err());
}

#[test]
fn no_split_pool_hands_out_whole_segments() {
    let h = harness();
    let pool = MempoolId(0, 1);
    h.allocator.create_or_incref_pool(0, pool, None).unwrap();
    h.allocator.set_no_split(0, pool).unwrap();
    h.allocator.begin_allocate_to_pool(0, pool, always()).unwrap();
    let p = h.alloc(512);
    h.allocator.end_allocate_to_pool(0, pool).unwrap();
    assert_eq!(h.allocator.allocation_sizes(p).unwrap(), (512, 2 * MB));
    assert_eq!(layout(&h.allocator.snapshot(pool, false).segments[0]), vec![(2 * MB, true)]);
    h.free(p);
}

#[test]
fn reclaim_hook_picks_blocks_to_release() {
    let h = small_device();
    let a = h.alloc_on(30 * MB, S1);
    let keep = h.alloc_on(4096, S1);
    h.free(a);
    let seen: Arc<Mutex<Vec<ReclaimCandidate>>> = Arc::default();
    let ctx_seen: Arc<Mutex<Vec<(usize, usize, usize)>>> = Arc::default();
    let (s, c) = (seen.clone(), ctx_seen.clone());
    h.allocator.set_reclaim_hook(Some(Arc::new(move |ctx: &ReclaimContext<'_>, cands: &[ReclaimCandidate]| {
        c.lock().unwrap().push((ctx.requested_size, ctx.alloc_size, ctx.total_reserved));
        *s.lock().unwrap() = cands.to_vec();
        cands.iter().filter(|c| c.size >= 30 * MB).map(|c| c.id).collect()
    })));
    let b = h.alloc_on(40 * MB, S2);
    let cands = seen.lock().unwrap().clone();
    // The small segment's free remainder is split, so it is no candidate.
    assert_eq!(cands.len(), 1);
    let big = &cands[0];
    assert_eq!(
        (big.stream, big.reclaimable_bytes, big.is_whole_segment, big.is_small_pool),
        (S1, 30 * MB, true, false)
    );
    assert_eq!(*ctx_seen.lock().unwrap(), vec![(40 * MB, 40 * MB, 32 * MB)]);
    let v = h.stats();
    assert_eq!(v.s.num_alloc_retries, 1);
    assert_eq!(v.reserved_bytes(), 42 * MB as i64, "the small segment was not released");
    h.free(b);
    h.free(keep);
}

#[test]
fn release_lock_on_cudamalloc_lets_other_threads_in() {
    for release in [true, false] {
        let h = Arc::new(Harness::with_config(1, 8 * GB, |s| s.release_lock_on_cudamalloc = release));
        let weak = Arc::downgrade(&h);
        let (tx, rx) = mpsc::channel::<bool>();
        let tx = Mutex::new(tx);
        h.backend.set_malloc_hook(Some(Arc::new(move || {
            // Another thread reads the stats during cudaMalloc.
            let h = weak.upgrade().unwrap();
            let (done_tx, done_rx) = mpsc::channel();
            std::thread::spawn(move || {
                h.allocator.device_stats(0).unwrap();
                let _ = done_tx.send(());
            });
            let got_in = done_rx.recv_timeout(Duration::from_millis(300)).is_ok();
            tx.lock().unwrap().send(got_in).unwrap();
        })));
        let p = h.alloc(4096);
        assert_eq!(rx.recv().unwrap(), release, "release_lock_on_cudamalloc={release}");
        h.backend.set_malloc_hook(None);
        h.free(p);
    }
}
