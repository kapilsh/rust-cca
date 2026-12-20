//! Callbacks into the embedding framework.
//!
//! These are the points where the C++ allocator calls into the rest of
//! PyTorch: the current stream, the free-memory callback registry and the
//! profiler. A standalone user can keep the defaults.

use std::sync::Arc;

use crate::types::{DeviceIndex, StreamHandle};

/// A user-supplied allocator backing a private pool (`MemPool(allocator=...)`).
/// Its calls never happen while the device lock is held.
pub trait PoolAllocator: Send + Sync {
    /// Returns null on failure.
    fn alloc(&self, size: usize, device: DeviceIndex, stream: StreamHandle) -> usize;
    /// On failure, the error message (a raised exception, for PyTorch).
    fn free(&self, ptr: usize, device: DeviceIndex, stream: StreamHandle) -> Result<(), String>;
}

/// Routes allocations into a private pool while
/// `begin_allocate_to_pool` is in effect; called with the request stream.
pub type StreamFilter = Arc<dyn Fn(StreamHandle) -> bool + Send + Sync>;

pub trait Hooks: Send + Sync {
    /// The stream the calling thread allocates on for `device`
    /// (`getCurrentCUDAStream`). Used to tell whether the caller is inside a
    /// graph capture.
    fn current_stream(&self, _device: DeviceIndex) -> StreamHandle {
        StreamHandle(0)
    }

    /// Runs the free-memory callbacks (`FreeCudaMemoryCallbacksRegistry`);
    /// returns whether any memory was freed. Called without the device lock,
    /// so callbacks may free tensors.
    fn free_memory_callbacks(&self) -> bool {
        false
    }

    /// `c10::reportMemoryUsageToProfiler`. `delta` is positive for an
    /// allocation and negative for a free. Called with the device lock held.
    fn report_memory_usage(
        &self,
        _ptr: usize,
        _delta: i64,
        _total_allocated: usize,
        _total_reserved: usize,
        _device: DeviceIndex,
    ) {
    }

    /// `c10::reportOutOfMemoryToProfiler`.
    fn report_out_of_memory(
        &self,
        _alloc_size: usize,
        _total_allocated: usize,
        _total_reserved: usize,
        _device: DeviceIndex,
    ) {
    }
}

/// Hooks with every default.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultHooks;

impl Hooks for DefaultHooks {}
