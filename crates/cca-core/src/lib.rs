//! A port of PyTorch's CUDA caching allocator
//! (`c10/cuda/CUDACachingAllocator.cpp`) to Rust.
//!
//! The allocator logic is independent of CUDA: all device operations go
//! through the [`backend::Backend`] trait, and the hooks into the embedding
//! framework (current stream, profiler, free-memory callbacks) through
//! [`hooks::Hooks`]. `cca-cuda` provides the CUDA backend; [`testing`]
//! provides a simulated one.
//!
//! Layout:
//! - [`allocator::CachingAllocator`]: all devices, pointer lookup, IPC
//! - [`device::DeviceAllocator`]: the per-device caching allocator
//! - [`block`], [`pool`]: blocks and the free-block sets
//! - [`expandable`]: expandable segments (virtual memory)
//! - [`capture`]: CUDA graph capture tracking
//! - [`stats`], [`snapshot`], [`trace`]: statistics, snapshots, history
//! - [`config`], [`sizing`]: settings and size rounding

pub mod allocator;
pub mod backend;
pub mod block;
pub mod capture;
pub mod config;
pub mod constants;
pub mod device;
pub mod error;
pub mod events;
pub mod expandable;
mod hash;
pub mod hooks;
pub mod log;
pub mod pool;
pub mod sizing;
pub mod snapshot;
pub mod stats;
pub mod testing;
pub mod trace;
pub mod types;

pub use allocator::CachingAllocator;
pub use error::{AllocError, BackendError, Result};
