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
//! - [`block`], [`pool`]: blocks and the free-block sets
//! - [`expandable`]: expandable segments (virtual memory)
//! - [`capture`]: CUDA graph capture tracking
//! - [`stats`], [`snapshot`], [`trace`]: statistics, snapshots, history
//! - [`config`], [`sizing`]: settings and size rounding

// The allocator, which uses the crate-private parts, is not here yet.
#![allow(dead_code, unused_imports, unused_macros)]

pub mod backend;
pub mod block;
pub mod capture;
pub mod config;
pub mod constants;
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

pub use error::{AllocError, BackendError, Result};
