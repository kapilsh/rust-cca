//! Size constants, identical to `c10/core/AllocatorConfig.h`.

/// "Small" allocations are packed in 2 MiB blocks.
pub const SMALL_BUFFER: usize = 2 * 1024 * 1024;
/// All sizes are rounded to at least 512 bytes.
pub const MIN_BLOCK_SIZE: usize = 512;
/// Largest "small" allocation is 1 MiB.
pub const SMALL_SIZE: usize = 1024 * 1024;
/// Allocations between 1 and 10 MiB may use the large segment size.
pub const MIN_LARGE_ALLOC: usize = 10 * 1024 * 1024;
/// Large allocations are rounded up to 2 MiB.
pub const ROUND_LARGE: usize = 2 * 1024 * 1024;
/// Default `large_segment_size_mb` (20 MiB).
pub const DEFAULT_LARGE_SEGMENT_SIZE: usize = 20 * 1024 * 1024;
/// Number of `roundup_power2_divisions` intervals, from 1 MiB to 64 GiB.
pub const ROUNDUP_POWER2_INTERVALS: usize = 16;
pub const MB: usize = 1024 * 1024;
/// Size of a `cudaIpcMemHandle_t`.
pub const CUDA_IPC_HANDLE_SIZE: usize = 64;
