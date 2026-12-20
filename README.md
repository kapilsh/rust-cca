# rust-cca

A Rust port of PyTorch's CUDA caching allocator
(`c10/cuda/CUDACachingAllocator.cpp`), meant to replace the native allocator
inside PyTorch without changing behaviour: the same statistics, memory
snapshots, trace history and error messages.

## Crates

| crate      | what it is |
|------------|------------|
| `cca-core` | The allocator, independent of CUDA. Every device operation goes through the `Backend` trait. Includes a simulated backend (`testing`). |

## Architecture of `cca-core`

- `block`: blocks live in a generational arena and are addressed by
  `BlockId`, not by pointer. A block records which free set it is in
  (`Membership`), so changing a sort key while the block is in a set is
  caught.
- `pool`: the ordered free sets of a pool, and private pools.
- `expandable`: expandable segments (virtual address reservation + mapped
  pages).
- `capture`: tracking of CUDA graph captures (`CUDAGraphMemory`).
- `config`: allocator settings. `ConfigSource` lets the PyTorch shim forward
  to PyTorch's own config singletons. `AllocatorConfig` parses
  `PYTORCH_CUDA_ALLOC_CONF` for standalone use.
- `hooks`: calls into the framework: current stream, free-memory callbacks,
  profiler reports.

## Testing

`cargo test` runs the unit tests.
