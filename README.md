# rust-cca

A Rust port of PyTorch's CUDA caching allocator
(`c10/cuda/CUDACachingAllocator.cpp`), meant to replace the native allocator
inside PyTorch without changing behaviour: the same statistics, memory
snapshots, trace history and error messages.

## Crates

| crate      | what it is |
|------------|------------|
| `cca-core` | The allocator, independent of CUDA. Every device operation goes through the `Backend` trait. Includes a simulated backend (`testing`). |
| `cca-cuda` | The CUDA `Backend`, on the driver API only (`libcuda.so.1` and, if present, NVML, both loaded with `dlopen`). |
| `cca-capi` | A C interface (`include/cca.h`) over `cca-core` + `cca-cuda`, built as a static library for the PyTorch shim. |

## Architecture of `cca-core`

- `allocator::CachingAllocator`: all devices (`NativeCachingAllocator`).
  Owns the sharded pointer-to-block map, history annotations and the cache
  of IPC handles opened from other processes.
- `device::DeviceAllocator`: one device (`DeviceCachingAllocator`). The
  public methods take the device lock and gather a context first.
  `device::state::DeviceState` holds the state under the lock. Its methods
  are split by topic: `alloc`, `free`, `release`, `pools`, `checkpoint`,
  `snapshot`, `address`, and `invariants` (a full consistency check for tests).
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

The device lock is a non-reentrant `parking_lot::Mutex`. Wherever the C++
code releases its recursive mutex, this code does the same with
`MutexGuard::unlocked`: around cudaMalloc with `release_lock_on_cudamalloc`,
around user pool allocators, and around free-memory callbacks.

## The CUDA backend (`cca-cuda`)

Entry points are resolved with `cuGetProcAddress_v2` for the CUDA 12.0 ABI,
like PyTorch's `c10::cuda::DriverAPI`. Every device call runs with the
device's primary context pushed (the context the CUDA runtime uses), so
memory is shared with the rest of the process. An embedder can bind entry
points to its own driver table (`Driver::bind`, `cca_bind_driver_entry`):
the PyTorch shim binds those it shares with `c10::cuda::DriverAPI`, so tests
that inject driver faults through that table reach this allocator too.

## Embedding in PyTorch

The C interface keeps PyTorch the owner of everything outside the
allocator. Through the `cca_host` callbacks it supplies streams, free-memory
callbacks, profiler reports, logging (c10 `LOG`) and every setting, read
from `CUDAAllocatorConfig`, so `PYTORCH_CUDA_ALLOC_CONF` keeps one parser.
Python contexts (`GatheredContext`) are opaque host pointers, which the
library hands back exactly once. Callbacks never unwind into Rust. The shim
parks a C++ exception and rethrows it once the call returns.

The shim lives here, in `pytorch/`, to keep PyTorch's own diff small:

- `RustCachingAllocator.cpp` implements PyTorch's `CUDAAllocator` over the C
  interface.
- `RustCachingAllocator.h` is what `CUDACachingAllocator.cpp` calls.
- `rust-cca.cmake` adds both, and the Rust library, to `libc10_cuda`.

Build PyTorch with `USE_RUST_CCA=1`. Its CMake includes `rust-cca.cmake` from
the checkout in `RUST_CCA_DIR` (default: `../rust-cca` next to the PyTorch
checkout). The Rust allocator then becomes the default CUDA allocator,
reporting the name `native`. `PYTORCH_CUDA_RUST_ALLOCATOR=0` selects the C++
allocator in the same build, for comparison.

The shim is compiled against PyTorch's internal `CUDAAllocator` class, which
changes without notice. It is known to work with PyTorch
`d0a416365ba3d84c2ec8e29e2d543a8ea752fbb1` plus the fork branch
`rust-cca-slim`. When moving to a newer PyTorch, check
`c10/cuda/CUDACachingAllocator.h` for changes, rerun the suites below, and
update this commit. PyTorch's CI does not build this code. Format it with
PyTorch's `.clang-format`.

## Testing

- `cargo test` runs unit tests, behaviour tests and the **differential
  tests** (`crates/cca-core/tests/golden.rs`).
- `tools/golden/gen_golden.py` runs seeded random scenarios through
  PyTorch's native allocator on a GPU. After every operation it records the
  full statistics and snapshot, and at the end the trace history. The Rust
  test replays each scenario on the simulated backend, which returns the
  device addresses recorded from the real run, and requires exactly the same
  results. Regenerate with:

  ```
  python tools/golden/gen_golden.py --out crates/cca-core/tests/golden
  ```

- `crates/cca-cuda/tests/gpu.rs` runs the allocator on a real GPU (it
  skips without one), including cross-process IPC.
- `crates/cca-capi/tests` check the C header's struct layouts against a C
  compiler and drive the C interface over the simulated backend.
- In PyTorch, run the CUDA test suites against both allocators of a
  `USE_RUST_CCA=1` build: unset and `PYTORCH_CUDA_RUST_ALLOCATOR=0`.

## C++ behaviour kept on purpose

The port reproduces the C++ allocator's behaviour, including these oddities:

- Splitting a block at the start of a segment moves the allocation into a
  new head block, which does not inherit `context_when_segment_allocated`.
  Merges keep it only when the merged block precedes the destination.
- `PrivatePool::cudaMalloc_count` goes up by one per expandable-segment
  allocation and down by one per unmap. For pools that use expandable
  segments it does not count segments, so such pools may never be deleted.
- `SNAPSHOT` trace entries record device 0 and the null stream.
- The order in which one `process_events` call completes frees on different
  streams, and in which freeable private pools are released, follows a hash
  map in C++. Here it is deterministic (ordered by stream / pool id). The
  differential tests compare those runs of trace entries as sets.
