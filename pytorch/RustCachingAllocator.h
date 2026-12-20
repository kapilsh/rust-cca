#pragma once

// What PyTorch calls in rust-cca. Only c10/cuda/CUDACachingAllocator.cpp
// includes this header, when USE_RUST_CCA is set: it selects the allocator as
// the default backend and routes the native-only free functions to it.

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGraphMemory.h>

namespace c10::cuda::CUDACachingAllocator::Rust {

// The allocator instance; it reports name() "native".
CUDAAllocator* allocator();

// False when PYTORCH_CUDA_RUST_ALLOCATOR=0 selects the C++ allocator.
bool enabledByEnv();

// isMappedByNativeAllocator for this allocator.
bool mappedBySelf(const void* ptr);

// Registration-aware capture hooks (see CUDAGraphMemory.h).
void markCaptureBegin(
    c10::DeviceIndex device,
    const CUDAGraphMemory::CaptureRegistration& registration);
size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id);

// Process-wide expandable segment gauges.
size_t expandableSegmentsReservedBytes();
size_t expandableSegmentsCount();

} // namespace c10::cuda::CUDACachingAllocator::Rust
