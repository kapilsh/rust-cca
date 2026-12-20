//! A [`cca_core::backend::Backend`] for real GPUs, over the CUDA driver API.
//!
//! The driver (`libcuda.so.1`) and NVML (`libnvidia-ml.so.1`, optional)
//! are loaded at runtime, so building needs no CUDA toolkit.

mod backend;
pub mod driver;
mod nvml;

pub use backend::CudaBackend;
