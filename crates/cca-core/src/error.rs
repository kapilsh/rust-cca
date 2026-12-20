//! Error types.

use std::fmt;

/// An error reported by a [`Backend`](crate::backend::Backend) call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendError {
    /// The device is out of memory (`cudaErrorMemoryAllocation`,
    /// `CUDA_ERROR_OUT_OF_MEMORY`). The allocator recovers from this one.
    OutOfMemory,
    /// The operation is not supported by this backend or device.
    Unsupported(String),
    /// Any other failure: the native error code and the complete message
    /// (e.g. `"CUDA driver error: invalid argument"`).
    Other { code: i32, message: String },
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::OutOfMemory => write!(f, "out of memory"),
            BackendError::Unsupported(m) => write!(f, "unsupported: {m}"),
            BackendError::Other { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for BackendError {}

/// Details of an out-of-memory failure, for embedders that build their own
/// exception (PyTorch's `OutOfMemoryError`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutOfMemory {
    pub message: String,
    pub device: crate::types::DeviceIndex,
    /// Bytes the allocator tried to obtain from the device.
    pub alloc_size: usize,
}

/// An allocator error. Variants map onto the exception types PyTorch raises.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AllocError {
    /// `torch.OutOfMemoryError`.
    OutOfMemory(OutOfMemory),
    /// A CUDA call failed (`C10_CUDA_CHECK`).
    Backend(BackendError),
    /// A user error (`TORCH_CHECK` / `TORCH_CHECK_VALUE`).
    InvalidArgument(String),
    /// A broken internal invariant (`TORCH_INTERNAL_ASSERT`).
    Internal(String),
    /// A pool's user allocator failed to free memory; the host's own error,
    /// which PyTorch re-raises unchanged.
    UserAllocator(String),
}

impl AllocError {
    pub fn oom(&self) -> Option<&OutOfMemory> {
        match self {
            AllocError::OutOfMemory(o) => Some(o),
            _ => None,
        }
    }
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AllocError::OutOfMemory(o) => f.write_str(&o.message),
            AllocError::Backend(e) => write!(f, "{e}"),
            AllocError::InvalidArgument(m) => f.write_str(m),
            AllocError::Internal(m) => write!(f, "internal allocator error: {m}"),
            AllocError::UserAllocator(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for AllocError {}

impl From<BackendError> for AllocError {
    fn from(e: BackendError) -> Self {
        AllocError::Backend(e)
    }
}

pub type Result<T, E = AllocError> = std::result::Result<T, E>;

/// `TORCH_CHECK`: returns `InvalidArgument` when `cond` is false.
macro_rules! check {
    ($cond:expr, $($arg:tt)+) => {
        if !$cond {
            return Err($crate::error::AllocError::InvalidArgument(format!($($arg)+)));
        }
    };
}

/// `TORCH_INTERNAL_ASSERT` for conditions that callers can trigger through
/// misuse (e.g. state handed back from another process); returns `Internal`.
macro_rules! ensure {
    ($cond:expr, $($arg:tt)+) => {
        if !$cond {
            return Err($crate::error::AllocError::Internal(format!($($arg)+)));
        }
    };
}

pub(crate) use check;
pub(crate) use ensure;
