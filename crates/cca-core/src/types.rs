//! Plain identifiers shared by every layer of the allocator.
//!
//! These mirror the CUDA runtime handles PyTorch passes around
//! (`cudaStream_t`, `cudaGraphNode_t`, ...) as opaque integers, so the core
//! never needs the CUDA headers and can be driven by a mock backend.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

/// Device ordinal (`c10::DeviceIndex`).
pub type DeviceIndex = i8;

/// CUDA graph capture id (`c10::CaptureId_t`).
pub type CaptureId = u64;

/// Raw `cudaStream_t`. `StreamHandle(0)` is the legacy default stream.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct StreamHandle(pub usize);

impl fmt::Debug for StreamHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Stream({:#x})", self.0)
    }
}

/// A stream together with the device it belongs to (`c10::cuda::CUDAStream`).
/// Blocks remember the streams they were used on so that events can be
/// recorded on the right device when they are freed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Stream {
    pub handle: StreamHandle,
    pub device: DeviceIndex,
}

impl Stream {
    pub const fn new(handle: usize, device: DeviceIndex) -> Self {
        Self { handle: StreamHandle(handle), device }
    }
}

/// Identifies a private memory pool (`c10::MempoolId_t`). `(0, 0)` is the
/// default pool; CUDA graph captures use `(capture_id, 0)` and
/// `graph_pool_handle()`/`MemPool` use `(0, n)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
pub struct MempoolId(pub u64, pub u64);

impl MempoolId {
    pub const DEFAULT: MempoolId = MempoolId(0, 0);

    pub fn is_default(self) -> bool {
        self == Self::DEFAULT
    }
}

/// Raw `cudaGraphNode_t`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct GraphNode(pub usize);

/// Raw `cudaGraph_t`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
pub struct GraphHandle(pub usize);

/// Opaque per-allocation context, e.g. a captured Python/C++ stack
/// (`c10::GatheredContext`). The allocator only stores and hands these back.
pub type Context = Arc<dyn Any + Send + Sync>;

/// Produces a [`Context`] for the current call site
/// (`CreateContextFn`). Always called without the allocator lock held.
pub type ContextRecorder = Arc<dyn Fn() -> Option<Context> + Send + Sync>;

/// How much context to keep (`c10::CachingDeviceAllocator::RecordContext`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
#[repr(u8)]
pub enum RecordContext {
    #[default]
    Never = 0,
    /// Only keep contexts for live allocations.
    State = 1,
    /// Additionally keep contexts for allocations in the trace history.
    Alloc = 2,
    /// Additionally record contexts when memory is freed.
    All = 3,
}

impl RecordContext {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::State,
            2 => Self::Alloc,
            3 => Self::All,
            _ => Self::Never,
        }
    }
}

/// Handle type an expandable segment's physical memory was created shareable
/// as (`Expandable_Segments_Handle_Type`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(i32)]
pub enum ShareableHandleType {
    #[default]
    Unspecified = 0,
    PosixFd = 1,
    Fabric = 2,
}

impl ShareableHandleType {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Unspecified),
            1 => Some(Self::PosixFd),
            2 => Some(Self::Fabric),
            _ => None,
        }
    }
}
