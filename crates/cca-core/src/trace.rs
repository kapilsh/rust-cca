//! Memory history: trace entries and the ring buffer that keeps them.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{AllocError, Result};
use crate::types::{Context, DeviceIndex, MempoolId, StreamHandle};

/// What happened (`TraceEntry::Action`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum TraceAction {
    /// Memory handed out by the allocator.
    Alloc = 0,
    /// Client freed memory; completion may be delayed by other streams.
    FreeRequested = 1,
    /// The block actually became free.
    FreeCompleted = 2,
    /// cudaMalloc.
    SegmentAlloc = 3,
    /// cudaFree.
    SegmentFree = 4,
    /// cuMemMap (expandable segments).
    SegmentMap = 5,
    /// cuMemUnmap (expandable segments).
    SegmentUnmap = 6,
    /// A snapshot was taken.
    Snapshot = 7,
    /// An out-of-memory error; `addr` holds the free bytes on the device.
    Oom = 8,
    /// Metadata attached to a live allocation.
    Annotate = 9,
}

impl TraceAction {
    pub const ALL: [TraceAction; 10] = [
        Self::Alloc,
        Self::FreeRequested,
        Self::FreeCompleted,
        Self::SegmentAlloc,
        Self::SegmentFree,
        Self::SegmentMap,
        Self::SegmentUnmap,
        Self::Snapshot,
        Self::Oom,
        Self::Annotate,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Alloc => "alloc",
            Self::FreeRequested => "free_requested",
            Self::FreeCompleted => "free_completed",
            Self::SegmentAlloc => "segment_alloc",
            Self::SegmentFree => "segment_free",
            Self::SegmentMap => "segment_map",
            Self::SegmentUnmap => "segment_unmap",
            Self::Snapshot => "snapshot",
            Self::Oom => "oom",
            Self::Annotate => "annotate",
        }
    }

    /// `parseTraceEntryAction`.
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|a| a.name() == name)
            .ok_or_else(|| AllocError::InvalidArgument(format!("Unknown TraceEntry action: {name}")))
    }
}

/// One recorded allocator event.
#[derive(Clone)]
pub struct TraceEntry {
    pub action: TraceAction,
    pub device: DeviceIndex,
    /// An address, except for `Oom` (free device bytes) and `Snapshot` (0).
    pub addr: usize,
    pub size: usize,
    pub stream: StreamHandle,
    pub mempool: MempoolId,
    /// Microseconds since the Unix epoch.
    pub time_us: i64,
    pub context: Option<Context>,
    pub compile_context: String,
    pub user_metadata: String,
    /// Tag set by allocator internals, e.g. `"mallocWithAddress"`.
    pub internal_metadata: String,
}

impl std::fmt::Debug for TraceEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceEntry")
            .field("action", &self.action)
            .field("device", &self.device)
            .field("addr", &format_args!("{:#x}", self.addr))
            .field("size", &self.size)
            .field("stream", &self.stream)
            .field("mempool", &self.mempool)
            .field("has_context", &self.context.is_some())
            .field("user_metadata", &self.user_metadata)
            .finish()
    }
}

/// Metadata recorded by `record_function` style annotations.
#[derive(Clone, Debug, PartialEq)]
pub struct AnnotationEntry {
    pub device: DeviceIndex,
    pub time_us: i64,
    pub metadata: BTreeMap<String, String>,
}

pub fn now_us() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_micros() as i64).unwrap_or(0)
}

/// Bounded history that overwrites its oldest entries, as `c10::RingBuffer`.
#[derive(Debug)]
pub struct RingBuffer<T> {
    entries: Vec<T>,
    max_entries: usize,
    next: usize,
}

impl<T> Default for RingBuffer<T> {
    fn default() -> Self {
        Self { entries: Vec::new(), max_entries: 1, next: 0 }
    }
}

impl<T: Clone> RingBuffer<T> {
    pub fn set_max_entries(&mut self, n: usize) {
        self.max_entries = n.max(1);
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn insert(&mut self, entry: T) {
        if self.entries.len() < self.max_entries {
            self.entries.push(entry);
        } else {
            // A shrunk limit keeps the larger buffer and wraps at the new
            // limit, as the C++ implementation does.
            self.entries[self.next] = entry;
            self.next += 1;
            if self.next == self.max_entries {
                self.next = 0;
            }
        }
    }

    /// Entries from oldest to newest.
    pub fn entries(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.entries.len());
        out.extend_from_slice(&self.entries[self.next..]);
        out.extend_from_slice(&self.entries[..self.next]);
        out
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries = Vec::new();
        self.next = 0;
    }
}

thread_local! {
    static COMPILE_CONTEXT: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static USER_METADATA: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Per-thread state recorded on trace entries. Thread-local and shared by
/// all devices, as in PyTorch: it labels a region of code, not a device.
pub struct ThreadTraceState;

impl ThreadTraceState {
    pub fn push_compile_context(md: String) {
        COMPILE_CONTEXT.with(|c| c.borrow_mut().push(md));
    }

    pub fn pop_compile_context() {
        COMPILE_CONTEXT.with(|c| {
            c.borrow_mut().pop();
        });
    }

    /// Innermost compile context, or `"N/A"`.
    pub fn compile_context() -> String {
        COMPILE_CONTEXT.with(|c| c.borrow().last().cloned().unwrap_or_else(|| "N/A".to_string()))
    }

    pub fn set_user_metadata(md: &str) {
        USER_METADATA.with(|m| *m.borrow_mut() = md.to_string());
    }

    pub fn user_metadata() -> String {
        USER_METADATA.with(|m| m.borrow().clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_wraps_oldest_first() {
        let mut r = RingBuffer::default();
        r.set_max_entries(3);
        for i in 0..5 {
            r.insert(i);
        }
        assert_eq!(r.entries(), vec![2, 3, 4]);
        r.clear();
        assert!(r.is_empty());
        r.insert(9);
        assert_eq!(r.entries(), vec![9]);
    }

    #[test]
    fn ring_buffer_minimum_one() {
        let mut r = RingBuffer::default();
        r.set_max_entries(0);
        r.insert(1);
        r.insert(2);
        assert_eq!(r.entries(), vec![2]);
    }

    #[test]
    fn ring_buffer_shrunk_limit() {
        let mut r = RingBuffer::default();
        r.set_max_entries(4);
        for i in 0..4 {
            r.insert(i);
        }
        r.set_max_entries(2);
        r.insert(10);
        r.insert(11);
        r.insert(12);
        // Same as c10::RingBuffer: indexes wrap at the new limit.
        assert_eq!(r.entries(), vec![11, 2, 3, 12]);
    }

    #[test]
    fn action_names_roundtrip() {
        for a in TraceAction::ALL {
            assert_eq!(TraceAction::parse(a.name()).unwrap(), a);
        }
        assert!(TraceAction::parse("nope").is_err());
    }

    #[test]
    fn thread_state_is_per_thread() {
        ThreadTraceState::push_compile_context("outer".into());
        ThreadTraceState::push_compile_context("inner".into());
        assert_eq!(ThreadTraceState::compile_context(), "inner");
        std::thread::spawn(|| assert_eq!(ThreadTraceState::compile_context(), "N/A")).join().unwrap();
        ThreadTraceState::pop_compile_context();
        assert_eq!(ThreadTraceState::compile_context(), "outer");
        ThreadTraceState::pop_compile_context();
        ThreadTraceState::pop_compile_context();
        assert_eq!(ThreadTraceState::compile_context(), "N/A");
    }
}
