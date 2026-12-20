//! Expandable segments (see "Note [Expandable Segments]" in
//! `CUDACachingAllocator.cpp`).
//!
//! A segment reserves a large virtual address range up front and maps
//! physical memory into it in `segment_size` pages as allocations need it,
//! so one segment per stream can grow instead of fragmenting into many
//! cudaMalloc'd segments. Pages are 2 MiB for the small pool and
//! `large_segment_size` for the large pool.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::backend::{Backend, BackendResult, ExportedHandle, PhysicalHandle};
use crate::error::{AllocError, BackendError, Result};
use crate::types::{DeviceIndex, ShareableHandleType, StreamHandle};

static RESERVED_BYTES: AtomicUsize = AtomicUsize::new(0);
static SEGMENT_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Virtual address bytes reserved by all live expandable segments.
pub fn expandable_segments_reserved_bytes() -> usize {
    RESERVED_BYTES.load(Ordering::Relaxed)
}

/// Number of live expandable segments in the process.
pub fn expandable_segments_count() -> usize {
    SEGMENT_COUNT.load(Ordering::Relaxed)
}

/// A `[ptr, ptr + size)` range of virtual addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentRange {
    pub ptr: usize,
    pub size: usize,
}

impl SegmentRange {
    pub fn new(ptr: usize, size: usize) -> Self {
        Self { ptr, size }
    }
}

#[derive(Debug)]
struct Handle {
    handle: PhysicalHandle,
    shareable: Option<ExportedHandle>,
    /// False for imported handles not yet mapped.
    mapped: bool,
}

/// Wire format version of shared expandable segments (matches the C++ `ShareHeader` layout).
const SHARE_HEADER_LEN: usize = 32;

pub struct ExpandableSegment {
    backend: Arc<dyn Backend>,
    device: DeviceIndex,
    /// The stream that owns the segment; `None` for IPC imports.
    stream: Option<StreamHandle>,
    ptr: usize,
    segment_size: usize,
    max_handles: usize,
    mapped_size: usize,
    handle_type: ShareableHandleType,
    handles: Vec<Option<Handle>>,
    /// Devices besides `device` that may access the memory.
    peers: Vec<DeviceIndex>,
    released: bool,
}

impl std::fmt::Debug for ExpandableSegment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpandableSegment")
            .field("device", &self.device)
            .field("ptr", &format_args!("{:#x}", self.ptr))
            .field("segment_size", &self.segment_size)
            .field("max_handles", &self.max_handles)
            .field("mapped_size", &self.mapped_size)
            .finish()
    }
}

impl ExpandableSegment {
    /// Reserves `segment_size * max_handles` bytes of address space, at
    /// `requested_addr` exactly if given (see "Note [Expandable Segment
    /// Reserved Address]").
    pub fn new(
        backend: Arc<dyn Backend>,
        device: DeviceIndex,
        stream: Option<StreamHandle>,
        segment_size: usize,
        max_handles: usize,
        peers: Vec<DeviceIndex>,
        requested_addr: Option<usize>,
    ) -> Result<Self> {
        assert!(segment_size > 0 && max_handles > 0);
        let reserve = segment_size * max_handles;
        let ptr = backend.mem_address_reserve(reserve, requested_addr).inspect_err(|e| {
            // Explains an out-of-address-space failure in the logs; the
            // error itself is the driver's, as in PyTorch.
            crate::log::error(&format!(
                "[ExpandableSegmentVA] Failed to reserve {reserve} bytes (~{} GiB) of virtual address space for an \
                 expandable CUDA segment on device {device} (driver reported: {e}). This process already holds {} \
                 live expandable segment(s) reserving {} bytes of virtual address space. This is \
                 virtual-address-space (VSZ) exhaustion from expandable segments, not physical GPU OOM. Reduce it \
                 via PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve / expandable_segments_reserve_by_class, \
                 or by using fewer CUDA streams.",
                reserve >> 30,
                expandable_segments_count(),
                expandable_segments_reserved_bytes()
            ));
        })?;
        if let Some(want) = requested_addr {
            if ptr != want {
                let _ = backend.mem_address_free(ptr, reserve);
                return Err(AllocError::InvalidArgument(format!(
                    "could not reserve the recorded expandable segment address {want}; the driver placed the \
                     reservation at {ptr} instead"
                )));
            }
        }
        RESERVED_BYTES.fetch_add(reserve, Ordering::Relaxed);
        SEGMENT_COUNT.fetch_add(1, Ordering::Relaxed);
        let handle_type = backend.shareable_handle_type(device);
        Ok(ExpandableSegment {
            backend,
            device,
            stream,
            ptr,
            segment_size,
            max_handles,
            mapped_size: 0,
            handle_type,
            handles: Vec::new(),
            peers,
            released: false,
        })
    }

    pub fn ptr(&self) -> usize {
        self.ptr
    }

    /// Size of the whole reservation.
    pub fn size(&self) -> usize {
        self.max_handles * self.segment_size
    }

    pub fn stream(&self) -> Option<StreamHandle> {
        self.stream
    }

    pub fn mapped_size(&self) -> usize {
        self.mapped_size
    }

    pub fn segment_size(&self) -> usize {
        self.segment_size
    }

    pub fn handle_type(&self) -> ShareableHandleType {
        self.handle_type
    }

    fn num_segments(&self, size: usize) -> usize {
        size.div_ceil(self.segment_size)
    }

    fn segment_left(&self, p: usize) -> usize {
        (p - self.ptr) / self.segment_size
    }

    fn segment_right(&self, p: usize) -> usize {
        self.num_segments(p - self.ptr)
    }

    fn range_from_handles(&self, begin: usize, end: usize) -> SegmentRange {
        SegmentRange::new(self.ptr + self.segment_size * begin, self.segment_size * (end - begin))
    }

    /// Maps physical memory over `range`, whose start must be page aligned.
    /// Returns the range actually mapped (rounded up to whole pages), or an
    /// empty range if the device is out of memory.
    pub fn map(&mut self, range: SegmentRange) -> Result<SegmentRange> {
        let begin = self.segment_left(range.ptr);
        let end = self.segment_right(range.ptr + range.size);
        assert_eq!(self.ptr + begin * self.segment_size, range.ptr, "map range must be page aligned");
        if begin == end {
            return Ok(self.range_from_handles(begin, end));
        }
        if end > self.handles.len() {
            self.handles.resize_with(end, || None);
        }
        for i in begin..end {
            assert!(self.handles[i].is_none(), "page {i} is already mapped");
            match self.backend.mem_create(self.device, self.segment_size, self.handle_type) {
                Ok(handle) => self.handles[i] = Some(Handle { handle, shareable: None, mapped: false }),
                Err(BackendError::OutOfMemory) => {
                    for j in begin..i {
                        let h = self.handles[j].take().expect("handle created above");
                        self.backend.mem_release(h.handle)?;
                    }
                    self.trim_handles();
                    return Ok(self.range_from_handles(begin, begin));
                }
                Err(e) => return Err(e.into()),
            }
        }
        self.map_and_set_access(begin, end)?;
        Ok(self.range_from_handles(begin, end))
    }

    /// Unmaps every whole page inside `range`. Returns the range unmapped,
    /// which is empty if no whole page fits.
    pub fn unmap(&mut self, range: SegmentRange) -> Result<SegmentRange> {
        let begin = self.segment_right(range.ptr);
        let end = self.segment_left(range.ptr + range.size);
        if begin >= end {
            return Ok(SegmentRange::new(range.ptr, 0));
        }
        self.unmap_handles(begin, end)?;
        self.mapped_size -= (end - begin) * self.segment_size;
        Ok(self.range_from_handles(begin, end))
    }

    /// Bytes `unmap(range)` would release.
    pub fn unmappable_bytes(&self, range: SegmentRange) -> usize {
        let begin = self.segment_right(range.ptr);
        let end = self.segment_left(range.ptr + range.size);
        if begin >= end {
            0
        } else {
            (end - begin) * self.segment_size
        }
    }

    pub fn add_peer(&mut self, device: DeviceIndex) -> Result<()> {
        self.peers.push(device);
        for (begin, end) in self.allocated_ranges() {
            self.set_access(device, begin, end)?;
        }
        Ok(())
    }

    /// Exports the pages under `range` for another process. Returns the
    /// (page aligned) range shared and appends the serialized handles to
    /// `out`, in the C++ `ShareHeader` layout.
    pub fn share(&mut self, range: SegmentRange, out: &mut Vec<u8>) -> Result<SegmentRange> {
        if self.handle_type == ShareableHandleType::Unspecified {
            return Err(AllocError::InvalidArgument(
                "Cannot share an expandable_segments allocation: IPC handles are disabled. Set \
                 TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC=1 or disable expandable_segments for cross-process tensors."
                    .into(),
            ));
        }
        let begin = self.segment_left(range.ptr);
        let end = self.segment_right(range.ptr + range.size);
        let pid = std::process::id() as i32;
        out.extend_from_slice(&pid.to_ne_bytes());
        out.extend_from_slice(&0u32.to_ne_bytes());
        out.extend_from_slice(&(self.segment_size as u64).to_ne_bytes());
        out.extend_from_slice(&((end - begin) as u64).to_ne_bytes());
        out.extend_from_slice(&(self.handle_type as i32).to_ne_bytes());
        out.extend_from_slice(&0u32.to_ne_bytes());
        for i in begin..end {
            let h = self.handles[i].as_mut().expect("shared page must be mapped");
            if h.shareable.is_none() {
                h.shareable = Some(self.backend.mem_export(h.handle, self.handle_type)?);
            }
            match h.shareable.as_ref().unwrap() {
                ExportedHandle::PosixFd(fd) => out.extend_from_slice(&fd.to_ne_bytes()),
                ExportedHandle::Fabric(bytes) => out.extend_from_slice(bytes),
            }
        }
        Ok(self.range_from_handles(begin, end))
    }

    /// Rebuilds a segment shared by another process from the bytes
    /// [`share`](Self::share) produced. Returns the segment and the number of
    /// bytes consumed.
    pub fn from_shared(
        backend: Arc<dyn Backend>,
        device: DeviceIndex,
        peers: Vec<DeviceIndex>,
        buf: &[u8],
    ) -> Result<(Self, usize)> {
        let bad = || AllocError::InvalidArgument("malformed expandable segment IPC handle".into());
        if buf.len() < SHARE_HEADER_LEN {
            return Err(bad());
        }
        let pid = i32::from_ne_bytes(buf[0..4].try_into().unwrap());
        let segment_size = u64::from_ne_bytes(buf[8..16].try_into().unwrap()) as usize;
        let num_handles = u64::from_ne_bytes(buf[16..24].try_into().unwrap()) as usize;
        let ty = ShareableHandleType::from_i32(i32::from_ne_bytes(buf[24..28].try_into().unwrap())).ok_or_else(bad)?;
        if num_handles == 0 {
            return Err(AllocError::InvalidArgument("IPC share header describes an empty expandable segment".into()));
        }
        let handle_len = match ty {
            ShareableHandleType::PosixFd => 4,
            ShareableHandleType::Fabric => 64,
            ShareableHandleType::Unspecified => {
                return Err(AllocError::InvalidArgument(format!(
                    "Unsupported expandable_segments IPC handle type 0 on device {device}"
                )))
            }
        };
        let total = SHARE_HEADER_LEN + handle_len * num_handles;
        if buf.len() < total {
            return Err(bad());
        }
        let mut segment =
            ExpandableSegment::new(backend.clone(), device, None, segment_size, num_handles, peers, None)?;
        for i in 0..num_handles {
            let raw = &buf[SHARE_HEADER_LEN + i * handle_len..SHARE_HEADER_LEN + (i + 1) * handle_len];
            let exported = match ty {
                ShareableHandleType::PosixFd => ExportedHandle::PosixFd(i32::from_ne_bytes(raw.try_into().unwrap())),
                _ => ExportedHandle::Fabric(raw.to_vec()),
            };
            let handle = backend.mem_import(device, pid, &exported)?;
            segment.handles.push(Some(Handle { handle, shareable: None, mapped: false }));
        }
        segment.map_and_set_access(0, num_handles)?;
        Ok((segment, total))
    }

    /// Unmaps everything and frees the address reservation. Idempotent.
    pub fn release(&mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        for (begin, end) in self.allocated_ranges() {
            self.unmap_handles(begin, end)?;
        }
        self.backend.mem_address_free(self.ptr, self.size())?;
        self.released = true;
        RESERVED_BYTES.fetch_sub(self.size(), Ordering::Relaxed);
        SEGMENT_COUNT.fetch_sub(1, Ordering::Relaxed);
        Ok(())
    }

    fn set_access(&self, device: DeviceIndex, begin: usize, end: usize) -> BackendResult<()> {
        self.backend.mem_set_access(self.ptr + begin * self.segment_size, (end - begin) * self.segment_size, device)
    }

    fn map_and_set_access(&mut self, begin: usize, end: usize) -> Result<()> {
        for i in begin..end {
            let h = self.handles[i].as_mut().expect("page to map has a handle");
            self.backend.mem_map(self.ptr + i * self.segment_size, self.segment_size, h.handle)?;
            h.mapped = true;
        }
        self.mapped_size += (end - begin) * self.segment_size;
        self.set_access(self.device, begin, end)?;
        for &p in &self.peers {
            self.set_access(p, begin, end)?;
        }
        Ok(())
    }

    fn unmap_handles(&mut self, begin: usize, end: usize) -> Result<()> {
        // Unlike cudaFree, unmapping does not synchronize, so wait for the
        // work that may still use the memory.
        match self.stream {
            Some(s) => self.backend.stream_synchronize(self.device, s)?,
            None => self.backend.device_synchronize(self.device)?,
        }
        for i in begin..end {
            let h = self.handles[i].take().expect("page to unmap has a handle");
            if h.mapped {
                self.backend.mem_unmap(self.ptr + self.segment_size * i, self.segment_size)?;
            }
            if let Some(exported) = h.shareable {
                self.backend.release_exported(exported);
            }
            self.backend.mem_release(h.handle)?;
        }
        self.trim_handles();
        Ok(())
    }

    fn trim_handles(&mut self) {
        while matches!(self.handles.last(), Some(None)) {
            self.handles.pop();
        }
    }

    /// Maximal runs `[begin, end)` of pages with handles.
    fn allocated_ranges(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut start = None;
        for (i, h) in self.handles.iter().enumerate() {
            match (h.is_some(), start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    out.push((s, i));
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            out.push((s, self.handles.len()));
        }
        out
    }

    /// Page-sized runs currently mapped, as (offset from base, length).
    pub fn mapped_ranges(&self) -> Vec<(usize, usize)> {
        self.allocated_ranges().into_iter().map(|(b, e)| (b * self.segment_size, (e - b) * self.segment_size)).collect()
    }
}

impl Drop for ExpandableSegment {
    fn drop(&mut self) {
        if let Err(e) = self.release() {
            crate::log::error(&format!("rust-cca: failed to release expandable segment {:#x}: {e}", self.ptr));
        }
    }
}
