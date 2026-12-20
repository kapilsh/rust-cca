//! CUDA graph capture bookkeeping (`c10/cuda/CUDAGraphMemory.cpp`).
//!
//! Counts the captures active on a device, so eager callers never query
//! the driver, and tracks conditional captures: which capture made each
//! allocation, which stream a child capture's allocations may be reused on,
//! and frees that happen in a capture unrelated to the allocation's.

use crate::backend::{Backend, CaptureStatus};
use crate::block::BlockId;
use crate::error::Result;
use crate::hash::{HashMap, HashSet};
use crate::types::{CaptureId, DeviceIndex, StreamHandle};

/// Registration of a capture with its place in a conditional capture tree
/// (`CaptureRegistration`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaptureRegistration {
    pub capture_id: CaptureId,
    pub parent_capture_id: Option<CaptureId>,
    /// Conditional captures only: the child's primary stream and the parent
    /// stream its conditional node was inserted on.
    pub primary_stream: StreamHandle,
    pub parent_dependency_stream: StreamHandle,
}

/// The capture state of an allocation request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocationContext {
    pub is_capturing: bool,
    pub tracked_capture_id: Option<CaptureId>,
}

#[derive(Clone, Copy, Debug)]
struct CaptureTreeNode {
    parent_capture_id: Option<CaptureId>,
    root_capture_id: CaptureId,
    primary_stream: StreamHandle,
    invalid_capture_free_count: usize,
}

#[derive(Default, Debug)]
pub(crate) struct CaptureTracker {
    active_captures: i32,
    capture_tree: HashMap<CaptureId, CaptureTreeNode>,
    reuse_stream_aliases: HashMap<StreamHandle, StreamHandle>,
    block_allocation_captures: HashMap<BlockId, CaptureId>,
}

impl CaptureTracker {
    pub fn has_active_captures(&self) -> bool {
        self.active_captures != 0
    }

    pub fn capture_begin(&mut self) {
        self.active_captures += 1;
    }

    pub fn capture_begin_registered(&mut self, reg: &CaptureRegistration) {
        assert_ne!(reg.capture_id, 0);
        assert!(!self.capture_tree.contains_key(&reg.capture_id), "capture registered twice");
        let mut root = reg.capture_id;
        if let Some(parent) = reg.parent_capture_id {
            let p = self.capture_tree.get(&parent).expect("Conditional capture parent is not active");
            root = p.root_capture_id;
        }
        self.capture_tree.insert(
            reg.capture_id,
            CaptureTreeNode {
                parent_capture_id: reg.parent_capture_id,
                root_capture_id: root,
                primary_stream: reg.primary_stream,
                invalid_capture_free_count: 0,
            },
        );
        self.capture_begin();
        if reg.parent_capture_id.is_some() {
            let alias = self.reuse_stream(reg.parent_dependency_stream);
            self.reuse_stream_aliases.insert(reg.primary_stream, alias);
        }
    }

    pub fn capture_end(&mut self) {
        assert!(self.active_captures > 0, "captureEnd called with no active capture");
        self.active_captures -= 1;
    }

    /// Ends a registered capture; returns the invalid frees it observed.
    pub fn capture_end_registered(&mut self, capture_id: CaptureId) -> usize {
        let ended = *self.capture_tree.get(&capture_id).expect("Capture is not registered or has already ended");
        if let Some(parent) = ended.parent_capture_id {
            assert!(self.capture_tree.contains_key(&parent), "Conditional capture parent is not active");
            // Surviving child allocations now belong to the enclosing capture.
            for owner in self.block_allocation_captures.values_mut() {
                if *owner == capture_id {
                    *owner = parent;
                }
            }
            self.capture_tree.get_mut(&parent).unwrap().invalid_capture_free_count += ended.invalid_capture_free_count;
            self.reuse_stream_aliases.remove(&ended.primary_stream);
            self.capture_tree.remove(&capture_id);
            self.capture_end();
        } else {
            let erased = self.erase_capture_tree(ended.root_capture_id);
            assert!(self.active_captures >= erased);
            self.active_captures -= erased;
        }
        ended.invalid_capture_free_count
    }

    pub fn allocation_context(
        &self,
        backend: &dyn Backend,
        device: DeviceIndex,
        stream: StreamHandle,
    ) -> Result<AllocationContext> {
        let info = backend.stream_capture_info(device, stream)?;
        let mut ctx = AllocationContext { is_capturing: info.status != CaptureStatus::None, tracked_capture_id: None };
        if info.status == CaptureStatus::Active && self.capture_tree.contains_key(&info.id) {
            ctx.tracked_capture_id = Some(info.id);
        }
        Ok(ctx)
    }

    /// The stream whose free blocks an allocation on `stream` may reuse.
    pub fn reuse_stream(&self, stream: StreamHandle) -> StreamHandle {
        self.reuse_stream_aliases.get(&stream).copied().unwrap_or(stream)
    }

    pub fn record_allocation(&mut self, block: BlockId, ctx: &AllocationContext) {
        if let Some(id) = ctx.tracked_capture_id {
            self.block_allocation_captures.insert(block, id);
        }
    }

    pub fn record_free(
        &mut self,
        backend: &dyn Backend,
        device: DeviceIndex,
        block: BlockId,
        free_stream: StreamHandle,
    ) -> Result<()> {
        assert!(self.has_active_captures());
        let Some(&alloc_capture) = self.block_allocation_captures.get(&block) else {
            return Ok(());
        };
        let free_ctx = self.allocation_context(backend, device, free_stream)?;
        if let Some(free_capture) = free_ctx.tracked_capture_id {
            if let (Some(a), Some(f)) = (self.capture_tree.get(&alloc_capture), self.capture_tree.get(&free_capture)) {
                if a.root_capture_id == f.root_capture_id
                    && !self.is_free_in_allocation_capture_or_ancestor(alloc_capture, free_capture)
                {
                    self.capture_tree.get_mut(&free_capture).unwrap().invalid_capture_free_count += 1;
                }
            }
        }
        self.block_allocation_captures.remove(&block);
        Ok(())
    }

    fn is_free_in_allocation_capture_or_ancestor(&self, mut alloc: CaptureId, free: CaptureId) -> bool {
        loop {
            if alloc == free {
                return true;
            }
            match self.capture_tree.get(&alloc).and_then(|n| n.parent_capture_id) {
                Some(parent) => alloc = parent,
                None => return false,
            }
        }
    }

    fn erase_capture_tree(&mut self, root: CaptureId) -> i32 {
        let ids: HashSet<CaptureId> =
            self.capture_tree.iter().filter(|(_, n)| n.root_capture_id == root).map(|(&id, _)| id).collect();
        for id in &ids {
            let node = self.capture_tree.remove(id).unwrap();
            self.reuse_stream_aliases.remove(&node.primary_stream);
        }
        self.block_allocation_captures.retain(|_, c| !ids.contains(c));
        ids.len() as i32
    }
}
