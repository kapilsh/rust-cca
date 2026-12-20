//! Freeing blocks, cross-stream event tracking and frees deferred by graph
//! capture.

use std::collections::VecDeque;

use crate::backend::CaptureStatus;
use crate::block::BlockId;
use crate::device::state::DeviceState;
use crate::error::{ensure, Result};
use crate::hash::HashSet;
use crate::trace::TraceAction;
use crate::types::{Context, GraphHandle, GraphNode, MempoolId, Stream, StreamHandle};

impl DeviceState {
    /// Client free of an allocated block. The block returns to its pool now,
    /// or once the other streams that used it are done.
    pub fn free_locked(&mut self, id: BlockId, context: &Option<Context>) -> Result<()> {
        if self.capture_tracker.has_active_captures() {
            let stream = self.hooks.current_stream(self.device);
            let backend = self.backend.clone();
            self.capture_tracker.record_free(&*backend, self.device, id, stream)?;
        }
        let b = &mut self.blocks[id];
        ensure!(b.allocated, "freeing block {id:?} that is not allocated");
        b.allocated = false;
        let (ptr, size, requested, pool, oversize) = (b.ptr, b.size, b.requested_size, b.pool, b.oversize_allocation);
        let ctx = context.clone().or_else(|| b.context_when_allocated.clone());
        let types = Self::stat_types(pool);
        types.decrease(&mut self.stats.allocation, 1);
        types.decrease(&mut self.stats.allocated_bytes, size);
        self.trace_block(TraceAction::FreeRequested, id, requested, ctx);
        if oversize {
            self.stats.oversize_allocations.decrease(1);
        }

        if !self.blocks[id].stream_uses.is_empty() {
            if self.is_capture_context()? {
                // Event queries are illegal during capture: free when it ends,
                // or earlier if the graph proves the uses complete.
                let markers = if self.config.graph_capture_record_stream_reuse() {
                    self.record_free_markers(id)?
                } else {
                    Vec::new()
                };
                self.deferred_blocks.entry(id).or_insert(markers);
            } else {
                self.insert_events(id)?;
            }
        } else {
            self.free_block(id, context);
        }
        self.report_usage(ptr, -(size as i64));
        Ok(())
    }

    /// Returns a block with no pending uses to its pool, merging it with
    /// free neighbours.
    pub fn free_block(&mut self, id: BlockId, context: &Option<Context>) {
        let b = &self.blocks[id];
        assert!(b.is_reusable(), "free_block on a busy block");
        let ctx = context.clone().or_else(|| b.context_when_allocated.clone());
        let (requested, original_size, pool) = (b.requested_size, b.size, b.pool);
        let neighbours = [b.prev, b.next];
        self.trace_block(TraceAction::FreeCompleted, id, requested, ctx);
        self.blocks[id].context_when_allocated = None;
        // Capture-time stream uses only matter while the free is pending.
        self.block_to_cudagraph_stream_uses.remove(&id);

        let mut net_blocks: i64 = 0;
        let mut net_bytes: i64 = 0;
        for n in neighbours {
            let subsumed = self.try_merge_blocks(id, n);
            if subsumed > 0 {
                net_blocks -= 1;
                net_bytes -= subsumed as i64;
            }
        }
        self.active_blocks.remove(&id);
        self.insert_free(id);
        let b = &self.blocks[id];
        if b.is_split() {
            net_blocks += 1;
            net_bytes += b.size as i64;
        }
        let expandable = b.expandable_segment.is_some();
        let types = Self::stat_types(pool);
        let s = &mut self.stats;
        // Whole free pages of expandable segments can always be released, so
        // they are not counted as inactive split memory.
        if !expandable {
            match net_blocks.signum() {
                1 => types.increase(&mut s.inactive_split, net_blocks as usize),
                -1 => types.decrease(&mut s.inactive_split, (-net_blocks) as usize),
                _ => {}
            }
            match net_bytes.signum() {
                1 => types.increase(&mut s.inactive_split_bytes, net_bytes as usize),
                -1 => types.decrease(&mut s.inactive_split_bytes, (-net_bytes) as usize),
                _ => {}
            }
        }
        types.decrease(&mut s.active, 1);
        types.decrease(&mut s.active_bytes, original_size);
        types.decrease(&mut s.requested_bytes, requested);
    }

    /// Records an event on every stream that used the block; the block is
    /// freed once all of them complete.
    pub fn insert_events(&mut self, id: BlockId) -> Result<()> {
        let streams: Vec<Stream> = self.blocks[id].stream_uses.drain().collect();
        for stream in streams {
            let event = self.event_pool.get(stream.device)?;
            self.backend.event_record(event.handle, stream)?;
            self.blocks[id].event_count += 1;
            self.cuda_events.entry(stream).or_default().push_back((event, id));
        }
        Ok(())
    }

    /// Frees blocks whose events completed. Events of one stream complete in
    /// order, so each stream's queue is scanned until the first busy one.
    pub fn process_events(&mut self, context: &Option<Context>) -> Result<()> {
        self.insert_events_deferred_until_no_capture(context)?;
        let streams: Vec<Stream> = self.cuda_events.keys().copied().collect();
        for stream in streams {
            while let Some((event, block)) = self.cuda_events.get(&stream).and_then(|q| q.front()) {
                let (handle, block) = (event.handle, *block);
                if !self.backend.event_query(handle)? {
                    break;
                }
                self.cuda_events.get_mut(&stream).unwrap().pop_front();
                self.complete_event(block, context);
            }
            if self.cuda_events.get(&stream).is_some_and(VecDeque::is_empty) {
                self.cuda_events.remove(&stream);
            }
        }
        Ok(())
    }

    fn complete_event(&mut self, block: BlockId, context: &Option<Context>) {
        let b = &mut self.blocks[block];
        b.event_count -= 1;
        if b.event_count == 0 {
            self.free_block(block, context);
        }
    }

    /// Waits for every outstanding event (of `pool` only, if given) and
    /// frees the blocks they held.
    pub fn synchronize_and_free_events(&mut self, context: &Option<Context>, pool: Option<MempoolId>) -> Result<()> {
        self.stats.num_sync_all_streams += 1;
        ensure!(!self.is_capture_context()?, "synchronize_and_free_events during capture");
        self.insert_events_deferred_until_no_capture(context)?;
        let streams: Vec<Stream> = self.cuda_events.keys().copied().collect();
        for stream in streams {
            let queue = self.cuda_events.remove(&stream).unwrap_or_default();
            let mut kept = VecDeque::new();
            for (event, block) in queue {
                if pool.is_some_and(|p| self.blocks[block].pool.mempool != p) {
                    kept.push_back((event, block));
                    continue;
                }
                self.backend.event_synchronize(event.handle)?;
                drop(event);
                self.complete_event(block, context);
            }
            if !kept.is_empty() {
                self.cuda_events.insert(stream, kept);
            }
        }
        Ok(())
    }

    /// Drops the stream uses recorded during capture: the capture's end
    /// guarantees they completed.
    pub fn remove_cudagraph_stream_uses(&mut self, id: BlockId) {
        if let Some(captured) = self.block_to_cudagraph_stream_uses.remove(&id) {
            self.blocks[id].stream_uses.retain(|s| !captured.contains(s));
        }
    }

    /// After capture: blocks whose free was deferred get events for their
    /// pre-capture stream uses, or are freed right away.
    pub fn insert_events_deferred_until_no_capture(&mut self, context: &Option<Context>) -> Result<()> {
        if self.deferred_blocks.is_empty() {
            return Ok(());
        }
        let deferred: Vec<BlockId> = std::mem::take(&mut self.deferred_blocks).into_keys().collect();
        for id in deferred {
            debug_assert!(!self.blocks[id].stream_uses.is_empty());
            self.remove_cudagraph_stream_uses(id);
            self.insert_events(id)?;
            if self.blocks[id].event_count == 0 {
                self.free_block(id, context);
            }
        }
        Ok(())
    }

    /// The capture graph's current terminal nodes on every stream that used
    /// the block: the block's last uses. Empty if any of those streams is not
    /// capturing, which defers the free to the end of capture.
    pub fn record_free_markers(&mut self, id: BlockId) -> Result<Vec<GraphNode>> {
        let b = &self.blocks[id];
        let streams: Vec<StreamHandle> =
            std::iter::once(b.stream).chain(b.stream_uses.iter().map(|s| s.handle)).collect();
        let mut markers = HashSet::default();
        let mut graph: Option<GraphHandle> = None;
        for s in streams {
            let info = self.backend.stream_capture_info(self.device, s)?;
            if info.status == CaptureStatus::None {
                return Ok(Vec::new());
            }
            ensure!(graph.is_none_or(|g| g == info.graph), "All streams in the same capture should agree on the graph");
            graph = Some(info.graph);
            markers.extend(info.terminals);
        }
        Ok(markers.into_iter().collect())
    }

    /// Frees deferred blocks of `stream` whose free markers precede every
    /// current terminal node of the capture: all later captured work runs
    /// after their last use.
    pub fn free_safe_blocks_in_capture(&mut self, context: &Option<Context>, stream: StreamHandle) -> Result<()> {
        let info = self.backend.stream_capture_info(self.device, stream)?;
        if info.status == CaptureStatus::None || info.terminals.is_empty() {
            return Ok(());
        }
        if !self.graph_reuse_context.contains_key(&info.id) {
            let pool = self.allocation_scopes.iter().rev().find(|(_, scope)| (scope.filter)(stream)).map(|(id, _)| *id);
            let Some(pool) = pool else {
                return Err(crate::error::AllocError::Internal("Could not find memory pool id for capture.".into()));
            };
            ensure!(self.pools.private.contains_key(&pool), "Could not find graph pool for capture.");
            self.graph_reuse_context.insert(info.id, Default::default());
            self.mempool_to_capture_id.insert(pool, info.id);
        }

        // Reverse DFS from the terminals; nodes seen before stay seen.
        let backend = self.backend.clone();
        let visited = self.graph_reuse_context.get_mut(&info.id).unwrap().visited.entry(stream).or_default();
        let mut stack: Vec<GraphNode> = info.terminals.clone();
        while let Some(node) = stack.pop() {
            if visited.insert(node) {
                stack.extend(backend.graph_node_dependencies(node)?);
            }
        }
        let visited = &self.graph_reuse_context[&info.id].visited[&stream];
        let reusable: Vec<BlockId> = self
            .deferred_blocks
            .iter()
            .filter(|(b, markers)| {
                !markers.is_empty() && self.blocks[**b].stream == stream && markers.iter().all(|m| visited.contains(m))
            })
            .map(|(b, _)| *b)
            .collect();
        for id in reusable {
            // The graph orders the uses; no events needed.
            self.blocks[id].stream_uses.clear();
            self.free_block(id, context);
            self.deferred_blocks.remove(&id);
        }
        Ok(())
    }
}
