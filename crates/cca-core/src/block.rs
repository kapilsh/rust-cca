//! Blocks and the arena that owns them.
//!
//! The C++ allocator links `Block`s through raw `prev`/`next` pointers and
//! keeps raw pointers in several ordered sets. Here every block lives in a
//! [`BlockArena`] and is named by a generational [`BlockId`]: a stale id is
//! caught on use instead of reading freed memory, and the sets hold plain
//! keys.

use std::ops::{Index, IndexMut};

use crate::hash::HashSet;
use crate::pool::PoolId;
use crate::types::{CaptureId, Context, DeviceIndex, Stream, StreamHandle};

/// Generational handle to a [`Block`] in a [`BlockArena`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct BlockId {
    index: u32,
    generation: u32,
}

impl BlockId {
    /// Sorts before every real id; used to build search keys.
    pub(crate) const MIN: BlockId = BlockId { index: 0, generation: 0 };
    /// Sorts after every real id; used to build search keys.
    pub(crate) const MAX: BlockId = BlockId { index: u32::MAX, generation: u32::MAX };
}

/// Id of an expandable segment owned by a device allocator.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct SegmentId(pub(crate) u64);

/// Which ordered set of its pool a block is in. Keys are derived from block
/// fields, so a block must leave its set before those fields change; this is
/// tracked to catch violations.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Membership {
    /// Allocated, waiting on events, or in transit.
    #[default]
    None,
    /// In `blocks` and `blocks_by_addr`: free and mapped.
    Free,
    /// In `unmapped`: an expandable segment range without physical memory.
    Unmapped,
}

/// A range of device memory: a whole segment, or a piece of a split one.
pub(crate) struct Block {
    pub device: DeviceIndex,
    /// Stream the block was allocated for; only reused on this stream.
    pub stream: StreamHandle,
    /// Capture in which this allocation was made, 0 if none.
    pub capture_id: CaptureId,
    /// Other streams the block was used on (`recordStream`).
    pub stream_uses: HashSet<Stream>,
    pub registration_counter: i32,
    pub size: usize,
    /// Size originally requested by the client.
    pub requested_size: usize,
    pub pool: PoolId,
    pub ptr: usize,
    pub allocated: bool,
    /// Whether stats.oversize_allocations / oversize_segments count this
    /// block; `max_split_size` can change between increase and decrease.
    pub oversize_allocation: bool,
    pub oversize_segment: bool,
    /// Whether physical memory backs the range. Always true outside
    /// expandable segments.
    pub mapped: bool,
    pub prev: Option<BlockId>,
    pub next: Option<BlockId>,
    /// Outstanding events from other streams' uses.
    pub event_count: u32,
    /// Pool's get_free_blocks_call_count when the block became free.
    pub gc_count_base: i64,
    /// Device free clock when the block became free (default pools only).
    pub free_tick: i64,
    pub context_when_allocated: Option<Context>,
    /// Set on the first block of a segment: where the segment was created.
    pub context_when_segment_allocated: Option<Context>,
    pub expandable_segment: Option<SegmentId>,
    pub(crate) membership: Membership,
}

impl Block {
    pub fn new(device: DeviceIndex, stream: StreamHandle, size: usize, pool: PoolId, ptr: usize) -> Self {
        Block {
            device,
            stream,
            capture_id: 0,
            stream_uses: HashSet::default(),
            registration_counter: -1,
            size,
            requested_size: 0,
            pool,
            ptr,
            allocated: false,
            oversize_allocation: false,
            oversize_segment: false,
            mapped: true,
            prev: None,
            next: None,
            event_count: 0,
            gc_count_base: 0,
            free_tick: 0,
            context_when_allocated: None,
            context_when_segment_allocated: None,
            expandable_segment: None,
            membership: Membership::None,
        }
    }

    pub fn is_split(&self) -> bool {
        self.prev.is_some() || self.next.is_some()
    }

    /// Free, with no pending uses on other streams.
    pub fn is_reusable(&self) -> bool {
        !self.allocated && self.event_count == 0 && self.stream_uses.is_empty()
    }

    pub fn end(&self) -> usize {
        self.ptr + self.size
    }
}

struct Slot {
    generation: u32,
    block: Option<Block>,
}

/// Owner of all blocks of one device allocator.
#[derive(Default)]
pub(crate) struct BlockArena {
    slots: Vec<Slot>,
    vacant: Vec<u32>,
    live: usize,
}

impl BlockArena {
    pub fn insert(&mut self, block: Block) -> BlockId {
        self.live += 1;
        if let Some(index) = self.vacant.pop() {
            let slot = &mut self.slots[index as usize];
            debug_assert!(slot.block.is_none());
            slot.block = Some(block);
            BlockId { index, generation: slot.generation }
        } else {
            let index = u32::try_from(self.slots.len()).expect("too many blocks");
            // Generation 0 is reserved for BlockId::MIN.
            self.slots.push(Slot { generation: 1, block: Some(block) });
            BlockId { index, generation: 1 }
        }
    }

    pub fn remove(&mut self, id: BlockId) -> Block {
        let slot = &mut self.slots[id.index as usize];
        assert_eq!(slot.generation, id.generation, "stale block id {id:?}");
        let block = slot.block.take().unwrap_or_else(|| panic!("block {id:?} already removed"));
        debug_assert_eq!(block.membership, Membership::None, "removing a block still in a pool set");
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.vacant.push(id.index);
        self.live -= 1;
        block
    }

    pub fn get(&self, id: BlockId) -> Option<&Block> {
        let slot = self.slots.get(id.index as usize)?;
        (slot.generation == id.generation).then_some(slot.block.as_ref()).flatten()
    }

    pub fn contains(&self, id: BlockId) -> bool {
        self.get(id).is_some()
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn iter(&self) -> impl Iterator<Item = (BlockId, &Block)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.block.as_ref().map(|b| (BlockId { index: i as u32, generation: s.generation }, b)))
    }
}

impl Index<BlockId> for BlockArena {
    type Output = Block;
    fn index(&self, id: BlockId) -> &Block {
        self.get(id).unwrap_or_else(|| panic!("invalid block id {id:?}"))
    }
}

impl IndexMut<BlockId> for BlockArena {
    fn index_mut(&mut self, id: BlockId) -> &mut Block {
        let slot = &mut self.slots[id.index as usize];
        assert_eq!(slot.generation, id.generation, "stale block id {id:?}");
        slot.block.as_mut().unwrap_or_else(|| panic!("invalid block id {id:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MempoolId;

    fn blk(size: usize) -> Block {
        Block::new(0, StreamHandle(0), size, PoolId { mempool: MempoolId::DEFAULT, small: false }, 0x1000)
    }

    #[test]
    fn ids_are_generational() {
        let mut a = BlockArena::default();
        let x = a.insert(blk(1));
        a.remove(x);
        let y = a.insert(blk(2));
        assert_ne!(x, y, "slot reuse must change the generation");
        assert!(a.get(x).is_none());
        assert_eq!(a[y].size, 2);
        assert_eq!(a.len(), 1);
    }

    #[test]
    #[should_panic(expected = "stale block id")]
    fn stale_id_panics() {
        let mut a = BlockArena::default();
        let x = a.insert(blk(1));
        a.remove(x);
        a.insert(blk(2));
        let _ = &mut a[x];
    }
}
