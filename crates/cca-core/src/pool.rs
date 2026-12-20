//! Pools of free blocks (`BlockPool`) and private pools (`PrivatePool`).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;
use std::sync::Arc;

use crate::block::{Block, BlockId, Membership};
use crate::hooks::PoolAllocator;
use crate::types::{MempoolId, StreamHandle};

/// Names one of a device's block pools.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct PoolId {
    /// `MempoolId::DEFAULT` for the default pools.
    pub mempool: MempoolId,
    /// Small (<= 1 MiB requests, 2 MiB segments) or large.
    pub small: bool,
}

impl PoolId {
    pub fn is_private(self) -> bool {
        !self.mempool.is_default()
    }
}

/// Best-fit order: stream, then size, then registration order, then address.
pub(crate) type SizeKey = (StreamHandle, usize, i32, usize, BlockId);
/// Address order within a stream.
pub(crate) type AddrKey = (StreamHandle, usize, BlockId);

/// The free blocks of one size class of one pool.
pub(crate) struct BlockPool {
    pub id: PoolId,
    /// Free, mapped blocks in best-fit order.
    pub blocks: BTreeSet<SizeKey>,
    /// The same blocks in address order.
    pub blocks_by_addr: BTreeSet<AddrKey>,
    /// Unmapped ranges of expandable segments.
    pub unmapped: BTreeSet<AddrKey>,
    /// Number of get_free_block calls, the clock for garbage collection ages.
    pub get_free_blocks_call_count: i64,
    /// Whether frees advance the device free clock (default pools only).
    pub tracks_free_clock: bool,
}

impl BlockPool {
    pub fn new(id: PoolId) -> Self {
        BlockPool {
            id,
            blocks: BTreeSet::new(),
            blocks_by_addr: BTreeSet::new(),
            unmapped: BTreeSet::new(),
            get_free_blocks_call_count: 0,
            tracks_free_clock: !id.is_private(),
        }
    }

    pub fn size_key(id: BlockId, b: &Block) -> SizeKey {
        (b.stream, b.size, b.registration_counter, b.ptr, id)
    }

    pub fn addr_key(id: BlockId, b: &Block) -> AddrKey {
        (b.stream, b.ptr, id)
    }

    /// Adds a free block, stamping its garbage-collection base and free tick.
    pub fn insert_free(&mut self, id: BlockId, b: &mut Block, free_clock: &mut i64) -> bool {
        debug_assert_eq!(b.pool, self.id);
        assert_eq!(b.membership, Membership::None, "block {id:?} is already in a pool set");
        b.gc_count_base = self.get_free_blocks_call_count;
        if self.tracks_free_clock {
            *free_clock += 1;
            b.free_tick = *free_clock;
        }
        let inserted = self.blocks.insert(Self::size_key(id, b));
        let inserted_by_addr = self.blocks_by_addr.insert(Self::addr_key(id, b));
        assert_eq!(inserted, inserted_by_addr);
        b.membership = Membership::Free;
        inserted
    }

    pub fn erase_free(&mut self, id: BlockId, b: &mut Block) -> bool {
        let erased = self.blocks.remove(&Self::size_key(id, b));
        let erased_by_addr = self.blocks_by_addr.remove(&Self::addr_key(id, b));
        assert_eq!(erased, erased_by_addr);
        if erased {
            debug_assert_eq!(b.membership, Membership::Free);
            b.membership = Membership::None;
        }
        erased
    }

    pub fn insert_unmapped(&mut self, id: BlockId, b: &mut Block) -> bool {
        assert_eq!(b.membership, Membership::None, "block {id:?} is already in a pool set");
        debug_assert!(!b.mapped);
        let inserted = self.unmapped.insert(Self::addr_key(id, b));
        b.membership = Membership::Unmapped;
        inserted
    }

    pub fn erase_unmapped(&mut self, id: BlockId, b: &mut Block) -> bool {
        let erased = self.unmapped.remove(&Self::addr_key(id, b));
        if erased {
            debug_assert_eq!(b.membership, Membership::Unmapped);
            b.membership = Membership::None;
        }
        erased
    }

    /// Free blocks of `stream` with size >= `size`, smallest first
    /// (`blocks.lower_bound(search_key)`), stopping at the stream boundary.
    pub fn best_fit_from(&self, stream: StreamHandle, size: usize) -> impl Iterator<Item = &SizeKey> + '_ {
        self.blocks
            .range((Bound::Included((stream, size, i32::MIN, 0, BlockId::MIN)), Bound::Unbounded))
            .take_while(move |k| k.0 == stream)
    }

    /// The free block with the highest address <= `addr` on `stream`.
    pub fn free_block_at_or_before(&self, stream: StreamHandle, addr: usize) -> Option<BlockId> {
        self.blocks_by_addr.range(..=(stream, addr, BlockId::MAX)).next_back().filter(|k| k.0 == stream).map(|k| k.2)
    }

    /// The unmapped range with the highest address <= `addr` on `stream`.
    pub fn unmapped_at_or_before(&self, stream: StreamHandle, addr: usize) -> Option<BlockId> {
        self.unmapped.range(..=(stream, addr, BlockId::MAX)).next_back().filter(|k| k.0 == stream).map(|k| k.2)
    }

    /// Unmapped ranges of `stream`, lowest address first.
    pub fn unmapped_of_stream(&self, stream: StreamHandle) -> impl Iterator<Item = BlockId> + '_ {
        self.unmapped.range((stream, 0, BlockId::MIN)..).take_while(move |k| k.0 == stream).map(|k| k.2)
    }

    pub fn free_block_ids(&self) -> Vec<BlockId> {
        self.blocks.iter().map(|k| k.4).collect()
    }

    pub fn total_free_bytes(&self) -> usize {
        self.blocks.iter().map(|k| k.1).sum()
    }
}

/// A pool used by a CUDA graph capture or a `MemPool`. Its blocks are never
/// handed to allocations outside the pool.
pub(crate) struct PrivatePool {
    /// Number of graphs / MemPools using the pool.
    pub use_count: i32,
    /// Segments obtained for this pool and not yet released. The pool can
    /// be deleted once this and `use_count` are zero.
    pub cuda_malloc_count: i32,
    /// Whether the pool ever mapped expandable segment memory. Then
    /// `cuda_malloc_count` no longer counts segments: as in C++, each
    /// expandable allocation adds one and each unmap removes one.
    pub used_expandable: bool,
    pub allocator: Option<Arc<dyn PoolAllocator>>,
    pub large: BlockPool,
    pub small: BlockPool,
}

impl PrivatePool {
    pub fn new(id: MempoolId, allocator: Option<Arc<dyn PoolAllocator>>) -> Self {
        PrivatePool {
            use_count: 1,
            cuda_malloc_count: 0,
            used_expandable: false,
            allocator,
            large: BlockPool::new(PoolId { mempool: id, small: false }),
            small: BlockPool::new(PoolId { mempool: id, small: true }),
        }
    }
}

/// All block pools of one device.
pub(crate) struct Pools {
    pub large: BlockPool,
    pub small: BlockPool,
    /// Ordered for deterministic iteration.
    pub private: BTreeMap<MempoolId, PrivatePool>,
}

impl Default for Pools {
    fn default() -> Self {
        Pools {
            large: BlockPool::new(PoolId { mempool: MempoolId::DEFAULT, small: false }),
            small: BlockPool::new(PoolId { mempool: MempoolId::DEFAULT, small: true }),
            private: BTreeMap::new(),
        }
    }
}

impl Pools {
    pub fn get(&self, id: PoolId) -> &BlockPool {
        if id.mempool.is_default() {
            if id.small {
                &self.small
            } else {
                &self.large
            }
        } else {
            let pp = self.private.get(&id.mempool).unwrap_or_else(|| panic!("no private pool {:?}", id.mempool));
            if id.small {
                &pp.small
            } else {
                &pp.large
            }
        }
    }

    pub fn get_mut(&mut self, id: PoolId) -> &mut BlockPool {
        if id.mempool.is_default() {
            if id.small {
                &mut self.small
            } else {
                &mut self.large
            }
        } else {
            let pp = self.private.get_mut(&id.mempool).unwrap_or_else(|| panic!("no private pool {:?}", id.mempool));
            if id.small {
                &mut pp.small
            } else {
                &mut pp.large
            }
        }
    }

    pub fn owner(&self, id: PoolId) -> Option<&PrivatePool> {
        self.private.get(&id.mempool)
    }

    pub fn owner_mut(&mut self, id: PoolId) -> Option<&mut PrivatePool> {
        self.private.get_mut(&id.mempool)
    }

    /// The custom allocator backing the pool, if any.
    pub fn custom_allocator(&self, id: PoolId) -> Option<Arc<dyn PoolAllocator>> {
        self.owner(id).and_then(|p| p.allocator.clone())
    }

    /// Every block pool, default ones first.
    pub fn all(&self) -> impl Iterator<Item = &BlockPool> {
        [&self.small, &self.large].into_iter().chain(self.private.values().flat_map(|p| [&p.small, &p.large]))
    }
}
