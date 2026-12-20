//! Full consistency check of a device's state, for tests and debugging.
//!
//! Recomputes every gauge in [`DeviceStats`](crate::stats::DeviceStats)
//! from the blocks and checks the structural invariants the allocator
//! relies on. Expensive: walks every block.

use std::collections::BTreeMap;

use crate::block::{BlockId, Membership};
use crate::device::state::DeviceState;
use crate::hash::HashSet;
use crate::pool::BlockPool;
use crate::stats::{StatArray, StatTypes, NUM_STAT_TYPES};
use crate::types::MempoolId;

macro_rules! fail {
    ($($arg:tt)+) => { return Err(format!($($arg)+)) };
}

macro_rules! expect_eq {
    ($what:expr, $got:expr, $want:expr) => {
        if $got != $want {
            fail!("{}: tracked {:?}, recomputed {:?}", $what, $got, $want);
        }
    };
}

fn currents(arr: &StatArray) -> [i64; NUM_STAT_TYPES] {
    [arr[0].current, arr[1].current, arr[2].current]
}

#[derive(Default)]
struct Expected {
    allocation: [i64; NUM_STAT_TYPES],
    allocated_bytes: [i64; NUM_STAT_TYPES],
    active: [i64; NUM_STAT_TYPES],
    active_bytes: [i64; NUM_STAT_TYPES],
    requested_bytes: [i64; NUM_STAT_TYPES],
    segment: [i64; NUM_STAT_TYPES],
    reserved_bytes: [i64; NUM_STAT_TYPES],
    inactive_split: [i64; NUM_STAT_TYPES],
    inactive_split_bytes: [i64; NUM_STAT_TYPES],
    private_reserved: BTreeMap<MempoolId, [i64; NUM_STAT_TYPES]>,
    oversize_allocations: i64,
    oversize_segments: i64,
}

fn add(arr: &mut [i64; NUM_STAT_TYPES], types: StatTypes, v: usize) {
    for i in types.iter() {
        arr[i] += v as i64;
    }
}

impl DeviceState {
    pub fn check_invariants(&self) -> Result<(), String> {
        self.check_pool_sets()?;
        self.check_links_and_segments()?;
        self.check_stats()
    }

    fn check_pool_sets(&self) -> Result<(), String> {
        let mut seen: HashSet<BlockId> = HashSet::default();
        for pool in self.pools.all() {
            for key in &pool.blocks {
                let id = key.4;
                let Some(b) = self.blocks.get(id) else { fail!("pool {:?} holds dead block {id:?}", pool.id) };
                expect_eq!(format!("size key of {id:?}"), *key, BlockPool::size_key(id, b));
                if !pool.blocks_by_addr.contains(&BlockPool::addr_key(id, b)) {
                    fail!("free block {id:?} missing from blocks_by_addr");
                }
                if b.membership != Membership::Free || b.pool != pool.id {
                    fail!("free block {id:?} has membership {:?}, pool {:?}", b.membership, b.pool);
                }
                if !b.is_reusable() || !b.mapped {
                    fail!("block {id:?} in the free set is busy or unmapped");
                }
                if !seen.insert(id) {
                    fail!("block {id:?} is in two pool sets");
                }
            }
            expect_eq!(format!("{:?} set sizes", pool.id), pool.blocks.len(), pool.blocks_by_addr.len());
            for key in &pool.unmapped {
                let id = key.2;
                let Some(b) = self.blocks.get(id) else { fail!("unmapped set holds dead block {id:?}") };
                expect_eq!(format!("addr key of {id:?}"), *key, BlockPool::addr_key(id, b));
                if b.membership != Membership::Unmapped || b.mapped || b.allocated || b.pool != pool.id {
                    fail!("unmapped block {id:?} has inconsistent state");
                }
                if !seen.insert(id) {
                    fail!("block {id:?} is in two pool sets");
                }
            }
        }
        for (id, b) in self.blocks.iter() {
            let tracked = self.active_blocks.contains(&id);
            let in_set = b.membership != Membership::None;
            if tracked == in_set {
                fail!("block {id:?}: active={tracked} but membership {:?}", b.membership);
            }
            if b.membership == Membership::None && !seen.contains(&id) && !b.allocated && b.is_reusable() {
                fail!("block {id:?} is neither allocated, busy nor in a pool");
            }
        }
        Ok(())
    }

    fn check_links_and_segments(&self) -> Result<(), String> {
        for (id, b) in self.blocks.iter() {
            if let Some(n) = b.next {
                let Some(nb) = self.blocks.get(n) else { fail!("{id:?}.next is dead") };
                if nb.prev != Some(id) {
                    fail!("{id:?}.next.prev != {id:?}");
                }
                if b.end() != nb.ptr {
                    fail!(
                        "{id:?} [{:#x}, {:#x}) is not followed contiguously by {n:?} at {:#x}",
                        b.ptr,
                        b.end(),
                        nb.ptr
                    );
                }
                if nb.pool != b.pool || nb.expandable_segment != b.expandable_segment || nb.stream != b.stream {
                    fail!("{id:?} and {n:?} are linked but differ in pool, segment or stream");
                }
                if nb.registration_counter != b.registration_counter {
                    fail!("{id:?} and {n:?} differ in registration counter");
                }
                // Free neighbours with equal mapping are always merged.
                if b.is_reusable() && nb.is_reusable() && b.mapped == nb.mapped {
                    fail!("adjacent free blocks {id:?} and {n:?} were not merged");
                }
            }
            if let Some(p) = b.prev {
                let Some(pb) = self.blocks.get(p) else { fail!("{id:?}.prev is dead") };
                if pb.next != Some(id) {
                    fail!("{id:?}.prev.next != {id:?}");
                }
            }
            if b.size == 0 {
                fail!("block {id:?} has size 0");
            }
        }
        for (sid, seg) in &self.segments {
            let mut blocks: Vec<(usize, BlockId)> = self
                .blocks
                .iter()
                .filter(|(_, b)| b.expandable_segment == Some(*sid))
                .map(|(id, b)| (b.ptr, id))
                .collect();
            blocks.sort();
            let Some(&(first_ptr, first)) = blocks.first() else { fail!("segment {sid:?} has no blocks") };
            if first_ptr != seg.ptr() || self.blocks[first].prev.is_some() {
                fail!("segment {sid:?} does not start at its reservation");
            }
            let mut mapped = 0;
            let mut cur = Some(first);
            let mut end = seg.ptr();
            let mut count = 0;
            while let Some(c) = cur {
                let b = &self.blocks[c];
                if b.mapped {
                    mapped += b.size;
                }
                end = b.end();
                count += 1;
                cur = b.next;
            }
            expect_eq!(format!("blocks linked in segment {sid:?}"), count, blocks.len());
            expect_eq!(format!("end of segment {sid:?}"), end, seg.ptr() + seg.size());
            expect_eq!(format!("mapped bytes of segment {sid:?}"), mapped, seg.mapped_size());
        }
        Ok(())
    }

    fn check_stats(&self) -> Result<(), String> {
        let mut e = Expected::default();
        let mut segments_with_oversize: HashSet<(usize, i32)> = HashSet::default();
        for (id, b) in self.blocks.iter() {
            let t = StatTypes::for_pool(b.pool.small);
            let active = self.active_blocks.contains(&id);
            if b.allocated {
                add(&mut e.allocation, t, 1);
                add(&mut e.allocated_bytes, t, b.size);
                if b.oversize_allocation {
                    e.oversize_allocations += 1;
                }
            }
            if active {
                add(&mut e.active, t, 1);
                add(&mut e.active_bytes, t, b.size);
                add(&mut e.requested_bytes, t, b.requested_size);
            }
            let expandable = b.expandable_segment.is_some();
            if !expandable && b.prev.is_none() {
                add(&mut e.segment, t, 1);
            }
            if b.mapped {
                add(&mut e.reserved_bytes, t, b.size);
                if b.pool.is_private() {
                    add(e.private_reserved.entry(b.pool.mempool).or_default(), t, b.size);
                }
            }
            if !expandable && !active && b.is_split() {
                add(&mut e.inactive_split, t, 1);
                add(&mut e.inactive_split_bytes, t, b.size);
            }
            if b.oversize_segment {
                let mut head = b;
                while let Some(p) = head.prev {
                    head = &self.blocks[p];
                }
                if !segments_with_oversize.insert((head.ptr, head.registration_counter)) {
                    fail!("two blocks of one segment carry oversize_segment");
                }
                e.oversize_segments += 1;
            }
        }
        let s = &self.stats;
        expect_eq!("allocation", currents(&s.allocation), e.allocation);
        expect_eq!("allocated_bytes", currents(&s.allocated_bytes), e.allocated_bytes);
        expect_eq!("active", currents(&s.active), e.active);
        expect_eq!("active_bytes", currents(&s.active_bytes), e.active_bytes);
        expect_eq!("requested_bytes", currents(&s.requested_bytes), e.requested_bytes);
        expect_eq!("segment", currents(&s.segment), e.segment);
        expect_eq!("reserved_bytes", currents(&s.reserved_bytes), e.reserved_bytes);
        expect_eq!("inactive_split", currents(&s.inactive_split), e.inactive_split);
        expect_eq!("inactive_split_bytes", currents(&s.inactive_split_bytes), e.inactive_split_bytes);
        expect_eq!("oversize_allocations", s.oversize_allocations.current, e.oversize_allocations);
        expect_eq!("oversize_segments", s.oversize_segments.current, e.oversize_segments);
        expect_eq!("total_allocated_memory", self.total_allocated_memory as i64, e.reserved_bytes[0]);
        for (id, arr) in &s.reserved_bytes_by_private_pools {
            let want = e.private_reserved.get(id).copied().unwrap_or_default();
            expect_eq!(format!("reserved_bytes of pool {id:?}"), currents(arr), want);
        }
        for (id, want) in &e.private_reserved {
            if !s.reserved_bytes_by_private_pools.contains_key(id) {
                fail!("pool {id:?} reserves {want:?} bytes but has no stats");
            }
        }
        for arr in [
            &s.allocation,
            &s.allocated_bytes,
            &s.reserved_bytes,
            &s.active,
            &s.active_bytes,
            &s.segment,
            &s.requested_bytes,
            &s.inactive_split,
            &s.inactive_split_bytes,
        ] {
            for stat in arr {
                if stat.current > stat.peak || stat.current < 0 {
                    fail!("stat {stat:?} is negative or exceeds its peak");
                }
            }
        }
        // Private pools count their cudaMalloc'd segments (expandable
        // mappings are counted differently, see PrivatePool::used_expandable).
        for (id, pp) in &self.pools.private {
            if !pp.used_expandable {
                let segs = self.blocks.iter().filter(|(_, b)| b.pool.mempool == *id && b.prev.is_none()).count() as i32;
                expect_eq!(format!("cuda_malloc_count of pool {id:?}"), pp.cuda_malloc_count, segs);
            }
        }
        Ok(())
    }
}
