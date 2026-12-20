//! Allocator statistics (`c10::CachingAllocator::Stat` and
//! `c10::CachingDeviceAllocator::DeviceStats`).

use crate::hash::HashMap;
use crate::types::MempoolId;

/// A gauge with history: current value, high-water mark and the cumulative
/// amounts added and removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stat {
    pub current: i64,
    pub peak: i64,
    pub allocated: i64,
    pub freed: i64,
}

impl Stat {
    pub fn increase(&mut self, amount: usize) {
        self.current += amount as i64;
        self.peak = self.peak.max(self.current);
        self.allocated += amount as i64;
    }

    pub fn decrease(&mut self, amount: usize) {
        self.current -= amount as i64;
        debug_assert!(self.current >= 0, "Negative tracked stat in device allocator (likely logic error).");
        self.freed += amount as i64;
    }

    pub fn reset_accumulated(&mut self) {
        self.allocated = 0;
        self.freed = 0;
    }

    pub fn reset_peak(&mut self) {
        self.peak = self.current;
    }
}

/// Index into a [`StatArray`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum StatType {
    Aggregate = 0,
    SmallPool = 1,
    LargePool = 2,
}

pub const NUM_STAT_TYPES: usize = 3;

pub type StatArray = [Stat; NUM_STAT_TYPES];

/// Which entries of a [`StatArray`] an update applies to: always the
/// aggregate, plus the small or the large pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct StatTypes([bool; NUM_STAT_TYPES]);

impl StatTypes {
    pub fn for_pool(is_small: bool) -> Self {
        let mut t = [false; NUM_STAT_TYPES];
        t[StatType::Aggregate as usize] = true;
        t[if is_small { StatType::SmallPool } else { StatType::LargePool } as usize] = true;
        StatTypes(t)
    }

    pub fn iter(self) -> impl Iterator<Item = usize> {
        (0..NUM_STAT_TYPES).filter(move |&i| self.0[i])
    }

    pub fn increase(self, arr: &mut StatArray, amount: usize) {
        for i in self.iter() {
            arr[i].increase(amount);
        }
    }

    pub fn decrease(self, arr: &mut StatArray, amount: usize) {
        for i in self.iter() {
            arr[i].decrease(amount);
        }
    }
}

fn reset_array_accumulated(arr: &mut StatArray) {
    arr.iter_mut().for_each(Stat::reset_accumulated);
}

fn reset_array_peak(arr: &mut StatArray) {
    arr.iter_mut().for_each(Stat::reset_peak);
}

/// Summary statistics for one device. Field meanings follow
/// `c10/core/CachingDeviceAllocator.h`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceStats {
    /// COUNT: allocations requested by client code.
    pub allocation: StatArray,
    /// COUNT: segments obtained from the device (cudaMalloc / mapped runs).
    pub segment: StatArray,
    /// COUNT: active blocks (allocated or still used by a stream).
    pub active: StatArray,
    /// COUNT: inactive, split blocks (free but not releasable).
    pub inactive_split: StatArray,
    /// SUM: bytes allocated by client code (rounded block sizes).
    pub allocated_bytes: StatArray,
    /// SUM: bytes reserved from the device, free or used.
    pub reserved_bytes: StatArray,
    /// SUM: bytes reserved by each private pool. `current` drops to 0 when a
    /// pool goes away; the history stays until reset.
    pub reserved_bytes_by_private_pools: HashMap<MempoolId, StatArray>,
    /// SUM: bytes in active blocks.
    pub active_bytes: StatArray,
    /// SUM: bytes in inactive, split blocks.
    pub inactive_split_bytes: StatArray,
    /// SUM: bytes requested by client code (unrounded).
    pub requested_bytes: StatArray,
    /// COUNT: failed device allocations that required a cache flush.
    pub num_alloc_retries: i64,
    /// COUNT: out-of-memory errors raised.
    pub num_ooms: i64,
    /// COUNT: oversize blocks handed out from the pool.
    pub oversize_allocations: Stat,
    /// COUNT: oversize segments obtained from the device.
    pub oversize_segments: Stat,
    /// COUNT: calls to synchronize_and_free_events.
    pub num_sync_all_streams: i64,
    /// COUNT: device memory allocations (cudaMalloc and cuMemMap).
    pub num_device_alloc: i64,
    /// COUNT: device memory releases (cudaFree and cuMemUnmap).
    pub num_device_free: i64,
    /// COUNT: allocations rejected by the `throw_on_cudamalloc_oom` policy.
    pub num_oom_rejections: i64,
    /// SIZE: the `max_split_size` in effect when the stats were read.
    pub max_split_size: i64,
}

impl DeviceStats {
    fn arrays_mut(&mut self) -> [&mut StatArray; 9] {
        [
            &mut self.allocation,
            &mut self.segment,
            &mut self.active,
            &mut self.inactive_split,
            &mut self.allocated_bytes,
            &mut self.reserved_bytes,
            &mut self.active_bytes,
            &mut self.inactive_split_bytes,
            &mut self.requested_bytes,
        ]
    }

    pub fn reset_accumulated(&mut self) {
        for arr in self.arrays_mut() {
            reset_array_accumulated(arr);
        }
        for arr in self.reserved_bytes_by_private_pools.values_mut() {
            reset_array_accumulated(arr);
        }
        self.num_alloc_retries = 0;
        self.num_ooms = 0;
        self.num_sync_all_streams = 0;
        self.num_device_alloc = 0;
        self.num_device_free = 0;
        self.num_oom_rejections = 0;
        self.oversize_allocations.reset_accumulated();
        self.oversize_segments.reset_accumulated();
    }

    pub fn reset_peak(&mut self) {
        for arr in self.arrays_mut() {
            reset_array_peak(arr);
        }
        for arr in self.reserved_bytes_by_private_pools.values_mut() {
            reset_array_peak(arr);
        }
        self.oversize_allocations.reset_peak();
        self.oversize_segments.reset_peak();
    }

    pub fn aggregate(arr: &StatArray) -> &Stat {
        &arr[StatType::Aggregate as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_tracks_peak_and_totals() {
        let mut s = Stat::default();
        s.increase(10);
        s.increase(5);
        s.decrease(12);
        assert_eq!(s, Stat { current: 3, peak: 15, allocated: 15, freed: 12 });
        s.reset_peak();
        assert_eq!(s.peak, 3);
        s.reset_accumulated();
        assert_eq!((s.allocated, s.freed, s.current), (0, 0, 3));
    }

    #[test]
    fn stat_types_select_pool() {
        let small: Vec<_> = StatTypes::for_pool(true).iter().collect();
        let large: Vec<_> = StatTypes::for_pool(false).iter().collect();
        assert_eq!(small, vec![0, 1]);
        assert_eq!(large, vec![0, 2]);
    }
}
