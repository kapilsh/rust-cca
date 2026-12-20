//! Request rounding and segment sizing (`round_size`,
//! `get_allocation_size` in `CUDACachingAllocator.cpp`).

use crate::config::ConfigSource;
use crate::constants::*;

/// Rounds `size` up to the next of `divisions` equal steps between the
/// surrounding powers of two. For example 1200 with 4 divisions lies between
/// 1024 and 2048, whose steps are 1024, 1280, 1536, 1792: the result is 1280.
pub fn roundup_power2_next_division(size: usize, divisions: usize) -> usize {
    if size.is_power_of_two() {
        return size;
    }
    assert!(divisions >= 2, "Only 2 or more divisions are supported");
    let power2_floor = 1usize << (usize::BITS - 1 - size.leading_zeros());
    let div_bits = (usize::BITS - divisions.leading_zeros()) as usize - 1;
    let power2_division = power2_floor >> div_bits;
    if power2_division == 0 {
        return power2_floor << 1;
    }
    let round_size_floor = size & !(power2_division - 1);
    if round_size_floor == size {
        size
    } else {
        round_size_floor + power2_division
    }
}

/// Size of the block that serves a request of `size` bytes.
pub fn round_size(config: &dyn ConfigSource, size: usize) -> usize {
    if size < MIN_BLOCK_SIZE {
        return MIN_BLOCK_SIZE;
    }
    let divisions = config.roundup_power2_divisions(size);
    if divisions > 1 && size > MIN_BLOCK_SIZE * divisions {
        roundup_power2_next_division(size, divisions)
    } else {
        MIN_BLOCK_SIZE * size.div_ceil(MIN_BLOCK_SIZE)
    }
}

/// Size of the segment to obtain from the device for a block of `size`.
pub fn allocation_size(config: &dyn ConfigSource, size: usize) -> usize {
    if size <= SMALL_SIZE {
        SMALL_BUFFER
    } else if size < MIN_LARGE_ALLOC {
        config.large_segment_size()
    } else {
        ROUND_LARGE * size.div_ceil(ROUND_LARGE)
    }
}

/// Human-readable size, byte-for-byte as `c10::CachingAllocator::format_size`.
pub fn format_size(size: u64) -> String {
    if size <= 1024 {
        format!("{size} bytes")
    } else if size <= 1_048_576 {
        format!("{:.2} KiB", size as f64 / 1024.0)
    } else if size <= 1_073_741_824 {
        format!("{:.2} MiB", size as f64 / 1_048_576.0)
    } else {
        format!("{:.2} GiB", size as f64 / 1_073_741_824.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AllocatorConfig;

    #[test]
    fn power2_division_examples() {
        assert_eq!(roundup_power2_next_division(1200, 4), 1280);
        assert_eq!(roundup_power2_next_division(1024, 4), 1024);
        assert_eq!(roundup_power2_next_division(1280, 4), 1280);
        assert_eq!(roundup_power2_next_division(1281, 4), 1536);
        assert_eq!(roundup_power2_next_division(1793, 4), 2048);
        assert_eq!(roundup_power2_next_division(1025, 2), 1536);
        // power2_division underflows to 0 for tiny sizes with many divisions.
        assert_eq!(roundup_power2_next_division(3, 8), 4);
    }

    #[test]
    fn round_size_defaults() {
        let c = AllocatorConfig::default();
        assert_eq!(round_size(&c, 0), 512);
        assert_eq!(round_size(&c, 1), 512);
        assert_eq!(round_size(&c, 512), 512);
        assert_eq!(round_size(&c, 513), 1024);
        assert_eq!(round_size(&c, 3 * MB + 1), 3 * MB + 512);
    }

    #[test]
    fn round_size_with_divisions() {
        let c = AllocatorConfig::default();
        c.parse("roundup_power2_divisions:4").unwrap();
        // 1200 is not > 512 * 4 so it still rounds to a 512 multiple.
        assert_eq!(round_size(&c, 1200), 1536);
        assert_eq!(round_size(&c, 2100), 2560);
        assert_eq!(round_size(&c, 5 * MB + 1), 6 * MB);
        assert_eq!(round_size(&c, 4 * MB), 4 * MB);
    }

    #[test]
    fn allocation_sizes() {
        let c = AllocatorConfig::default();
        assert_eq!(allocation_size(&c, 512), SMALL_BUFFER);
        assert_eq!(allocation_size(&c, SMALL_SIZE), SMALL_BUFFER);
        assert_eq!(allocation_size(&c, SMALL_SIZE + 512), 20 * MB);
        assert_eq!(allocation_size(&c, MIN_LARGE_ALLOC - 512), 20 * MB);
        assert_eq!(allocation_size(&c, MIN_LARGE_ALLOC), MIN_LARGE_ALLOC);
        assert_eq!(allocation_size(&c, MIN_LARGE_ALLOC + 1), 12 * MB);
    }

    #[test]
    fn format_size_matches_cpp() {
        assert_eq!(format_size(1024), "1024 bytes");
        assert_eq!(format_size(1025), "1.00 KiB");
        assert_eq!(format_size(1536 * 1024), "1.50 MiB");
        assert_eq!(format_size(1 << 30), "1024.00 MiB");
        assert_eq!(format_size(3 << 30), "3.00 GiB");
    }
}
