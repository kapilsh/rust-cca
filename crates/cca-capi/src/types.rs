//! `#[repr(C)]` mirrors of the types in `include/cca.h`.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

pub type cca_status = c_int;
pub const CCA_OK: cca_status = 0;
pub const CCA_OUT_OF_MEMORY: cca_status = 1;
pub const CCA_INVALID_ARGUMENT: cca_status = 2;
pub const CCA_BACKEND_ERROR: cca_status = 3;
pub const CCA_INTERNAL_ERROR: cca_status = 4;
pub const CCA_CALLBACK_ERROR: cca_status = 5;

pub type cca_drop_fn = unsafe extern "C" fn(*mut c_void);
pub type cca_context_recorder = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
pub type cca_stream_filter = unsafe extern "C" fn(*mut c_void, usize) -> bool;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct cca_mempool_id {
    pub first: u64,
    pub second: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_str {
    pub data: *const c_char,
    pub len: usize,
}

impl cca_str {
    pub fn of(s: &str) -> cca_str {
        cca_str { data: s.as_ptr().cast(), len: s.len() }
    }

    /// # Safety
    /// `data` must point to `len` readable bytes (or `len` must be 0).
    pub unsafe fn to_string(self) -> String {
        if self.len == 0 || self.data.is_null() {
            return String::new();
        }
        String::from_utf8_lossy(std::slice::from_raw_parts(self.data.cast::<u8>(), self.len)).into_owned()
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct cca_host {
    pub user: *mut c_void,
    pub current_stream: unsafe extern "C" fn(*mut c_void, i8) -> usize,
    pub free_memory_callbacks: unsafe extern "C" fn(*mut c_void) -> bool,
    pub report_memory_usage: unsafe extern "C" fn(*mut c_void, usize, i64, usize, usize, i8),
    pub report_out_of_memory: unsafe extern "C" fn(*mut c_void, i64, usize, usize, i8),
    pub release_context: unsafe extern "C" fn(*mut c_void, *mut c_void),
    pub max_split_size: unsafe extern "C" fn(*mut c_void) -> usize,
    pub max_non_split_rounding_size: unsafe extern "C" fn(*mut c_void) -> usize,
    pub roundup_power2_divisions: unsafe extern "C" fn(*mut c_void, usize) -> usize,
    pub garbage_collection_threshold: unsafe extern "C" fn(*mut c_void) -> f64,
    pub large_segment_size: unsafe extern "C" fn(*mut c_void) -> usize,
    pub expandable_segments: unsafe extern "C" fn(*mut c_void) -> bool,
    pub release_lock_on_cudamalloc: unsafe extern "C" fn(*mut c_void) -> bool,
    pub graph_capture_record_stream_reuse: unsafe extern "C" fn(*mut c_void) -> bool,
    pub throw_on_cudamalloc_oom: unsafe extern "C" fn(*mut c_void) -> bool,
    pub per_process_memory_fraction: unsafe extern "C" fn(*mut c_void) -> f64,
    pub expandable_segment_reserve: unsafe extern "C" fn(*mut c_void, bool, usize, usize, usize) -> usize,
    pub expandable_segment_reserve_class: unsafe extern "C" fn(*mut c_void, usize, *mut c_char, usize) -> usize,
    pub log: unsafe extern "C" fn(*mut c_void, c_int, cca_str),
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_stream_segment_size {
    pub stream: usize,
    pub is_small_pool: bool,
    pub total_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct cca_stat {
    pub current: i64,
    pub peak: i64,
    pub allocated: i64,
    pub freed: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct cca_pool_reserved {
    pub id: cca_mempool_id,
    pub reserved_bytes: [cca_stat; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_device_stats {
    pub allocation: [cca_stat; 3],
    pub segment: [cca_stat; 3],
    pub active: [cca_stat; 3],
    pub inactive_split: [cca_stat; 3],
    pub allocated_bytes: [cca_stat; 3],
    pub reserved_bytes: [cca_stat; 3],
    pub active_bytes: [cca_stat; 3],
    pub inactive_split_bytes: [cca_stat; 3],
    pub requested_bytes: [cca_stat; 3],
    pub num_alloc_retries: i64,
    pub num_ooms: i64,
    pub oversize_allocations: cca_stat,
    pub oversize_segments: cca_stat,
    pub num_sync_all_streams: i64,
    pub num_device_alloc: i64,
    pub num_device_free: i64,
    pub num_oom_rejections: i64,
    pub max_split_size: i64,
    pub pools: *mut cca_pool_reserved,
    pub num_pools: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_trace_entry {
    pub action: c_int,
    pub device: i8,
    pub addr: usize,
    pub size: usize,
    pub stream: usize,
    pub mempool: cca_mempool_id,
    pub time_us: i64,
    pub context: *mut c_void,
    pub compile_context: cca_str,
    pub user_metadata: cca_str,
    pub internal_metadata: cca_str,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_str_pair {
    pub key: cca_str,
    pub value: cca_str,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_block_info {
    pub size: usize,
    pub requested_size: usize,
    pub allocated: bool,
    pub active: bool,
    pub context_when_allocated: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_segment_info {
    pub device: i8,
    pub registration_counter: i32,
    pub address: usize,
    pub total_size: usize,
    pub requested_size: usize,
    pub allocated_size: usize,
    pub active_size: usize,
    pub stream: usize,
    pub is_large: bool,
    pub is_expandable: bool,
    pub expandable_segment_base: usize,
    pub expandable_reservation_size: usize,
    pub expandable_segment_size: usize,
    pub expandable_segment_handle_type: c_int,
    pub owner_private_pool_id: cca_mempool_id,
    pub blocks: *const cca_block_info,
    pub num_blocks: usize,
    pub context_when_allocated: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_annotation {
    pub device: i8,
    pub time_us: i64,
    pub metadata: *const cca_str_pair,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_reclaim_context {
    pub device: i8,
    pub stream: usize,
    pub requested_size: usize,
    pub alloc_size: usize,
    pub total_reserved: usize,
    pub has_allowed_memory_maximum: bool,
    pub allowed_memory_maximum: usize,
    pub stats: *const cca_device_stats,
    pub device_total_memory: usize,
    pub is_small_pool: bool,
    pub is_expandable_segments_active: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_reclaim_candidate {
    pub id: usize,
    pub stream: usize,
    pub size: usize,
    pub reclaimable_bytes: usize,
    pub age: usize,
    pub is_expandable: bool,
    pub is_small_pool: bool,
    pub is_whole_segment: bool,
}

pub type cca_reclaim_hook = unsafe extern "C" fn(
    *mut c_void,
    *const cca_reclaim_context,
    *const cca_reclaim_candidate,
    usize,
    *mut usize,
    *mut usize,
);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct cca_pool_allocator {
    pub user: *mut c_void,
    pub alloc: unsafe extern "C" fn(*mut c_void, usize, i8, usize) -> *mut c_void,
    pub free: unsafe extern "C" fn(*mut c_void, *mut c_void, i8, usize) -> *const c_char,
    pub drop: Option<cca_drop_fn>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cca_capture_registration {
    pub capture_id: u64,
    pub has_parent: bool,
    pub parent_capture_id: u64,
    pub primary_stream: usize,
    pub parent_dependency_stream: usize,
}
