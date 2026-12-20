//! The structs in include/cca.h, as a C compiler lays them out, match the
//! Rust definitions.

use std::mem::{offset_of, size_of};
use std::process::Command;

use cca_capi::types::*;

macro_rules! layouts {
    ($($ty:ident { $($field:ident),* })*) => {{
        let mut c = String::from("#include <stddef.h>\n#include <stdio.h>\n#include \"cca.h\"\nint main(void) {\n");
        let mut rust = String::new();
        $(
            c.push_str(&format!("printf(\"{} %zu\\n\", sizeof({}));\n", stringify!($ty), stringify!($ty)));
            rust.push_str(&format!("{} {}\n", stringify!($ty), size_of::<$ty>()));
            $(
                c.push_str(&format!(
                    "printf(\"{}.{} %zu\\n\", offsetof({}, {}));\n",
                    stringify!($ty), stringify!($field), stringify!($ty), stringify!($field)
                ));
                rust.push_str(&format!("{}.{} {}\n", stringify!($ty), stringify!($field), offset_of!($ty, $field)));
            )*
        )*
        c.push_str("return 0;\n}\n");
        (c, rust)
    }};
}

#[test]
fn c_and_rust_layouts_agree() {
    let (c, rust) = layouts! {
        cca_mempool_id { first, second }
        cca_str { data, len }
        cca_host {
            user, current_stream, free_memory_callbacks, report_memory_usage, report_out_of_memory,
            release_context, max_split_size, max_non_split_rounding_size, roundup_power2_divisions,
            garbage_collection_threshold, large_segment_size, expandable_segments,
            release_lock_on_cudamalloc, graph_capture_record_stream_reuse, throw_on_cudamalloc_oom,
            per_process_memory_fraction, expandable_segment_reserve, expandable_segment_reserve_class, log
        }
        cca_stream_segment_size { stream, is_small_pool, total_size }
        cca_stat { current, peak, allocated, freed }
        cca_pool_reserved { id, reserved_bytes }
        cca_device_stats {
            allocation, segment, active, inactive_split, allocated_bytes, reserved_bytes, active_bytes,
            inactive_split_bytes, requested_bytes, num_alloc_retries, num_ooms, oversize_allocations,
            oversize_segments, num_sync_all_streams, num_device_alloc, num_device_free, num_oom_rejections,
            max_split_size, pools, num_pools
        }
        cca_trace_entry {
            action, device, addr, size, stream, mempool, time_us, context, compile_context, user_metadata,
            internal_metadata
        }
        cca_str_pair { key, value }
        cca_block_info { size, requested_size, allocated, active, context_when_allocated }
        cca_segment_info {
            device, registration_counter, address, total_size, requested_size, allocated_size, active_size,
            stream, is_large, is_expandable, expandable_segment_base, expandable_reservation_size,
            expandable_segment_size, expandable_segment_handle_type, owner_private_pool_id, blocks,
            num_blocks, context_when_allocated
        }
        cca_annotation { device, time_us, metadata, len }
        cca_reclaim_context {
            device, stream, requested_size, alloc_size, total_reserved, has_allowed_memory_maximum,
            allowed_memory_maximum, stats, device_total_memory, is_small_pool, is_expandable_segments_active
        }
        cca_reclaim_candidate {
            id, stream, size, reclaimable_bytes, age, is_expandable, is_small_pool, is_whole_segment
        }
        cca_pool_allocator { user, alloc, free, drop }
        cca_capture_registration { capture_id, has_parent, parent_capture_id, primary_stream, parent_dependency_stream }
    };
    let dir = std::env::temp_dir().join(format!("cca-abi-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("layout.c");
    let exe = dir.join("layout");
    std::fs::write(&src, c).unwrap();
    let include = concat!(env!("CARGO_MANIFEST_DIR"), "/include");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let status =
        Command::new(&cc).args(["-std=c11", "-Wall", "-Werror", "-I", include]).arg(&src).arg("-o").arg(&exe).status();
    let Ok(status) = status else {
        eprintln!("skipped: no C compiler ({cc})");
        return;
    };
    assert!(status.success(), "the header does not compile as C11");
    let out = Command::new(&exe).output().unwrap();
    let c_layout = String::from_utf8(out.stdout).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    for (c_line, r_line) in c_layout.lines().zip(rust.lines()) {
        assert_eq!(c_line, r_line, "layout mismatch");
    }
    assert_eq!(c_layout.lines().count(), rust.lines().count());
}
