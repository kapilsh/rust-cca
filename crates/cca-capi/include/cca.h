/*
 * C interface to rust-cca, a port of PyTorch's CUDA caching allocator.
 *
 * Conventions
 * - Calls that can fail return cca_status. On failure, cca_last_error()
 *   describes the error until the next failing call on the same thread.
 * - Devices are int8_t ordinals; streams are raw cudaStream_t values passed
 *   as uintptr_t.
 * - Callbacks the host provides must not throw or unwind into the library,
 *   and must not call back into the allocator unless documented.
 * - "Context" values are opaque host pointers (e.g. a heap-allocated
 *   std::shared_ptr<GatheredContext>). The library holds them while needed
 *   and gives each one back exactly once through cca_host.release_context.
 *   Pointers to contexts in snapshots and trace entries are borrowed.
 */
#ifndef CCA_H
#define CCA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cca_status {
  CCA_OK = 0,
  /* torch.OutOfMemoryError */
  CCA_OUT_OF_MEMORY = 1,
  /* a user error (TORCH_CHECK) */
  CCA_INVALID_ARGUMENT = 2,
  /* a CUDA call failed; cca_last_error_code() is the native error code */
  CCA_BACKEND_ERROR = 3,
  /* a broken internal invariant, or a panic */
  CCA_INTERNAL_ERROR = 4,
  /* a host callback failed (a pool allocator's free); cca_last_error() is
   * the message it returned */
  CCA_CALLBACK_ERROR = 5,
} cca_status;

/* Message of the last failed call on this thread, NUL-terminated. */
const char* cca_last_error(void);
/* Native error code of the last CCA_BACKEND_ERROR on this thread. */
int32_t cca_last_error_code(void);

typedef struct cca_allocator cca_allocator;

typedef struct cca_mempool_id {
  uint64_t first;
  uint64_t second;
} cca_mempool_id;

typedef struct cca_str {
  const char* data;
  size_t len;
} cca_str;

/* ---- host interface ---- */

typedef struct cca_host {
  void* user;
  /* getCurrentCUDAStream(device) */
  uintptr_t (*current_stream)(void* user, int8_t device);
  /* FreeCudaMemoryCallbacksRegistry; true if any memory was freed. Called
   * without allocator locks held. */
  bool (*free_memory_callbacks)(void* user);
  /* c10::reportMemoryUsageToProfiler; called with a device lock held. */
  void (*report_memory_usage)(
      void* user,
      uintptr_t ptr,
      int64_t delta,
      size_t total_allocated,
      size_t total_reserved,
      int8_t device);
  /* c10::reportOutOfMemoryToProfiler */
  void (*report_out_of_memory)(
      void* user,
      int64_t alloc_size,
      size_t total_allocated,
      size_t total_reserved,
      int8_t device);
  /* Gives back a context the library no longer holds. */
  void (*release_context)(void* user, void* context);

  /* Settings, read whenever the allocator needs them. */
  size_t (*max_split_size)(void* user);
  size_t (*max_non_split_rounding_size)(void* user);
  /* divisions for the power-of-two interval `size` falls in */
  size_t (*roundup_power2_divisions)(void* user, size_t size);
  double (*garbage_collection_threshold)(void* user);
  size_t (*large_segment_size)(void* user);
  bool (*expandable_segments)(void* user);
  bool (*release_lock_on_cudamalloc)(void* user);
  bool (*graph_capture_record_stream_reuse)(void* user);
  bool (*throw_on_cudamalloc_oom)(void* user);
  double (*per_process_memory_fraction)(void* user);
  /* Address space for a new growable expandable segment. */
  size_t (*expandable_segment_reserve)(
      void* user,
      bool has_stream,
      uintptr_t stream,
      size_t total_memory,
      size_t full_reserve);
  /* Copies the reserve class name of `stream` into buf (up to cap bytes)
   * and returns its full length. */
  size_t (*expandable_segment_reserve_class)(
      void* user,
      uintptr_t stream,
      char* buf,
      size_t cap);
  /* Diagnostics, at CCA_LOG_* levels; may be called with a device lock
   * held and from any thread. */
  void (*log)(void* user, int level, cca_str message);
} cca_host;

enum {
  CCA_LOG_INFO = 0,
  CCA_LOG_WARNING = 1,
  CCA_LOG_ERROR = 2,
};

/* Makes the library call driver entry point `name` (e.g. "cuMemCreate")
 * through *slot, a host driver table's entry for the same function resolved
 * for the CUDA 12.0 ABI. The slot is read on every call, so the host may
 * replace the function (as fault-injection tests do); NULL in the slot falls
 * back to the library's own. `slot` must stay valid for the life of the
 * process. Returns false if the driver cannot be loaded or the library does
 * not use `name`. */
bool cca_bind_driver_entry(const char* name, void* const* slot);

/* Creates an allocator over the CUDA driver. `host` is copied, and its log
 * callback becomes the library's process-wide log sink, so its `user` must
 * stay valid until the process exits or another allocator is created. */
cca_status cca_create(const cca_host* host, cca_allocator** out);
void cca_destroy(cca_allocator* a);

/* ---- devices and allocations ---- */

cca_status cca_init(cca_allocator* a, int device_count);
int cca_device_count(cca_allocator* a);

/* A zero-size request returns NULL. */
cca_status cca_malloc(
    cca_allocator* a,
    int8_t device,
    size_t size,
    uintptr_t stream,
    void** out);
cca_status cca_malloc_with_address(
    cca_allocator* a,
    int8_t device,
    size_t size,
    uintptr_t stream,
    uintptr_t address,
    void** out);
/* NULL is ignored. */
cca_status cca_free(cca_allocator* a, void* ptr);
/* Whether ptr is a live allocation of this allocator. */
bool cca_owns(cca_allocator* a, const void* ptr);
/* Live, and not memory of a pool's user allocator. */
bool cca_mapped_by_self(cca_allocator* a, const void* ptr);
cca_status cca_record_stream(
    cca_allocator* a,
    const void* ptr,
    uintptr_t stream,
    int8_t stream_device);
cca_status
cca_base_allocation(cca_allocator* a, const void* ptr, void** base, size_t* size);
/* Calls visit with the allocation's context, if it has one. */
void cca_context_for_pointer(
    cca_allocator* a,
    const void* ptr,
    void (*visit)(void* user, void* context),
    void* user);
/* Returns false if ptr is not a live allocation. */
bool cca_allocation_stream_info(
    cca_allocator* a,
    const void* ptr,
    uintptr_t* stream,
    int8_t* device,
    uint64_t* capture_id,
    bool* is_private_pool);
cca_status
cca_annotate_memory(cca_allocator* a, const void* ptr, cca_str metadata);

/* ---- limits and cache ---- */

cca_status cca_memory_fraction(cca_allocator* a, int8_t device, double* out);
cca_status
cca_set_memory_fraction(cca_allocator* a, double fraction, int8_t device);

typedef struct cca_stream_segment_size {
  uintptr_t stream;
  bool is_small_pool;
  size_t total_size;
} cca_stream_segment_size;

/* *out is allocated with malloc; release it with free(). */
cca_status cca_expandable_segment_sizes(
    cca_allocator* a,
    int8_t device,
    cca_stream_segment_size** out,
    size_t* len);
/* *largest is in/out, as in CUDAAllocator::cacheInfo. */
cca_status cca_cache_info(cca_allocator* a, int8_t device, size_t* largest);
cca_status cca_empty_cache(cca_allocator* a, cca_mempool_id pool);
cca_status cca_enable_peer_access(cca_allocator* a, int8_t device, int8_t peer);
cca_status
cca_has_allocated_expandable_segments(cca_allocator* a, int8_t device, bool* out);

/* ---- statistics ---- */

typedef struct cca_stat {
  int64_t current;
  int64_t peak;
  int64_t allocated;
  int64_t freed;
} cca_stat;

/* Indices of a stat array: aggregate, small pool, large pool. */
typedef struct cca_pool_reserved {
  cca_mempool_id id;
  cca_stat reserved_bytes[3];
} cca_pool_reserved;

typedef struct cca_device_stats {
  cca_stat allocation[3];
  cca_stat segment[3];
  cca_stat active[3];
  cca_stat inactive_split[3];
  cca_stat allocated_bytes[3];
  cca_stat reserved_bytes[3];
  cca_stat active_bytes[3];
  cca_stat inactive_split_bytes[3];
  cca_stat requested_bytes[3];
  int64_t num_alloc_retries;
  int64_t num_ooms;
  cca_stat oversize_allocations;
  cca_stat oversize_segments;
  int64_t num_sync_all_streams;
  int64_t num_device_alloc;
  int64_t num_device_free;
  int64_t num_oom_rejections;
  int64_t max_split_size;
  /* allocated with malloc; release with free() */
  cca_pool_reserved* pools;
  size_t num_pools;
} cca_device_stats;

cca_status
cca_device_stats_get(cca_allocator* a, int8_t device, cca_device_stats* out);
cca_status cca_reset_accumulated_stats(cca_allocator* a, int8_t device);
cca_status cca_reset_peak_stats(cca_allocator* a, int8_t device);

/* ---- history, snapshots and observers ---- */

enum {
  CCA_TRACE_ALLOC = 0,
  CCA_TRACE_FREE_REQUESTED = 1,
  CCA_TRACE_FREE_COMPLETED = 2,
  CCA_TRACE_SEGMENT_ALLOC = 3,
  CCA_TRACE_SEGMENT_FREE = 4,
  CCA_TRACE_SEGMENT_MAP = 5,
  CCA_TRACE_SEGMENT_UNMAP = 6,
  CCA_TRACE_SNAPSHOT = 7,
  CCA_TRACE_OOM = 8,
  CCA_TRACE_ANNOTATE = 9,
};

typedef struct cca_trace_entry {
  int action;
  int8_t device;
  uintptr_t addr;
  size_t size;
  uintptr_t stream;
  cca_mempool_id mempool;
  /* microseconds since the Unix epoch */
  int64_t time_us;
  void* context; /* borrowed, may be NULL */
  cca_str compile_context;
  cca_str user_metadata;
  cca_str internal_metadata;
} cca_trace_entry;

/* Returns a new context, or NULL. Called without allocator locks. */
typedef void* (*cca_context_recorder)(void* user);

/* when: 0 never, 1 state, 2 alloc, 3 all (RecordContext). recorder may be
 * NULL when `when` is 0. */
cca_status cca_record_history(
    cca_allocator* a,
    bool enabled,
    cca_context_recorder recorder,
    void* recorder_user,
    size_t max_entries,
    int when,
    bool clear_history,
    const cca_str* skip_actions,
    size_t num_skip_actions);
cca_status cca_is_history_enabled(cca_allocator* a, int8_t device, bool* out);

typedef struct cca_str_pair {
  cca_str key;
  cca_str value;
} cca_str_pair;

void cca_record_annotation(
    cca_allocator* a,
    int8_t device,
    const cca_str_pair* metadata,
    size_t len);

/* Per-thread trace state (compile context and user metadata). */
void cca_push_compile_context(cca_str context);
void cca_pop_compile_context(void);
void cca_set_user_metadata(cca_str metadata);
/* Copies the thread's user metadata into buf; returns its full length. */
size_t cca_user_metadata(char* buf, size_t cap);

typedef struct cca_block_info {
  size_t size;
  size_t requested_size;
  bool allocated;
  bool active;
  void* context_when_allocated;
} cca_block_info;

typedef struct cca_segment_info {
  int8_t device;
  int32_t registration_counter;
  uintptr_t address;
  size_t total_size;
  size_t requested_size;
  size_t allocated_size;
  size_t active_size;
  uintptr_t stream;
  bool is_large;
  bool is_expandable;
  uintptr_t expandable_segment_base;
  size_t expandable_reservation_size;
  size_t expandable_segment_size;
  int expandable_segment_handle_type;
  cca_mempool_id owner_private_pool_id;
  const cca_block_info* blocks;
  size_t num_blocks;
  void* context_when_allocated;
} cca_segment_info;

typedef struct cca_annotation {
  int8_t device;
  int64_t time_us;
  const cca_str_pair* metadata;
  size_t len;
} cca_annotation;

typedef struct cca_snapshot cca_snapshot;

cca_snapshot*
cca_snapshot_take(cca_allocator* a, cca_mempool_id pool, bool include_traces);
void cca_snapshot_free(cca_snapshot* s);
size_t cca_snapshot_num_segments(const cca_snapshot* s);
const cca_segment_info* cca_snapshot_segment(const cca_snapshot* s, size_t i);
/* One trace per device, empty without include_traces. */
size_t cca_snapshot_num_traces(const cca_snapshot* s);
size_t cca_snapshot_trace_len(const cca_snapshot* s, size_t device);
const cca_trace_entry*
cca_snapshot_trace_entry(const cca_snapshot* s, size_t device, size_t i);
size_t cca_snapshot_num_annotations(const cca_snapshot* s);
const cca_annotation* cca_snapshot_annotation(const cca_snapshot* s, size_t i);

/* Observers get a `user` pointer and a `drop` callback to release it when
 * the allocator is destroyed (may be NULL). */
typedef void (*cca_drop_fn)(void* user);

void cca_attach_oom_observer(
    cca_allocator* a,
    void (*observer)(
        void* user,
        int64_t device,
        size_t alloc_size,
        size_t device_total,
        size_t device_free),
    void* user,
    cca_drop_fn drop);
/* Called on a separate thread. */
void cca_attach_oom_rejection_observer(
    cca_allocator* a,
    void (*observer)(
        void* user,
        int64_t device,
        size_t alloc_size,
        size_t total_allocated,
        size_t device_total),
    void* user,
    cca_drop_fn drop);
/* Sees every trace event, under a device lock. */
void cca_attach_trace_tracker(
    cca_allocator* a,
    void (*tracker)(void* user, const cca_trace_entry* entry),
    void* user,
    cca_drop_fn drop);

typedef struct cca_reclaim_context {
  int8_t device;
  uintptr_t stream;
  size_t requested_size;
  size_t alloc_size;
  size_t total_reserved;
  bool has_allowed_memory_maximum;
  size_t allowed_memory_maximum;
  const cca_device_stats* stats;
  size_t device_total_memory;
  bool is_small_pool;
  bool is_expandable_segments_active;
} cca_reclaim_context;

typedef struct cca_reclaim_candidate {
  size_t id;
  uintptr_t stream;
  size_t size;
  size_t reclaimable_bytes;
  size_t age;
  bool is_expandable;
  bool is_small_pool;
  bool is_whole_segment;
} cca_reclaim_candidate;

/* Writes the ids of the candidates to release into out_ids (capacity
 * num_candidates) and their number into *num_out. Runs under a device
 * lock. */
typedef void (*cca_reclaim_hook)(
    void* user,
    const cca_reclaim_context* context,
    const cca_reclaim_candidate* candidates,
    size_t num_candidates,
    size_t* out_ids,
    size_t* num_out);

/* hook NULL removes the hook. */
void cca_set_reclaim_hook(
    cca_allocator* a,
    cca_reclaim_hook hook,
    void* user,
    cca_drop_fn drop);

/* ---- private pools and graph capture ---- */

/* A MemPool's user allocator. Never called with allocator locks held. */
typedef struct cca_pool_allocator {
  void* user;
  /* returns NULL on failure */
  void* (*alloc)(void* user, size_t size, int8_t device, uintptr_t stream);
  /* Returns NULL on success, else an error message that stays valid until
   * the next callback on this thread. A failure is logged and ignored,
   * except by cca_empty_cache, which returns CCA_CALLBACK_ERROR after making
   * the remaining frees. */
  const char* (*free)(void* user, void* ptr, int8_t device, uintptr_t stream);
  cca_drop_fn drop;
} cca_pool_allocator;

/* allocator may be NULL. */
cca_status cca_create_or_incref_pool(
    cca_allocator* a,
    int8_t device,
    cca_mempool_id pool,
    const cca_pool_allocator* allocator);
cca_status cca_release_pool(cca_allocator* a, int8_t device, cca_mempool_id pool);
cca_status cca_pool_use_count(
    cca_allocator* a,
    int8_t device,
    cca_mempool_id pool,
    int* out);
cca_status cca_set_use_on_oom(
    cca_allocator* a,
    int8_t device,
    cca_mempool_id pool,
    bool use_on_oom);
cca_status cca_set_no_split(cca_allocator* a, int8_t device, cca_mempool_id pool);

/* filter(user, stream) decides which allocations go to the pool. */
typedef bool (*cca_stream_filter)(void* user, uintptr_t stream);

cca_status cca_begin_allocate_to_pool(
    cca_allocator* a,
    int8_t device,
    cca_mempool_id pool,
    cca_stream_filter filter,
    void* user,
    cca_drop_fn drop,
    bool no_grow);
cca_status
cca_end_allocate_to_pool(cca_allocator* a, int8_t device, cca_mempool_id pool);

typedef struct cca_capture_registration {
  uint64_t capture_id;
  bool has_parent;
  uint64_t parent_capture_id;
  uintptr_t primary_stream;
  uintptr_t parent_dependency_stream;
} cca_capture_registration;

/* registration NULL: the legacy markCaptureBegin(device). */
cca_status cca_mark_capture_begin(
    cca_allocator* a,
    int8_t device,
    const cca_capture_registration* registration);
/* has_capture_id false: the legacy markCaptureEnd(device). */
cca_status cca_mark_capture_end(
    cca_allocator* a,
    int8_t device,
    bool has_capture_id,
    uint64_t capture_id,
    size_t* invalid_free_count);
cca_status cca_is_capture_context(cca_allocator* a, int8_t device, bool* out);
cca_status cca_check_pool_live_allocations(
    cca_allocator* a,
    int8_t device,
    cca_mempool_id pool,
    const uintptr_t* expected,
    size_t num_expected,
    bool include_in_flight,
    bool* out);

typedef struct cca_pool_state cca_pool_state;

cca_status cca_checkpoint_state(
    cca_allocator* a,
    int8_t device,
    cca_mempool_id pool,
    cca_pool_state** out);
void cca_pool_state_free(cca_pool_state* s);
/* *freed and *allocated are allocated with malloc; release with free(). */
cca_status cca_set_checkpoint_state(
    cca_allocator* a,
    int8_t device,
    const cca_pool_state* state,
    void*** freed,
    size_t* num_freed,
    void*** allocated,
    size_t* num_allocated);
/* mapped_ranges holds num_ranges (offset, length) pairs. */
cca_status cca_restore_expandable_segment(
    cca_allocator* a,
    int8_t device,
    uintptr_t stream,
    cca_mempool_id pool,
    bool is_small,
    uintptr_t address,
    size_t reserve_size,
    size_t segment_size,
    int handle_type,
    const size_t* mapped_ranges,
    size_t num_ranges);

/* ---- IPC ---- */

/* *handle is allocated with malloc; release it with free(). */
cca_status cca_share_ipc_handle(
    cca_allocator* a,
    const void* ptr,
    ptrdiff_t* offset,
    uint8_t** handle,
    size_t* handle_len);

typedef struct cca_ipc_mapping cca_ipc_mapping;

/* Maps memory shared by another process on `device`. Mappings of one
 * handle share the memory until the last is released. */
cca_status cca_ipc_open(
    cca_allocator* a,
    int8_t device,
    const uint8_t* handle,
    size_t len,
    cca_ipc_mapping** mapping,
    void** ptr);
void cca_ipc_close(cca_ipc_mapping* mapping);

/* Process-wide gauges of expandable segment address reservations. */
size_t cca_expandable_segments_reserved_bytes(void);
size_t cca_expandable_segments_count(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CCA_H */
