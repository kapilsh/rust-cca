# Adds the Rust CUDA caching allocator to PyTorch's c10_cuda target.
# c10/cuda/CMakeLists.txt includes this file when USE_RUST_CCA is set.

get_filename_component(_rust_cca_root "${CMAKE_CURRENT_LIST_DIR}" DIRECTORY)
set(_rust_cca_target_dir "${CMAKE_BINARY_DIR}/rust-cca")
set(_rust_cca_lib "${_rust_cca_target_dir}/release/libcca_capi.a")
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin" REQUIRED)

# Always runs: cargo's own dependency tracking decides what rebuilds.
add_custom_target(rust_cca_build
  COMMAND "${CARGO_EXECUTABLE}" build --release --locked -p cca-capi
          --target-dir "${_rust_cca_target_dir}"
  WORKING_DIRECTORY "${_rust_cca_root}"
  BYPRODUCTS "${_rust_cca_lib}"
  COMMENT "Building rust-cca"
  USES_TERMINAL VERBATIM)
add_dependencies(c10_cuda rust_cca_build)

target_sources(c10_cuda PRIVATE "${CMAKE_CURRENT_LIST_DIR}/RustCachingAllocator.cpp")
target_compile_definitions(c10_cuda PRIVATE USE_RUST_CCA)
target_include_directories(c10_cuda PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}"
  "${_rust_cca_root}/crates/cca-capi/include")
# Keep the Rust runtime's symbols out of libc10_cuda's exports.
target_link_libraries(c10_cuda PRIVATE "${_rust_cca_lib}" pthread dl m
                      "-Wl,--exclude-libs,libcca_capi.a")
message(STATUS "rust-cca: ${_rust_cca_root}")
