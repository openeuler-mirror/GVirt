cmake_minimum_required(VERSION 3.26)  # Python3_add_library(... USE_SABI) + Development.SABIModule need >= 3.26
project(xlite)

set(RUN_MODE "npu" CACHE STRING "sim/npu")
set(SOC_VERSION "Ascend910B3" CACHE STRING "system on chip type")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
    CACHE STRING "ASCEND CANN package installation directory"
)
# Package version for find_package(xlite) compatibility checks.
set(XLITE_VERSION "" CACHE STRING "xlite package version (e.g. 0.2.0); empty = dev build")
if(XLITE_VERSION STREQUAL "")
    set(XLITE_VERSION "0.0.0-dev")
    message(STATUS "XLITE_VERSION unset; using dev sentinel '${XLITE_VERSION}'")
endif()
message(STATUS "RUN_MODE: ${RUN_MODE}")
message(STATUS "SOC_VERSION: ${SOC_VERSION}")
message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

# In-kernel timed micro-benchmark variants (SYS_CNT sampling via BENCH_TICK*
# in kernel_macro.h). ON: the merged bench_aic/aiv/mix kernels additionally
# compile their timed switch cases (scalar *_timed twins, cube mmad, and on AIV
# the MTE/vector families) plus the bench_timed / bench_mte / bench_vec /
# bench_cube host entry points. OFF (default): only EMPTY + the six scalar
# chains. The timed cases are gated inside each .cpp by MICROBENCH_TIMED, so
# BENCH_KERNEL_FILES_COMMON stays at 3 TUs for both builds.
option(XLITE_BENCH_TIMED "Build in-kernel timed micro-benchmark variants" OFF)

find_program(CCACHE_FOUND ccache)
# find_program caches its result: a build dir configured while ccache was
# installed keeps launching the removed binary (make error 127). Re-search
# when the cached path no longer exists.
if(CCACHE_FOUND AND NOT EXISTS "${CCACHE_FOUND}")
    message(STATUS "Stale cached ccache '${CCACHE_FOUND}' no longer exists; re-searching")
    unset(CCACHE_FOUND CACHE)
    find_program(CCACHE_FOUND ccache)
    if(CCACHE_FOUND)
        message(STATUS "Found ccache: ${CCACHE_FOUND}")
    else()
        message(STATUS "ccache not found; building without a compiler cache")
    endif()
endif()
if (CCACHE_FOUND)
    set(CMAKE_CXX_COMPILER_LAUNCHER ccache)
endif()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type Release/Debug (default Release)" FORCE)
endif()
if(CMAKE_INSTALL_PREFIX STREQUAL /usr/local)
    set(CMAKE_INSTALL_PATH ${CMAKE_CURRENT_LIST_DIR})
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/out" CACHE STRING "path for install()" FORCE)
else()
    set(CMAKE_INSTALL_PATH ${CMAKE_INSTALL_PREFIX})
endif()
message(STATUS "CMAKE_INSTALL_PATH: ${CMAKE_INSTALL_PATH}")

# xlite_kernels_common_${RUN_MODE}
file(GLOB KERNEL_FILES_COMMON
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/conv1d_and_silu_prefill_paged_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_prefill_paged_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_kda_prefill_paged_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/beta_decay_native_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/add_bias_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/group_matmul_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/matmul_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/silu_and_mul_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/softmax_topk_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/sigmoid_topk_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/sqrtsoftplus_hash_topk_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/topk_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/cast_bfloat16_t_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/softmax.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/permutation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/remap_gate_outputs.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/unpermutation_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/all_reduce.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/reduce_scatter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/all_gather.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/matmul_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_topk_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/gather_sparse_kv_and_dequant_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/fusion_operator_matmul_dequant_pipeline_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/fused_quant_matmul_dequant_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/matmul_int4b_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/unpack_activation_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/group_matmul_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/fused_group_matmul_dequant_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/group_matmul_int4b_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/experts_counts_sum.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/reorder_moe.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/concat.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/dsa_cp_metadata.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/dsa_cp_gather_metadata.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/gather_sparse_kv_cache_per_query_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/dsa_cp_write_kv_cache_by_slot.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/dsa_cp_reorder_wo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/split.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/conv1d_and_silu_paged_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/beta_decay_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_paged_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_kda_paged_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/msd_merge_dequant_int8_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/hc_act_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/compressor_float.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/kpool_tail_compress_float.cpp
)

# Bench kernels live one-per-TU - see csrc/kernels/microbench.h
# ("Translation unit layout") for the AIC/AIV multi-kernel TU registration bug.
set(BENCH_KERNEL_FILES_COMMON
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/bench_aic.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/bench_aiv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/bench_mix.cpp
)
list(APPEND KERNEL_FILES_COMMON ${BENCH_KERNEL_FILES_COMMON})

# xlite_kernels_bf16_${RUN_MODE}
file(GLOB KERNEL_FILES_BF16
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/beta_decay_native_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_prefill_paged_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_kda_prefill_paged_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/conv1d_and_silu_prefill_paged_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/silu_gate_mul_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/add_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/add_bias_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/cast_float_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/embed_kernel_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/group_matmul_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/matmul_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/rope_and_cache_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/silu_and_mul_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/softmax_topk_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/sigmoid_topk_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/sqrtsoftplus_hash_topk_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/topk_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/unpermutation_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/attention_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/cxa_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/flash_cxa_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/rope_complex_and_cache_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/flash_attention_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/quant_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/quant_dyn_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/norm_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/qk_rms_norm_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mla_prepare_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mla_prepare_c8_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mla_cache_c8_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_scores_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/muls_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mla_v2_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/flash_mla_v2_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/gather_sparse_kv_cache_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/gather_sparse_kv_cache_nope_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/gather_mla_v2_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/conv1d_and_silu_paged_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/beta_decay_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/sigmoid_gate_mul_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_paged_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_kda_paged_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/hc_mean_collapse_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/transpose_1_2_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_topk_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/einsum_mht_hdt_mhd_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/einsum_mht_htd_mhd_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_prepare_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_prepare_c8_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/quant_cache_c8_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/quant_q_c8_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/hc_post_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/hc_pre_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/compressor_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/engram_gate_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/kpool_tail_compress_bfloat16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/rms_norm_sigmoid_gate_bfloat16_t.cpp
)

# xlite_kernels_f16_${RUN_MODE}
file(GLOB KERNEL_FILES_F16
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/beta_decay_native_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_prefill_paged_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_kda_prefill_paged_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/conv1d_and_silu_prefill_paged_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/silu_gate_mul_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/add_bias_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/add_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/embed_kernel_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/group_matmul_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/matmul_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/rope_and_cache_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/silu_and_mul_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/attention_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/rope_complex_and_cache_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/flash_attention_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/dequant_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/norm_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/qk_rms_norm_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mla_prepare_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_scores_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/muls_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/conv1d_and_silu_paged_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/beta_decay_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/sigmoid_gate_mul_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/rms_norm_sigmoid_gate_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_paged_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/recurrent_gated_delta_rule_kda_paged_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/hc_mean_collapse_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/transpose_1_2_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_topk_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/einsum_mht_hdt_mhd_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/einsum_mht_htd_mhd_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/indexer_prepare_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/compressor_float16_t.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/kpool_tail_compress_float16_t.cpp
)

if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
else()
    message(FATAL_ERROR "ascendc_kernel_cmake does not exist ,please check whether the cann package is installed")
endif()
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

# ascendc_library use to add kernel file to generate ascendc library
ascendc_library(xlite_kernels_common_${RUN_MODE} SHARED ${KERNEL_FILES_COMMON})
ascendc_library(xlite_kernels_bf16_${RUN_MODE} SHARED ${KERNEL_FILES_BF16})
ascendc_library(xlite_kernels_f16_${RUN_MODE} SHARED ${KERNEL_FILES_F16})

# CANN's merge_aic/aiv_obj_text steps relink every device object in place
# (ld.lld <f>.o -o <f>.o) to merge template text sections, flipping it from
# ET_REL to ET_EXEC; the merge is a custom ALL target, so it re-runs on every
# build and the already-merged objects fail the next incremental build with
# "ld.lld: error: ...: unknown file type". Preclean them before each kernel
# preprocess ExternalProject so incremental rebuilds self-heal instead of
# requiring a manual build-dir wipe (trap present since the ascendc_library
# build was introduced; the object libraries rebuild deleted objects fresh).
set(_XLITE_PRECLEAN_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/scripts/preclean_poisoned_device_objs.cmake)
add_custom_target(xlite_preclean_device_objs
    COMMAND ${CMAKE_COMMAND} -DCLR_DIR=${CMAKE_BINARY_DIR} -P ${_XLITE_PRECLEAN_SCRIPT}
    VERBATIM
)
foreach(_kernel_target IN ITEMS
        xlite_kernels_common_${RUN_MODE}
        xlite_kernels_bf16_${RUN_MODE}
        xlite_kernels_f16_${RUN_MODE})
    add_dependencies(${_kernel_target}_preprocess xlite_preclean_device_objs)
endforeach()
unset(_XLITE_PRECLEAN_SCRIPT)

# Bundle all generated aclrtlaunch_*.h headers into one merged header so
# csrc/op.cpp only needs a single #include. The individual headers are only
# produced while the ascendc kernel libraries build (not at configure time),
# so the merge is regenerated by the build after the kernel libs are done.
set(_MERGED_KERN_H "${CMAKE_CURRENT_BINARY_DIR}/aclrtlaunch_all.h")
add_custom_command(
    OUTPUT "${_MERGED_KERN_H}"
    COMMAND bash -c "{ \
        echo '#pragma once'; \
        find '${CMAKE_CURRENT_BINARY_DIR}/include' -name 'aclrtlaunch_*.h' \
            -printf '#include \"%f\"\\n' | sort; } > \
            '${_MERGED_KERN_H}'"
    DEPENDS xlite_kernels_common_${RUN_MODE}
            xlite_kernels_bf16_${RUN_MODE}
            xlite_kernels_f16_${RUN_MODE}
    COMMENT "Generating ${_MERGED_KERN_H}"
    VERBATIM
)
add_custom_target(xlite_aclrtlaunch_all DEPENDS "${_MERGED_KERN_H}")

set(_xlite_msprof_enabled FALSE)
if(DEFINED ENV{XLITE_MSPROF_RECODE_SHAPE})
    string(TOLOWER "$ENV{XLITE_MSPROF_RECODE_SHAPE}" _xlite_msprof_raw)
    string(STRIP "${_xlite_msprof_raw}" _xlite_msprof_raw)
    if(NOT (_xlite_msprof_raw STREQUAL "" OR _xlite_msprof_raw MATCHES "^(0|false|no|off)$"))
        set(_xlite_msprof_enabled TRUE)
    endif()
endif()

# Post-process the generated host_stub.cpp files (see
# scripts/patch_host_stub.py). Always applied: remove the per-launch
# overflow-status device malloc/free pair (debug-only facility, disabled by
# passing null -- the kernel-side write is null-guarded). With
# XLITE_MSPROF_RECODE_SHAPE on, the XLiteMsprofShapeHook injection is added
# on top via --msprof.
set(_XLITE_AUTO_GEN_DIRS
    ${CMAKE_CURRENT_BINARY_DIR}/auto_gen
)
set(_xlite_stub_patch_args)
if(_xlite_msprof_enabled)
    list(APPEND _xlite_stub_patch_args --msprof)
endif()
add_custom_target(xlite_patch_host_stub ALL
    COMMAND ${CMAKE_COMMAND} -E env python3
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/patch_host_stub.py
            ${_xlite_stub_patch_args} ${_XLITE_AUTO_GEN_DIRS}
    VERBATIM
)
foreach(_kernel_target IN ITEMS
        xlite_kernels_common_${RUN_MODE}
        xlite_kernels_bf16_${RUN_MODE}
        xlite_kernels_f16_${RUN_MODE})
    add_dependencies(xlite_patch_host_stub ${_kernel_target}_merge_obj)
    add_dependencies(${_kernel_target}_host_stub_obj xlite_patch_host_stub)
endforeach()

# If XLITE_DEBUG_ON env var is NOT set (empty / falsy), disable ascendc printf
# by adding ASCENDC_DUMP=0 to the ascendc kernel compile definitions. When
# XLITE_DEBUG_ON is set, ASCENDC_DUMP is left as the default (1) so printf
# remains enabled for debugging.
set(_xlite_dbg_enabled FALSE)
if(DEFINED ENV{XLITE_DEBUG_ON})
    string(TOLOWER "$ENV{XLITE_DEBUG_ON}" _xlite_dbg_raw)
    string(STRIP "${_xlite_dbg_raw}" _xlite_dbg_raw)
    if(NOT (_xlite_dbg_raw STREQUAL "" OR _xlite_dbg_raw MATCHES "^(0|false|no|off)$"))
        set(_xlite_dbg_enabled TRUE)
    endif()
    unset(_xlite_dbg_raw)
endif()

if(NOT _xlite_dbg_enabled)
    message(STATUS "XLITE_DEBUG_ON not set -> disabling ascendc printf via ASCENDC_DUMP=0 (default ASCENDC_DUMP=1)")
    ascendc_compile_definitions(xlite_kernels_common_${RUN_MODE} PRIVATE ASCENDC_DUMP=0)
    ascendc_compile_definitions(xlite_kernels_bf16_${RUN_MODE} PRIVATE ASCENDC_DUMP=0)
    ascendc_compile_definitions(xlite_kernels_f16_${RUN_MODE} PRIVATE ASCENDC_DUMP=0)
endif()

# Thread MICROBENCH_TIMED into the ascendc kernel build the same way as
# ASCENDC_DUMP above: the definition must reach the precompile step (which
# extracts the kernel stubs from the preprocessed sources) and both device
# channels, not just the host objects.
if(XLITE_BENCH_TIMED)
    message(STATUS "XLITE_BENCH_TIMED=ON -> MICROBENCH_TIMED=1 (timed micro-bench kernels + bench_timed API)")
    ascendc_compile_definitions(xlite_kernels_common_${RUN_MODE} PRIVATE MICROBENCH_TIMED=1)
endif()

# ---------------------------------------------------------------------------
# ACL status-code compatibility.
#
# ACL_SUCCESS and ACL_ERROR_NONE are both 0. Newer toolkits annotate the
# latter with a compiler-level deprecation attribute, which -Wall -Werror turns
# into an error, so a single hardcoded spelling cannot work everywhere. Neither
# name is a macro, so #ifdef cannot choose between them: probe the header once
# and let CMake pass one macro to the sources. If the probe does not find
# ACL_SUCCESS, the build falls back to ACL_ERROR_NONE.
# ---------------------------------------------------------------------------
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES "${ASCEND_CANN_PACKAGE_PATH}/include")
check_cxx_source_compiles("
    #include <acl/acl.h>
    int main() { return ACL_SUCCESS; }
" XLITE_HAS_ACL_SUCCESS)
unset(CMAKE_REQUIRED_INCLUDES)
if(XLITE_HAS_ACL_SUCCESS)
    set(XLITE_ACL_OK ACL_SUCCESS)
else()
    set(XLITE_ACL_OK ACL_ERROR_NONE)
endif()
message(STATUS "ACL status code: XLITE_ACL_OK=${XLITE_ACL_OK} (ACL_SUCCESS probe: ${XLITE_HAS_ACL_SUCCESS})")

# xlite
add_library(xlite SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/base.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/debug.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/sock.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/swizzle.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/op.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/model.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/core_assigner.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/ccl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/auto_tuner.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/trace/csv_sink.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/trace/matmul_tracer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/trace/msprof_shape.cpp
)

target_include_directories(xlite PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

add_dependencies(xlite xlite_aclrtlaunch_all)

# A5 (Ascend950PR, dav-c310 / __NPU_ARCH__ 3510): CANN's LoadData 2dv2 rejects
# int4b_t (dav_3510/kernel_operator_mm_impl.h static_assert), so the int4
# matmul/group_matmul kernel TUs compile empty (gated on __DAV_C310__ inside
# each TU) and their aclrtlaunch symbols do not exist. Mirror that on the host
# side so op.cpp's INT4 dispatch branches are compiled out and requests fail
# with "not supported" at runtime instead of a host link failure. Drop this
# (and the TU guards) once an A5-native 4-bit load path lands.
if(SOC_VERSION MATCHES "^Ascend950")
    target_compile_definitions(xlite PRIVATE XLITE_DISABLE_INT4_MATMUL)
endif()

# ---------------------------------------------------------------------------
# Debug control.
#
# Driven solely by the XLITE_DEBUG_ON env var (a comma-separated token list).
# CMake only PARSES it into macros; the debug module (csrc/debug.h) owns the
# logic of which macro gates which block.
#
#   XLITE_DEBUG_ON not set, empty, or a falsy token (0/false/no/off)
#       -> no debug macros defined (distribution build).
#   XLITE_DEBUG_ON=<tok>[,<tok>...]  (any non-falsy value)
#       -> defines XLITE_DEBUG_ON (base debug) PLUS, for each token <tok>,
#          a macro XLITE_DEBUG_ON_<TOK> (token uppercased). e.g.
#          XLITE_DEBUG_ON=forward,tuner  ->  XLITE_DEBUG_ON
#                                            XLITE_DEBUG_ON_FORWARD
#                                            XLITE_DEBUG_ON_TUNER
#
# Token recognition (uppercasing) happens here; unknown tokens are still passed
# through as XLITE_DEBUG_ON_<TOK> so the debug module can warn/ignore them.
# ---------------------------------------------------------------------------
if(DEFINED ENV{XLITE_DEBUG_ON})
    string(TOLOWER "$ENV{XLITE_DEBUG_ON}" _xlite_dbg_raw)
    string(STRIP "${_xlite_dbg_raw}" _xlite_dbg_raw)
    if(NOT (_xlite_dbg_raw STREQUAL "" OR _xlite_dbg_raw MATCHES "^(0|false|no|off)$"))
        target_compile_definitions(xlite PUBLIC XLITE_DEBUG_ON)
        string(REPLACE "," ";" _xlite_dbg_list "${_xlite_dbg_raw}")
        foreach(_tok IN LISTS _xlite_dbg_list)
            string(STRIP "${_tok}" _tok)
            if(_tok STREQUAL "")
                continue()
            endif()
            string(TOUPPER "${_tok}" _tok)
            target_compile_definitions(xlite PUBLIC "XLITE_DEBUG_ON_${_tok}")
        endforeach()
        message(STATUS "XLITE_DEBUG_ON='${_xlite_dbg_raw}' -> XLITE_DEBUG_ON + per-token XLITE_DEBUG_ON_<TOK>")
    else()
        message(STATUS "XLITE_DEBUG_ON='${_xlite_dbg_raw}' -> no debug macros")
    endif()
    unset(_xlite_dbg_raw)
    unset(_xlite_dbg_list)
    unset(_tok)
endif()

# ---------------------------------------------------------------------------
# Matmul shape trace. Driven solely by the XLITE_TRACE_MATMUL env var. When set
# (truthy), defines XLITE_TRACE_MATMUL so xlite tracer records a histogram of
# matmul shapes and flushes it crash-safely to a file.
# ---------------------------------------------------------------------------
if(DEFINED ENV{XLITE_TRACE_MATMUL})
    string(TOLOWER "$ENV{XLITE_TRACE_MATMUL}" _xlite_trace_raw)
    string(STRIP "${_xlite_trace_raw}" _xlite_trace_raw)
    if(NOT (_xlite_trace_raw STREQUAL "" OR _xlite_trace_raw MATCHES "^(0|false|no|off)$"))
        target_compile_definitions(xlite PUBLIC XLITE_TRACE_MATMUL)
        message(STATUS "XLITE_TRACE_MATMUL='${_xlite_trace_raw}' -> XLITE_TRACE_MATMUL")
    endif()
    unset(_xlite_trace_raw)
endif()

# ---------------------------------------------------------------------------
# Msprof shape record. Driven solely by the XLITE_MSPROF_RECODE_SHAPE env var
# (parsed at the top of this file, where it also gates the host_stub patch).
# ---------------------------------------------------------------------------
if(_xlite_msprof_enabled)
    target_compile_definitions(xlite PUBLIC XLITE_MSPROF_RECODE_SHAPE)
    message(STATUS "XLITE_MSPROF_RECODE_SHAPE='${_xlite_msprof_raw}' -> XLITE_MSPROF_RECODE_SHAPE")
endif()
unset(_xlite_msprof_raw)
unset(_xlite_msprof_enabled)

target_compile_options(xlite PRIVATE
    -std=c++17 -O3 -Wall -Werror
)

target_compile_definitions(xlite PRIVATE XLITE_ACL_OK=${XLITE_ACL_OK})

target_link_libraries(xlite PRIVATE
    xlite_kernels_common_${RUN_MODE}
    xlite_kernels_bf16_${RUN_MODE}
    xlite_kernels_f16_${RUN_MODE}
    hccl
    torch
)

# Python bindings: the abi3 SABI module (xlite_sabi) is the sole binding.
# Development.SABIModule is required by Python3_add_library(... USE_SABI ...);
# Development.Module is kept for any in-tree tooling that probes the interpreter.
find_package(Python3 COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('purelib'))"
    OUTPUT_VARIABLE PYTHON_SYS_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(PYTHON_SYS_DIR)
  # prepend so Python sys dir is searched first; use APPEND if you want it last
  list(PREPEND CMAKE_PREFIX_PATH "${PYTHON_SYS_DIR}")
endif()

find_package(Torch COMPONENTS Development REQUIRED)

message(STATUS "Python3 executable: ${Python3_EXECUTABLE}")
message(STATUS "torch cpp_extension include: ${TORCH_INCLUDE_DIRS}")
message(STATUS "torch cpp_extension lib: ${TORCH_INSTALL_PREFIX}/lib")

# Host side of XLITE_BENCH_TIMED: gates XliteOpBenchTimed in op.cpp/op.h and
# the bench_timed entry in the SABI module (via _C.cpp wrappers -> xlite lib).
if(XLITE_BENCH_TIMED)
    target_compile_definitions(xlite PRIVATE MICROBENCH_TIMED=1)
endif()

set(XLITE_EDITABLE_BUILD "OFF" CACHE STRING "Enable editable build and include torch from source path")
if (XLITE_EDITABLE_BUILD STREQUAL "ON")
    set(TORCH_RPATH "\$ORIGIN/../torch/lib:${TORCH_INSTALL_PREFIX}/lib")
else()
    set(TORCH_RPATH "\$ORIGIN/../torch/lib")
endif()
message(STATUS "TORCH_RPATH: ${TORCH_RPATH}")

set_target_properties(xlite PROPERTIES
    LINK_FLAGS "-Wl,-rpath,\$ORIGIN:\$ORIGIN/lib:${TORCH_RPATH}"
)

install(TARGETS xlite_kernels_common_${RUN_MODE} xlite_kernels_bf16_${RUN_MODE} xlite_kernels_f16_${RUN_MODE} xlite
    LIBRARY DESTINATION ${CMAKE_INSTALL_PATH}/xlite/lib
)

# ---------------------------------------------------------------------------
# xlite_sabi — abi3 binding module, the sole Python binding. Registers torch
# ops/classes through torch's dispatcher and never touches the Python C-API,
# so one .abi3.so loads on any CPython >= 3.11. setup.py's abi3 retag detects
# the .abi3.so suffix and rewrites the wheel tag to cp311-abi3; the pure-Python
# xlite/_C.py shim re-exports its names so `from xlite._C import ...` is
# unchanged.
# ---------------------------------------------------------------------------
Python3_add_library(xlite_sabi MODULE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/_C.cpp
    USE_SABI 3.11
    WITH_SOABI)

# Some cmake/python-sysconfig combinations compute a platform-tagged
# WITH_SOABI suffix (xlite_sabi.abi3-<platform>.so); setup.py's abi3 retag
# and inplace copy expect the literal .abi3.so suffix, so pin it.
set_target_properties(xlite_sabi PROPERTIES SUFFIX ".abi3.so")

target_compile_options(xlite_sabi PRIVATE
    -std=c++17 -O3 -Wall -Werror -fPIC
)

target_compile_definitions(xlite_sabi PRIVATE XLITE_ACL_OK=${XLITE_ACL_OK})

# Host side of XLITE_BENCH_TIMED for the SABI module: gates the bench_timed/
# bench_mte/bench_vec/bench_cube wrapper entry points in _C.cpp.
if(XLITE_BENCH_TIMED)
    target_compile_definitions(xlite_sabi PRIVATE MICROBENCH_TIMED=1)
endif()

target_include_directories(xlite_sabi PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}        # generated aclrtlaunch_all.h
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${TORCH_INCLUDE_DIRS}
    ${ASCEND_CANN_PACKAGE_PATH}/include
)

# Do not link torch_python — it is CPython-bound and would re-introduce a
# Python-version dependency. torch / torch_cpu / c10 are CPython-agnostic:
# the torch::class_ / class_base symbols _C.cpp uses (custom-class
# registration) are defined in libtorch_cpu, not libtorch_python, so the
# abi3 module needs no Python-version-specific symbol. xlite provides the
# op implementations, XRuntime, and the bridge layer (_CModel /
# CModelAttnMeta / ...) in _C.cpp alongside the SABI registration.
target_link_libraries(xlite_sabi PRIVATE
    xlite
    c10
    torch
    torch_cpu
)

set_target_properties(xlite_sabi PROPERTIES
    LINK_FLAGS "-Wl,-rpath,\$ORIGIN:\$ORIGIN/lib:${TORCH_RPATH}"
)

install(TARGETS xlite_sabi
    LIBRARY DESTINATION ${CMAKE_INSTALL_PATH}/xlite
)

# Install public C++ headers under a namespaced layout (<prefix>/xlite/include/xlite/*.h)
# so downstream consumers use `#include "xlite/xlite.h"`.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/csrc/xlite.h
              ${CMAKE_CURRENT_SOURCE_DIR}/csrc/base.h
              ${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime.h
              ${CMAKE_CURRENT_SOURCE_DIR}/csrc/model.h
        DESTINATION ${CMAKE_INSTALL_PATH}/xlite/include/xlite)

# find_package(xlite) config — a self-locating hand-authored config
include(CMakePackageConfigHelpers)
configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/xliteConfig.cmake.in
    ${CMAKE_BINARY_DIR}/xliteConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_PATH}/xlite/lib/cmake/xlite)
install(FILES ${CMAKE_BINARY_DIR}/xliteConfig.cmake
        DESTINATION ${CMAKE_INSTALL_PATH}/xlite/lib/cmake/xlite)

write_basic_package_version_file(
    ${CMAKE_BINARY_DIR}/xliteConfigVersion.cmake
    VERSION ${XLITE_VERSION}
    COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_BINARY_DIR}/xliteConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_PATH}/xlite/lib/cmake/xlite)
