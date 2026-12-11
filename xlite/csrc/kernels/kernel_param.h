/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_KERNEL_PARAM_H_
#define _XLITE_KERNEL_PARAM_H_

// ccl kernel param
#define XLITE_CCL_MAX_RANK_SIZE 32
#define XLITE_IPC_MEM_FLAG_OFFSET 4096
#define COPY_SIZE 32768
#define MAX_TOTAL_COPY_SIZE 12800
#define DOUBLE_AIVNUM_SIZE_BOUND 327680

// per-rank IPC flag slots (ipcMems[r] + XLITE_IPC_MEM_FLAG_OFFSET, 4B each,
// compared with >= against the per-call generation):
//   flag 0: kernel started, offsets published (all kernels)
//   flag 1: reduce-scatter section final (all_reduce); fetches done at exit (all_gather)
//   flag 2: all fetches done — a rank exits only after all peers finished reading
//           its pool-resident in/out (all_reduce, reduce_scatter)

// ipc mem layout
struct XcclIpcMemData {
    uint64_t inputOffset;
    uint64_t outputOffset;
};

struct XcclParam {
    uint64_t ipcMems[XLITE_CCL_MAX_RANK_SIZE];
    uint64_t ipcXTensorMems[XLITE_CCL_MAX_RANK_SIZE];
};

// norm
enum class NormKind {
    Rms,
    Layer,
    L2,
};

// hardware
#define UB_BLOCK_SIZE 32  // unified buffer block size in bytes
// embed UB budget in bytes: [zero template | ping | pong] staging, dim elements
// each. Equals the in-file UB_SIZE (192KB) for the C220 arch embed_kernel
// targets; defined here as a shared constant for host op.cpp and the kernel.
#define EMBED_UB_BUDGET 196608
#define VECTOR_MAX_BYTESIZE 256  // The maximum byte size of one repeat in vector
#define UB_BUF_ALIGN_SIZE 32     // The align size of UB buffer address; i.e., BLOCK_SIZE
#if __NPU_ARCH__ != 3510
#define UB_SIZE 196608  // 192KB, total size of unified buffer (UB), = UB_BANK_SIZE * UB_BANK_NUM
#else
// 3510 (A5/950): CANN's TOTAL_UB_SIZE (dav_3510 address-assert bound) is 248KB.
#define UB_SIZE 253952  // 248KB usable; the 256KB bank total has 8KB reserved
#endif
// performance tuning
#define GM_UB_BURST_SIZE 16384  // 16KB, recommended burst size for GM <--> UB copy bandwidth-wise
// gather_sparse_kv_cache tiling (top-k slots per chunk task, rotating buffer count)
#define GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP 32
#define GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP 16
#define GATHER_SPARSE_KV_CACHE_BUF_NUM 2
// per_query (bf16): the padding zero-fill is one Duplicate (repeatTimes is a
// uint8_t field), capping the wider of kvLoraRank/ropeHeadDim at
// VECTOR_MAX_REPEAT * VECTOR_MAX_BYTESIZE / sizeof(bfloat16_t) /
// GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP (= 1020); the host rejects wider ranks.
#define MAX_GATHER_PER_QUERY_RANK 1020
// model initialization
#define INIT_MIN_SEQ_POS 102400ull  // for the identity table 0.1.2...maxSeqLen-1
// attention/mla/cxa/indexer
// Conservative BF16 Q RoPE budget for 192 KiB UB (178.5 KiB at ropeDim=64).
#define ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN 4096
// MLA-C8 capacity envelope (mla_prepare_c8 / mla_cache_c8): kernels size
// ping-pong UB from (latentDim, ropeDim) but only debug-assert the fit, so the
// shape is pinned here, host-guarded per-dimension, corner static_asserted.
// Latent maxima = widest 128-multiples at the rope corner (prepare 190208B,
// cache 195584B, C220 192KB UB); ropeDim 256 = 4x production (covers <= 144).
#define MLA_PREPARE_C8_MAX_LATENT_DIM 6784
#define MLA_CACHE_C8_MAX_LATENT_DIM 10624
#define MLA_C8_MAX_ROPE_DIM 256
#define XLITE_MAX_M0 128
// mmad k/n granularity in elements for a 2-byte dtype (BLOCK_SIZE / 2); the lead-in
// RunAicQK/RunAicSV round windowStart down to is always less than this.
#define K_BLOCK_SIZE_2B 16
// compress-segment n/k tile (svck0) in RunAicQK/RunAicSV (see cxa_aic_helper.h); the
// compress segment of the scores workspace is padded to a multiple of 4*svck0 because
// RunAicSV reads 4*svck0 compress-score elements per call.
#define CXA_SVCK0 64

// indexer
// 24 is the measured optimum for the tile-flat tiers (decode, >4096-row
// prefill): A/B showed tile 25 regressing 1.6-2.8%. The 22/17 tiers (chunked
// prefill / mixed) are host-side overrides, still <= this macro.
#define MAX_INDEXER_Q_TILE_LEN 24
#define MAX_INDEXER_KV_TILE_LEN 4096
// Rows of index-KV aggregated into one QK mmad / one score write. The score
// write (L0C->GM fixpipe) drains PIPE_FIX on every call, so its cost scales
// with the number of calls, not bytes; 128 rows amortise 4 index pages per
// flush. Must be a multiple of the index page size at the call sites (the
// cube loop uses floor(INDEXER_QK_ROWS / blockSize) pages per chunk).
#define INDEXER_QK_ROWS 128
#define INDEXER_C8_TILE_ROWS 32
#define QUANT_CACHE_C8_MAX_DIM 4096
#define QUANT_Q_C8_MAX_DIM 4096
#if MAX_INDEXER_KV_TILE_LEN > INIT_MIN_SEQ_POS
#error "MAX_INDEXER_KV_TILE_LEN must not exceed INIT_MIN_SEQ_POS"
#endif
#define MAX_TOPK_NUM 2048
// Runtime topk row width may exceed MAX_TOPK_NUM: the GLM5 kpool path packs the
// PKI causal tail into columns [topK, topK+kpool-1) (e.g. 2048+3=2051). The aiv
// softmax mask walks 128-slot blocks, so widened rows are padded to TOPK_RUN_ALIGN
// slots with -1 (2051 -> 2176); MAX_TOPK_NUM stays the bound for DSA shapes.
#define TOPK_RUN_ALIGN 128
#define MAX_TOPK_RUN_NUM ((MAX_TOPK_NUM + 8 + TOPK_RUN_ALIGN - 1) / TOPK_RUN_ALIGN * TOPK_RUN_ALIGN)
// RunAivSoftmaxPingPong row bound: softmax row len = MAX(outN, topK +
// swaSegWidth) must fit UB for the worst-case feature mix (saveMaxSum + topK +
// attnSink on); binding scenario SWA + topK = 195072B at MAX_TOPK_NUM (1536B
// slack, static_asserts in softmax_attn_aiv.h). Enforced host-side by flash_cxa
// and flash_mla_v2 / mla_v2 / flash_attention; cxa's row by the Python layer.
#define MAX_SOFTMAX_PINGPONG_LEN 10496
// RunAivSoftmaxLong row capacity (host guard XliteOpCXA + kernel assert): the
// layout is exactly full at 127 sub-blocks without the conditional sink slot,
// capping the sink path at 126 (C220); 254 = VECTOR_MAX_REPEAT - 1
// (static_assert in softmax_attn_aiv.h).
#define SOFTMAX_LONG_SUB_CONTEXT_SIZE (254 * (VECTOR_MAX_BYTESIZE / 4))
// Arch-independent long-path row cap: the stage1/stage2 merge flags (maxFlag[])
// hold one slot per sub-block — C310's 248KB UB would otherwise derive 238 sink
// sub-blocks the fixed flag array cannot index (kernel_macro.h MIN() is
// unusable here: it includes this file).
#define SOFTMAX_LONG_MAX_SUB_BLOCK_NUM 128
#define SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM_UB                                                  \
    ((UB_SIZE / VECTOR_MAX_BYTESIZE - 8 * SOFTMAX_LONG_SUB_CONTEXT_SIZE / VECTOR_MAX_BYTESIZE - \
      7) /                                                                                      \
     2)
#define SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM                                  \
    (SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM_UB > SOFTMAX_LONG_MAX_SUB_BLOCK_NUM \
         ? SOFTMAX_LONG_MAX_SUB_BLOCK_NUM                                    \
         : SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM_UB)
#define SOFTMAX_LONG_SINK_MAX_N \
    (SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM * SOFTMAX_LONG_SUB_CONTEXT_SIZE)
// SWA segment width bound: swaSegWidth = windowSize + XLITE_MAX_M0 +
// K_BLOCK_SIZE_2B (cxa.h / flash_cxa.h); the host rejects wider windows —
// inTopK holds topK + swaSegWidth and must stay within the budget above.
#define MAX_SWA_SEG_WIDTH 4096
#define SOFTMAX_MASK_CHUNK 2048  // topkMask vand-slot granularity
#define MSD_MERGE_DEQUANT_MAX_N 8064

// kpool tail
#define KPOOL_TAIL_MAX_HEAD_DIM 256  // kpool_tail input caps
#define KPOOL_TAIL_MAX_KPOOL 8

// muls
#define MAX_MULS_CALC_NUM 16320

// add
// Row width (in elements) of the elementwise kernel's 64-lane fp32 repeat
// envelope: the Level-0 repeat count is a uint8 field, so a wider row wraps
// it to zero and silently corrupts the output. XliteOpAdd rejects wider rows.
#define ADD_MAX_ROW_ELEMS 16320

// silu_and_mul
// Hidden-size (dim * sizeof(CalType)) byte budget of one UB piece for the
// templated fp16/fp32 kernel (MAX_HIDDENSIZE_PER_PIECE aliases it): a wider
// hidden slice zeroes tokens_per_tile and hangs the tile loop (issue #40), so
// XliteOpSiluAndMul rejects it at the host; bf16 splits wide rows, exempt.
#define SILU_AND_MUL_MAX_HIDDENSIZE_BYTES 38912

// experts_counts_sum
// experts_counts_sum shape envelope (issue #45): the host rejects shapes
// beyond these component bounds and experts_counts_sum.cpp static_asserts the
// corner fits UB_SIZE (the need is monotone in both arguments, so component
// bounds suffice); rectangular/conservative to keep the host layout-decoupled.
#define EXPERTS_COUNTS_SUM_MAX_EXPERTS 384
#define EXPERTS_COUNTS_SUM_MAX_EP_SIZE 120

// beta_decay
// num_v_heads envelope (issue #69): the kernel lays out 11 zero-based UB slots
// on the fp16/bf16 path (4 narrow conv staging + 7 fp32 buffers), each 256B
// aligned and sized from num_v_heads, so the need peaks at
// 4*ROUND_UP(2H,256) + 7*ROUND_UP(4H,256) bytes — 184320B at the zero-padding
// corner H=5120. The raw 184KB dav_c220 TPipe bound (192KB UB minus the 8KB
// library band) would allow up to H=5184 (187136B); 5120 keeps every slot
// padding-free and stays conservative. The uint8 Level-0 repeat fields cap H
// at 16320 on the fp32 side, so the UB budget binds first. XliteOpBetaDecay
// rejects wider head counts instead of silently overflowing UB.
#define BETA_DECAY_MAX_V_HEADS 5120

// sigmoid_topk / sqrtsoftplus_hash_topk
// Weight-gather contract (issue #70): both kernels compute the gather byte offsets with
// Muls srcBlkStride=0, so the 8 source 32B blocks of the repeat re-read the same block and
// only indicesTopK[0..7] ever reach the 64-lane Gather — weightsTopK[i] =
// weights[indices[i % 8]]. With topK > 8 the routed weights at positions [8, topK)
// silently duplicate the first 8 experts' weights (and mismatch the output bitmap), and
// the ReduceSum(topK) normalization denominator absorbs the duplicates. Enforced by the
// XliteOpSigmoidTopK / XliteOpSqrtsoftplusHashTopK host guards; widening beyond 8 needs
// the kernel gather rewritten to per-lane offsets (canonical Muls stride plus a gather
// mask re-window), which changes the codegen shape of both kernels.
#define MOE_GATE_MAX_TOPK 8

// bench micro-benchmark op selector: each merged bench_<ct> kernel (bench_aic /
// bench_aiv / bench_mix) dispatches on this uint32_t; host (op.cpp) and kernel
// (microbench.h) share the enum so the per-core-type dispatch stays in sync.
enum BenchOp : uint32_t {
    // ---- AIC / AIV / MIX ----
    BENCH_OP_EMPTY = 0,  // empty launch-floor probe (all 3 core types)
    // ---- AIC / AIV (no MIX): scalar dependent chains, default build ----
    BENCH_OP_SCALAR_ADD = 1,
    BENCH_OP_SCALAR_XOR = 2,
    BENCH_OP_SCALAR_MUL = 3,
    BENCH_OP_SCALAR_DIV = 4,
    BENCH_OP_SCALAR_FADD = 5,  // float variant
    BENCH_OP_SCALAR_ADD_UNROLL4 = 6,
    // ---- Timed twins (MICROBENCH_TIMED only) ----
    BENCH_OP_SCALAR_ADD_TIMED = 7,
    BENCH_OP_SCALAR_XOR_TIMED = 8,
    BENCH_OP_SCALAR_MUL_TIMED = 9,
    BENCH_OP_SCALAR_DIV_TIMED = 10,
    BENCH_OP_SCALAR_FADD_TIMED = 11,
    BENCH_OP_SCALAR_ADD_UNROLL4_TIMED = 12,
    // ---- AIC only (MICROBENCH_TIMED) ----
    BENCH_OP_CUBE_MMAD = 13,
    // ---- AIV only (MICROBENCH_TIMED) ----
    BENCH_OP_MTE_READ = 14,
    BENCH_OP_MTE_WRITE = 15,
    BENCH_OP_MTE_COPY = 16,
    BENCH_OP_MTE_CHASE = 17,
    BENCH_OP_VEC_ADD_F32 = 18,
    BENCH_OP_VEC_MUL_F32 = 19,
    BENCH_OP_VEC_ADD_I32 = 20,
    BENCH_OP_VEC_ADD_F16 = 21,
    BENCH_OP_VEC_SQRT_F32 = 22,
    BENCH_OP_VEC_EXP_F32 = 23,
};
#endif
