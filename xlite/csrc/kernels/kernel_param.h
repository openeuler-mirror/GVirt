/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_KERNEL_PARAM_H_
#define _XLITE_KERNEL_PARAM_H_
// DIV_ROUND_UP fallback for TUs that include this header without base.h /
// kernel_macro.h; identical to both definitions.
#ifndef DIV_ROUND_UP
#define DIV_ROUND_UP(x, y) (((x) + ((y) - 1)) / (y))
#endif

#include <cstdint>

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

// RDMA (HCCP RoCE in-die) device-side state. Host fills this and passes it as a
// __gm__ pointer, mirroring XcclParam's pattern. One peer slot per remote rank.
// Layout derives from shmem's in-die WQE engine (ai_data_plane_info -> AiQpRMAWQ/
// AiQpRMACQ) so the kernel can drive WQE/doorbell/CQE without per-call host work.
// One RDMA-WRITE WQE carries at most this many payload bytes (larger messages
// split into pieces). The collective gate also caps the CHUNK at this bound, so
// every post is single-piece: mixed-size back-to-back multi-piece sequences
// lose WQEs on the NIC even though isolated single-size runs pass, and the
// extra chunk headroom is not worth an unreachable-by-contract risk — chunks
// wider than this fall back to HCCL.
#define XLITE_RDMA_WQE_MAX_BYTES (8U * 1024U * 1024U)
#define XLITE_RDMA_WQE_CTX_BYTES 32  // 32B control ctx (opcode/owner/len/rkey/VA)
#define XLITE_RDMA_SGE_BYTES 16      // 16B SGE (len/lkey/addr); WQE total 48B, wqeSize pad 64
struct RdmaSqCtx {
    uint32_t wqn;       // queue number (doorbell DB_TAG)
    uint64_t bufAddr;   // sqVa: WQE ring base
    uint32_t wqeSize;   // per-WQE slot bytes (64)
    uint32_t depth;     // ring depth (power of 2)
    uint64_t headAddr;  // producer index (PI) address
    uint64_t tailAddr;  // consumer index (CI) address
    uint64_t dbHwVa;    // hardware doorbell register address
    uint32_t sl;        // service level (doorbell DB_SL)
};
struct RdmaCqCtx {
    uint32_t cqn;         // completion queue number (doorbell DB_TAG)
    uint64_t bufAddr;     // cqVa: CQE ring base
    uint32_t cqeSize;     // per-CQE bytes (32)
    uint32_t depth;       // ring depth (power of 2)
    uint64_t cqTailAddr;  // CQ consumer index address
    uint64_t dbHwVa;      // hardware doorbell register address
};
struct RdmaMr {
    uint64_t addr;  // registered memory base (local or remote VA)
    uint64_t size;
    uint32_t lkey;
    uint32_t rkey;
};
#define XLITE_RDMA_QPS_MAX 4  // QPs per edge (extra QPs = parallel NIC streams)
struct RdmaParam {
    // Full-mesh layout: sq[p*QPS_MAX+q]/cq[...] = MY QP q toward peer p (both
    // endpoints of each edge create every QP — CM handshake needs both). A WQE
    // for peer p posts on QP q of that edge; its CQEs land in cq[p*QPS_MAX+q].
    // QP 0 carries the stamps; extra QPs (q>0) carry only parallel data slices.
    RdmaSqCtx sq[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX];
    RdmaCqCtx cq[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX];
    RdmaMr localMr;  // this rank's scratch MR base (addr shared; lkey is per-QP below)
    uint32_t localLkeyQp[XLITE_CCL_MAX_RANK_SIZE * XLITE_RDMA_QPS_MAX];  // MY lkey on QP (p,q)
    RdmaMr remoteMr[XLITE_CCL_MAX_RANK_SIZE];  // peer p's scratch MR (addr; rkey per QP below)
    RdmaMr remoteMrQp[XLITE_CCL_MAX_RANK_SIZE *
                      XLITE_RDMA_QPS_MAX];  // peer (p,q): addr+rkey registered on ITS QP q
    uint64_t capBytes;  // send-area capacity; chunkCap = capBytes / rankSize (same on all ranks)
    uint32_t myRankId;
    uint32_t rankSize;
    uint32_t qps;  // QPs created per edge (host-filled; kernel uses min(qps, auto))
    // Kernel-side fail mirror on a PLAIN (non-NIC-registered) allocation: the
    // post-launch check D2Hs this word, and the SDMA engine must not touch the
    // NIC-registered scratch while fabric traffic is in flight.
    uint32_t hostFail;
};

// rdma scratch MR layout (one allocation per rank, registered once, rkey
// exchanged at init; NIC writes land in it, kernel reads/writes it, host D2H-able):
//   [0, 256)            stamp + forensics page: slot[r] @ r*4 for r < 16, then
//                       DIAG(64)/MARK(80)/FAIL(84)/CYC(88,92)/stage(96..159).
//                       The host gate pins RDMA to
//                       rankSize <= XLITE_RDMA_MAX_RANKS.
//   [256, 256+cap)      sendArea — my input copy (WQE SGE source region)
//   [256+cap, ...)      rsRecv — parity-doubled, slot stride 2*chunkCap,
//                       +Parity()*chunkCap per generation
//   [256+3cap, ...)     agRecv — parity-doubled, same slot math as rsRecv
// cap = (scratchBytes-256)/5, chunkCap = cap/rankSize (identical on all ranks).
// Stamp protocol: stamp = 2*generation + phase (0 = rs/data, 1 = ag) written to
// MY slot, SGE'd to peer's slot[me]; receivers poll slot[p] >= 2*gen+phase.
// Per-QP WQE ordering (data before stamp on the same QP) makes a stamp imply
// the peer's data landed — stamps are the only cross-rank sync needed.
#define XLITE_RDMA_OFF_SEND XLITE_RDMA_SLOTS_BYTES  // 256: 16 stamp slots + forensics
// rsRecv/agRecv are DOUBLE-BUFFERED by generation parity: a peer running one
// iteration ahead (the max skew the stamp back-pressure allows before it must
// wait for my stamp) posts its next data into the OTHER parity slot, so my
// in-flight reduce/copy-out can never observe a torn overwrite.
#define XLITE_RDMA_OFF_RS(cap) (XLITE_RDMA_SLOTS_BYTES + (cap))
#define XLITE_RDMA_OFF_AG(cap) (XLITE_RDMA_SLOTS_BYTES + 3 * (cap))
#define XLITE_RDMA_SLOTS_BYTES 256
// Stamp/forensics page capacity: 16 stamp slots share the 256B page with the
// forensics words — the RDMA dispatch refuses rankSize above this (falls to
// HCCL, which handles any rank size).
#define XLITE_RDMA_MAX_RANKS 16U
#define XLITE_RDMA_DIAG_OFF 64
#define XLITE_RDMA_MARK_OFF 80
#define XLITE_RDMA_FAIL_OFF 84
#define XLITE_RDMA_CYC0_OFF 88
#define XLITE_RDMA_CYC1_OFF 92
#define XLITE_RDMA_STAGE_OFF 96

// norm
#define RMS_NORM_SIGMOID_GATE_TILE_ROWS 32
#define RMS_NORM_SIGMOID_GATE_MAX_HEAD_DIM 256

enum class NormKind {
    Rms,
    Layer,
    L2,
};

// hardware
#define UB_BLOCK_SIZE 32         // unified buffer block size in bytes
#define VECTOR_MAX_BYTESIZE 256  // The maximum byte size of one repeat in vector
#define UB_BUF_ALIGN_SIZE 32     // The align size of UB buffer address; i.e., BLOCK_SIZE
// Device-only arch gate (ccec __NPU_ARCH__, 2201 on A3 / 3510 on A5); host TUs
// have no __NPU_ARCH__ and take the runtime hwCap.ubSize mirrors below instead.
#if __NPU_ARCH__ != 3510
#define UB_SIZE 196608  // 192KB, total size of unified buffer (UB), = UB_BANK_SIZE * UB_BANK_NUM
#else
#define UB_SIZE 253952  // 248KB usable; the 256KB bank total has 8KB reserved
#endif
// embed UB budget in bytes: [zero template | ping | pong] staging, dim elements
// each, so the whole 3 * dim * sizeof(Dtype) row staging must fit one UB.
#define EMBED_UB_BUDGET UB_SIZE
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
// BF16 Q RoPE budget per token: model.cpp tiles Q rows to headsPerTile = this /
// ropeHeadDim (44B/elem conservative corner; XliteOpRopeComplex has no host guard).
inline uint32_t ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN(uint64_t ubSize)
{
    return ubSize >= 253952 ? 5504 : 4096;
}
// MLA-C8 capacity envelope (mla_prepare_c8 / mla_cache_c8): the kernels only
// debug-assert the ping-pong fit, so the shape is pinned here and host-guarded.
#if __NPU_ARCH__ != 3510
#define MLA_PREPARE_C8_MAX_LATENT_DIM 6784
#define MLA_CACHE_C8_MAX_LATENT_DIM 10624
#else
#define MLA_PREPARE_C8_MAX_LATENT_DIM 8960
#define MLA_CACHE_C8_MAX_LATENT_DIM 13824
#endif
inline uint32_t MlaPrepareC8MaxLatent(uint64_t ubSize)
{
    return ubSize >= 253952 ? 8960 : 6784;
}
inline uint32_t MlaCacheC8MaxLatent(uint64_t ubSize)
{
    return ubSize >= 253952 ? 13824 : 10624;
}
#define MLA_C8_MAX_ROPE_DIM 256
// Fused C8: softmax + two gather slots use 174656 B at topK=2048 and the
// dimension limits below. MlaAicHelper loads the whole RoPE head in one L0 tile.
#define GATHER_MLA_C8_MAX_LATENT_DIM 512
#define GATHER_MLA_C8_MAX_ROPE_DIM 128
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
// Target number of index-KV cache rows aggregated into one QK/score chunk.
// This is a row target, not a query-row count or a single page bound: when
// blockSize < 128 the chunk spans floor(128 / blockSize) cache pages (for
// example four blockSize=32 pages or eight blockSize=16 pages). The L0C->GM
// score fixpipe drains on every call, so 128-row chunks amortise its cost.
#define INDEXER_KV_CHUNK_ROWS 128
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
// RunAivSoftmaxPingPong row bound: row len = MAX(outN, topK + swaSegWidth) must fit UB
// at the worst feature mix (1792B per 128-element step + 48128B fixed; host-enforced).
#if __NPU_ARCH__ != 3510
#define MAX_SOFTMAX_PINGPONG_LEN 10496
#else
#define MAX_SOFTMAX_PINGPONG_LEN 14592
#endif
inline uint32_t SoftmaxPingPongLenCap(uint64_t ubSize)
{
    return ubSize >= 253952 ? 14592 : 10496;
}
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
// Host-side runtime sink-row bound (the 3510 UB column of the device clamp above).
inline uint64_t SoftmaxLongSinkMaxN(uint64_t ubSize)
{
    uint32_t numUb =
        static_cast<uint32_t>((ubSize / VECTOR_MAX_BYTESIZE -
                               8 * SOFTMAX_LONG_SUB_CONTEXT_SIZE / VECTOR_MAX_BYTESIZE - 7) /
                              2);
    uint32_t num = numUb > SOFTMAX_LONG_MAX_SUB_BLOCK_NUM ? SOFTMAX_LONG_MAX_SUB_BLOCK_NUM : numUb;
    return static_cast<uint64_t>(num) * SOFTMAX_LONG_SUB_CONTEXT_SIZE;
}
// SWA segment width bound: swaSegWidth = windowSize + XLITE_MAX_M0 +
// K_BLOCK_SIZE_2B (cxa.h / flash_cxa.h); the host rejects wider windows —
// inTopK holds topK + swaSegWidth and must stay within the budget above.
#define MAX_SWA_SEG_WIDTH 4096
#define SOFTMAX_MASK_CHUNK 2048  // topkMask vand-slot granularity
// MSD result merge row bound (msd_merge_dequant): single-row layout, 24B/elem on
// n_pad = ROUND_UP(n, 128) + a 32B counts slice (host-side guard).
inline uint32_t MSD_MERGE_DEQUANT_MAX_N(uint64_t ubSize)
{
    return static_cast<uint32_t>((ubSize - UB_BUF_ALIGN_SIZE) / 24 / 128 * 128);
}

// kpool tail
#define KPOOL_TAIL_MAX_HEAD_DIM 256  // kpool_tail input caps
#define KPOOL_TAIL_MAX_KPOOL 8

// muls
#define MAX_MULS_CALC_NUM 16320  // uint8 repeat ceiling (255*64), arch-independent
// Chunked fast path cap: DIV_ROUND_UP packing of half the max row keeps every
// chunk envelope <= MAX_MULS_CALC_NUM; wider rows run as single-row chunks.
// Expression macros (host/device mirror; DIV_ROUND_UP expands only at use sites).
#define MULS_CHUNK_ELEMS (MAX_MULS_CALC_NUM / 2)
#define MULS_ROWS_PER_CHUNK(calcNum_) DIV_ROUND_UP(MULS_CHUNK_ELEMS, (calcNum_))
// 2D-burst eligibility: 32B-granular blockLen/rowGap/offset and rowGap within
// the uint16 stride field; shape0, calcNum and the calc range are host-checked.
#define MULS_CHUNK_ELIGIBLE(shape1_, calcOffset_, calcNum_, elemBytes_) \
    (((calcOffset_) * (elemBytes_)) % UB_BLOCK_SIZE == 0 &&             \
     ((calcNum_) * (elemBytes_)) % UB_BLOCK_SIZE == 0 &&                \
     (((shape1_) - (calcNum_)) * (elemBytes_)) % UB_BLOCK_SIZE == 0 &&  \
     ((shape1_) - (calcNum_)) * (elemBytes_) / UB_BLOCK_SIZE <= UINT16_MAX)

// unpack_activation chunked fast path: rows batch into flat R-row chunks, UB
// footprint 11 x rows x k bytes; caps 16KB C220 / 20KB C310 fit the usable UBs
// (188416 / 253952) below.
#if __NPU_ARCH__ != 3510
#define UNPACK_CHUNK_BYTES 16384
#else
#define UNPACK_CHUNK_BYTES 20480
#endif
// Host mirror of the arch branch.
inline uint64_t UnpackChunkBytes(uint64_t ubSize)
{
    return ubSize >= 253952 ? 20480 : 16384;
}
// Host guard: the largest k whose R=1 layout (the widest legacy chunk) fits the
// usable UB — C220 usable 188416 (TMP_UB_OFFSET, 184 KiB), C310 253952.
inline uint64_t UnpackMaxRowBytes(uint64_t ubSize)
{
    const uint64_t usable = ubSize >= 253952 ? 253952 : 188416;
    return usable / 11 / 256 * 256;
}
// Rows per chunk (host/device derive identically): 4 for narrow k, shrinking
// to 1 as the row width grows.
#define UNPACK_ROWS_PER_CHUNK(bytes_, k_) \
    ((k_) * 4 <= (bytes_) ? 4 : ((k_) * 2 <= (bytes_) ? 2 : 1))
// Expression macro (host/device): flat R-row bursts need k % 512 == 0 (kh_pad
// == k_pad/2 keeps every repeat envelope exact, no envelope slop) within the
// uint8 repeat ceiling.
#define UNPACK_CHUNK_ELIGIBLE(bytes_, k_) \
    ((k_) > 0 && (k_) % 512 == 0 && UNPACK_ROWS_PER_CHUNK(bytes_, k_) * ((k_) / 128) <= 255)

// add
// Row width (in elements) of the elementwise kernel's 64-lane fp32 repeat
// envelope: the Level-0 repeat count is a uint8 field, so a wider row wraps
// it to zero and silently corrupts the output. XliteOpAdd rejects wider rows.
#define ADD_MAX_ROW_ELEMS 16320

// silu_gate_mul / sigmoid_gate_mul flat-stream tile cap (elements), shared by the
// device kernel and the host grid setup; measured 950PR_9599: 4096 beats 2048 by 2-5%.
#if __NPU_ARCH__ != 3510
#define SILU_GATE_MUL_MAX_TILE 2048
#else
#define SILU_GATE_MUL_MAX_TILE 4096
#endif
// Host mirror of the arch branch: hwCap.ubSize is 196608 (C220) vs 253952 (C310).
inline uint64_t SiluGateMulTileCap(uint64_t ubSize)
{
    return ubSize >= 253952 ? 4096 : 2048;
}

// Outer grid rows for XliteOpSiluGateMul: with dim no wider than the tile the
// kernel packs whole rows per chunk, else the grid stays per-row.
inline uint64_t SiluGateMulGridRows(uint64_t ubSize, uint64_t numTokens, uint64_t dim)
{
    const uint64_t tile = SiluGateMulTileCap(ubSize);
    if (dim >= 1 && dim <= tile) {
        const uint64_t chunkTokens = tile / dim;
        return DIV_ROUND_UP(numTokens, chunkTokens);
    }
    return numTokens;
}

// silu_and_mul
// Hidden-size byte budget of one UB piece for the fp16/fp32 kernel: five-segment
// layout + 2048B tail must fit UB (5*38912 + 2048 = 196608 exact on C220; 50176 on C310).
#if __NPU_ARCH__ != 3510
#define SILU_AND_MUL_MAX_HIDDENSIZE_BYTES 38912
#else
#define SILU_AND_MUL_MAX_HIDDENSIZE_BYTES 50176
#endif
inline uint32_t SiluAndMulMaxHiddenBytes(uint64_t ubSize)
{
    return ubSize >= 253952 ? 50176 : 38912;
}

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
