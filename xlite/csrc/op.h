/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_OP_H_
#define _XLITE_OP_H_

#include "base.h"
#include "runtime.h"
#include "ascend.h"
#include "auto_tuner.h"
#include "kernels/kernel_param.h"

static_assert(MAX_KV_TILE_SIZE <= MAX_SOFTMAX_PINGPONG_LEN);

HcclDataType XDtype2HcclDtype(enum XDtype dtype);
// Intersect each request with [shardBegin, shardEnd) in the flattened batch:
// local query starts index the rank-local token buffer, local cached lengths
// include preceding tokens of the same request, and localSlotMapping addresses
// a contiguous temporary KV buffer (block size 1).
void XliteOpDsaCpMetadata(XRuntime &rt, XTensor &queryStartLoc, XTensor &queryLens,
                          XTensor &cachedLens, XTensor &localQueryStartLoc, XTensor &localQueryLens,
                          XTensor &localCachedLens, XTensor &localSlotMapping, uint32_t batch,
                          uint32_t shardBegin, uint32_t shardEnd);
// Write the valid rows of gathered new KV to this rank's paged cache using
// global slots. Negative slots are skipped; numTokens excludes gather padding.
void XliteOpDsaCpWriteKVCacheBySlot(XRuntime &rt, XTensor &input, XTensor &cache,
                                    XTensor &slotMapping, uint32_t numTokens, uint32_t blockSize);
// Gather TP input-channel shards in their original format. The returned pool
// tensor contains a full weight; the caller releases it after projection.
XTensor &XliteOpDsaCpGatherWeight(XRuntime &rt, XTensor &weight, bool transposed = false);
// Reorder AllGathered NZ weights from [rank, N1, ...] into [N1, rank, ...] at
// whole-NZ-block granularity; exposed for kernel-level testing.
void XliteOpDsaCpReorderWo(XRuntime &rt, XTensor &input, XTensor &output, uint32_t ranks,
                           uint32_t columnBlocks, uint64_t blockBytes);
void XliteOpAllGather(XRuntime &rt, XTensor &in, XTensor &out, enum commType type,
                      bool fetchOffset = false, DebugSrcLoc loc = UNKNOWN_DBG_LOC,
                      uint32_t copySize = COPY_SIZE);
void XliteOpReduceScatter(XRuntime &rt, XTensor &in, XTensor &out, enum commType type,
                          bool fetchOffset = false, DebugSrcLoc loc = UNKNOWN_DBG_LOC,
                          uint32_t copySize = COPY_SIZE);
void XliteOpAllReduceSum(XRuntime &rt, XTensor &in, XTensor &out, enum commType type,
                         bool fetchOffset = false, DebugSrcLoc loc = UNKNOWN_DBG_LOC,
                         uint32_t copySize = COPY_SIZE);
void XliteOpAlltoAllV(XRuntime &rt, XTensor &in, XTensor &out, XTensor &sendCounts,
                      XTensor &recvCounts, XTensor &sdispls, XTensor &rdispls, enum commType type,
                      DebugSrcLoc loc = UNKNOWN_DBG_LOC);

void XliteOpEmbed(XRuntime &rt, XTensor &in, XTensor &embed, uint32_t start, uint32_t end,
                  XTensor &out);
void XliteOpRmsNorm(XRuntime &rt, XTensor &in, const XTensor &norm, XTensor &out, float normEps,
                    uint32_t normDim, bool useNorm = true, const XTensor &normBias = XTensor(),
                    uint32_t cntPerToken = 1, uint32_t inStartOffset = 0,
                    uint32_t outStartOffset = 0, const XTensor &variance = XTensor());
void XliteOpRmsNormSigmoidGate(XRuntime &rt, XTensor &in, XTensor &gate, const XTensor &norm,
                               XTensor &out, uint32_t headDim, float normEps);
void XliteOpLayerNorm(XRuntime &rt, XTensor &in, XTensor &norm, XTensor &normBias, XTensor &out,
                      float normEps, uint32_t normDim, uint32_t cntPerToken = 1,
                      uint32_t inStartOffset = 0, uint32_t outStartOffset = 0);
void XliteOpL2Norm(XRuntime &rt, XTensor &in, XTensor &out, float normEps, uint32_t normDim,
                   uint32_t cntPerToken = 1, uint32_t inStartOffset = 0,
                   uint32_t outStartOffset = 0);
void XliteOpAdd(XRuntime &rt, XTensor &in1, XTensor &in2, XTensor &out);
// out = (A * B + bias) * scaleB (W8A8: per-column dequant scale); MXFP8 on dav_3510
// (issue #47 T5): fp8 + per-32-group e8m0 scaleB [n,k/32] + scaleA [m,k/32] in-cube.
void XliteOpMatmul(XRuntime &rt, XTensor &in, XTensor &weight, XTensor &out,
                   const XTensor &bias = XTensor(), const XTensor &scaleB = XTensor(),
                   bool transpose = false, uint64_t m0 = MATMUL_M0_N0_K0_DEFAULT_VALUE,
                   uint64_t n0 = MATMUL_M0_N0_K0_DEFAULT_VALUE,
                   uint64_t k0 = MATMUL_M0_N0_K0_DEFAULT_VALUE, const XTensor &scaleA = XTensor());

void XliteOpSiluAndMul(XRuntime &rt, XTensor &in, XTensor &out, const XTensor &num = XTensor(),
                       float swigluLimit = 0.0f);
void XliteOpCastDown(XRuntime &rt, XTensor &in, XTensor &out, XTensor &outScale);
void XliteOpCastUp(XRuntime &rt, XTensor &in, XTensor &inScale, XTensor &out);
// EPLB: when expertLoad is bound, Permutation adds this rank's per-physical-expert dispatch
// counts in place — expertLoad[i] += counts[i] * recordFlag — reading the shared device-side
// flag so captured graphs record exactly on controller-enabled steps. expertLoad is
// [counts.shape[0]] INT32; recordFlag is 1-element INT32/INT8.
void XliteOpPermutation(XRuntime &rt, XTensor &in, XTensor &routing, uint32_t start, uint32_t end,
                        XTensor &out, XTensor &unpIdx, XTensor &counts,
                        const XTensor &scaleIn = XTensor(), const XTensor &scaleOut = XTensor(),
                        const XTensor &expertLoad = XTensor(),
                        const XTensor &recordFlag = XTensor());
void XliteOpUnpermutation(XRuntime &rt, XTensor &in, XTensor &unpIdx, XTensor &routing,
                          XTensor &weights, uint32_t start, uint32_t end, XTensor &out);
// weights is an INT64 pointer table with no layout info: the caller passes the
// first local expert's nz flag.
void XliteOpGroupMatmul(XRuntime &rt, XTensor &in, XTensor &weights, XTensor &deqScales,
                        XTensor &counts, uint32_t start, uint32_t end, XDtype weightDtype,
                        long outDim, long inDim, XTensor &output, bool weightNZ = false,
                        bool transpose = false);
void XliteOpRopeCache(XRuntime &rt, XTensor &inout, XTensor &kCache, XTensor &vCache,
                      XTensor &position, XTensor &cossin, XTensor &slotMapping, uint32_t nHeads,
                      uint32_t nKvHeads, uint32_t headDim, uint32_t rotDim, uint32_t blockSize,
                      bool isNeox, uint64_t mropeMaskH, uint64_t mropeMaskW);
void XliteOpAttention(XRuntime &rt, XTensor &qkv, XTensor &kCache, XTensor &vCache, XTensor &qk,
                      XTensor &output, XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                      XTensor &blockTables, uint32_t nHeads, uint32_t nKvHeads, uint32_t headDim,
                      uint32_t blockSize, uint32_t batch);
void XliteOpFlashAttention(XRuntime &rt, XTensor &qkv, XTensor &kCache, XTensor &vCache,
                           XTensor &qk, XTensor &sv, XTensor &max, XTensor &sum, XTensor &lastMax,
                           XTensor &lastSum, XTensor &sync, XTensor &output, XTensor &queryStartLoc,
                           XTensor &lens, XTensor &cachedLens, XTensor &blockTables,
                           uint32_t nHeads, uint32_t nKvHeads, uint32_t headDim, uint32_t blockSize,
                           uint32_t batch, uint32_t tileSizeOfCachedKV = MAX_KV_TILE_SIZE);
void XliteOpCXA(XRuntime &rt, XTensor &q, XTensor &swaKCache, XTensor &compressKCache,
                XTensor &swaBlockTables, XTensor &compressBlockTables, uint32_t swaBlockSize,
                uint32_t compressBlockSize, XTensor &attnSink, XTensor &scores, XTensor &output,
                uint32_t batch, XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                uint32_t nHeads, uint32_t headDim, float scale, uint32_t windowSize,
                uint32_t kvSize, uint32_t compressRatio, uint32_t indexTopK,
                const XTensor &topkIndices = XTensor(), bool dense = false);
// Flash (online-softmax) variant of CXA: tiles the compress-token (KV-len)
// dimension into tileSizeOfCachedKV chunks merged with online softmax. Sparse
// (paged) path only; dense decode uses the non-flash cxa kernel.
void XliteOpFlashCXA(XRuntime &rt, XTensor &q, XTensor &swaKCache, XTensor &compressKCache,
                     XTensor &swaBlockTables, XTensor &compressBlockTables, uint32_t swaBlockSize,
                     uint32_t compressBlockSize, XTensor &attnSink, XTensor &qk, XTensor &sv,
                     XTensor &max, XTensor &sum, XTensor &lastMax, XTensor &lastSum, XTensor &sync,
                     XTensor &output, uint32_t batch, XTensor &queryStartLoc, XTensor &lens,
                     XTensor &cachedLens, uint32_t nHeads, uint32_t headDim, float scale,
                     uint32_t windowSize, uint32_t compressRatio, uint32_t indexTopK,
                     const XTensor &topkIndices = XTensor(),
                     uint32_t tileSizeOfCachedKV = MAX_KV_TILE_SIZE);
void XliteOpMLAV2(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache, XTensor &peCache,
                  XTensor &qk, XTensor &oAbsorb, XTensor &queryStartLoc, XTensor &lens,
                  XTensor &cachedLens, XTensor &blockTables, uint32_t nHeads, uint32_t ropeHeadDim,
                  uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, uint32_t maxSeqLen,
                  float scale, uint32_t topK = 0, const XTensor &topkIndices = XTensor(),
                  bool dense = false, bool densePerQuery = true);
void XliteOpFlashMLAV2(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache,
                       XTensor &peCache, XTensor &qk, XTensor &sv, XTensor &max, XTensor &sum,
                       XTensor &lastMax, XTensor &lastSum, XTensor &sync, XTensor &oAbsorb,
                       XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                       XTensor &blockTables, uint32_t nHeads, uint32_t ropeHeadDim,
                       uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, float scale,
                       uint32_t tileSizeOfCachedKV = MAX_KV_TILE_SIZE, uint32_t topK = 0,
                       const XTensor &topkIndices = XTensor(), bool dense = false);
// C8 supports sequential expansion with null indices.
void XliteOpGatherSparseKVCache(XRuntime &rt, XTensor &kCache, const XTensor &peCache,
                                XTensor &blockTables, XTensor &topkIndices, XTensor &queryStartLoc,
                                XTensor &queryLens, XTensor &cachedLens, XTensor &kDenseCache,
                                const XTensor &peDenseCache, uint32_t batch, uint32_t indexTopK,
                                uint32_t blockSize, uint32_t kvLoraRank, uint32_t ropeHeadDim,
                                uint32_t kvHeads, uint32_t compressRatio = 1,
                                uint32_t burstCopySize = GM_UB_BURST_SIZE,
                                const XTensor &kScaleCache = XTensor());
void XliteOpDsaCpGatherMLA(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache,
                           XTensor &peCache, XTensor &oAbsorb, XTensor &queryStartLoc,
                           XTensor &queryLens, XTensor &cachedLens, XTensor &blockTables,
                           XTensor &topkIndices, uint32_t nHeads, uint32_t ropeHeadDim,
                           uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, uint32_t topK,
                           float scale);
// Batch threshold routing the gather family (XliteOpGatherMLA) between the serial
// two-op path and the tile-level fused kernel: below it the per-row gather ∥
// softmax overlap cannot pay off at low row counts; at or above it it wins.
#define XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD 12
// Max query length for still treating a step as small prefill (decode / MTP):
// small prefill degrades to the serial two-op route below the batch threshold,
// larger (chunked) prefill always fuses when eligible.
#define XLITE_SMALL_PREFILL_THRESHOLD 6

// Row-tile batching factor; the tile workspace is TILE_WS_PHASES*ROW_TILE*aicNum rows
// (triple-buffered, derivation in gather_mla_v2.h). 1 today: decode callers have <= 1
// group row and a wider tile reopens the softmax scratch-parking geometry.
#ifndef XLITE_GATHER_MLA_ROW_TILE
#define XLITE_GATHER_MLA_ROW_TILE 1
#endif
#ifndef XLITE_GATHER_MLA_TILE_WS_PHASES
#define XLITE_GATHER_MLA_TILE_WS_PHASES 3
#endif
// Shared fused-kernel eligibility: mirrors the geometry throw set of
// XliteOpGatherMLAV2 (topk ceiling/alignment, M0 row budget, rank relation, 32B
// channel alignment, blockSize multiple) so both routers (model.cpp's family
// fold, op.cpp's internal dispatch) degrade to the serial two-op path instead of
// throwing. Keep in sync with the op's throws. indexTopK == 0 passes here yet
// still throws in the op — a zero-width gather is a caller bug, kept fail-loud.
inline bool GatherMlaV2FusedEligible(uint32_t indexTopK, uint32_t nHeads, uint32_t kvLoraRank,
                                     uint32_t ropeHeadDim, uint32_t blockSize)
{
    return indexTopK <= MAX_TOPK_NUM && indexTopK % (UB_BLOCK_SIZE / sizeof(uint16_t)) == 0 &&
           XLITE_GATHER_MLA_ROW_TILE * nHeads + 4 <= XLITE_MAX_M0 && kvLoraRank >= ropeHeadDim &&
           blockSize % GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP == 0 &&
           kvLoraRank % (UB_BLOCK_SIZE / sizeof(uint16_t)) == 0 &&
           ropeHeadDim % (UB_BLOCK_SIZE / sizeof(uint16_t)) == 0;
}
// Gather + MLA decode (dense path), fused-only with no serial fallback: per-row
// gather DMA (MTE2/MTE3) overlaps per-row softmax V-compute on the AIV. Geometry
// preconditions (GatherMlaV2FusedEligible) throw inside the op as the fail-loud
// backstop; the model call site routes to the serial two-op path instead. K/PE are
// bound positionally for BF16; packed SFA-C8 takes an empty pagedPeCache. kDense/peDense is the
// caller-allocated tile-local triple buffer ([3*ROW_TILE*aicNum, topK, dim], O(1) in
// m). QK/softmax/SV math matches XliteOpMLAV2(dense=true) per query row, so outputs
// are bit-identical to the serial reference. indexTopK is both gather's output width
// and the cube's maxSeqLen (dense cache tokens per query). The one routing caller is
// ForwardAttnMLAV2 (model.cpp): ineligible geometry degrades to the serial two-op path
// first (serial dense has no width ceiling), so the predicate degrades instead of
// diverging into "batch 11 runs, batch 12 throws"; the _C.cpp binding routes nothing.
void XliteOpGatherMLAV2(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &pagedKCache,
                        XTensor &pagedPeCache, XTensor &topkIndices, XTensor &blockTables,
                        XTensor &queryStartLoc, XTensor &queryLens, XTensor &cachedLens,
                        XTensor &kDense, XTensor &peDense, XTensor &qk, XTensor &oAbsorb,
                        uint32_t batch, uint32_t indexTopK, uint32_t blockSize, uint32_t kvLoraRank,
                        uint32_t ropeHeadDim, uint32_t nHeads, float scale,
                        uint32_t compressRatio = 1, uint32_t burstCopySize = GM_UB_BURST_SIZE);
// DSA sparse-gather attention, one call: the tile-pipelined fused kernel
// (XliteOpGatherMLAV2) when eligible, else the serial two-op sequence
// (XliteOpGatherSparseKVCache -> XliteOpMLAV2 dense) for small batches below
// XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD or fused-ineligible geometry; INT8 caches
// use the serial gather/dequant + BF16 MLA route. Allocates both routes' workspaces
// from the runtime pool. Routing contract: exactly one caller, ForwardAttnMLAV2.
void XliteOpGatherMLA(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache,
                      XTensor &peCache, XTensor &topkIndices, XTensor &blockTables,
                      XTensor &queryStartLoc, XTensor &queryLens, XTensor &cachedLens,
                      XTensor &oAbsorb, uint32_t numQueryTokens, uint32_t batch, uint32_t indexTopK,
                      uint32_t nHeads, uint32_t ropeHeadDim, uint32_t kvLoraRank, uint32_t nKvHeads,
                      uint32_t blockSize, uint32_t maxQueryLen, float scale,
                      const XTensor &kScaleCache = XTensor());
// MLA attention without Top-K gather: paged XliteOpMLAV2 when the cached KV fits one
// tile (maxSeqLen <= tileSizeOfCachedKV), flash (XliteOpFlashMLAV2) otherwise;
// topkIndices stays an optional sparse mask on both routes. INT8 caches are expanded
// into a BF16 cache shared by each request's queries.
void XliteOpMLA(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache, XTensor &peCache,
                XTensor &oAbsorb, XTensor &sync, XTensor &queryStartLoc, XTensor &queryLens,
                XTensor &cachedLens, XTensor &blockTables, uint32_t topkWidth,
                const XTensor &topkIndices, uint32_t nHeads, uint32_t ropeHeadDim,
                uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, uint32_t maxSeqLen,
                uint32_t numQueryTokens, uint32_t tileSizeOfCachedKV, float scale,
                const XTensor &kScaleCache = XTensor());
void XliteOpAddBias(XRuntime &rt, XTensor &input, XTensor &weight, XTensor &output);
void XliteOpAddAndRmsNorm(XRuntime &rt, XTensor &in, XTensor &addInOut, XTensor &norm,
                          float normEps, XTensor &out, const XTensor &normBias = XTensor());
// EPLB: expertReplicaRoutingTable is the per-layer [numRows, nRoutedExperts] INT32
// logical->physical table (upstream expert_replica_routing_table, replica rotation baked in).
// When bound, the gate scatters each token row t through table[t % numRows] and outputs
// physical-width [numTokens, outWeights.shape[1]] tensors; when empty, logical ids at
// nRoutedExperts width.
void XliteOpSoftmaxTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &outWeights,
                        XTensor &outRouting, uint32_t topK, bool normTopKProb,
                        const XTensor &expertReplicaRoutingTable = XTensor());
void XliteOpSigmoidTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &bias, float scale,
                        XTensor &outWeights, XTensor &outRouting, uint32_t nGroup,
                        uint32_t nTopkGroup, uint32_t topK, bool normTopKProb,
                        const XTensor &expertReplicaRoutingTable = XTensor());
void XliteOpSqrtsoftplusHashTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &bias,
                                 XTensor &inputIds, const XTensor &tid2eid, XTensor &outWeights,
                                 XTensor &routingMap, float scale, uint32_t topK, bool hash,
                                 const XTensor &expertReplicaRoutingTable = XTensor());
void XliteOpTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &outIndices,
                 XTensor &queryLens, XTensor &cachedLens, uint32_t batch, size_t k);
void XliteOpSoftmax(XRuntime &rt, uint32_t calcLen, XTensor &x);
void XliteOpSoftmaxLong(XRuntime &rt, uint32_t calcLen, XTensor &x, XTensor &expBuf);
void XliteOpRopeComplex(XRuntime &rt, uint32_t nLocalHeads, uint32_t stepDim, uint32_t outStepDim,
                        uint32_t ropeDim, uint32_t offset, uint32_t outOffset, XTensor &inputWithR,
                        XTensor &freqs, XTensor &position, XTensor &output, bool inverse = false,
                        bool outInterleaved = false, uint64_t minPosition = 0,
                        bool doRotate = false);
void XliteOpRopeComplexAndCache(XRuntime &rt, uint32_t nLocalHeads, uint32_t stepDim,
                                uint32_t ropeDim, uint32_t offset, uint32_t vdim,
                                XTensor &inputWithR, XTensor &freqs, XTensor &position,
                                uint32_t blockSize, XTensor &vCache, XTensor &slotMapping,
                                bool outInterleaved = false, bool doRotate = false);
void XliteOpMlaPrepare(XRuntime &rt, XTensor &attnQkvc, const XTensor &qNorm,
                       const XTensor &qNormBias, XTensor &attnNormQc, const XTensor &kvNorm,
                       const XTensor &kvNormBias, const XTensor &freqs, const XTensor &position,
                       uint32_t qLoraRank, uint32_t kvLoraRank, uint32_t ropeHeadDim,
                       uint32_t blockSize, XTensor &kCache, XTensor &peCache,
                       const XTensor &slotMapping, float normEps,
                       const XTensor &attnNormKvc = XTensor(),
                       const XTensor &kScaleCache = XTensor());
size_t MlaC8CacheBytes(uint32_t latentDim, uint32_t ropeDim);
void XliteOpMlaCacheC8(XRuntime &rt, XTensor &latent, XTensor &pe, const XTensor &slotMapping,
                       XTensor &cache);
void XliteOpQkRmsNorm(XRuntime &rt, XTensor &in, const XTensor &qNorm, const XTensor &qNormBias,
                      const XTensor &kNorm, const XTensor &kNormBias, XTensor &out, float normEps,
                      uint32_t qNormDim, uint32_t qCntPerToken, uint32_t kNormDim,
                      uint32_t kCntPerToken, uint32_t kStartOffset, bool useNorm,
                      const XTensor &qVariance = XTensor(), const XTensor &kVariance = XTensor());
void XliteOpIndexerPrepare(XRuntime &rt, XTensor &kw, const XTensor &kNorm,
                           const XTensor &kNormBias, const XTensor &freqs, const XTensor &position,
                           uint32_t indexHeadDim, uint32_t indexNHeads, uint32_t ropeHeadDim,
                           uint32_t blockSize, XTensor &indexKCache, const XTensor &slotMapping,
                           float normEps, const XTensor &q = XTensor(), float scale = 1.0f,
                           uint32_t topK = 2048, bool isLong = false, uint32_t tpSize = 1,
                           const XTensor &kScaleCache = XTensor(), const XTensor &q8 = XTensor(),
                           const XTensor &qScale = XTensor(),
                           const XTensor &scaledWeights = XTensor());

// LI-C8 writer only. Inputs are contiguous; K may have fused head-weight columns
// after its first 128 elements. Valid slots must be unique, or -1 for padding.
// Native callers validate indices and order producers/consumers on rt.stream.
void XliteOpIndexerKCacheC8(XRuntime &rt, const XTensor &k, const XTensor &kNorm,
                            const XTensor &kNormBias, const XTensor &freqs, const XTensor &position,
                            const XTensor &slotMapping, XTensor &kCache, const XTensor &scaleCache,
                            float normEps = 1e-6f);
void XliteOpQuantCacheC8(XRuntime &rt, const XTensor &x, const XTensor &slotMapping,
                         XTensor &kCache, XTensor &kScaleCache, uint32_t blockSize);
void XliteOpQuantQC8(XRuntime &rt, const XTensor &q, const XTensor &headWeight, XTensor &q8,
                     XTensor &scaledWeights, float rotateScale);
void XliteOpCompressor(XRuntime &rt, XTensor &kv, const XTensor &score, const XTensor &ape,
                       const XTensor &norm, const XTensor &freqs, XTensor &weightedSum,
                       const XTensor &queryStartLoc, const XTensor &queryLens,
                       const XTensor &cachedLens, uint32_t batch, uint32_t nTotalBlocks,
                       uint32_t ratio, uint32_t overlap, uint32_t headDim, uint32_t ropeHeadDim,
                       float normEps, XTensor &compressKv, const XTensor &compressPositions,
                       const XTensor &compressSlotMapping, uint32_t compressBlockSize,
                       XTensor &state, const XTensor &stateSlotMapping,
                       const XTensor &stateBlockTable, uint32_t stateBlockSize,
                       bool doRotate = false);
void XliteOpCompressorSlot(XRuntime &rt, const XTensor &kvBlockTable, const XTensor &cachedLens,
                           const XTensor &qLens, XTensor &outSlots, uint32_t batch, uint32_t ratio,
                           uint32_t storageBs);

void XliteOpQuant(XRuntime &rt, XTensor &x, XTensor &scale_reciprocal, XTensor &offset,
                  XTensor &out);
void XliteOpQuantDyn(XRuntime &rt, XTensor &x, XTensor &scale, XTensor &out,
                     const XTensor &num = XTensor());
// MXFP8 dynamic activation quant (dav_3510): fp8_e4m3(x/2^e) + e8m0 byte per
// (row, 32-element group); k % 64.
void XliteOpQuantDynMx(XRuntime &rt, XTensor &x, XTensor &scale, XTensor &out);
void XliteOpDeQuant(XRuntime &rt, XTensor &in, XTensor &out, const XTensor &scale = XTensor(),
                    const XTensor &num = XTensor());
void XliteOpMSDMergeDequant(XRuntime &rt, XTensor &yMerged, XTensor &scaleBiasPtrs, XTensor &counts,
                            uint32_t start, uint32_t end, XTensor &perTokenScale, XTensor &out);
void XliteOpMatmulDeQuant(XRuntime &rt, XTensor &in, XTensor &weight, XTensor &out,
                          const XTensor &quantBias = XTensor(),
                          const XTensor &weightScale = XTensor(), bool transpose = false,
                          const XTensor &outScale = XTensor(), const XTensor &num = XTensor());
void XliteOpFusionOperatorMatmulDequantPipeline(
    XRuntime &rt, XTensor &in, XTensor &weight, XTensor &out, const XTensor &quantBias = XTensor(),
    const XTensor &weightScale = XTensor(), bool transpose = false,
    const XTensor &outScale = XTensor(), const XTensor &num = XTensor(),
    uint64_t m0 = MATMUL_M0_N0_K0_DEFAULT_VALUE, uint64_t n0 = MATMUL_M0_N0_K0_DEFAULT_VALUE,
    uint64_t k0 = MATMUL_M0_N0_K0_DEFAULT_VALUE);
// Fused bf16 quant (static per-channel or dynamic per-token) -> int8 matmul
// (+fixpipe deqScale) -> dequant. xQuant ([m,k] INT8) is the quant workspace the
// AIVs fill and the AICs consume; outScale ([m] FP32) carries the per-token scales
// in dynQuant mode (written by quant, read back by dequant inside the kernel).
void XliteOpFusedQuantMatmulDequant(XRuntime &rt, XTensor &x, const XTensor &quantScaleRec,
                                    const XTensor &quantOffset, XTensor &weight, XTensor &out,
                                    const XTensor &quantBias, const XTensor &weightScale,
                                    XTensor &xQuant, XTensor &outScale, const XTensor &num,
                                    bool dynQuant, bool transpose = false,
                                    uint64_t m0 = MATMUL_M0_N0_K0_DEFAULT_VALUE,
                                    uint64_t n0 = MATMUL_M0_N0_K0_DEFAULT_VALUE,
                                    uint64_t k0 = MATMUL_M0_N0_K0_DEFAULT_VALUE);
constexpr uint32_t DEQUANT_SWIGLU_QUANT_MAX_DIM = 8192;
void XliteOpDequantSwiGLUQuant(XRuntime &rt, const XTensor &in, const XTensor &inScale,
                               XTensor &out, XTensor &outScale, const XTensor &num,
                               float swigluLimit);
// Routed-expert W8A8 remainder: in is already-quantized INT8 (QuantDyn or the MoE
// dispatch permutation-quant); dispatches between the fused (group_matmul + dequant)
// MIX kernel and the serial 2-launch chain. expectedRows: host-side estimate of
// sum(counts[start:end)) for the fused-vs-serial dispatch; 0 (default) = serial chain.
void XliteOpGroupMatmulDeQuant(XRuntime &rt, XTensor &in, XTensor &weights, XTensor &deqScales,
                               XTensor &counts, uint32_t start, uint32_t end, XDtype weightDtype,
                               long outDim, long inDim, XTensor &output, XTensor &outScale,
                               const XTensor &num = XTensor(), bool weightNZ = false,
                               bool transpose = false, uint64_t expectedRows = 0);
// Fused int8 grouped matmul (+fixpipe deqScale) -> dequant, one MIX launch. in
// ([m,k] INT8) is the pre-quantized activation; outScale ([m] FP32) carries the
// per-token scales from whichever quant stage ran before (empty when the producer
// wrote none — dequant then skips the per-token multiply, as in hasScale=false).
void XliteOpFusedGroupMatmulDequant(XRuntime &rt, XTensor &in, XTensor &weights, XTensor &deqScales,
                                    XTensor &counts, uint32_t start, uint32_t end,
                                    XDtype weightDtype, long outDim, long inDim, XTensor &output,
                                    XTensor &outScale, bool weightNZ = false,
                                    bool transpose = false);
void XliteOpConcat(XRuntime &rt, const std::vector<XTensor> &inputs, XTensor &out);
// Expand gathered GLM pool indices after removing rank-row padding. Only the
// compact 512 pool ids travel over TP; causal tails are rebuilt locally.
void XliteOpIndexerExpandPoolTopk(XRuntime &rt, XTensor &gathered, XTensor &positions,
                                  XTensor &identity, XTensor &out,
                                  const std::vector<uint32_t> &bounds, uint32_t capacity);
void XliteOpConcatCol(XRuntime &rt, const std::vector<XTensor> &inputs, XTensor &out);
void XliteOpSplitCol(XRuntime &rt, XTensor &in, const std::vector<XTensor> &outputs);
void XliteOpSplit(XRuntime &rt, XTensor &in, const std::vector<XTensor> &outputs,
                  const std::vector<size_t> &sizes, uint32_t numPackets);
void XliteOpSigmoidGateMul(XRuntime &rt, XTensor &attn, XTensor &gate, XTensor &out,
                           XTensor *add = nullptr);
void XliteOpIndexerScores(XRuntime &rt, XTensor &q, XTensor &kCache, XTensor &weight,
                          XTensor &scores, XTensor &queryStartLoc, XTensor &lens,
                          XTensor &cachedLens, XTensor &blockTables, uint32_t nHeads,
                          uint32_t headDim, uint32_t blockSize, uint32_t batch);
// kvSplit: 0 = serial (batch, query tile) tasks, 1 = (tile, chunk) tasks with the
// cross-core topK relay. qTile: 0 = the compile-time macro default; larger than
// MAX_INDEXER_Q_TILE_LEN is rejected because the kernel's L1 q/w staging is
// macro-sized at build time.
// Candidate pre-filter (two-level top-k level 1, V4.1): candidates is the persistent
// per-query-token buffer of candidateTopkBlocks int32 block IDs (mode 1 writes it,
// mode 2 reads it); candidateRelay is mode 1's running block-level topk across KV
// chunks — the candidates analogue of lastTopk. candidateMode: 0 = off (V4 default,
// byte-identical), 1 = source (emit top blocks by block-max score; forces serial
// kvSplit to keep the relay same-core; emits ascending-sorted IDs), 2 = consumer
// (degrade non-candidate scores to a large negative so the position top-k keeps
// candidates first, then binary-search the sorted IDs without re-sorting). Both modes
// require candidateBlockSize 8 — the kernel hardcodes 8 rows per group (the consumer's
// mask broadcast maps position p to group p/8, and the source's layouts assume it).
// Mode 1 additionally requires candidateTopkBlocks <= MAX_TOPK_NUM and a multiple
// of 8 (the emit's VEC scratch bases in mrgSortBuf1/totalSort stay 32B-aligned);
// host validates all of these.
void XliteOpIndexerTopK(XRuntime &rt, XTensor &q, XTensor &kCache, XTensor &weight, XTensor &scores,
                        XTensor &lastTopk, XTensor &seqPositions, XTensor &topkIndices,
                        XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                        XTensor &blockTables, XTensor &sync, uint32_t nHeads, uint32_t headDim,
                        uint32_t blockSize, uint32_t batch, uint32_t topK,
                        uint8_t skipDenseTopk = 0, const XTensor &kScaleCache = XTensor(),
                        uint32_t compressRatio = 1, uint8_t kvSplit = 0, uint8_t qTile = 0,
                        uint8_t packTail = 0, uint8_t reluQk = 1, uint32_t outStride = 0,
                        const XTensor &candidates = XTensor(),
                        const XTensor &candidateRelay = XTensor(), uint32_t candidateMode = 0,
                        uint32_t candidateTopkBlocks = 0, uint32_t candidateBlockSize = 0);
void XliteOpMuls(XRuntime &rt, XTensor &input, float scale, XTensor &output,
                 uint32_t calcOffset = 0, uint32_t calcNum = UINT32_MAX);
void XliteOpExpertsCountsSum(XRuntime &rt, XTensor &expertsCountsInput, XTensor &tokensPerEpgroup,
                             XTensor &expertsCountsOutput, uint32_t nRoutedExperts);
void XliteOpReorderMoE(XRuntime &rt, XTensor &in, XTensor &out, const XTensor &counts,
                       uint32_t hiddenSize, uint32_t localStart, uint32_t localEnd, bool forward);
void XliteOpTranspose_1_2(XRuntime &rt, XTensor &input, XTensor &output);
void XliteOpConv1dAndSiLUPaged(XRuntime &rt, XTensor &state, XTensor &input, XTensor &weight,
                               XTensor &output, XTensor &stateIndices,
                               XTensor *cachedLens = nullptr, uint32_t stateBlockSize = 0,
                               bool aligned = false, uint32_t stateLayout = 1,
                               uint32_t chanOffset = 0);
void XliteOpBetaDecay(XRuntime &rt, XTensor &b, XTensor &a, XTensor &A_log, XTensor &dt_bias,
                      XTensor &beta, XTensor &g, uint32_t bsz, uint32_t seqlen,
                      uint32_t num_v_heads);
// Single-token decode on native [P, Hv, V, K] pages; Q/K retain their Hk heads.
void XliteOpRecurrentGatedDeltaRulePaged(XRuntime &rt, XTensor &query, XTensor &key, XTensor &value,
                                         XTensor &beta, XTensor &g, XTensor &state, XTensor &out,
                                         XTensor *stateIndices, uint32_t batch, uint32_t kHeads,
                                         uint32_t vHeads, uint32_t kDim, uint32_t vDim,
                                         XTensor *cachedLens = nullptr, uint32_t stateBlockSize = 0,
                                         bool aligned = false);
// GLM-5.3-Flash KDA single-token decode: raw beta/gate sigmoid'd in-kernel,
// per-k decay, q/k L2-normed in-kernel. Raw inputs: beta [T, Hv], gate [T, Hk*K];
// aLog [Hk] / dtBias [Hk*K] are fp32 parameters.
void XliteOpRecurrentGatedDeltaRuleKdaPaged(XRuntime &rt, XTensor &query, XTensor &key,
                                            XTensor &value, XTensor &beta, XTensor &gate,
                                            XTensor &aLog, XTensor &dtBias, XTensor &state,
                                            XTensor &out, XTensor *stateIndices, uint32_t batch,
                                            uint32_t kHeads, uint32_t vHeads, uint32_t kDim,
                                            uint32_t vDim, float scale, float lowerBound,
                                            float normEps, XTensor *cachedLens = nullptr,
                                            uint32_t stateBlockSize = 0, bool aligned = false);
void XliteOpEinsumMhtHdtMhd(XRuntime &rt, XTensor &mht, XTensor &hdt, XTensor &mhd, uint32_t m,
                            uint32_t h, uint32_t t, uint32_t d, int T = -1, int D = -1);
void XliteOpEinsumMhtHtdMhd(XRuntime &rt, XTensor &mht, XTensor &htd, XTensor &mhd, uint32_t m,
                            uint32_t h, uint32_t t, uint32_t d, int T = -1, int D = -1);
void XliteOpUnpackActivation(XRuntime &rt, XTensor &input, XTensor &output);
void XliteOpHcAct(XRuntime &rt, XTensor &mixes, const XTensor &hcScale, const XTensor &hcBase,
                  XTensor &post, XTensor &comb, uint32_t hcMult, float eps, uint32_t sinkhornIters,
                  bool headOnly, XTensor &xResid, XTensor &output);
void XliteOpHcPost(XRuntime &rt, XTensor &x, XTensor &post, XTensor &comb, XTensor &residual,
                   XTensor &y, uint32_t m, uint32_t hcMult, uint32_t hidden);
void XliteOpHcSplitSinkhorn(XRuntime &rt, XTensor &mixes, const XTensor &hcScale,
                            const XTensor &hcBase, XTensor &pre, XTensor &post, XTensor &comb,
                            uint32_t hcMult, float eps, uint32_t sinkhornIters, bool headOnly);
void XliteOpHcPre(XRuntime &rt, XTensor &xResid, const XTensor &pre, XTensor &output, uint32_t m,
                  uint32_t hcMult, uint32_t hidden);
// Whole ForwardHcPre pipeline in one mixed-core launch (rmsnorm -> matmul -> hc_act
// gates -> merge): see kernels/hc_pre_fused.h. mergeMode: 0 = write pre/post/comb only
// (hc_split_sinkhorn equivalent, pre is the output); 1 = merge with the in-kernel pre
// (hc_act V4 equivalent, pre unused); 2 = write the sinkhorn pre and merge with the
// external preMix routing weights (V4.1, replaces the trailing hc_pre launch; a null
// pre is absorbed by an internal pooled scratch). headOnly is derived from
// hcFn.shape[0] == hcMult. xNorm/mixes workspaces are pooled internally.
void XliteOpHcPreFused(XRuntime &rt, XTensor &x, const XTensor &hcFn, const XTensor &hcScale,
                       const XTensor &hcBase, XTensor &post, XTensor &comb, XTensor &output,
                       uint32_t hcMult, float normEps, float hcEps, uint32_t sinkhornIters,
                       uint32_t mergeMode, const XTensor *pre, const XTensor &preMix);
// Benchmarks
uint32_t XliteOpBenchEmpty(XRuntime &rt, const std::string &variant, uint32_t blockNum = 0);
uint32_t XliteOpBenchScalar(XRuntime &rt, const std::string &variant, XTensor &out, double seed,
                            uint32_t iters, uint32_t blockNum = 0);
#ifdef MICROBENCH_TIMED
uint32_t XliteOpBenchTimed(XRuntime &rt, const std::string &variant, XTensor &out, XTensor &ticks,
                           double seed, uint32_t iters, uint32_t blockNum = 0);
uint32_t XliteOpBenchMte(XRuntime &rt, const std::string &variant, const XTensor &src, XTensor &dst,
                         XTensor &ticks, uint64_t bytes, uint32_t iters, uint32_t blockNum = 0);
uint32_t XliteOpBenchVec(XRuntime &rt, const std::string &variant, const XTensor &src, XTensor &out,
                         XTensor &ticks, uint64_t elems, uint32_t iters, uint32_t blockNum = 0);
uint32_t XliteOpBenchCube(XRuntime &rt, const std::string &variant, const XTensor &a,
                          const XTensor &b, XTensor &c, XTensor &ticks, uint64_t m0, uint64_t n0,
                          uint64_t k0, uint32_t blockNum = 0);
#endif  // MICROBENCH_TIMED

void XliteOpSiluGateMul(XRuntime &rt, XTensor &normed, XTensor &gate, XTensor &out);
void XliteOpConv1dAndSiLUPrefillPaged(XRuntime &rt, XTensor &state, XTensor &input, XTensor &weight,
                                      XTensor &output, XTensor &indices, XTensor &starts,
                                      XTensor &initial, uint32_t stateLayout = 1,
                                      uint32_t chanOffset = 0);
void XliteOpRecurrentGatedDeltaRulePrefillPaged(XRuntime &rt, XTensor &query, XTensor &key,
                                                XTensor &value, XTensor &beta, XTensor &g,
                                                XTensor &state, XTensor &out, XTensor &indices,
                                                XTensor &starts, XTensor &initial, uint32_t kHeads,
                                                uint32_t vHeads, uint32_t kDim, uint32_t vDim);
// KDA safe-gate prefill: same in-kernel contracts as the decode variant.
void XliteOpRecurrentGatedDeltaRuleKdaPrefillPaged(XRuntime &rt, XTensor &query, XTensor &key,
                                                   XTensor &value, XTensor &beta, XTensor &gate,
                                                   XTensor &aLog, XTensor &dtBias, XTensor &state,
                                                   XTensor &out, XTensor &indices, XTensor &starts,
                                                   XTensor &initial, uint32_t kHeads,
                                                   uint32_t vHeads, uint32_t kDim, uint32_t vDim,
                                                   float scale, float lowerBound, float normEps);
// GLM5 head: weight-free mean collapse over hcMult streams. input: [m, hcMult*hidden] -> output:
// [m, hidden].
void XliteOpHcMeanCollapse(XRuntime &rt, XTensor &input, XTensor &output, uint32_t m,
                           uint32_t hcMult, uint32_t hidden);
// GLM5 kpool tail compress + spill. Compress: for each pool-completing token, gather
// the kpool raw k/gate window (current batch from the k/gate inputs, older rows from
// the request-owned fp32 tail ring) and write softmax(gate+ape)-weighted k into the
// paged indexer cache. Spill: seed the last <= cap batch rows per request into the
// tail ring. Slots derive inside the kernels: pooled write slot = mainSlot/kpool
// (mainSlot from `slotMapping`); spill slot = tailBlockTable[req]*cap + pos%cap;
// seqLen = cachedLens[req] + queryLen. tailCache: [tailBlocks, cap, 2*headDim] FP32,
// row-major [k | gate] per pool slot (matching the runner's paged tail pool view);
// indexerCache: [idxBlocks, indexerBlockSize, 1, headDim]; k/gate: [numTokens, headDim].
void XliteOpKpoolTailCompressAndSpill(XRuntime &rt, XTensor &tailCache, XTensor &indexerCache,
                                      XTensor &k, XTensor &gate, const XTensor &ape,
                                      XTensor &positions, XTensor &queryStartLoc, XTensor &lens,
                                      XTensor &cachedLens, XTensor &slotMapping,
                                      XTensor &tailBlockTable, uint32_t headDim, uint32_t kpool,
                                      uint32_t mainBlockSize);
// DeepSeek-V4.1 engram gate: fused RMSNorm-rstd-pair + weighted dot + sign-preserving
// sigmoid + residual inject (out = hResid + gate*value). kv is the post-wkv [T,(HC+1)*DIM]
// tensor (HC*DIM key ++ DIM value); q_weight/k_weight [HC,DIM] may be pre-folded. When
// rotated, the caller passes the un-rotated hidden as `hidden` (gate math) and the rotated
// residual as hiddenResidual; an empty hiddenResidual (ptr==nullptr) aliases `hidden`.
void XliteOpEngramGate(XRuntime &rt, XTensor &hidden, XTensor &hiddenResidual, XTensor &kv,
                       XTensor &qWeight, XTensor &kWeight, XTensor &mask, XTensor &out,
                       uint32_t hcMult, uint32_t dim, float eps);
#endif
