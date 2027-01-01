/*
 * Copyright (C) 2025 - 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "base.h"
#include "debug.h"
#include "ascend.h"
#include "runtime.h"
#include "ccl.h"
#include "op.h"
#include "auto_tuner.h"
#include "dsa_cp_weight.h"
#include "swizzle.h"
#include "aclrtlaunch_all.h"
#include "gdn_metadata.h"

#include "kernels/kernel_param.h"
#include "trace/trace.h"
#include "trace/msprof_shape.h"

#include <set>
#include <mutex>
#include <sstream>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <cstdint>

#define KERNEL_PTR_TYPE(name) decltype(aclrtlaunch_##name##_bfloat16_t)

static inline bool IsDummyRuntime(const XRuntime &rt)
{
    return rt.IsDummyRuntime();
}

inline uint64_t HcMeanUbNeed(uint32_t hcMult, uint32_t hidden, uint32_t dtypeSize)
{
    return ROUND_UP((uint64_t)hcMult * hidden * dtypeSize, UB_BUF_ALIGN_SIZE) +
           ROUND_UP((uint64_t)hidden * dtypeSize, UB_BUF_ALIGN_SIZE) +
           ROUND_UP((uint64_t)hcMult * hidden * 4, UB_BUF_ALIGN_SIZE) +
           ROUND_UP((uint64_t)hidden * 4, UB_BUF_ALIGN_SIZE);
}

// Host mirror of the engram_gate kernel UB layout: 12 bf16 row buffers
// (h/key/val/res/out ping-pong + qw/kw), 3 fp32 buffers (qwF + calcH/calcKey
// scratch), and 4 scalar landing slots (rstdH/K/mag/gate).
inline uint64_t EngramGateUbNeed(uint32_t dim, uint32_t dtypeSize)
{
    return ROUND_UP((uint64_t)dim * dtypeSize, UB_BUF_ALIGN_SIZE) * 12 +
           ROUND_UP((uint64_t)dim * 4, UB_BUF_ALIGN_SIZE) * 3 +
           ROUND_UP((uint64_t)4, UB_BUF_ALIGN_SIZE) * 4;
}

inline uint64_t SoftmaxPingPongUbNeed(uint32_t len, uint32_t topK)
{
    const uint32_t v = VECTOR_MAX_BYTESIZE;
    len = len > topK ? len : topK;
    uint64_t need = ROUND_UP((uint64_t)len * 2, v) * 4 + ROUND_UP((uint64_t)len * 4, v) +
                    ((static_cast<uint64_t>(len) * 4 + v - 1) / v / 2) * v +
                    static_cast<uint64_t>(v) * 5;
    if (topK != 0) {
        need += ROUND_UP((uint64_t)topK * 4, v) * 4 +  // indices0/1 + fp32 + currIndices
                ROUND_UP((uint64_t)topK * 2, v) + static_cast<uint64_t>(v) * 5 +
                ((topK + SOFTMAX_MASK_CHUNK - 1) / SOFTMAX_MASK_CHUNK) * SOFTMAX_MASK_CHUNK / 8 * 2;
    }
    return need;
}

// Kernels read these as dense ND raw pointers; reject stride mismatch on size>1 dims.
inline void RequireContiguous(const XTensor &t, const char *name)
{
    size_t expect = 1;
    for (int64_t i = static_cast<int64_t>(t.shape.size()) - 1; i >= 0; i--) {
        if (t.shape[i] > 1 && t.stride[i] != expect) {
            throw std::runtime_error(std::string(name) + ": non-contiguous descriptor " +
                                     t.ToStr());
        }
        expect *= t.shape[i];
    }
}

// Paged-pool cache views: dense inner dims; the dim-0 pitch (page padding) is passed to
// kernels as a stride, so blocks may be page-aligned with arbitrary padding.
inline void RequireDim0Pitched(const XTensor &t, const char *name)
{
    size_t expect = 1;
    for (int64_t i = static_cast<int64_t>(t.shape.size()) - 1; i >= 1; i--) {
        if (t.shape[i] > 1 && t.stride[i] != expect) {
            throw std::runtime_error(std::string(name) +
                                     ": non-dense inner dims (dim0-pitched cache contract)");
        }
        expect *= t.shape[i];
    }
    if (t.shape.size() > 1 && t.shape[0] > 1 && t.stride[0] < expect) {
        throw std::runtime_error(std::string(name) + ": dim0 stride smaller than inner span");
    }
}

// Kernels that index `positions` as a flat 1D array read only the first row of a 2D
// (mrope) input; warn once per op so a wrong-layout call stays visible in per-step logs.
static void WarnPositions2D(const char *op)
{
    static std::set<std::string> warned;
    if (warned.insert(op).second) {
        std::cout << "xlite: " << op
                  << " op received `positions` in 2D shape but only consumes "
                     "its first row. Double check for correctness."
                  << std::endl;
    }
}

void XliteOpDsaCpMetadata(XRuntime &rt, XTensor &queryStartLoc, XTensor &queryLens,
                          XTensor &cachedLens, XTensor &localQueryStartLoc, XTensor &localQueryLens,
                          XTensor &localCachedLens, XTensor &localSlotMapping, uint32_t batch,
                          uint32_t shardBegin, uint32_t shardEnd)
{
    if (!IsDummyRuntime(rt)) {
        aclrtlaunch_dsa_cp_metadata(1, rt.stream, queryStartLoc.ptr, queryLens.ptr, cachedLens.ptr,
                                    localQueryStartLoc.ptr, localQueryLens.ptr, localCachedLens.ptr,
                                    localSlotMapping.ptr, batch, shardBegin, shardEnd,
                                    localSlotMapping.numel);
    }
}

void XliteOpDsaCpWriteKVCacheBySlot(XRuntime &rt, XTensor &input, XTensor &cache,
                                    XTensor &slotMapping, uint32_t numTokens, uint32_t blockSize)
{
    if (!IsDummyRuntime(rt) && numTokens > 0) {
        if (input.dtype != cache.dtype || numTokens > input.shape[0] ||
            numTokens > slotMapping.numel) {
            throw std::invalid_argument(
                "DsaCpWriteKVCacheBySlot: incompatible input/cache/slot mapping");
        }
        const size_t elementBytes = XDtypeBit(input.dtype) / 8;
        const size_t blockStride = std::max(cache.stride[0], blockSize * input.shape[1]);
        aclrtlaunch_dsa_cp_write_kv_cache_by_slot(
            rt.aivNum, rt.stream, input.ptr, cache.ptr, slotMapping.ptr, numTokens,
            input.shape[1] * elementBytes, input.stride[0] * elementBytes, blockSize,
            blockStride * elementBytes);
    }
}

// Reorders AllGathered NZ weights from [rank, N1, ...] into [N1, rank, ...] at
// whole-NZ-block granularity. Exposed separately from XliteOpDsaCpGatherWeight
// so the kernel can be unit-tested without a multi-rank runtime.
void XliteOpDsaCpReorderWo(XRuntime &rt, XTensor &input, XTensor &output, uint32_t ranks,
                           uint32_t columnBlocks, uint64_t blockBytes)
{
    if (!IsDummyRuntime(rt) && blockBytes > 0) {
        if (input.numel * XDtypeBit(input.dtype) / 8 <
                static_cast<uint64_t>(ranks) * columnBlocks * blockBytes ||
            output.numel * XDtypeBit(output.dtype) / 8 <
                static_cast<uint64_t>(ranks) * columnBlocks * blockBytes) {
            throw std::invalid_argument(
                "DsaCpReorderWo: input/output too small for ranks*columnBlocks*blockBytes");
        }
        aclrtlaunch_dsa_cp_reorder_wo(rt.aivNum, rt.stream, input.ptr, output.ptr, ranks,
                                      columnBlocks, blockBytes);
    }
}

XTensor &XliteOpDsaCpGatherWeight(XRuntime &rt, XTensor &weight, bool transposed)
{
    const size_t tp = rt.tpSize();
    const bool nz = weight.nz;
    const auto storageShape = DsaCpWeightStorageShape(weight, nz);
    XTensor storage(storageShape, weight.dtype, weight.ptr);
    const size_t storageLen = storage.numel;
    auto fullShape = weight.shape;
    fullShape[transposed ? 0 : 1] *= tp;
    if (nz) {
        const size_t block = transposed ? DSA_CP_NZ_ROWS : storageShape.back();
        if (weight.shape[transposed ? 0 : 1] % block != 0) {
            throw std::invalid_argument("DsaCpGatherWeight: TP shard must contain whole NZ blocks");
        }
    }
    auto &gathered = rt.GetTensor({tp, storageLen}, weight.dtype, DBG_LOC);
    gathered.nz = nz;
    XTensor input({storageLen}, weight.dtype, weight.ptr);
    if (rt._tpXcclComm != nullptr) {
        // Keep the view's pool provenance for dummy runtime accounting too.
        input = gathered;
        const size_t rank = rt.rankId() % tp;
        input.SliceView(rank, rank + 1).View(std::vector<size_t>{storageLen});
        if (!IsDummyRuntime(rt)) {
            CHECK_ACL(aclrtMemcpyAsync(input.ptr, input.bytes, weight.ptr, input.bytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream));
        }
    }
    // HCCL uses the persistent, disjoint input directly; only XCCL uses the
    // own-rank region of the receive buffer and skips its local copy.
    XliteOpAllGather(rt, input, gathered, TP, true, DBG_LOC);
    if (nz && transposed) {
        auto &full = rt.GetTensor({tp, storageLen}, weight.dtype, DBG_LOC);
        full.nz = nz;
        if (!IsDummyRuntime(rt)) {
            const size_t columnBlocks = storageShape[0];
            const size_t blockBytes = storageLen / columnBlocks * XDtypeBit(weight.dtype) / 8;
            XliteOpDsaCpReorderWo(rt, gathered, full, static_cast<uint32_t>(tp),
                                  static_cast<uint32_t>(columnBlocks), blockBytes);
        }
        rt.PutTensor(gathered);
        return full.View(fullShape);
    }
    if (!nz && !transposed) {
        auto &full = rt.GetTensor(fullShape, weight.dtype, DBG_LOC);
        full.nz = nz;
        std::vector<XTensor> shards;
        for (size_t rank = 0; rank < tp; ++rank) {
            auto shard = gathered;
            shard.SliceView(rank, rank + 1).View(weight.shape);
            shards.push_back(shard);
        }
        XliteOpConcatCol(rt, shards, full);
        rt.PutTensor(gathered);
        return full;
    }
    return gathered.View(fullShape);
}

// Kernel scalar params are uint32_t in the launch ABI while XTensor metadata is 64-bit;
// fail fast instead of silently truncating an element count that no longer fits.
static inline uint32_t LaunchNumel(uint64_t numel, const char *op)
{
    if (numel > UINT32_MAX) {
        throw std::runtime_error(std::string(op) +
                                 ": element count exceeds the uint32_t launch "
                                 "ABI: " +
                                 std::to_string(numel));
    }
    return static_cast<uint32_t>(numel);
}

// EPLB gate-op launch args: the logical->physical table plus the physical output width it implies.
// An unbound table means no remap — the gate then writes logical ids at nRoutedExperts width.
struct EplbTableArgs {
    void *ptr = nullptr;
    uint32_t nOut = 0;
    uint32_t numRows = 1;
};

static EplbTableArgs ResolveEplbTable(const XTensor &scores, const XTensor &outWeights,
                                      const XTensor &outRouting, const XTensor &table)
{
    EplbTableArgs args;
    if (table.ptr == nullptr) {
        args.nOut = static_cast<uint32_t>(scores.shape[1]);
        return args;
    }
    if (table.dtype != INT32 || table.shape.size() != 2 || table.shape[1] != scores.shape[1] ||
        table.shape[0] == 0 || outWeights.shape[1] < table.shape[1]) {
        std::string err_str = DBG_PREFIX + XT_STR(scores) + XT_STR(outWeights) + XT_STR(table);
        throw std::runtime_error(
            err_str + " expects expert_replica_routing_table [numRows, n_routed_experts] INT32");
    }
    // nOut must be %8: gate writes DIV_ROUND_UP(nOut,8)-byte rows, permutation reads flat
    // nOut/8 stride. The shape check sees the declared XTensor (the Python adapter
    // validates the real carrier's bytes before fabricating the BIT1 view).
    if (outRouting.shape.size() != 2 ||
        static_cast<uint64_t>(outRouting.shape[1]) * XDtypeBit(outRouting.dtype) / 8 <
            (static_cast<uint64_t>(outWeights.shape[1]) + 7) / 8 ||
        outWeights.shape[1] % 8 != 0) {
        std::string err_str = DBG_PREFIX + XT_STR(outWeights) + XT_STR(outRouting) + XT_STR(table);
        throw std::runtime_error(err_str + " expects EPLB routing rows sized for " +
                                 std::to_string(outWeights.shape[1]) +
                                 " physical slots (bit/byte capacity, count % 8 == 0)");
    }
    args.ptr = table.ptr;
    args.nOut = static_cast<uint32_t>(outWeights.shape[1]);
    args.numRows = static_cast<uint32_t>(table.shape[0]);
    return args;
}

// AIV block count for byte-wise copy kernels (concat/split): each block processes ~tilePerCore
// bytes in series, so small data launches only a few blocks (multi-core launch + pipe_barrier
// sync dominates tiny transfers); tilePerCore ~2 MB keeps per-block work above the launch cost.
static inline uint32_t CopyKernelBlockNum(const XRuntime &rt, uint64_t totalBytes,
                                          uint64_t tilePerCore = 2 * 1024 * 1024)
{
    if (totalBytes == 0 || rt.aivNum <= 1) {
        return 1;
    }
    uint64_t needed = DIV_ROUND_UP(totalBytes, tilePerCore);
    if (needed >= rt.aivNum) {
        return rt.aivNum;
    }
    return static_cast<uint32_t>(needed);
}

HcclDataType XDtype2HcclDtype(enum XDtype dtype)
{
    switch (dtype) {
        case INT8:
            return HCCL_DATA_TYPE_INT8;
        case INT32:
            return HCCL_DATA_TYPE_INT32;
        case INT64:
            return HCCL_DATA_TYPE_INT64;
        case FP16:
            return HCCL_DATA_TYPE_FP16;
        case BF16:
            return HCCL_DATA_TYPE_BFP16;
        case FP32:
            return HCCL_DATA_TYPE_FP32;
        default:
            throw std::runtime_error(std::string("unknown data type ") + XDtypeStr(dtype));
    }
}

template <typename... Args>
static bool EachXDtype(enum XDtype dtype, Args &&...args)
{
    return (... && (std::forward<Args>(args).dtype == dtype));
}

// HCCP RoCE path for the standalone ccl kernels (env XLITE_RDMA_CCL=1,
// transport built at comm init). Launches rdma_<op> when the shape fits the
// static scratch contract: bytes % rankSize == 0, 32B-aligned chunk, chunk within
// the per-rank scratch capacity; RS/AR additionally need a reduce-capable dtype.
// Returns false → caller falls through to the existing IPC/HCCL paths unchanged.
enum RdmaCclOp {
    RDMA_CCL_AG = 0,
    RDMA_CCL_RS = 1,
    RDMA_CCL_AR = 2,
};

// One-shot fallback reporting: a collective that declines the RDMA path logs its
// reason once per process per (op, reason) — the model fires these hundreds of
// times per step, so anything more would drown the log. A hit at >=1MB reports
// once per (op, MB bucket). Silent where XDebugStream output is disabled.
static void RdmaSkipLog(uint32_t rank, const char *opName, const char *reason, uint64_t bytes,
                        uint64_t cap = 0)
{
    static std::mutex mu;
    static std::set<std::string> seen;
    {
        std::scoped_lock<std::mutex> lk(mu);
        if (!seen.insert(std::string(opName) + "|" + reason).second) {
            return;
        }
    }
    XDebugStream s(rank, "rdma:skip");
    s << opName << " -> HCCL/xccl: " << reason << " bytes=" << bytes;
    if (cap != 0) {
        s << " cap=" << cap;
    }
    s << '\n';
}

static void RdmaHitLog(uint32_t rank, const char *opName, uint64_t bytes)
{
    if (bytes < (1ULL << 20)) {
        return;  // sub-MB hits are the common case; no log
    }
    static std::mutex mu;
    static std::set<std::string> seen;
    std::scoped_lock<std::mutex> lk(mu);
    std::string key = std::string(opName) + "|hit|" + std::to_string(bytes >> 20);
    if (!seen.insert(key).second) {
        return;
    }
    XDebugStream s(rank, "rdma:hit");
    s << opName << " rdma bytes=" << bytes << '\n';
}

// Post-launch fail check (unconditional): async D2H snapshots of the scratch
// head, read back only after their own completion event fires. The kernel fail
// flag is monotone (0 -> 1 once, never cleared), so any nonzero read is a true
// failure; skipping a snapshot whose DMA is still in flight only delays
// detection, never fabricates one. TryRdmaCcl commits true before the kernel
// runs, so a timed-out collective's partial output must not be consumed
// silently: detection LATCHES the transport and throws, so the request
// carrying the partial output fails visibly. There is deliberately no
// latch-to-HCCL conversion: a latch observed on SOME ranks only would let one
// rank enter HCCL while its peers are still in RDMA (HCCL sequence mismatch ->
// hang); failing fast keeps the group state consistent (restart re-enables).
// The pinned buffers and events are per-transport — a process holds several
// RDMA comms and shared state would let one group's flag latch another.
static void RdmaPostLaunchCheck(XcclComm *xcclComm, const char *opName, uint32_t rank,
                                aclrtStream stream)
{
    if (xcclComm->_rdma->failLatched) {
        return;
    }
    const uint32_t slot = xcclComm->_rdma->postLaunchSlot & 1U;
    uint32_t *head = xcclComm->_rdma->postLaunchHead[slot];
    aclrtEvent evt = xcclComm->_rdma->postLaunchEvent[slot];
    if (head == nullptr) {
        // Lazy alloc (first RDMA call): two pinned 64B buffers + completion
        // events, one slot each.
        for (uint32_t i = 0; i < 2; i++) {
            void *p = nullptr;
            if (aclrtMallocHost(&p, 64) != 0 || p == nullptr) {
                return;
            }
            xcclComm->_rdma->postLaunchHead[i] = static_cast<uint32_t *>(p);
            memset(p, 0, 64);
            aclrtEvent ev = nullptr;
            if (aclrtCreateEvent(&ev) != 0) {
                return;
            }
            xcclComm->_rdma->postLaunchEvent[i] = ev;
            // Record immediately so the first query returns COMPLETE against
            // the zeroed buffer (benign) instead of stalling forever on an
            // event that was never recorded.
            (void)aclrtRecordEvent(ev, stream);
        }
        head = xcclComm->_rdma->postLaunchHead[slot];
    }
    if (evt != nullptr) {
        // Only read a snapshot whose D2H has completed: the pinned buffer is
        // otherwise being written by the in-flight DMA (torn host reads are
        // UB). Completion is checked per slot, so the alternate slot's DMA
        // never targets the buffer being read.
        aclrtEventRecordedStatus st = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        if (aclrtQueryEventStatus(evt, &st) != 0 || st != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
            return;  // snapshot in flight — skip this call, catch it later
        }
        if (head[0] != 0) {  // hostFail mirror (SetFail / entry reject, prior call's kernel)
            xcclComm->_rdma->failLatched = true;
            XDebugStream s(rank, "rdma:FAIL");
            s << opName << " kernel failed (post-launch flag; scratch forensics via probe "
              << "dump — DIAG/MARK stay in the registered page)" << '\n';
            throw std::runtime_error("xlite rdma ccl: kernel fail flag latched on " +
                                     std::string(opName) +
                                     " (prior collective timed out; output of the accepted "
                                     "call(s) in flight may be partial);"
                                     " RDMA is disabled for this group (restart to re-enable)");
        }
    }
    // Issue the next snapshot into THIS slot and mark it; the slot alternates
    // each check so each D2H has at least one full call to land before reuse.
    // Snapshot the hostFail mirror on the dParam page — a PLAIN allocation.
    // The scratch MR is NIC-registered: an SDMA read racing fabric traffic
    // faulted the copy engine (sdma cqeStatus=0x3) under back-to-back load.
    const uint64_t base =
        reinterpret_cast<uintptr_t>(xcclComm->_rdma->dParam) + offsetof(struct RdmaParam, hostFail);
    if (aclrtMemcpyAsync(head, 4, reinterpret_cast<void *>(base), 4, ACL_MEMCPY_DEVICE_TO_HOST,
                         stream) != 0) {
        return;
    }
    (void)aclrtRecordEvent(evt, stream);
    xcclComm->_rdma->postLaunchSlot++;
}

// A failed kernel launch means the kernel never runs: no stamps are posted, so
// peers would burn the full 60s budget on a phantom collective, and the fail
// flag (kernel-written) would never be set for the post-launch check to catch.
// Latch and throw — the same contract as the post-launch fail check.
static void RdmaLaunchDie(XcclComm *xcclComm, const char *opName, uint32_t rank, uint32_t rc)
{
    xcclComm->_rdma->failLatched = true;
    XDebugStream s(rank, "rdma:FAIL");
    s << opName << " kernel launch failed rc=" << rc << " — transport latched" << '\n';
    throw std::runtime_error("xlite rdma ccl: " + std::string(opName) +
                             " kernel launch failed (rc=" + std::to_string(rc) +
                             "); RDMA is disabled for this group");
}

static bool TryRdmaCcl(XcclComm *xcclComm, XRuntime &rt, void *inPtr, void *outPtr, uint64_t bytes,
                       uint32_t localRank, enum RdmaCclOp op, enum XDtype dtype, DebugSrcLoc loc)
{
    // Policy: a fully intra-node group keeps the ORIGINAL xccl self-kernel path
    // (IpcReady); only cross-node groups route collectives through the RDMA
    // transport. Per-call misfits (alignment/capacity/dtype) fall to HCCL.
    // XLITE_RDMA_FORCE_INTRA=1 overrides the topology policy so intra-node
    // groups also exercise the RDMA path (model-level validation on one host).
    const uint32_t rsize = xcclComm != nullptr ? xcclComm->RankSize() : 0;
    const char *opName = "ar";
    if (op == RDMA_CCL_AG) {
        opName = "ag";
    } else if (op == RDMA_CCL_RS) {
        opName = "rs";
    }
    if (xcclComm == nullptr || xcclComm->_rdma == nullptr) {
        RdmaSkipLog(rt.rankId(), opName, "no xccl comm / rdma transport mounted", bytes);
        return false;
    }
    if (xcclComm->_rdma->failLatched) {
        // A prior collective timed out (post-launch check latched the poison).
        // Fail fast instead of silently switching this rank to HCCL: peers
        // that have not latched yet would keep dispatching RDMA and wait on
        // stamps that never come, and an HCCL collective missing some of its
        // ranks hangs until HCCL's own timeout. A group-wide backend switch
        // without a rendezvous cannot converge — restart re-enables RDMA.
        RdmaSkipLog(rt.rankId(), opName, "fail latched (prior collective timed out)", bytes);
        throw std::runtime_error("xlite rdma ccl: " + std::string(opName) +
                                 " on a group whose RDMA path latched a prior kernel failure"
                                 " (RDMA disabled; restart to re-enable)");
    }
    if (xcclComm->generation >= (1ULL << 30)) {
        // Generation budget: stamp = 2*gen+phase lives in a uint32 slot, so at
        // gen >= 2^31 the value wraps and the >= poll would false-pass on
        // residual stamps (the wrapped rank silently reads stale slots while
        // its peers 60s-fail). 2^30 accepted calls (~12+ days at 1k calls/s)
        // is far past any continuous-serving horizon — degrade to HCCL first.
        RdmaSkipLog(rt.rankId(), opName, "generation budget exhausted (2^30 calls)", bytes);
        return false;
    }
    if (xcclComm->IpcReady() && !rt.rdmaForceIntra) {
        RdmaSkipLog(rt.rankId(), opName,
                    "intra-node group -> xccl kernels (policy; XLITE_RDMA_FORCE_INTRA=1 overrides)",
                    bytes);
        return false;
    }
    if (rsize > XLITE_RDMA_MAX_RANKS) {
        // The scratch forensics page (DIAG/MARK/FAIL/stage, bytes 64..159) is
        // laid out for at most XLITE_RDMA_MAX_RANKS stamp slots (slot[r] @ r*4);
        // rankSize above that collides peer stamps with the forensics words.
        RdmaSkipLog(rt.rankId(), opName,
                    "rankSize > XLITE_RDMA_MAX_RANKS (stamp/forensics page contract)", bytes);
        return false;
    }
    if (bytes == 0) {
        RdmaSkipLog(rt.rankId(), opName, "empty call", bytes);
        return false;
    }
    // AG: bytes IS the chunk (must fit one peer slot; byte granularity fine —
    // the AG math uses bytes and the chunkCap slot math only). RS/AR: bytes is
    // the full buffer; the chunk must be 32B-aligned for the atomic-add reduce.
    const uint64_t chunkBytes = (op == RDMA_CCL_AG) ? bytes : bytes / rsize;
    if (op == RDMA_CCL_AG) {
        if (bytes > xcclComm->RdmaChunkCap()) {
            RdmaSkipLog(rt.rankId(), opName, "AG chunk > chunkCap", bytes,
                        xcclComm->RdmaChunkCap());
            return false;
        }
        if (bytes > XLITE_RDMA_WQE_MAX_BYTES) {
            // Single-piece policy: a single WQE above ~8MB wedged the NIC once
            // (32MB incident). Multi-piece was validated experimentally after
            // the accounting fixes (9MB/70MB mixed, 8/8) but decode/prefill
            // working sizes stay far below the fence, so production keeps the
            // conservative single-piece rule; capacity (chunkCap) remains the
            // real gate and larger collectives fall to HCCL.
            RdmaSkipLog(rt.rankId(), opName, "chunk > WQE max (single-piece fence)", bytes,
                        XLITE_RDMA_WQE_MAX_BYTES);
            return false;
        }
    } else {
        if (bytes % rsize != 0) {
            RdmaSkipLog(rt.rankId(), opName, "full bytes % rankSize != 0", bytes);
            return false;
        }
        if (chunkBytes % 32 != 0) {
            RdmaSkipLog(rt.rankId(), opName, "chunk not 32B aligned", bytes);
            return false;
        }
        if (chunkBytes > xcclComm->RdmaChunkCap()) {
            RdmaSkipLog(rt.rankId(), opName, "chunk > chunkCap", bytes, xcclComm->RdmaChunkCap());
            return false;
        }
        if (chunkBytes > XLITE_RDMA_WQE_MAX_BYTES) {
            // Single-piece policy — see the AG fence note above.
            RdmaSkipLog(rt.rankId(), opName, "chunk > WQE max (single-piece fence)", bytes,
                        XLITE_RDMA_WQE_MAX_BYTES);
            return false;
        }
    }
    if (op != RDMA_CCL_AG && dtype != FP16 && dtype != BF16 && dtype != FP32 && dtype != INT32) {
        RdmaSkipLog(rt.rankId(), opName, "dtype not reduce-capable", bytes);
        return false;  // reduce-capable dtypes only; others fall back to HCCL
    }

    RdmaHitLog(rt.rankId(), opName, bytes);

    const uint64_t gen = xcclComm->generation++;
    // RS/AR: the kernel atomically adds contributions into the output chunk —
    // No host pre-zeroing: the kernels are self-priming (first reduce
    // contribution is a plain copy covering the chunk, the rest atomic-add).

    struct RdmaParam *p = xcclComm->_rdma->dParam;
    // Multicore partitioning policy: parallel copies only pay off once the
    // message is large enough to amortize the cross-core barrier overhead;
    // below that threshold a single block is faster.
    const uint32_t blocks = bytes >= 1048576 ? 8U : 1U;
    if (op == RDMA_CCL_AG) {
        uint32_t rc = aclrtlaunch_rdma_allgather(blocks, rt.stream, p, inPtr, outPtr, bytes,
                                                 localRank, rsize, gen);
        if (rc != 0) {
            RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
        }
        RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
        return true;
    }
    if (op == RDMA_CCL_RS) {
        switch (dtype) {
            case FP16: {
                uint32_t rc = aclrtlaunch_rdma_reduce_scatter_float16_t(
                    blocks, rt.stream, p, inPtr, outPtr, bytes, localRank, rsize, gen);
                if (rc != 0) {
                    RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
                }
                RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
                return true;
            }
            case BF16: {
                uint32_t rc = aclrtlaunch_rdma_reduce_scatter_bfloat16_t(
                    blocks, rt.stream, p, inPtr, outPtr, bytes, localRank, rsize, gen);
                if (rc != 0) {
                    RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
                }
                RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
                return true;
            }
            case FP32: {
                uint32_t rc = aclrtlaunch_rdma_reduce_scatter_float(
                    blocks, rt.stream, p, inPtr, outPtr, bytes, localRank, rsize, gen);
                if (rc != 0) {
                    RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
                }
                RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
                return true;
            }
            case INT32: {
                uint32_t rc = aclrtlaunch_rdma_reduce_scatter_int32_t(
                    blocks, rt.stream, p, inPtr, outPtr, bytes, localRank, rsize, gen);
                if (rc != 0) {
                    RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
                }
                RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
                return true;
            }
            default:
                RdmaSkipLog(rt.rankId(), opName, "dtype unhandled in RS launch switch", bytes);
                return false;
        }
    }
    switch (dtype) {
        case FP16: {
            uint32_t rc = aclrtlaunch_rdma_allreduce_float16_t(blocks, rt.stream, p, inPtr, outPtr,
                                                               bytes, localRank, rsize, gen);
            if (rc != 0) {
                RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
            }
            RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
            return true;
        }
        case BF16: {
            uint32_t rc = aclrtlaunch_rdma_allreduce_bfloat16_t(blocks, rt.stream, p, inPtr, outPtr,
                                                                bytes, localRank, rsize, gen);
            if (rc != 0) {
                RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
            }
            RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
            return true;
        }
        case FP32: {
            uint32_t rc = aclrtlaunch_rdma_allreduce_float(blocks, rt.stream, p, inPtr, outPtr,
                                                           bytes, localRank, rsize, gen);
            if (rc != 0) {
                RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
            }
            RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
            return true;
        }
        case INT32: {
            uint32_t rc = aclrtlaunch_rdma_allreduce_int32_t(blocks, rt.stream, p, inPtr, outPtr,
                                                             bytes, localRank, rsize, gen);
            if (rc != 0) {
                RdmaLaunchDie(xcclComm, opName, rt.rankId(), rc);
            }
            RdmaPostLaunchCheck(xcclComm, opName, rt.rankId(), rt.stream);
            return true;
        }
        default:
            RdmaSkipLog(rt.rankId(), opName, "dtype unhandled in AR launch switch", bytes);
            return false;
    }
}

void XliteOpAllGather(XRuntime &rt, XTensor &in, XTensor &out, enum commType type, bool fetchOffset,
                      DebugSrcLoc loc, uint32_t copySize)
{
    uint32_t rankSize = rt.tpSize();
    if (type == DP) {
        rankSize = rt.dpSize();
    } else if (type == EP) {
        rankSize = rt.moeEpSize();
    }
    if (in.dtype != out.dtype || in.numel * rankSize != out.numel) {
        std::stringstream ss;
        ss << loc.ToStr() << __func__ << ": check tensor failed! in.dtype=" << XDtypeStr(in.dtype)
           << "(" << in.dtype << "), out.dtype=" << XDtypeStr(out.dtype) << "(" << out.dtype
           << "); in.numel=" << in.numel << " rankSize=" << rankSize
           << ", expected out.numel=" << (in.numel * rankSize)
           << ", actual out.numel=" << out.numel;
        throw std::runtime_error(ss.str());
    }
    if ((in.numel * XDtypeBit(in.dtype)) % XDtypeBit(INT8)) {
        throw std::runtime_error(loc.ToStr() + std::string(__func__) +
                                 ": all gather 8bit align check failed!");
    }

    XcclComm *xcclComm = nullptr;
    HcclComm hcclComm = nullptr;
    uint32_t rank = 0;
    uint32_t localRank = 0;
    if (type == TP) {
        xcclComm = rt._tpXcclComm;
        hcclComm = rt._tpComm;
        rank = rt.tpSize();
        localRank = rt.rankId() % rt.tpSize();
    } else if (type == DP) {
        xcclComm = rt._dpXcclComm;
        hcclComm = rt._dpComm;
        rank = rt.dpSize();
        localRank = rt.rankId() / rt.tpSize();
    } else if (type == EP) {
        xcclComm = rt._epXcclComm;
        hcclComm = rt._epComm;
        rank = rt.moeEpSize();
        localRank = rt.rankId() / rt.moeTpSize();
    }

    // Dummy comm objects never run XcclComm::Init, so IpcReady() is constant
    // false and the real gates below cannot fire; the tmp accounting mirrors
    // the xccl gate shape (comm present, reduce-capable dtype, rank > 1) so
    // the pool-sizing pass measures the tmp a real run would allocate.
    if (IsDummyRuntime(rt)) {
        if (xcclComm && in.dtype != INT64 && rank > 1) {
            bool needCopy = (!rt.TensorInPool(in) || !rt.TensorInPool(out));
            if (needCopy) {
                XTensor &tmpIn =
                    rt.GetTensor(in.shape, in.dtype, DBG_LOC);  // tmp to ensure not from pool
                XTensor &tmpOut = rt.GetTensor(out.shape, out.dtype, DBG_LOC);
                rt.PutTensor(tmpIn);
                rt.PutTensor(tmpOut);
            }
        }
        return;
    }

    if (rankSize <= 1) {
        if (in.ptr != out.ptr) {
            TRACECHECK_ACL(aclrtMemcpyAsync(out.ptr, out.bytes, in.ptr, in.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
        }
        return;
    }

    if (TryRdmaCcl(xcclComm, rt, in.ptr, out.ptr, in.bytes, localRank, RDMA_CCL_AG, in.dtype,
                   loc)) {
        return;
    }

    if (xcclComm && xcclComm->IpcReady() && in.dtype != INT64) {
        bool needCopy = (!rt.TensorInPool(in) || !rt.TensorInPool(out));
        void *inPtr = in.ptr;
        void *outPtr = out.ptr;
        XTensor *tmpIn = nullptr;
        XTensor *tmpOut = nullptr;

        if (needCopy) {
            tmpIn = &rt.GetTensor(in.shape, in.dtype, DBG_LOC);  // tmp to ensure not from pool
            tmpOut = &rt.GetTensor(out.shape, out.dtype, DBG_LOC);
            TRACECHECK_ACL(aclrtMemcpyAsync(tmpIn->ptr, in.bytes, in.ptr, in.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
            inPtr = tmpIn->ptr;
            outPtr = tmpOut->ptr;
        }

        // prevents the size of each copy from being too small.
        uint64_t sizePerRank = DIV_ROUND_UP(in.bytes, rank);
        uint64_t maxCoreNum = rank;
        if (sizePerRank >= DOUBLE_AIVNUM_SIZE_BOUND) {
            maxCoreNum = static_cast<uint64_t>(rank) * 2;
        }
        uint32_t coreNum = rt.aivNum;
        if (coreNum > maxCoreNum) {
            coreNum = maxCoreNum;
        }

        if (coreNum >= rank) {
            coreNum = ROUND_DOWN(coreNum, rank);
            uint32_t corePerRank = coreNum / rank;
            if (corePerRank > 1 && copySize * corePerRank > MAX_TOTAL_COPY_SIZE) {
                copySize = MAX_TOTAL_COPY_SIZE / corePerRank;
            }
        }

        uintptr_t count;
        KERNEL_PTR_TYPE(allgather) * launchKernel;
        switch (in.dtype) {
            case FP16:
                count = in.numel;
                launchKernel = aclrtlaunch_allgather_float16_t;
                break;
            case BF16:
                count = in.numel;
                launchKernel = aclrtlaunch_allgather_bfloat16_t;
                break;
            // BIT1 is packed, so count is in.numel / 8.
            case BIT1:
                count = in.numel * XDtypeBit(in.dtype) / XDtypeBit(INT8);
                launchKernel = aclrtlaunch_allgather_int8_t;
                break;
            case INT8:
                count = in.numel;
                launchKernel = aclrtlaunch_allgather_int8_t;
                break;
            case INT32:
                count = in.numel;
                launchKernel = aclrtlaunch_allgather_int32_t;
                break;
            case FP32:
                count = in.numel;
                launchKernel = aclrtlaunch_allgather_float;
                break;
            default:
                std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out);
                throw std::runtime_error(err_str + " unsupported dtype for xccl func");
                break;
        }
        launchKernel(coreNum, rt.stream, inPtr, outPtr, LaunchNumel(count, "XliteOpAllGather"),
                     localRank, rank, xcclComm->generation++, xcclComm->dParam, copySize,
                     fetchOffset || type == DP);

        if (needCopy) {
            TRACECHECK_ACL(aclrtMemcpyAsync(out.ptr, out.bytes, outPtr, out.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
            rt.PutTensor(*tmpIn);
            rt.PutTensor(*tmpOut);
        }
        return;
    }

    // fallback to HCCL path
    TRACECHECK_HCCL(HcclAllGather(in.ptr, out.ptr, in.numel * XDtypeBit(in.dtype) / XDtypeBit(INT8),
                                  HCCL_DATA_TYPE_INT8, hcclComm, rt.stream),
                    loc);
}

void XliteOpReduceScatter(XRuntime &rt, XTensor &in, XTensor &out, enum commType type,
                          bool fetchOffset, DebugSrcLoc loc, uint32_t copySize)
{
    uint32_t rankSize = type == TP ? rt.tpSize() : rt.dpSize();
    if (in.dtype != out.dtype || in.numel != out.numel * rankSize) {
        std::stringstream ss;
        ss << loc.ToStr() << __func__ << ": check tensor failed! in.dtype=" << XDtypeStr(in.dtype)
           << "(" << in.dtype << "), out.dtype=" << XDtypeStr(out.dtype) << "(" << out.dtype
           << "); out.numel=" << out.numel << " rankSize=" << rankSize
           << ", expected in.numel=" << (out.numel * rankSize) << ", actual in.numel=" << in.numel;
        throw std::runtime_error(ss.str());
    }

    auto xcclComm = (type == TP) ? rt._tpXcclComm : rt._dpXcclComm;
    auto hcclComm = (type == TP) ? rt._tpComm : rt._dpComm;
    uint32_t rank = (type == TP) ? rt.tpSize() : rt.dpSize();
    uint32_t localRank = (type == TP) ? (rt.rankId() % rt.tpSize()) : (rt.rankId() / rt.tpSize());

    // Dummy comm objects never run XcclComm::Init, so IpcReady() is constant
    // false and the real gates below cannot fire; the tmp accounting mirrors
    // the xccl gate shape (comm present, reduce-capable dtype, rank > 1) so
    // the pool-sizing pass measures the tmp a real run would allocate.
    if (IsDummyRuntime(rt)) {
        if (xcclComm && in.dtype != INT64 && rank > 1) {
            bool needCopy = (!rt.TensorInPool(in) || !rt.TensorInPool(out));
            if (needCopy) {
                XTensor &tmpIn =
                    rt.GetTensor(in.shape, in.dtype, DBG_LOC);  // tmp to ensure not from pool
                XTensor &tmpOut = rt.GetTensor(out.shape, out.dtype, DBG_LOC);
                rt.PutTensor(tmpIn);
                rt.PutTensor(tmpOut);
            }
        }
        return;
    }

    if (rankSize <= 1) {
        if (in.ptr != out.ptr) {
            TRACECHECK_ACL(aclrtMemcpyAsync(out.ptr, out.bytes, in.ptr, in.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
        }
        return;
    }

    if (TryRdmaCcl(xcclComm, rt, in.ptr, out.ptr, in.bytes, localRank, RDMA_CCL_RS, in.dtype,
                   loc)) {
        return;
    }

    if (xcclComm && xcclComm->IpcReady() && in.dtype != INT64) {
        bool needCopy = (!rt.TensorInPool(in) || !rt.TensorInPool(out));
        void *inPtr = in.ptr;
        void *outPtr = out.ptr;
        XTensor *tmpIn = nullptr;
        XTensor *tmpOut = nullptr;

        if (needCopy) {
            tmpIn = &rt.GetTensor(in.shape, in.dtype, DBG_LOC);  // tmp to ensure not from pool
            tmpOut = &rt.GetTensor(out.shape, out.dtype, DBG_LOC);
            TRACECHECK_ACL(aclrtMemcpyAsync(tmpIn->ptr, in.bytes, in.ptr, in.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
            inPtr = tmpIn->ptr;
            outPtr = tmpOut->ptr;
        }

        // prevents the size of each copy from being too small.
        uint64_t sizePerRank = DIV_ROUND_UP(in.bytes, rank);
        uint64_t maxCoreNum = rank;
        if (sizePerRank >= DOUBLE_AIVNUM_SIZE_BOUND) {
            maxCoreNum = static_cast<uint64_t>(rank) * 2;
        }
        uint32_t coreNum = rt.aivNum;
        if (coreNum > maxCoreNum) {
            coreNum = maxCoreNum;
        }

        if (coreNum >= rank) {
            coreNum = ROUND_DOWN(coreNum, rank);
            uint32_t corePerRank = coreNum / rank;
            if (corePerRank > 1 && copySize * corePerRank > MAX_TOTAL_COPY_SIZE) {
                copySize = MAX_TOTAL_COPY_SIZE / corePerRank;
            }
        }

        KERNEL_PTR_TYPE(reduce_scatter) * launchKernel;
        switch (in.dtype) {
            case FP16:
                launchKernel = aclrtlaunch_reduce_scatter_float16_t;
                break;
            case BF16:
                launchKernel = aclrtlaunch_reduce_scatter_bfloat16_t;
                break;
            case INT8:
                launchKernel = aclrtlaunch_reduce_scatter_int8_t;
                break;
            case INT32:
                launchKernel = aclrtlaunch_reduce_scatter_int32_t;
                break;
            case FP32:
                launchKernel = aclrtlaunch_reduce_scatter_float;
                break;
            default:
                std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out);
                throw std::runtime_error(err_str + " unsupported dtype for xccl func");
                break;
        }
        launchKernel(coreNum, rt.stream, inPtr, outPtr,
                     LaunchNumel(in.numel, "XliteOpReduceScatter"), localRank, rank,
                     xcclComm->generation++, xcclComm->dParam, copySize, fetchOffset || type == DP);

        if (needCopy) {
            TRACECHECK_ACL(aclrtMemcpyAsync(out.ptr, out.bytes, outPtr, out.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
            rt.PutTensor(*tmpIn);
            rt.PutTensor(*tmpOut);
        }
        return;
    }

    // fallback to HCCL path
    TRACECHECK_HCCL(HcclReduceScatter(in.ptr, out.ptr, out.numel, XDtype2HcclDtype(in.dtype),
                                      HCCL_REDUCE_SUM, hcclComm, rt.stream),
                    loc);
}

void XliteOpAllReduceSum(XRuntime &rt, XTensor &in, XTensor &out, enum commType type,
                         bool fetchOffset, DebugSrcLoc loc, uint32_t copySize)
{
    if (in.dtype != out.dtype || in.numel != out.numel) {
        std::stringstream ss;
        ss << loc.ToStr() << __func__ << ": check tensor failed! in.dtype=" << XDtypeStr(in.dtype)
           << "(" << in.dtype << "), out.dtype=" << XDtypeStr(out.dtype) << "(" << out.dtype
           << "); in.numel=" << in.numel << ", out.numel=" << out.numel;
        throw std::runtime_error(ss.str());
    }

    auto xcclComm = (type == TP) ? rt._tpXcclComm : rt._dpXcclComm;
    auto hcclComm = (type == TP) ? rt._tpComm : rt._dpComm;
    uint32_t rank = (type == TP) ? rt.tpSize() : rt.dpSize();
    uint32_t localRank = (type == TP) ? (rt.rankId() % rt.tpSize()) : (rt.rankId() / rt.tpSize());

    // Same constant-false IpcReady rationale as the AG/RS dummy branches
    // above; the tmp accounting mirrors the xccl gate shape (comm present,
    // reduce-capable dtype, rank > 1).
    if (IsDummyRuntime(rt)) {
        if (xcclComm && in.dtype != INT64 && rank > 1) {
            bool needCopy = (!rt.TensorInPool(in) || !rt.TensorInPool(out));
            if (needCopy) {
                XTensor &tmpBuff =
                    rt.GetTensor(in.shape, in.dtype, DBG_LOC);  // tmp to ensure not from pool
                rt.PutTensor(tmpBuff);
            }
        }
        return;
    }

    if (rank <= 1) {
        if (in.ptr != out.ptr) {
            TRACECHECK_ACL(aclrtMemcpyAsync(out.ptr, in.bytes, in.ptr, in.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
        }
        return;
    }

    if (TryRdmaCcl(xcclComm, rt, in.ptr, out.ptr, in.bytes, localRank, RDMA_CCL_AR, in.dtype,
                   loc)) {
        return;
    }

    if (xcclComm && xcclComm->IpcReady() && in.dtype != INT64) {
        bool needCopy = (!rt.TensorInPool(in) || !rt.TensorInPool(out));
        void *inPtr = in.ptr;
        void *outPtr = out.ptr;
        XTensor *tmpBuff = nullptr;

        if (needCopy) {
            tmpBuff = &rt.GetTensor(in.shape, in.dtype, DBG_LOC);  // tmp to ensure not from pool
            TRACECHECK_ACL(aclrtMemcpyAsync(tmpBuff->ptr, in.bytes, in.ptr, in.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
            inPtr = tmpBuff->ptr;
            outPtr = tmpBuff->ptr;
        }

        // prevents the size of each copy from being too small.
        uint64_t sizePerRank = DIV_ROUND_UP(in.bytes, rank);
        uint64_t maxCoreNum = rank;
        if (sizePerRank >= DOUBLE_AIVNUM_SIZE_BOUND) {
            maxCoreNum = static_cast<uint64_t>(rank) * 2;
        }
        uint32_t coreNum = rt.aivNum;
        if (coreNum > maxCoreNum) {
            coreNum = maxCoreNum;
        }

        if (coreNum >= rank) {
            coreNum = ROUND_DOWN(coreNum, rank);
            uint32_t corePerRank = coreNum / rank;
            if (corePerRank > 1 && copySize * corePerRank > MAX_TOTAL_COPY_SIZE) {
                copySize = MAX_TOTAL_COPY_SIZE / corePerRank;
            }
        }

        KERNEL_PTR_TYPE(allreduce) * launchKernel;
        switch (in.dtype) {
            case FP16:
                launchKernel = aclrtlaunch_allreduce_float16_t;
                break;
            case BF16:
                launchKernel = aclrtlaunch_allreduce_bfloat16_t;
                break;
            case INT8:
                launchKernel = aclrtlaunch_allreduce_int8_t;
                break;
            case INT32:
                launchKernel = aclrtlaunch_allreduce_int32_t;
                break;
            case FP32:
                launchKernel = aclrtlaunch_allreduce_float;
                break;
            default:
                std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out);
                throw std::runtime_error(err_str + " unsupported dtype for xccl func");
                break;
        }
        launchKernel(coreNum, rt.stream, inPtr, outPtr,
                     LaunchNumel(in.numel, "XliteOpAllReduceSum"), localRank, rank,
                     xcclComm->generation++, xcclComm->dParam, copySize, fetchOffset || type == DP);

        if (needCopy) {
            TRACECHECK_ACL(aclrtMemcpyAsync(out.ptr, out.bytes, outPtr, out.bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream),
                           loc);
            rt.PutTensor(*tmpBuff);
        }
        return;
    }

    // fallback to HCCL path
    TRACECHECK_HCCL(HcclAllReduce(in.ptr, out.ptr, in.numel, XDtype2HcclDtype(in.dtype),
                                  HCCL_REDUCE_SUM, hcclComm, rt.stream),
                    loc);
}

void XliteOpAlltoAllV(XRuntime &rt, XTensor &in, XTensor &out, XTensor &sendCounts,
                      XTensor &recvCounts, XTensor &sdispls, XTensor &rdispls, enum commType type,
                      DebugSrcLoc loc)
{
    if (IsDummyRuntime(rt)) {
        return;
    }

    if (in.dtype != out.dtype) {
        throw std::runtime_error(loc.ToStr() + std::string(__func__) +
                                 ": check tensor failed! input: " + std::to_string(in.dtype) +
                                 " output: " + std::to_string(out.dtype));
    }

    HcclComm hcclComm = rt._tpComm;
    if (type == DP) {
        hcclComm = rt._dpComm;
    } else if (type == EP) {
        hcclComm = rt._epComm;
    }

    TRACECHECK_HCCL(HcclAlltoAllV(in.ptr, sendCounts.ptr, sdispls.ptr, XDtype2HcclDtype(in.dtype),
                                  out.ptr, recvCounts.ptr, rdispls.ptr, XDtype2HcclDtype(out.dtype),
                                  hcclComm, rt.stream),
                    loc);
}

void XliteOpEmbed(XRuntime &rt, XTensor &in, XTensor &embed, uint32_t start, uint32_t end,
                  XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // embed kernel reads ids as int32; an int64 tensor would be silently misparsed.
    if (in.dtype != INT32) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(in) + " embed ids must be INT32 (got dtype " +
                                 std::to_string(static_cast<int>(in.dtype)) + ")");
    }
    // Kernel UB layout is [zero template | ping | pong], dim elements each; the in-kernel
    // assert compiles out under NDEBUG, so this host check is the only real guard.
    const uint32_t dim = embed.shape[1];
    if (dim % 16 != 0 || static_cast<uint64_t>(dim) * 3 * 2 > rt.hw.ubSize) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(in) + XT_STR(embed) + " embed dim " +
                                 std::to_string(dim) + " must be a multiple of 16 and at most " +
                                 std::to_string(rt.hw.ubSize / 6) + " rows-worth of UB");
    }
    KERNEL_PTR_TYPE(embed_kernel) * launchKernel;
    if (EachXDtype(FP16, embed, out)) {
        launchKernel = aclrtlaunch_embed_kernel_float16_t;
    } else if (EachXDtype(BF16, embed, out)) {
        launchKernel = aclrtlaunch_embed_kernel_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(embed) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(PickMinBlockNum(rt.aivNum, in.shape[0]), rt.stream, embed.ptr, in.ptr, out.ptr,
                 embed.shape[1], in.shape[0], start, end, rt.tpSize());
}

// The membase repeat envelope is 64 fp32 lanes (256B) per row while the calc buffer
// only pads to 32B: rows with norm_dim % 64 != 0 overflow calc1 into the weight/bias
// slots and silently corrupt the output. These shapes were never supported; fail fast.
static void ValidateNormRowShape(const char *op, uint32_t normDim)
{
    if (normDim % 64 != 0) {
        throw std::invalid_argument(std::string(op) + ": unsupported norm_dim=" +
                                    std::to_string(normDim) + " (requires norm_dim % 64 == 0)");
    }
}

void XliteOpRmsNorm(XRuntime &rt, XTensor &in, const XTensor &norm, XTensor &out, float normEps,
                    uint32_t normDim, bool useNorm, const XTensor &normBias, uint32_t cntPerToken,
                    uint32_t inStartOffset, uint32_t outStartOffset, const XTensor &variance)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    ValidateNormRowShape("rms norm", normDim);
    KERNEL_PTR_TYPE(norm) * launchKernel;
    if (in.dtype == FP16 && (out.dtype == FP16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_norm_float16_t;
    } else if (in.dtype == BF16 && (out.dtype == BF16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_norm_bfloat16_t;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(in) + XT_STR(norm) + XT_STR(out) + XT_STR(normBias);
        throw std::runtime_error(err_str + "not supported!");
    }
    auto kind = static_cast<std::underlying_type_t<NormKind>>(NormKind::Rms);
    uint32_t blockNum = PickMinBlockNum(rt.aivNum, in.shape[0]);
    launchKernel(blockNum, rt.stream, in.ptr, nullptr, norm.ptr, normBias.ptr, out.ptr, in.shape[0],
                 normDim, normEps, kind, cntPerToken, in.shape[1], out.shape[1], inStartOffset,
                 outStartOffset, useNorm, variance.ptr, rt.tpSize(), out.dtype == FP32);
}

void XliteOpLayerNorm(XRuntime &rt, XTensor &in, XTensor &norm, XTensor &normBias, XTensor &out,
                      float normEps, uint32_t normDim, uint32_t cntPerToken, uint32_t inStartOffset,
                      uint32_t outStartOffset)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    ValidateNormRowShape("layer norm", normDim);
    KERNEL_PTR_TYPE(norm) * launchKernel;
    if (in.dtype == FP16 && (out.dtype == FP16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_norm_float16_t;
    } else if (in.dtype == BF16 && (out.dtype == BF16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_norm_bfloat16_t;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(in) + XT_STR(norm) + XT_STR(normBias) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    auto kind = static_cast<std::underlying_type_t<NormKind>>(NormKind::Layer);
    uint32_t blockNum = PickMinBlockNum(rt.aivNum, in.shape[0]);
    launchKernel(blockNum, rt.stream, in.ptr, nullptr, norm.ptr, normBias.ptr, out.ptr, in.shape[0],
                 normDim, normEps, kind, cntPerToken, in.shape[1], out.shape[1], inStartOffset,
                 outStartOffset, true, nullptr, rt.tpSize(), out.dtype == FP32);
}

void XliteOpL2Norm(XRuntime &rt, XTensor &in, XTensor &out, float normEps, uint32_t normDim,
                   uint32_t cntPerToken, uint32_t inStartOffset, uint32_t outStartOffset)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    ValidateNormRowShape("l2 norm", normDim);
    KERNEL_PTR_TYPE(norm) * launchKernel;
    if (in.dtype == FP16 && (out.dtype == FP16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_norm_float16_t;
    } else if (in.dtype == BF16 && (out.dtype == BF16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_norm_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    auto kind = static_cast<std::underlying_type_t<NormKind>>(NormKind::L2);
    uint32_t blockNum = PickMinBlockNum(rt.aivNum, in.shape[0]);
    launchKernel(blockNum, rt.stream, in.ptr, nullptr, nullptr, nullptr, out.ptr, in.shape[0],
                 normDim, normEps, kind, cntPerToken, in.shape[1], out.shape[1], inStartOffset,
                 outStartOffset, true, nullptr, rt.tpSize(), out.dtype == FP32);
}

void XliteOpAdd(XRuntime &rt, XTensor &in1, XTensor &in2, XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // The kernel stages whole rows with block-aligned GM/UB DMA windows: a row width that is
    // not a 32B multiple misaligns both the GM row addresses and the t2_out UB window, which
    // the device rejects with a vector-core 507035. Reject here instead of dying on the device.
    if (in1.shape[1] % 16 != 0) {  // 32B / 2B dtype = 16 elements
        throw std::runtime_error(std::string(__func__) +
                                 ": row width (in1.shape[1]) must be a multiple of 16 (32B) for "
                                 "fp16/bf16 rows");
    }
    // The kernel computes each row as a whole 64-lane fp32 repeat envelope with a uint8 repeat
    // count: a wider row wraps the count to zero and silently corrupts the output, so reject
    // here instead.
    if (in1.shape[1] > ADD_MAX_ROW_ELEMS) {
        throw std::runtime_error(
            std::string(__func__) +
            ": row width (in1.shape[1]) must be <= " + std::to_string(ADD_MAX_ROW_ELEMS) +
            " elements (uint8 repeat x 64-lane fp32 envelope) for fp16/bf16 rows");
    }
    KERNEL_PTR_TYPE(add) * launchKernel;
    if (EachXDtype(FP16, in1, in2, out)) {
        launchKernel = aclrtlaunch_add_float16_t;
    } else if (EachXDtype(BF16, in1, in2, out)) {
        launchKernel = aclrtlaunch_add_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in1) + XT_STR(in2) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(PickMinBlockNum(rt.aivNum, in1.shape[0]), rt.stream, in1.ptr, in2.ptr, out.ptr,
                 in1.shape[0], in1.shape[1]);
}

void XliteOpAddAndRmsNorm(XRuntime &rt, XTensor &in, XTensor &addInOut, XTensor &norm,
                          float normEps, XTensor &out, const XTensor &normBias)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    ValidateNormRowShape("add and rms norm", in.shape[1]);
    KERNEL_PTR_TYPE(norm) * launchKernel;
    if (EachXDtype(FP16, in, addInOut, out)) {
        launchKernel = aclrtlaunch_norm_float16_t;
    } else if (EachXDtype(BF16, in, addInOut, out)) {
        launchKernel = aclrtlaunch_norm_bfloat16_t;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(in) + XT_STR(addInOut) + XT_STR(norm) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    auto kind = static_cast<std::underlying_type_t<NormKind>>(NormKind::Rms);
    uint32_t blockNum = PickMinBlockNum(rt.aivNum, in.shape[0]);
    launchKernel(blockNum, rt.stream, in.ptr, addInOut.ptr, norm.ptr, normBias.ptr, out.ptr,
                 in.shape[0], in.shape[1], normEps, kind, 1, in.shape[1], out.shape[1], 0, 0, true,
                 nullptr, rt.tpSize(), false);
}

void XliteOpMatmul(XRuntime &rt, XTensor &in, XTensor &weight, XTensor &out, const XTensor &bias,
                   const XTensor &scaleB, bool transpose, uint64_t m0, uint64_t n0, uint64_t k0,
                   const XTensor &scaleA)
{
    if (IsDummyRuntime(rt)) {
        if (EachXDtype(BF16, in, weight, out) && bias.ptr != nullptr) {
            XTensor &biasFp32 = rt.GetTensor(bias.shape, FP32, DBG_LOC);
            rt.PutTensor(biasFp32);
        } else if (in.dtype == BF16 && weight.dtype == FP32 && out.dtype == FP32 && !transpose) {
            XTensor &tmp = rt.GetTensor(in.shape, FP32, DBG_LOC);
            rt.PutTensor(tmp);
        } else if (in.dtype == BF16 && weight.dtype == FP32 && out.dtype == BF16 && !transpose) {
            XTensor &inFp32 = rt.GetTensor(in.shape, FP32, DBG_LOC);
            XTensor &outFp32 = rt.GetTensor(out.shape, FP32, DBG_LOC);
            rt.PutTensor(inFp32);
            rt.PutTensor(outFp32);
        }
        return;
    }
    if (in.numel == 0) {
        return;
    }

    const bool weightNZ = weight.nz;
    // MXFP4 (Phase A): the packed fp4x2_e2m1 operands ride UINT8 (torch has no fp4
    // dtype), two elements per byte, shapes [m, k/2] / [n, k/2]. Only the
    // weight-shape-derived k needs the ×2 correction; m/n stay row counts.
    const bool fp4Mx = EachXDtype(UINT8, in, weight) && scaleA.ptr != nullptr;
    uint64_t m = in.shape[0];
    uint64_t n = transpose ? weight.shape[1] : weight.shape[0];
    uint64_t k = transpose ? weight.shape[0] : weight.shape[1];
    if (fp4Mx && !transpose) {
        k *= 2;
    }
    uint64_t swizzle = rt.defaultMatmulSwizzle;
    uint32_t aicNum;

    if (!rt.disableSwizzleTable) {
        XlitePickSwizzle(n, k, &swizzle);
    }

    KERNEL_PTR_TYPE(matmul) *launchKernel = nullptr;
    bool mxKernel = false;
    bool w4a8Kernel = false;
    XTensor *castedIn = nullptr;
    XTensor *castedBias = nullptr;
    XTensor *castedOut = nullptr;
    if (EachXDtype(FP16, in, weight, out)) {
        launchKernel = aclrtlaunch_matmul_float16_t;
    } else if (EachXDtype(BF16, in, weight, out)) {
        if (bias.ptr != nullptr && EachXDtype(BF16, bias)) {
            castedBias = &rt.GetTensor(bias.shape, FP32, DBG_LOC);
            aclrtlaunch_cast_bfloat16_t_float(rt.aivNum, rt.stream, bias.ptr, castedBias->ptr,
                                              bias.numel);
        }
        launchKernel = aclrtlaunch_matmul_bfloat16_t;
    } else if (EachXDtype(FP32, in, weight, out) && !transpose) {
        launchKernel = aclrtlaunch_matmul_float;
    } else if (in.dtype == BF16 && EachXDtype(FP32, weight, out) && !transpose) {
        castedIn = &rt.GetTensor(in.shape, FP32, DBG_LOC);
        aclrtlaunch_cast_bfloat16_t_float(rt.aivNum, rt.stream, in.ptr, castedIn->ptr, in.numel);
        launchKernel = aclrtlaunch_matmul_float;
    } else if (in.dtype == BF16 && weight.dtype == FP32 && out.dtype == BF16 && !transpose) {
        castedIn = &rt.GetTensor(in.shape, FP32, DBG_LOC);
        aclrtlaunch_cast_bfloat16_t_float(rt.aivNum, rt.stream, in.ptr, castedIn->ptr, in.numel);
        castedOut = &rt.GetTensor(out.shape, FP32, DBG_LOC);
        launchKernel = aclrtlaunch_matmul_float;
    } else if (EachXDtype(INT8, in, weight) && out.dtype == FP16) {
        launchKernel = aclrtlaunch_matmul_int8_t;
#ifndef XLITE_DISABLE_FP8_MATMUL
        // fp8 on dav_3510: no transposed-B load; bias must be FP32 or absent. scaleA +
        // scaleB (e8m0 codes) select the in-cube MmadMx path; neither = plain fp8.
    } else if (EachXDtype(FP8_E4M3, in, weight) && out.dtype == FP16 && !transpose &&
               (bias.ptr == nullptr || bias.dtype == FP32)) {
        if (scaleA.ptr != nullptr || scaleB.ptr != nullptr) {
            if (scaleA.ptr == nullptr || scaleB.ptr == nullptr) {
                std::string err_str = DBG_PREFIX + XT_STR(scaleA) + XT_STR(scaleB);
                throw std::runtime_error(err_str +
                                         "mx matmul requires both scaleA and scaleB (or neither)!");
            }
            if ((scaleA.dtype != E8M0 && scaleA.dtype != UINT8) ||
                (scaleB.dtype != E8M0 && scaleB.dtype != UINT8)) {
                std::string err_str = DBG_PREFIX + XT_STR(scaleA) + XT_STR(scaleB);
                throw std::runtime_error(err_str + "mx scales must be 1-byte e8m0 codes!");
            }
            if (scaleA.shape.size() != 2 || scaleA.shape[0] != m || scaleA.shape[1] != k / 32 ||
                scaleB.shape.size() != 2 || scaleB.shape[0] != n || scaleB.shape[1] != k / 32) {
                std::string err_str =
                    DBG_PREFIX + XT_STR(in) + XT_STR(weight) + XT_STR(scaleA) + XT_STR(scaleB);
                throw std::runtime_error(
                    err_str + "mx scale shape mismatch (expected [m, k/32] / [n, k/32])!");
            }
            if (k % 64 != 0) {
                // Pair-packed e8m0 scales need an even group count per row.
                std::string err_str = DBG_PREFIX + XT_STR(in);
                throw std::runtime_error(err_str +
                                         "k (=shape[1]) must be a multiple of 64 for the mx path!");
            }
            mxKernel = true;
        } else {
            launchKernel = aclrtlaunch_matmul_fp8_e4m3fn_t;
        }
#endif
#ifndef XLITE_DISABLE_FP4_MATMUL
        // MXFP4 (Phase A, issue #47 T5): packed fp4x2_e2m1 checkpoint bytes ride
        // UINT8 (torch has no fp4 dtype), two elements per byte, shapes [m, k/2] /
        // [n, k/2]; the e8m0 scale pair applies in-cube via MmadMx. ND only: the
        // kernel nz branch is not unit-correct for packed fp4 (it assumes the host
        // rejects NZ there). No transposed-B load — mirror of the fp8 mx gate.
    } else if (EachXDtype(UINT8, in, weight) && out.dtype == FP16 && !transpose && !weightNZ &&
               (bias.ptr == nullptr || bias.dtype == FP32) && scaleA.ptr != nullptr &&
               scaleB.ptr != nullptr) {
        if ((scaleA.dtype != E8M0 && scaleA.dtype != UINT8) ||
            (scaleB.dtype != E8M0 && scaleB.dtype != UINT8)) {
            std::string err_str = DBG_PREFIX + XT_STR(scaleA) + XT_STR(scaleB);
            throw std::runtime_error(err_str + "mx scales must be 1-byte e8m0 codes!");
        }
        if (scaleA.shape.size() != 2 || scaleA.shape[0] != m || scaleA.shape[1] != k / 32 ||
            scaleB.shape.size() != 2 || scaleB.shape[0] != n || scaleB.shape[1] != k / 32) {
            std::string err_str =
                DBG_PREFIX + XT_STR(in) + XT_STR(weight) + XT_STR(scaleA) + XT_STR(scaleB);
            throw std::runtime_error(err_str +
                                     "mx scale shape mismatch (expected [m, k/32] / [n, k/32])!");
        }
        if (in.shape[1] != k / 2 || (!transpose && weight.shape[1] != k / 2)) {
            std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(weight);
            throw std::runtime_error(
                err_str + "fp4 operand shapes must be [m, k/2] / [n, k/2] packed bytes!");
        }
        if (k % 64 != 0) {
            // Pair-packed e8m0 scales need an even group count per row.
            std::string err_str = DBG_PREFIX + XT_STR(in);
            throw std::runtime_error(err_str +
                                     "k (=packed byte count * 2) must be a multiple of 64 for the "
                                     "fp4 mx path!");
        }
        mxKernel = true;
#endif
#ifndef XLITE_DISABLE_FP8_MATMUL
        // MXFP W4A8 (issue #47 T5): fp8 e4m3 activation x packed fp4x2_e2m1
        // weight; the fused MIX kernel's expansion factor 2^-6 folds into
        // scaleB (caller pre-adds 6 to the e8m0 bytes — see _C.pyi). ND only,
        // no transposed-B load — mirrors the other mx gates.
    } else if (in.dtype == FP8_E4M3 && weight.dtype == UINT8 && out.dtype == FP16 && !transpose &&
               !weightNZ && (bias.ptr == nullptr || bias.dtype == FP32) && scaleA.ptr != nullptr &&
               scaleB.ptr != nullptr) {
        if ((scaleA.dtype != E8M0 && scaleA.dtype != UINT8) ||
            (scaleB.dtype != E8M0 && scaleB.dtype != UINT8)) {
            std::string err_str = DBG_PREFIX + XT_STR(scaleA) + XT_STR(scaleB);
            throw std::runtime_error(err_str + "mx scales must be 1-byte e8m0 codes!");
        }
        if (in.shape.size() != 2 || weight.shape.size() != 2 ||
            weight.shape[1] != in.shape[1] / 2) {
            std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(weight);
            throw std::runtime_error(
                err_str + "w4a8 operand shapes must be [m, k] fp8 / [n, k/2] packed bytes!");
        }
        // The activation carries the real k; the shared derivation above saw
        // the packed-B byte count (k/2), so re-derive it here like the fp4 path.
        k = in.shape[1];
        if (scaleA.shape.size() != 2 || scaleA.shape[0] != m || scaleA.shape[1] != k / 32 ||
            scaleB.shape.size() != 2 || scaleB.shape[0] != n || scaleB.shape[1] != k / 32) {
            std::string err_str =
                DBG_PREFIX + XT_STR(in) + XT_STR(weight) + XT_STR(scaleA) + XT_STR(scaleB);
            throw std::runtime_error(err_str +
                                     "mx scale shape mismatch (expected [m, k/32] / [n, k/32])!");
        }
        if (k % 64 != 0) {
            std::string err_str = DBG_PREFIX + XT_STR(in);
            throw std::runtime_error(
                err_str + "k must be a multiple of 64 for the w4a8 mx path (pair-packed scales)!");
        }
        w4a8Kernel = true;
#endif
#ifndef XLITE_DISABLE_INT4_MATMUL
        // A5 (dav_3510): LoadData 2dv2 rejects int4b_t, so the kernel TU is not compiled and
        // the aclrtlaunch symbol does not exist. Leave the branch out; INT4 requests hit the
        // "not supported" error below instead of a link failure.
    } else if (EachXDtype(INT4, in, weight) && out.dtype == FP16) {
        launchKernel = aclrtlaunch_matmul_int4b_t;
#endif
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(weight) + XT_STR(out) +
                              XT_STR(scaleA) + XT_STR(scaleB) +
                              " transpose=" + std::to_string(transpose);
        throw std::runtime_error(err_str + "not supported!");
    }
    auto inPtr = castedIn ? castedIn->ptr : in.ptr;
    auto biasPtr = castedBias ? castedBias->ptr : bias.ptr;
    auto outPtr = castedOut ? castedOut->ptr : out.ptr;

    auto inDtype = castedIn ? castedIn->dtype : in.dtype;
    xlite_trace::RecordMatmul(rt.rankId(), inDtype, transpose, weightNZ, m, n, k);

#ifdef XLITE_MSPROF_RECODE_SHAPE
    const char *mmName = "matmul_int4b_t";
    if (launchKernel == aclrtlaunch_matmul_float16_t) {
        mmName = "matmul_float16_t";
    } else if (launchKernel == aclrtlaunch_matmul_bfloat16_t) {
        mmName = "matmul_bfloat16_t";
    } else if (launchKernel == aclrtlaunch_matmul_float) {
        mmName = "matmul_float";
    } else if (launchKernel == aclrtlaunch_matmul_int8_t) {
        mmName = "matmul_int8_t";
#ifndef XLITE_DISABLE_FP8_MATMUL
    } else if (launchKernel == aclrtlaunch_matmul_fp8_e4m3fn_t) {
        mmName = "matmul_fp8_e4m3fn_t";
    } else if (mxKernel && !fp4Mx) {
        mmName = "matmul_mx_fp8_e4m3fn_t";
#endif
#ifndef XLITE_DISABLE_FP4_MATMUL
    } else if (mxKernel && fp4Mx) {
        mmName = "matmul_mx_fp4x2_e2m1_t";
#endif
#ifndef XLITE_DISABLE_FP8_MATMUL
    } else if (w4a8Kernel) {
        mmName = "matmul_mx_w4a8_mxfp_t";
#endif
    }
    const msprofshape::TensorDesc mmInputs[] = {{inPtr, inDtype, in.shape},
                                                {weight.ptr, weight.dtype, weight.shape}};
    const msprofshape::TensorDesc mmOutputs[] = {
        {outPtr, castedOut ? castedOut->dtype : out.dtype, out.shape}};
    msprofshape::StageLaunchShapes(mmName, mmInputs, 2, mmOutputs, 1);
#endif
    // The mx path has no fixpipe dequant (scaleB is the e8m0 companion there), so the
    // deq staging clamp does not apply to it. fp4 rides UINT8: its per-element bit
    // width is 4, not the 8 the XDtype table reports for the packed byte view.
    const bool hasDeqScale = !mxKernel && !w4a8Kernel && scaleB.ptr != nullptr;
    // w4a8: the L1/L0 footprint is the EXPANDED fp8 (8-bit) even though the GM
    // weight is 4-bit packed; tiling must use 8.
    uint64_t operandBits = XDtypeBit(weight.dtype);
    if (fp4Mx) {
        operandBits = 4;
    }
    if (w4a8Kernel) {
        operandBits = 8;
    }
    PickMatmulTiling(rt.hw.aicNum, rt.hw.l0cBytes, rt.hw.biasBufBytes, rt.hw.deqBufBytes, m, n, k,
                     operandBits, biasPtr != nullptr, hasDeqScale, m0, n0, k0, aicNum,
                     mxKernel || w4a8Kernel);
    if (w4a8Kernel) {
        // The AIV's UB windows (packed + expanded fp8, two ping-pong slots)
        // need 3 * n0 * k4TileSize bytes; the shared resolver only models the
        // L1/L0 footprint. Cap the tile at n0=256 / k0=64: 192KB of UB
        // windows, inside the 248KB budget for every shape. The 16-rounding
        // keeps the NZ row pitch inside the L1B tile for any caller.
        n0 = ROUND_UP(std::min<uint64_t>(n0, 256u), 16u);
        k0 = 64;
    }
#ifndef XLITE_DISABLE_FP8_MATMUL
    if (mxKernel && !fp4Mx) {
        // The mx entry takes one more GM pointer than KERNEL_PTR_TYPE(matmul), so it
        // cannot ride the shared launchKernel pointer.
        aclrtlaunch_matmul_mx_fp8_e4m3fn_t(aicNum, rt.stream, inPtr, weight.ptr, outPtr, m, n, k,
                                           weightNZ, transpose, m0, n0, k0, swizzle, biasPtr,
                                           scaleA.ptr, scaleB.ptr);
    } else
#endif
#ifndef XLITE_DISABLE_FP4_MATMUL
        if (mxKernel && fp4Mx) {
        aclrtlaunch_matmul_mx_fp4x2_e2m1_t(aicNum, rt.stream, inPtr, weight.ptr, outPtr, m, n, k,
                                           weightNZ, transpose, m0, n0, k0, swizzle, biasPtr,
                                           scaleA.ptr, scaleB.ptr);
    } else
#endif
#ifndef XLITE_DISABLE_FP8_MATMUL
        if (w4a8Kernel) {
        // The w4a8 fused MIX entry takes the scale pointers instead of the
        // nz/transpose/swizzle controls (ND-only); k is the real k.
        aclrtlaunch_matmul_mx_w4a8_mxfp_t(aicNum, rt.stream, inPtr, weight.ptr, outPtr, scaleA.ptr,
                                          scaleB.ptr, biasPtr, m, n, k, m0, n0, k0);
    } else
#endif
    {
        launchKernel(aicNum, rt.stream, inPtr, weight.ptr, outPtr, m, n, k, weightNZ, transpose, m0,
                     n0, k0, swizzle, biasPtr, scaleB.ptr);
    }

    if (castedOut) {
        aclrtlaunch_cast_float_bfloat16_t(rt.aivNum, rt.stream, castedOut->ptr, out.ptr, out.numel);
    }
    if (castedIn) {
        rt.PutTensor(*castedIn);
    }
    if (castedBias) {
        rt.PutTensor(*castedBias);
    }
    if (castedOut) {
        rt.PutTensor(*castedOut);
    }
}

void XliteOpSiluAndMul(XRuntime &rt, XTensor &in, XTensor &out, const XTensor &num,
                       float swigluLimit)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    KERNEL_PTR_TYPE(silu_and_mul) * launchKernel;
    if (EachXDtype(FP16, in, out)) {
        launchKernel = aclrtlaunch_silu_and_mul_float16_t;
    } else if (EachXDtype(BF16, in, out)) {
        launchKernel = aclrtlaunch_silu_and_mul_bfloat16_t;
    } else if (EachXDtype(FP32, in, out)) {
        launchKernel = aclrtlaunch_silu_and_mul_float;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    // The templated fp16/fp32 kernels stage a whole hidden slice (dim * sizeof(CalType) bytes)
    // in one UB piece; a wider slice zeroes tokens_per_tile and hangs the tile loop (issue #40).
    const uint32_t siluHiddenBytes = SiluAndMulMaxHiddenBytes(rt.hw.ubSize);
    if ((in.dtype == FP16 || in.dtype == FP32) &&
        out.shape[1] * (XDtypeBit(in.dtype) / 8) > siluHiddenBytes) {
        throw std::runtime_error(
            std::string(__func__) + ": hidden size (out.shape[1]=" + std::to_string(out.shape[1]) +
            ") * sizeof(" + XDtypeStr(in.dtype) +
            ") must be <= " + std::to_string(siluHiddenBytes) +
            " bytes for the fp16/fp32 silu_and_mul "
            "kernel (dim <= " +
            std::to_string(siluHiddenBytes / (XDtypeBit(in.dtype) / 8)) +
            "); a wider hidden slice hangs the tile loop (tokens_per_tile == 0, issue #40)");
    }
    // fp16/fp32 rows must be 32B multiples, else the multi-burst MTE block
    // copies drift across row boundaries (issue #38; silu_and_mul.md).
    if ((in.dtype == FP16 || in.dtype == FP32) &&
        out.shape[1] * (XDtypeBit(in.dtype) / 8) % UB_BLOCK_SIZE != 0) {
        throw std::runtime_error(
            std::string(__func__) + ": hidden size (out.shape[1]=" + std::to_string(out.shape[1]) +
            ") * sizeof(" + XDtypeStr(in.dtype) +
            ") must be a 32B multiple for the fp16/fp32 "
            "silu_and_mul row copies, i.e. dim must be a multiple of " +
            std::to_string(UB_BLOCK_SIZE / (XDtypeBit(in.dtype) / 8)) +
            " elements; a misaligned row quantizes the MTE block copies' row pitch up to 32B and "
            "drifts them across row boundaries (issue #38)");
    }
    // bf16 rows must be 32B multiples: each split-segment copy counts 32B
    // blocks, and a misaligned tail segment drifts past row/tensor bounds (issue #55).
    if (in.dtype == BF16 && out.shape[1] % (UB_BLOCK_SIZE / (XDtypeBit(in.dtype) / 8)) != 0) {
        throw std::runtime_error(
            std::string(__func__) + ": hidden size (out.shape[1]=" + std::to_string(out.shape[1]) +
            ") * sizeof(" + XDtypeStr(in.dtype) +
            ") must be a 32B multiple for the bf16 silu_and_mul "
            "split-segment copies, i.e. dim must be a multiple of " +
            std::to_string(UB_BLOCK_SIZE / (XDtypeBit(in.dtype) / 8)) +
            " elements; a misaligned row leaves a tail segment whose block-rounded copies drift "
            "across row boundaries and past the tensor tail (issue #55)");
    }
    launchKernel(rt.aivNum, rt.stream, in.ptr, out.ptr, num.ptr, in.shape[0], out.shape[1],
                 swigluLimit);
}

void XliteOpCastDown(XRuntime &rt, XTensor &in, XTensor &out, XTensor &outScale)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (in.dtype == FP32 && out.dtype == BF16) {
        aclrtlaunch_cast_float_bfloat16_t(rt.aivNum, rt.stream, in.ptr, out.ptr, in.numel);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out) + XT_STR(outScale);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpCastUp(XRuntime &rt, XTensor &in, XTensor &inScale, XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (in.dtype == BF16 && out.dtype == FP32) {
        aclrtlaunch_cast_bfloat16_t_float(rt.aivNum, rt.stream, in.ptr, out.ptr, in.numel);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(inScale) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpPermutation(XRuntime &rt, XTensor &in, XTensor &routing, uint32_t start, uint32_t end,
                        XTensor &out, XTensor &unpIdx, XTensor &counts, const XTensor &scaleIn,
                        const XTensor &scaleOut, const XTensor &expertLoad,
                        const XTensor &recordFlag)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    if (in.ptr == nullptr || out.ptr == nullptr || routing.ptr == nullptr ||
        unpIdx.ptr == nullptr || counts.ptr == nullptr) {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out) + XT_STR(routing) +
                              XT_STR(unpIdx) + XT_STR(counts);
        throw std::runtime_error(err_str + " null pointer!");
    }
    if (in.dtype != out.dtype) {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out);
        throw std::runtime_error(err_str + "in/out dtype mismatch!");
    }
    if ((in.shape[1] * XDtypeBit(in.dtype) / 8) % 32 != 0) {
        std::string err_str = DBG_PREFIX + XT_STR(in);
        throw std::runtime_error(err_str + " dim*elemBytes must be a multiple of 32!");
    }
    bool hasScaleIn = scaleIn.ptr != nullptr;
    bool hasScaleOut = scaleOut.ptr != nullptr;
    if (hasScaleIn != hasScaleOut) {
        std::string err_str = DBG_PREFIX + "scale_in/scale_out must be provided together";
        throw std::runtime_error(err_str);
    }
    if (hasScaleIn) {
        if (scaleIn.dtype != FP32 || scaleOut.dtype != FP32) {
            std::string err_str = DBG_PREFIX + XT_STR(scaleIn) + XT_STR(scaleOut);
            throw std::runtime_error(err_str + "scale_in/scale_out must be FP32!");
        }
        if (scaleIn.shape[0] != in.shape[0] || scaleOut.shape[0] != out.shape[0]) {
            std::string err_str =
                DBG_PREFIX + XT_STR(scaleIn) + XT_STR(scaleOut) + XT_STR(in) + XT_STR(out);
            throw std::runtime_error(err_str + "scale length mismatch!");
        }
    }
    bool hasLoad = expertLoad.ptr != nullptr;
    if (hasLoad != (recordFlag.ptr != nullptr)) {
        throw std::runtime_error(std::string(__func__) +
                                 ": expert_load/record_flag must be provided together");
    }
    if (hasLoad &&
        (expertLoad.dtype != INT32 || expertLoad.numel != counts.shape[0] ||
         (recordFlag.dtype != INT32 && recordFlag.dtype != INT8) || recordFlag.numel != 1)) {
        std::string err_str = DBG_PREFIX + XT_STR(expertLoad) + XT_STR(recordFlag) + XT_STR(counts);
        throw std::runtime_error(err_str +
                                 "expert_load [counts] INT32 + record_flag [1] INT32/INT8!");
    }
    uint32_t elemBytes = XDtypeBit(in.dtype) / 8;
    aclrtlaunch_permutation(
        rt.aivNum, rt.stream, in.ptr, routing.ptr, out.ptr, unpIdx.ptr, counts.ptr,
        hasLoad ? expertLoad.ptr : nullptr, hasLoad ? recordFlag.ptr : nullptr, in.shape[0],
        in.shape[1], out.shape[0], counts.shape[0], start, end, elemBytes,
        hasScaleIn ? scaleIn.ptr : nullptr, hasScaleOut ? scaleOut.ptr : nullptr);
}

void XliteOpUnpermutation(XRuntime &rt, XTensor &in, XTensor &unpIdx, XTensor &routing,
                          XTensor &weights, uint32_t start, uint32_t end, XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(unpermutation) * launchKernel;
    if (EachXDtype(BF16, in, out, weights)) {
        launchKernel = aclrtlaunch_unpermutation_bfloat16_t;
    } else if (in.dtype == BF16 && out.dtype == BF16 && weights.dtype == FP32) {
        launchKernel = aclrtlaunch_unpermutation_float;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(unpIdx) + XT_STR(routing) +
                              XT_STR(weights) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(PickMinBlockNum(rt.aivNum, out.shape[0]), rt.stream, in.ptr, routing.ptr, out.ptr,
                 unpIdx.ptr, weights.ptr, out.shape[0], in.shape[1], weights.shape[1], start, end);
}

// deqScales: uint64_t, low 32 bits hold a TF32 value (1 sign / 8 exp / 10 mantissa bits); the
// trailing 13 low bits and the upper 32 bits do not participate in computation.
void XliteOpGroupMatmul(XRuntime &rt, XTensor &in, XTensor &weights, XTensor &deqScales,
                        XTensor &counts, uint32_t start, uint32_t end, XDtype weightDtype,
                        long outDim, long inDim, XTensor &output, bool weightNZ, bool transpose)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    KERNEL_PTR_TYPE(group_matmul) * launchKernel;
    if (in.dtype == BF16 && weightDtype == BF16 && output.dtype == BF16) {
        launchKernel = aclrtlaunch_group_matmul_bfloat16_t;
    } else if (in.dtype == FP16 && weightDtype == FP16 && output.dtype == FP16) {
        launchKernel = aclrtlaunch_group_matmul_float16_t;
    } else if (in.dtype == FP32 && weightDtype == FP32 && output.dtype == FP32 && !transpose) {
        launchKernel = aclrtlaunch_group_matmul_float;
    } else if (in.dtype == INT8 && weightDtype == INT8 && output.dtype == FP16) {
        launchKernel = aclrtlaunch_group_matmul_int8_t;
#ifndef XLITE_DISABLE_INT4_MATMUL
        // A5 (dav_3510): LoadData 2dv2 rejects int4b_t, so the kernel TU is not compiled
        // and the aclrtlaunch symbol does not exist; INT4 requests hit the "not supported"
        // error below instead of a link failure.
    } else if (in.dtype == INT4 && weightDtype == INT4 && output.dtype == FP16) {
        launchKernel = aclrtlaunch_group_matmul_int4b_t;
#endif
    } else {
        std::string err_str = DBG_PREFIX;
        err_str += XT_STR(in) + XT_STR(output) + ", weight dtype:" + XDtypeStr(weightDtype);
        throw std::runtime_error(err_str + "not supported!");
    }
    xlite_trace::RecordGroupMatmul(rt, counts, start, end, weightDtype, transpose, weightNZ,
                                   static_cast<uint64_t>(outDim), static_cast<uint64_t>(inDim));

    launchKernel(rt.aicNum, rt.stream, in.ptr, weights.ptr, output.ptr, deqScales.ptr, counts.ptr,
                 counts.shape[0], outDim, inDim, MATMUL_M0_N0_K0_DEFAULT_VALUE,
                 MATMUL_M0_N0_K0_DEFAULT_VALUE, MATMUL_M0_N0_K0_DEFAULT_VALUE, start, end, weightNZ,
                 transpose, rt.defaultMatmulSwizzle);
}

void XliteOpRopeCache(XRuntime &rt, XTensor &inout, XTensor &kCache, XTensor &vCache,
                      XTensor &position, XTensor &cossin, XTensor &slotMapping, uint32_t nHeads,
                      uint32_t nKvHeads, uint32_t headDim, uint32_t rotDim, uint32_t blockSize,
                      bool isNeox, uint64_t mropeMaskH, uint64_t mropeMaskW)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    uint32_t localHeads = nHeads / rt.tpSize();
    uint32_t localKvHeads = nKvHeads / rt.tpSize();
    localKvHeads = localKvHeads == 0 ? 1 : localKvHeads;
    uintptr_t qPtr = reinterpret_cast<uintptr_t>(inout.ptr);
    uintptr_t kPtr =
        qPtr + static_cast<uint64_t>(localHeads) * headDim * XDtypeBit(inout.dtype) / 8;
    uintptr_t vPtr =
        kPtr + static_cast<uint64_t>(localKvHeads) * headDim * XDtypeBit(inout.dtype) / 8;
    void *k = reinterpret_cast<void *>(kPtr);
    void *v = reinterpret_cast<void *>(vPtr);
    float scale = 1.0f / sqrtf(static_cast<float>(headDim));

    if (!isNeox) {
        throw std::runtime_error(std::string(__func__) + ": unsupported rope type gptj");
    }

    bool cossinInFp32 = cossin.dtype == FP32;
    KERNEL_PTR_TYPE(rope_and_cache) * launchKernel;
    if (EachXDtype(FP16, inout, kCache, vCache) && (cossinInFp32 || cossin.dtype == FP16)) {
        launchKernel = aclrtlaunch_rope_and_cache_float16_t;
    } else if (EachXDtype(BF16, inout, kCache, vCache) && (cossinInFp32 || cossin.dtype == BF16)) {
        launchKernel = aclrtlaunch_rope_and_cache_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(inout) + XT_STR(kCache) + XT_STR(vCache) +
                              XT_STR(position) + XT_STR(cossin) + XT_STR(slotMapping);
        throw std::runtime_error(err_str + "not supported!");
    }

    launchKernel(rt.aivNum, rt.stream, position.ptr, inout.ptr, k, v, cossin.ptr, kCache.ptr,
                 vCache.ptr, slotMapping.ptr, position.stride[0], kCache.stride[0],
                 vCache.stride[0], inout.shape[0], rotDim, inout.shape[1], inout.shape[1],
                 inout.shape[1], localHeads, localKvHeads, headDim, blockSize, scale, mropeMaskH,
                 mropeMaskW, cossinInFp32);
}

void XliteOpAttention(XRuntime &rt, XTensor &qkv, XTensor &kCache, XTensor &vCache, XTensor &qk,
                      XTensor &output, XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                      XTensor &blockTables, uint32_t nHeads, uint32_t nKvHeads, uint32_t headDim,
                      uint32_t blockSize, uint32_t batch)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // attention.h tiles the query dimension per KV group as queryTaskLen * (nHeads / nKvHeads)
    // rows into an XLITE_MAX_M0-row L1 A buffer / qk workspace (see XliteFitM0ToHeads), so one
    // token's heads within a KV group must already fit one tile.
    if (nKvHeads == 0 || nHeads % nKvHeads != 0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads (" + std::to_string(nHeads) +
                                 ") is not a multiple of nKvHeads (" + std::to_string(nKvHeads) +
                                 ")");
    }
    if (nHeads / nKvHeads > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads / nKvHeads (" +
                                 std::to_string(nHeads / nKvHeads) + ") > XLITE_MAX_M0 (" +
                                 std::to_string(XLITE_MAX_M0) +
                                 "): one cube M0 tile cannot hold every head of a query token");
    }
    KERNEL_PTR_TYPE(attention) * launchKernel;
    if (EachXDtype(FP16, qkv, qk, kCache, vCache, output)) {
        launchKernel = aclrtlaunch_attention_float16_t;
    } else if (EachXDtype(BF16, qkv, qk, kCache, vCache, output)) {
        launchKernel = aclrtlaunch_attention_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(qkv) + XT_STR(kCache) + XT_STR(vCache) +
                              XT_STR(qk) + XT_STR(output);
        throw std::runtime_error(err_str + "not supported!");
    }
    blockTables.AtLeast2D();
    launchKernel(rt.aicNum, rt.stream, qkv.ptr, kCache.ptr, vCache.ptr, qk.ptr, output.ptr,
                 queryStartLoc.ptr, lens.ptr, cachedLens.ptr, blockTables.ptr, kCache.stride[0],
                 vCache.stride[0], nHeads, nKvHeads, headDim, blockSize, batch,
                 static_cast<uint32_t>(blockTables.stride[0]),
                 static_cast<uint32_t>(blockTables.shape[1]) * blockSize, rt._attnZeroBuffer.ptr);
}

void XliteOpFlashAttention(XRuntime &rt, XTensor &qkv, XTensor &kCache, XTensor &vCache,
                           XTensor &qk, XTensor &sv, XTensor &max, XTensor &sum, XTensor &lastMax,
                           XTensor &lastSum, XTensor &sync, XTensor &output, XTensor &queryStartLoc,
                           XTensor &lens, XTensor &cachedLens, XTensor &blockTables,
                           uint32_t nHeads, uint32_t nKvHeads, uint32_t headDim, uint32_t blockSize,
                           uint32_t batch, uint32_t tileSizeOfCachedKV)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // See XliteOpAttention: attention.h tiles the query dimension per KV group, so
    // one query token's heads within a KV group must fit a single XLITE_MAX_M0-row tile.
    if (nKvHeads == 0 || nHeads % nKvHeads != 0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads (" + std::to_string(nHeads) +
                                 ") is not a multiple of nKvHeads (" + std::to_string(nKvHeads) +
                                 ")");
    }
    if (nHeads / nKvHeads > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads / nKvHeads (" +
                                 std::to_string(nHeads / nKvHeads) + ") > XLITE_MAX_M0 (" +
                                 std::to_string(XLITE_MAX_M0) +
                                 "): one cube M0 tile cannot hold every head of a query token");
    }

    KERNEL_PTR_TYPE(flash_attention) * launchKernel;
    if (EachXDtype(FP16, qkv, qk, kCache, vCache, output)) {
        launchKernel = aclrtlaunch_flash_attention_float16_t;
    } else if (EachXDtype(BF16, qkv, qk, kCache, vCache, output)) {
        launchKernel = aclrtlaunch_flash_attention_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(qkv) + XT_STR(kCache) + XT_STR(vCache) +
                              XT_STR(qk) + XT_STR(output);
        throw std::runtime_error(err_str + "not supported!");
    }
    blockTables.AtLeast2D();
    launchKernel(rt.aicNum, rt.stream, qkv.ptr, kCache.ptr, vCache.ptr, qk.ptr, sv.ptr, max.ptr,
                 sum.ptr, lastMax.ptr, lastSum.ptr, sync.ptr, output.ptr, queryStartLoc.ptr,
                 lens.ptr, cachedLens.ptr, blockTables.ptr, kCache.stride[0], vCache.stride[0],
                 nHeads, nKvHeads, headDim, blockSize, batch,
                 static_cast<uint32_t>(blockTables.stride[0]), tileSizeOfCachedKV,
                 rt._attnZeroBuffer.ptr);
}

// attnSink contract (cxa.h): [nHeads] fp32, one bias per head. The softmax kernels gate the
// sink path on a non-null GM pointer and read one bias per head, so an under-length sink with
// non-null storage reads past its allocation (issue #52); a null/empty sink means no sink path.
// The kernels cast the GM address to `__gm__ float *`, so a bf16/fp16 sink would be silently
// reinterpreted; reject any non-FP32 dtype on the host before the launch.
static XTensor NormalizeAttnSink(const XTensor &attnSink, uint32_t nHeads, const char *op)
{
    if (attnSink.ptr == nullptr || attnSink.numel == 0) {
        return {};
    }
    if (attnSink.dtype != FP32) {
        throw std::runtime_error(std::string(op) + ": attnSink dtype (" +
                                 XDtypeStr(attnSink.dtype) + ") must be FP32");
    }
    if (attnSink.numel < nHeads) {
        throw std::runtime_error(std::string(op) + ": attnSink numel (" +
                                 std::to_string(attnSink.numel) + ") < nHeads (" +
                                 std::to_string(nHeads) +
                                 "): the sink must hold one fp32 bias per head");
    }
    return attnSink;
}

void XliteOpCXA(XRuntime &rt, XTensor &q, XTensor &swaKCache, XTensor &compressKCache,
                XTensor &swaBlockTables, XTensor &compressBlockTables, uint32_t swaBlockSize,
                uint32_t compressBlockSize, XTensor &attnSink, XTensor &scores, XTensor &output,
                uint32_t batch, XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                uint32_t nHeads, uint32_t headDim, float scale, uint32_t windowSize,
                uint32_t kvSize, uint32_t compressRatio, uint32_t indexTopK,
                const XTensor &topkIndices, bool dense)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // vllm's DP-idle keepalive submits a 1-token request on the null block (id 0); the paged
    // walk has no null-block skip and would fault (507035), so zero-fill and return.
    // Discriminator: a DP dummy is the only forward with maxTotalLens==1 && cachedLens==0 —
    // decode step k has cachedLens == k-1 >= 1, prefill maxTotalLens >= 2, and a hypothetical
    // real 1-token prefill would carry an allocated block, so no real forward is dropped.
    // TODO(kernel): null-block skip in cxa_aic_helper.h (mirror vllm indexer.py has_block).
    if (rt._maxTotalLens == 1 && !rt._cachedLensHost.empty() && rt._batch > 0 &&
        rt._cachedLensHost[0] == 0) {
        // One-shot: the guard fires on every DP dummy batch; log once so a
        // real 1-token prompt silently dropped here cannot go unnoticed.
        static bool warned = false;
        if (!warned) {
            warned = true;
            (void)fprintf(stderr,
                          "xlite CXA: dummy-batch guard hit (maxTotalLens==1, cachedLens==0); "
                          "a real 1-token prompt would be zero-filled and dropped\n");
        }
        output.Memset(0, rt.stream);
        return;
    }
    // See XliteOpMLAV2: cxa.h tiles the query dimension as mSize = queryTaskLen * nHeads
    // rows, so one query token's heads must fit a single XLITE_MAX_M0-row tile.
    if (nHeads > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads (" + std::to_string(nHeads) +
                                 ") > XLITE_MAX_M0 (" + std::to_string(XLITE_MAX_M0) +
                                 "): one cube M0 tile cannot hold every head of a query token");
    }
    // Sink numel contract (issue #52): normalize before any use below.
    XTensor sink = NormalizeAttnSink(attnSink, nHeads, __func__);
    if (dense && compressRatio == 0) {
        throw std::runtime_error(std::string(__func__) +
                                 ": dense=True requires compressRatio > 0 (no compress cache)");
    }
    if (dense && indexTopK == 0) {
        throw std::runtime_error(std::string(__func__) +
                                 ": dense=True requires indexTopK > 0 (dense cache length)");
    }
    if (indexTopK > MAX_TOPK_NUM) {
        throw std::runtime_error(std::string(__func__) +
                                 ": indexTopK should be less than or "
                                 "equal to " +
                                 std::to_string(MAX_TOPK_NUM));
    }
    if (!dense && indexTopK != 0 && indexTopK % TOPK_RUN_ALIGN != 0) {
        throw std::runtime_error(std::string(__func__) + ": indexTopK must be a multiple of " +
                                 std::to_string(TOPK_RUN_ALIGN) + " in the sparse top-k path");
    }
    // swaSegWidth mirrors cxa.h Init (windowSize + XLITE_MAX_M0 + K_BLOCK_SIZE_2B).
    const uint32_t swaSegWidth = windowSize == 0 ? 0 : windowSize + XLITE_MAX_M0 + K_BLOCK_SIZE_2B;
    if (windowSize != 0) {
        // The topK>0 path runs RunAivSoftmaxPingPong with an inTopK buffer of topK + swaSegWidth
        // elements; keep the SWA segment inside the MAX_SWA_SEG_WIDTH budget. The per-row width
        // is lens-dependent, so only the Python layer (test_cxa.py) enforces it.
        if (swaSegWidth > MAX_SWA_SEG_WIDTH) {
            throw std::runtime_error(std::string(__func__) + ": windowSize (" +
                                     std::to_string(windowSize) + ") needs swaSegWidth (" +
                                     std::to_string(swaSegWidth) + ") > MAX_SWA_SEG_WIDTH (" +
                                     std::to_string(MAX_SWA_SEG_WIDTH) + ")");
        }
    }
    // RunAivSoftmaxLong capacity, sink path (issue #36): topK==0 rows run the long softmax
    // path, whose sink slot leaves no UB room at 127 sub-blocks (SoftmaxLongSinkMaxN).
    const uint64_t sinkMaxN = SoftmaxLongSinkMaxN(rt.hw.ubSize);
    if (sink.ptr != nullptr && (dense || indexTopK == 0 || topkIndices.ptr == nullptr) &&
        swaSegWidth + kvSize > sinkMaxN) {
        throw std::runtime_error(
            std::string(__func__) + ": attnSink long-softmax row width (swaSegWidth + kvSize = " +
            std::to_string(swaSegWidth + kvSize) + ") > SoftmaxLongSinkMaxN (" +
            std::to_string(sinkMaxN) +
            "): the sink slot leaves no UB room at 127 sub-blocks; shrink the row or drop "
            "attnSink");
    }
    KERNEL_PTR_TYPE(cxa) * launchKernel;
    if (EachXDtype(BF16, q, swaKCache, compressKCache, scores, output)) {
        launchKernel = aclrtlaunch_cxa_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(q) + XT_STR(swaKCache) + XT_STR(compressKCache) +
                              XT_STR(scores) + XT_STR(output);
        throw std::runtime_error(err_str + " unsupported!");
    }
    swaBlockTables.AtLeast2D();
    compressBlockTables.AtLeast2D();
    // ratio==0 layers pass an empty compressBt (no compress cache): stride is
    // empty, so fall back to 0 — the kernel skips the compress walk (kvSize==0).
    uint32_t swaStride =
        swaBlockTables.stride.empty() ? 0 : static_cast<uint32_t>(swaBlockTables.stride[0]);
    uint32_t compStride = (dense || compressBlockTables.stride.empty())
                              ? 0
                              : static_cast<uint32_t>(compressBlockTables.stride[0]);
    launchKernel(rt.aicNum, rt.stream, q.ptr, swaKCache.ptr, compressKCache.ptr, swaBlockTables.ptr,
                 compressBlockTables.ptr, swaBlockSize, dense ? 0 : compressBlockSize, swaStride,
                 compStride, sink.ptr, scores.ptr, output.ptr, batch, queryStartLoc.ptr, lens.ptr,
                 cachedLens.ptr, nHeads, headDim, scale, windowSize, kvSize, compressRatio,
                 indexTopK, topkIndices.ptr, swaKCache.stride[0], compressKCache.stride[0],
                 dense ? 1u : 0u, rt._attnZeroBuffer.ptr);
}

// Unified MLA decode kernel entry. dense=false walks the paged KV cache via blockTables (with
// optional top-k token selection); dense=true reads a per-batch contiguous KV cache (gathered by
// gather_sparse_kv_cache), where maxSeqLen == indexTopK and blockTables/topK are unused.
void XliteOpMLAV2(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache, XTensor &peCache,
                  XTensor &qk, XTensor &oAbsorb, XTensor &queryStartLoc, XTensor &lens,
                  XTensor &cachedLens, XTensor &blockTables, uint32_t nHeads, uint32_t ropeHeadDim,
                  uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, uint32_t maxSeqLen,
                  float scale, uint32_t topK, const XTensor &topkIndices, bool dense,
                  bool densePerQuery)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    uint32_t topkStride = topK == 0 ? 0 : ROUND_UP(topK, TOPK_RUN_ALIGN);
    if (!dense || (topK != 0 && topkIndices.ptr != nullptr)) {
        if (topK != 0 && maxSeqLen > SoftmaxPingPongLenCap(rt.hw.ubSize)) {
            throw std::runtime_error(std::string(__func__) +
                                     ": topK > 0 is not supported when maxSeqLen (" +
                                     std::to_string(maxSeqLen) + ") > " +
                                     std::to_string(SoftmaxPingPongLenCap(rt.hw.ubSize)));
        }
        // The GLM5 kpool path widens the row past MAX_TOPK_NUM (PKI causal tail
        // + 128-slot padding); the kernel derives the same stride from topK.
        if (topkStride > MAX_TOPK_RUN_NUM) {
            throw std::runtime_error(std::string(__func__) +
                                     ": topK-derived topkStride should be less than or equal to " +
                                     std::to_string(MAX_TOPK_RUN_NUM));
        }
        if (topK != 0 && topkIndices.ptr != nullptr &&
            (topkIndices.shape.size() != 2 || topkIndices.shape[1] != topkStride)) {
            throw std::runtime_error(std::string(__func__) + ": topkIndices must be [tokens, " +
                                     std::to_string(topkStride) + "] when topK > 0");
        }
    }
    // topK-gated: topK == 0 runs RunAivSoftmax without the pingpong carve.
    if (topK != 0 &&
        SoftmaxPingPongUbNeed(std::max(maxSeqLen, topkStride), topkStride) > rt.hw.ubSize) {
        throw std::runtime_error(std::string(__func__) + ": softmax pingpong UB budget exceeded");
    }
    // The cube tiles the query dimension as mSize = queryTaskLen * nHeads rows into an
    // XLITE_MAX_M0-row L1 A buffer / qk workspace (see XliteFitM0ToHeads), so a single
    // query token's heads must already fit one tile.
    if (nHeads > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads (" + std::to_string(nHeads) +
                                 ") > XLITE_MAX_M0 (" + std::to_string(XLITE_MAX_M0) +
                                 "): one cube M0 tile cannot hold every head of a query token");
    }
    blockTables.AtLeast2D();
    if (EachXDtype(BF16, qAbsorb, qr, kCache, peCache, oAbsorb)) {
        aclrtlaunch_mla_v2_bfloat16_t(
            rt.aicNum, rt.stream, qAbsorb.ptr, qr.ptr, kCache.ptr, peCache.ptr, topkIndices.ptr,
            qk.ptr, oAbsorb.ptr, queryStartLoc.ptr, lens.ptr, cachedLens.ptr, blockTables.ptr,
            nHeads, ropeHeadDim, kvLoraRank, blockSize, batch,
            dense ? 0u : static_cast<uint32_t>(blockTables.stride[0]), maxSeqLen, scale, topK,
            kCache.stride[0], peCache.stride[0], dense ? 1u : 0u, densePerQuery ? 1u : 0u,
            rt._attnZeroBuffer.ptr);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(qAbsorb) + XT_STR(qr) + XT_STR(kCache) +
                              XT_STR(peCache) + XT_STR(oAbsorb);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpFlashMLAV2(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache,
                       XTensor &peCache, XTensor &qk, XTensor &sv, XTensor &max, XTensor &sum,
                       XTensor &lastMax, XTensor &lastSum, XTensor &sync, XTensor &oAbsorb,
                       XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                       XTensor &blockTables, uint32_t nHeads, uint32_t ropeHeadDim,
                       uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, float scale,
                       uint32_t tileSizeOfCachedKV, uint32_t topK, const XTensor &topkIndices,
                       bool dense)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (tileSizeOfCachedKV > SoftmaxPingPongLenCap(rt.hw.ubSize)) {
        throw std::runtime_error(std::string(__func__) + ": tile size of kv " +
                                 std::to_string(tileSizeOfCachedKV) + " > " +
                                 std::to_string(SoftmaxPingPongLenCap(rt.hw.ubSize)));
    }
    uint32_t topkStride = topK == 0 ? 0 : ROUND_UP(topK, TOPK_RUN_ALIGN);
    if (topkStride > MAX_TOPK_RUN_NUM) {
        throw std::runtime_error(std::string(__func__) +
                                 ": topK-derived topkStride should be less than or equal to " +
                                 std::to_string(MAX_TOPK_RUN_NUM));
    }
    if (topK != 0 && topkIndices.ptr != nullptr &&
        (topkIndices.shape.size() != 2 || topkIndices.shape[1] != topkStride)) {
        throw std::runtime_error(std::string(__func__) + ": topkIndices must be [tokens, " +
                                 std::to_string(topkStride) + "] when topK > 0");
    }
    // RunAivSoftmaxPingPong carve mirror fail-closed.
    if (SoftmaxPingPongUbNeed(std::max(tileSizeOfCachedKV, topkStride), topkStride) >
        rt.hw.ubSize) {
        throw std::runtime_error(std::string(__func__) + ": softmax pingpong UB budget exceeded");
    }
    // See XliteOpMLAV2: one query token's heads must fit a single XLITE_MAX_M0-row tile.
    if (nHeads > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads (" + std::to_string(nHeads) +
                                 ") > XLITE_MAX_M0 (" + std::to_string(XLITE_MAX_M0) +
                                 "): one cube M0 tile cannot hold every head of a query token");
    }
    blockTables.AtLeast2D();
    if (EachXDtype(BF16, qAbsorb, qr, kCache, peCache, oAbsorb)) {
        aclrtlaunch_flash_mla_v2_bfloat16_t(
            rt.aicNum, rt.stream, qAbsorb.ptr, qr.ptr, kCache.ptr, peCache.ptr, topkIndices.ptr,
            qk.ptr, sv.ptr, max.ptr, sum.ptr, lastMax.ptr, lastSum.ptr, sync.ptr, oAbsorb.ptr,
            queryStartLoc.ptr, lens.ptr, cachedLens.ptr, blockTables.ptr, nHeads, ropeHeadDim,
            kvLoraRank, blockSize, batch, dense ? 0u : static_cast<uint32_t>(blockTables.stride[0]),
            scale, tileSizeOfCachedKV, topK, kCache.stride[0], peCache.stride[0], dense ? 1u : 0u,
            rt._attnZeroBuffer.ptr);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(qAbsorb) + XT_STR(qr) + XT_STR(kCache) +
                              XT_STR(peCache) + XT_STR(oAbsorb);
        throw std::runtime_error(err_str + "not supported!");
    }
}

// Flash (online-softmax) variant of CXA: tiles the compress-token dimension into
// tileSizeOfCachedKV chunks merged with online softmax, for long prefill/topK rows exceeding
// the PingPong UB budget. Sparse (paged) path only; dense decode uses the non-flash cxa kernel.
void XliteOpFlashCXA(XRuntime &rt, XTensor &q, XTensor &swaKCache, XTensor &compressKCache,
                     XTensor &swaBlockTables, XTensor &compressBlockTables, uint32_t swaBlockSize,
                     uint32_t compressBlockSize, XTensor &attnSink, XTensor &qk, XTensor &sv,
                     XTensor &max, XTensor &sum, XTensor &lastMax, XTensor &lastSum, XTensor &sync,
                     XTensor &output, uint32_t batch, XTensor &queryStartLoc, XTensor &lens,
                     XTensor &cachedLens, uint32_t nHeads, uint32_t headDim, float scale,
                     uint32_t windowSize, uint32_t compressRatio, uint32_t indexTopK,
                     const XTensor &topkIndices, uint32_t tileSizeOfCachedKV)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // See XliteOpMLAV2: cxa.h tiles the query dimension as mSize = queryTaskLen * nHeads
    // rows, so one query token's heads must fit a single XLITE_MAX_M0-row tile.
    if (nHeads > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads (" + std::to_string(nHeads) +
                                 ") > XLITE_MAX_M0 (" + std::to_string(XLITE_MAX_M0) +
                                 "): one cube M0 tile cannot hold every head of a query token");
    }
    // Sink numel contract (issue #52): normalize before the launch below.
    XTensor sink = NormalizeAttnSink(attnSink, nHeads, __func__);
    if (tileSizeOfCachedKV > SoftmaxPingPongLenCap(rt.hw.ubSize)) {
        throw std::runtime_error(std::string(__func__) + ": tile size of kv " +
                                 std::to_string(tileSizeOfCachedKV) + " > " +
                                 std::to_string(SoftmaxPingPongLenCap(rt.hw.ubSize)));
    }
    if (windowSize != 0) {
        // Tile 0 runs RunAivSoftmaxPingPong over the full [SWA | compress] row (outN =
        // swaSegWidth + compress tile width), so the row must stay within
        // MAX_SOFTMAX_PINGPONG_LEN and the SWA segment within MAX_SWA_SEG_WIDTH.
        uint32_t swaSegWidth = windowSize + XLITE_MAX_M0 + K_BLOCK_SIZE_2B;
        if (swaSegWidth > MAX_SWA_SEG_WIDTH) {
            throw std::runtime_error(std::string(__func__) + ": windowSize (" +
                                     std::to_string(windowSize) + ") needs swaSegWidth (" +
                                     std::to_string(swaSegWidth) + ") > MAX_SWA_SEG_WIDTH (" +
                                     std::to_string(MAX_SWA_SEG_WIDTH) + ")");
        }
        if (swaSegWidth + tileSizeOfCachedKV > SoftmaxPingPongLenCap(rt.hw.ubSize)) {
            throw std::runtime_error(std::string(__func__) + ": qk row width (swaSegWidth + tile " +
                                     std::to_string(swaSegWidth + tileSizeOfCachedKV) + ") > " +
                                     std::to_string(SoftmaxPingPongLenCap(rt.hw.ubSize)) +
                                     ": shrink tile_size_of_cached_kv");
        }
    }
    if (indexTopK > MAX_TOPK_NUM) {
        throw std::runtime_error(std::string(__func__) +
                                 ": indexTopK should be less than or "
                                 "equal to " +
                                 std::to_string(MAX_TOPK_NUM));
    }
    if (indexTopK != 0 && indexTopK % TOPK_RUN_ALIGN != 0) {
        throw std::runtime_error(std::string(__func__) + ": indexTopK must be a multiple of " +
                                 std::to_string(TOPK_RUN_ALIGN));
    }
    if (compressRatio == 0) {
        throw std::runtime_error(std::string(__func__) +
                                 ": compressRatio should be greater than 0");
    }
    swaBlockTables.AtLeast2D();
    compressBlockTables.AtLeast2D();
    if (EachXDtype(BF16, q, swaKCache, compressKCache, qk, sv, output)) {
        aclrtlaunch_flash_cxa_bfloat16_t(
            rt.aicNum, rt.stream, q.ptr, swaKCache.ptr, compressKCache.ptr, swaBlockTables.ptr,
            compressBlockTables.ptr, swaBlockSize, compressBlockSize,
            static_cast<uint32_t>(swaBlockTables.stride[0]),
            static_cast<uint32_t>(compressBlockTables.stride[0]), sink.ptr, qk.ptr, sv.ptr, max.ptr,
            sum.ptr, lastMax.ptr, lastSum.ptr, sync.ptr, output.ptr, batch, queryStartLoc.ptr,
            lens.ptr, cachedLens.ptr, nHeads, headDim, scale, windowSize, compressRatio, indexTopK,
            topkIndices.ptr, swaKCache.stride[0], compressKCache.stride[0], tileSizeOfCachedKV,
            rt._attnZeroBuffer.ptr);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(q) + XT_STR(swaKCache) + XT_STR(compressKCache) +
                              XT_STR(qk) + XT_STR(sv) + XT_STR(output);
        throw std::runtime_error(err_str + " unsupported!");
    }
}

size_t MlaC8CacheBytes(uint32_t latentDim, uint32_t ropeDim)
{
    return latentDim * sizeof(int8_t) + ropeDim * XDtypeBit(BF16) / 8 +
           (latentDim / 128) * sizeof(float);
}

static bool IsPackedMlaC8Cache(const XTensor &cache, uint32_t latentDim, uint32_t ropeDim)
{
    return latentDim != 0 && latentDim % 128 == 0 && ropeDim != 0 &&
           (ropeDim * XDtypeBit(BF16) / 8) % UB_BLOCK_SIZE == 0 && cache.dtype == INT8 &&
           cache.IsContiguous() && !cache.shape.empty() &&
           cache.shape.back() == MlaC8CacheBytes(latentDim, ropeDim);
}

void XliteOpGatherSparseKVCache(XRuntime &rt, XTensor &kCache, const XTensor &peCache,
                                XTensor &blockTables, XTensor &topkIndices, XTensor &queryStartLoc,
                                XTensor &queryLens, XTensor &cachedLens, XTensor &kDenseCache,
                                const XTensor &peDenseCache, uint32_t batch, uint32_t indexTopK,
                                uint32_t blockSize, uint32_t kvLoraRank, uint32_t ropeHeadDim,
                                uint32_t kvHeads, uint32_t compressRatio, uint32_t burstCopySize,
                                const XTensor &kScaleCache)
{
    // a zero-size channel (NoPE rope head) counts as absent; a non-empty input
    // channel with an absent output (or vice versa) is a caller bug
    auto channelPresent = [](const XTensor &t) { return t.ptr != nullptr && t.numel > 0; };
    const bool useK = channelPresent(kCache);
    const bool usePe = channelPresent(peCache);
    if (IsDummyRuntime(rt) || (!useK && !usePe)) {
        return;
    }
    if (kvHeads != 1) {
        throw std::runtime_error(std::string(__func__) +
                                 ": kvHeads should be less than or equal to 1");
    }
    const bool c8 = useK && kCache.dtype == INT8;
    if (!c8 && (useK != channelPresent(kDenseCache) || usePe != channelPresent(peDenseCache))) {
        throw std::runtime_error(std::string(__func__) +
                                 ": cache and dense cache channel emptiness must match");
    }
    blockTables.AtLeast2D();
    uint32_t blockTableStride = static_cast<uint32_t>(blockTables.stride[0]);
    uint32_t aivNum = PickMinBlockNum(
        rt.aivNum, static_cast<uint64_t>(batch) *
                       DIV_ROUND_UP(indexTopK, GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP));
    // The identity dense-row template maps a whole chunk onto one physical block (blockSize
    // must cover the chunk width), and a per-token channel row must be 32B-aligned in UB
    // (bf16 element count % 16 == 0).
    const uint32_t chunkTokens =
        c8 ? GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP : GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP;
    const uint32_t elemsPer32B = UB_BLOCK_SIZE / (XDtypeBit(BF16) / 8);
    if (indexTopK == 0 || compressRatio == 0 || blockSize % chunkTokens != 0) {
        throw std::runtime_error(std::string(__func__) +
                                 ": indexTopK/compressRatio should be > 0 "
                                 "and blockSize (" +
                                 std::to_string(blockSize) + ") a multiple of the chunk width (" +
                                 std::to_string(chunkTokens) + ")");
    }
    if (!c8 && topkIndices.ptr == nullptr) {
        // Sequential (null-topk) whole-cache expansion is C8-only; the non-C8
        // kernels always need real indices.
        throw std::runtime_error(
            std::string(__func__) +
            ": sequential (null-topk) expansion is only supported for the C8 int8 cache");
    }
    // kvLoraRank >= ropeHeadDim needs no separate check: the swaps below always
    // put the wider channel first.
    if ((useK && kvLoraRank % elemsPer32B != 0) || (usePe && ropeHeadDim % elemsPer32B != 0)) {
        throw std::runtime_error(std::string(__func__) + ": channel rank should be a multiple of " +
                                 std::to_string(elemsPer32B) + " bf16 elements (32B UB row)");
    }
    if (c8) {
        if (!IsPackedMlaC8Cache(kCache, kvLoraRank, ropeHeadDim) || peCache.numel != 0 ||
            kScaleCache.numel != 0 || compressRatio != 1 || kDenseCache.ptr == nullptr ||
            peDenseCache.ptr == nullptr || !EachXDtype(BF16, kDenseCache, peDenseCache) ||
            !kDenseCache.IsContiguous() || !peDenseCache.IsContiguous()) {
            throw std::invalid_argument("gather_sparse_kv_cache: unsupported SFA-C8 layout");
        }
    }

    if (c8) {
        aclrtlaunch_gather_sparse_kv_and_dequant_int8_t(
            PickMinBlockNum(rt.aivNum,
                            static_cast<uint64_t>(batch) *
                                DIV_ROUND_UP(indexTopK, GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP)),
            rt.stream, kCache.ptr, blockTables.ptr, topkIndices.ptr, queryStartLoc.ptr,
            queryLens.ptr, cachedLens.ptr, kDenseCache.ptr, peDenseCache.ptr, batch, indexTopK,
            blockSize, blockTableStride, kvLoraRank, ropeHeadDim, burstCopySize);
    } else if ((useK && !EachXDtype(BF16, kCache, kDenseCache)) ||
               (usePe && !EachXDtype(BF16, peCache, peDenseCache))) {
        std::string err_str = DBG_PREFIX + XT_STR(kCache) + XT_STR(peCache) + XT_STR(kDenseCache) +
                              XT_STR(peDenseCache);
        throw std::runtime_error(err_str + "not supported!");
    } else if (!useK || !usePe) {
        // the kernel op assumes the first cache is always present; the second is optional
        aclrtlaunch_gather_sparse_kv_cache_nope_bfloat16_t(
            aivNum, rt.stream, useK ? kCache.ptr : peCache.ptr, useK ? peCache.ptr : nullptr,
            blockTables.ptr, topkIndices.ptr, queryStartLoc.ptr, queryLens.ptr, cachedLens.ptr,
            useK ? kDenseCache.ptr : peDenseCache.ptr, usePe ? peDenseCache.ptr : nullptr, batch,
            indexTopK, blockSize, blockTableStride, useK ? kvLoraRank : ropeHeadDim,
            usePe ? ropeHeadDim : 0, useK ? kCache.stride[0] : peCache.stride[0], 0u, compressRatio,
            burstCopySize);
    } else if (kvLoraRank >= ropeHeadDim) {
        // the kernel op also assumes the first cache's dimension is no smaller than the second
        aclrtlaunch_gather_sparse_kv_cache_bfloat16_t(
            aivNum, rt.stream, kCache.ptr, peCache.ptr, blockTables.ptr, topkIndices.ptr,
            queryStartLoc.ptr, queryLens.ptr, cachedLens.ptr, kDenseCache.ptr, peDenseCache.ptr,
            batch, indexTopK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim,
            kCache.stride[0], peCache.stride[0], compressRatio, burstCopySize);
    } else {
        aclrtlaunch_gather_sparse_kv_cache_bfloat16_t(
            aivNum, rt.stream, peCache.ptr, kCache.ptr, blockTables.ptr, topkIndices.ptr,
            queryStartLoc.ptr, queryLens.ptr, cachedLens.ptr, peDenseCache.ptr, kDenseCache.ptr,
            batch, indexTopK, blockSize, blockTableStride, ropeHeadDim, kvLoraRank,
            peCache.stride[0], kCache.stride[0], compressRatio, burstCopySize);
    }
}

void XliteOpDsaCpGatherMLA(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache,
                           XTensor &peCache, XTensor &oAbsorb, XTensor &queryStartLoc,
                           XTensor &queryLens, XTensor &cachedLens, XTensor &blockTables,
                           XTensor &topkIndices, uint32_t nHeads, uint32_t ropeHeadDim,
                           uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, uint32_t topK,
                           float scale)
{
    const size_t shardLen = qAbsorb.shape[0];
    if (shardLen == 0) {
        return;
    }
    if (nHeads == 0 || nHeads > XLITE_MAX_M0 || rt.aicNum == 0 || topK == 0 ||
        topK > MAX_TOPK_NUM || topK % 128 != 0 || blockSize == 0 ||
        blockSize % GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP != 0 ||
        !EachXDtype(BF16, qAbsorb, qr, kCache, peCache, oAbsorb) ||
        !EachXDtype(INT32, queryStartLoc, queryLens, cachedLens, blockTables, topkIndices) ||
        qAbsorb.numel != shardLen * nHeads * kvLoraRank || oAbsorb.numel != qAbsorb.numel ||
        qr.numel != shardLen * nHeads * ropeHeadDim ||
        topkIndices.shape != std::vector<size_t>{shardLen, topK} || blockTables.shape.size() != 2 ||
        blockTables.shape[0] < batch || queryStartLoc.numel < batch || queryLens.numel < batch ||
        cachedLens.numel < batch) {
        throw std::invalid_argument(
            "DsaCpGatherMLA: incompatible query, cache or metadata geometry");
    }
    // The per-query gather zero-fills each padded head row with a single
    // repeat-bounded Duplicate (uint8_t repeatTimes): reject the wider rank up
    // front instead of the kernel's run-time assert (real shapes run 512/768).
    const uint32_t widerRank = kvLoraRank > ropeHeadDim ? kvLoraRank : ropeHeadDim;
    if (widerRank > MAX_GATHER_PER_QUERY_RANK) {
        throw std::invalid_argument(
            "DsaCpGatherMLA: the wider of kvLoraRank/ropeHeadDim should be <= " +
            std::to_string(MAX_GATHER_PER_QUERY_RANK));
    }
    // Dense MLA pipelines one query's softmax with the next query's QK on
    // each cube core. Keep two queries per core in a group to enable that
    // overlap while bounding the expanded KV workspace.
    const size_t groupCapacity = std::min<size_t>(shardLen, static_cast<size_t>(rt.aicNum) * 2);
    const uint32_t blockTableStride = static_cast<uint32_t>(blockTables.stride[0]);
    auto &groupQueryStartLoc = rt.GetTensor({groupCapacity}, INT32, DBG_LOC);
    auto &groupQueryLens = rt.GetTensor({groupCapacity}, INT32, DBG_LOC);
    auto &groupCachedLens = rt.GetTensor({groupCapacity}, INT32, DBG_LOC);
    auto &groupRequestIds = rt.GetTensor({groupCapacity}, INT32, DBG_LOC);
    auto &kDense = rt.GetTensor({groupCapacity, topK, kvLoraRank}, BF16, DBG_LOC);
    auto &peDense = rt.GetTensor({groupCapacity, topK, ropeHeadDim}, BF16, DBG_LOC);
    auto &qk = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, topK}, BF16, DBG_LOC);
    for (size_t groupBegin = 0; groupBegin < shardLen; groupBegin += groupCapacity) {
        const size_t groupEnd = std::min(groupBegin + groupCapacity, shardLen);
        const size_t groupLen = groupEnd - groupBegin;
        groupQueryStartLoc.View(groupLen);
        groupQueryLens.View(groupLen);
        groupCachedLens.View(groupLen);
        groupRequestIds.View(groupLen);
        kDense.View(groupLen);
        peDense.View(groupLen);
        if (!IsDummyRuntime(rt)) {
            aclrtlaunch_dsa_cp_gather_metadata(1, rt.stream, queryStartLoc.ptr, queryLens.ptr,
                                               cachedLens.ptr, groupQueryStartLoc.ptr,
                                               groupQueryLens.ptr, groupCachedLens.ptr,
                                               groupRequestIds.ptr, batch, groupBegin, groupEnd);
        }
        XTensor groupTopkIndices(
            {groupLen, topK}, INT32,
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(topkIndices.ptr) +
                                     groupBegin * topK * sizeof(int32_t)));
        XTensor groupQAbsorb(
            {groupLen, nHeads * kvLoraRank}, BF16,
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(qAbsorb.ptr) +
                                     groupBegin * nHeads * kvLoraRank * sizeof(uint16_t)));
        XTensor groupQPe(
            {groupLen, nHeads * ropeHeadDim}, BF16,
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(qr.ptr) +
                                     groupBegin * nHeads * ropeHeadDim * sizeof(uint16_t)));
        XTensor groupOAbsorb(
            {groupLen, nHeads * kvLoraRank}, BF16,
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(oAbsorb.ptr) +
                                     groupBegin * nHeads * kvLoraRank * sizeof(uint16_t)));
        if (!IsDummyRuntime(rt)) {
            const uint32_t aivNum = PickMinBlockNum(
                rt.aivNum, groupLen * DIV_ROUND_UP(topK, GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP));
            // The Gather implementation requires the wider channel first.
            const bool swap = kvLoraRank < ropeHeadDim;
            aclrtlaunch_gather_sparse_kv_cache_per_query_bfloat16_t(
                aivNum, rt.stream, swap ? peCache.ptr : kCache.ptr, swap ? kCache.ptr : peCache.ptr,
                blockTables.ptr, groupTopkIndices.ptr, groupCachedLens.ptr, groupRequestIds.ptr,
                swap ? peDense.ptr : kDense.ptr, swap ? kDense.ptr : peDense.ptr, groupLen, topK,
                blockSize, blockTableStride, swap ? ropeHeadDim : kvLoraRank,
                swap ? kvLoraRank : ropeHeadDim, swap ? peCache.stride[0] : kCache.stride[0],
                swap ? kCache.stride[0] : peCache.stride[0]);
        }
        XliteOpMLAV2(rt, groupQAbsorb, groupQPe, kDense, peDense, qk, groupOAbsorb,
                     groupQueryStartLoc, groupQueryLens, groupCachedLens, blockTables, nHeads,
                     ropeHeadDim, kvLoraRank, blockSize, groupLen, topK, scale, 0, XTensor(),
                     /*dense=*/true, /*densePerQuery=*/true);
    }
    rt.PutTensor(qk);
    rt.PutTensor(peDense);
    rt.PutTensor(kDense);
    rt.PutTensor(groupRequestIds);
    rt.PutTensor(groupCachedLens);
    rt.PutTensor(groupQueryLens);
    rt.PutTensor(groupQueryStartLoc);
}
// Gather + MLA decode (dense path), fused tile kernel only. Design and the
// fused-only/routing contract: XliteOpGatherMLAV2 in op.h.
void XliteOpGatherMLAV2(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &pagedKCache,
                        XTensor &pagedPeCache, XTensor &topkIndices, XTensor &blockTables,
                        XTensor &queryStartLoc, XTensor &queryLens, XTensor &cachedLens,
                        XTensor &kDense, XTensor &peDense, XTensor &qk, XTensor &oAbsorb,
                        uint32_t batch, uint32_t indexTopK, uint32_t blockSize, uint32_t kvLoraRank,
                        uint32_t ropeHeadDim, uint32_t nHeads, float scale, uint32_t compressRatio,
                        uint32_t burstCopySize)
{
    const bool useK = pagedKCache.ptr != nullptr, usePe = pagedPeCache.ptr != nullptr;
    if (IsDummyRuntime(rt)) {
        return;
    }
    const bool c8 = pagedKCache.dtype == INT8;
    if (c8) {
        if (!useK || pagedKCache.numel == 0 ||
            !IsPackedMlaC8Cache(pagedKCache, kvLoraRank, ropeHeadDim) || pagedPeCache.numel != 0 ||
            kvLoraRank > GATHER_MLA_C8_MAX_LATENT_DIM || ropeHeadDim > GATHER_MLA_C8_MAX_ROPE_DIM) {
            throw std::invalid_argument("gather_mla_v2: unsupported SFA-C8 layout");
        }
    } else if (!useK || !usePe) {
        throw std::runtime_error(std::string(__func__) +
                                 ": requires both pagedKCache and pagedPeCache (fused kernel "
                                 "binds K/PE positionally)");
    }
    // The fused path always gathers by index (no sequential-expansion mode):
    // a null would reach the device and fault instead of failing host-side.
    if (topkIndices.ptr == nullptr) {
        throw std::runtime_error(std::string(__func__) + ": topkIndices must be non-null");
    }
    if (indexTopK == 0) {
        throw std::runtime_error(std::string(__func__) + ": indexTopK must be > 0");
    }
    // indexTopK must stay within MAX_TOPK_NUM: the fused AIV softmax's UB layout derives from
    // maxSeqLen and must leave room for the gather slots (the device asserts the fit) — stricter
    // than XliteOpMLAV2, which has no indexTopK ceiling; see op.h for who routes around this.
    if (indexTopK > MAX_TOPK_NUM) {
        throw std::runtime_error(std::string(__func__) +
                                 ": indexTopK should be less than or "
                                 "equal to " +
                                 std::to_string(MAX_TOPK_NUM));
    }
    // The SV softmax fetches each qk row with 32B-block-aligned GM reads; a row whose calcLen
    // tops out at maxSeqLen (== indexTopK) tail-fetches past the row end unless the width is
    // 16-aligned. The tail is covered by the softmax's [calcLen, outN) zero-fill writeback.
    if (indexTopK % (UB_BLOCK_SIZE / sizeof(uint16_t)) != 0) {
        throw std::runtime_error(std::string(__func__) + ": indexTopK (" +
                                 std::to_string(indexTopK) + ") must be a multiple of " +
                                 std::to_string(UB_BLOCK_SIZE / sizeof(uint16_t)) +
                                 " (bf16 elements per 32B DMA block): the block-aligned "
                                 "QK read would otherwise cross the qk row end");
    }
    // Fusion geometry contract: the gather emits indexTopK uncompressed dense tokens per
    // query, and QK calcLen matches that width only when compressRatio == 1 — both kernel
    // consumers fold by the ratio otherwise, silently computing wrong geometry.
    if (compressRatio != 1) {
        throw std::runtime_error(std::string(__func__) +
                                 ": compressRatio must be 1 on the fused path (uncompressed "
                                 "dense gather), got " +
                                 std::to_string(compressRatio));
    }
    const uint32_t chunkTokens =
        c8 ? GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP : GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP;
    if (blockSize == 0 || blockSize % chunkTokens != 0) {
        throw std::runtime_error(std::string(__func__) + ": blockSize (" +
                                 std::to_string(blockSize) + ") must be a positive multiple of " +
                                 std::to_string(chunkTokens));
    }
    // The fused kernel binds K/PE positionally (no host-side channel swap), so
    // kvLoraRank >= ropeHeadDim (a device assert, compiled out under NDEBUG) is enforced
    // host-side, fail-closed. 32B-aligned UB rows, as the serial gather op enforces.
    if (kvLoraRank % (UB_BLOCK_SIZE / sizeof(uint16_t)) != 0 ||
        ropeHeadDim % (UB_BLOCK_SIZE / sizeof(uint16_t)) != 0) {
        throw std::runtime_error(std::string(__func__) + ": channel rank should be a multiple of " +
                                 std::to_string(UB_BLOCK_SIZE / sizeof(uint16_t)) +
                                 " bf16 elements (32B UB row)");
    }
    if (kvLoraRank < ropeHeadDim) {
        throw std::runtime_error(std::string(__func__) + ": kvLoraRank (" +
                                 std::to_string(kvLoraRank) + ") < ropeHeadDim (" +
                                 std::to_string(ropeHeadDim) +
                                 "): the fused kernel binds K/PE positionally and cannot "
                                 "swap channels host-side -- use the serial two-op path");
    }
    // MLA invariants (mirror XliteOpMLAV2)
    if (nHeads > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": nHeads (" + std::to_string(nHeads) +
                                 ") > XLITE_MAX_M0 (" + std::to_string(XLITE_MAX_M0) +
                                 "): one cube M0 tile cannot hold every head of a query token");
    }
    // The only enforcement of ROW_TILE*nHeads + 4 <= XLITE_MAX_M0: the softmax's expBuf parks
    // at qk rows [nHeads, nHeads+4), and a wider tile would let later rows' QK overwrite it
    // (silent wrong results). See op.h for who routes around this throw.
    if (XLITE_GATHER_MLA_ROW_TILE * nHeads + 4 > XLITE_MAX_M0) {
        throw std::runtime_error(std::string(__func__) + ": XLITE_GATHER_MLA_ROW_TILE (" +
                                 std::to_string(XLITE_GATHER_MLA_ROW_TILE) + ") * nHeads (" +
                                 std::to_string(nHeads) + ") + 4 > XLITE_MAX_M0 (" +
                                 std::to_string(XLITE_MAX_M0) +
                                 "): no softmax scratch parking room in the qk slot -- use the "
                                 "serial two-op path");
    }
    blockTables.AtLeast2D();
    if (!EachXDtype(BF16, qAbsorb, qr, oAbsorb, kDense, peDense, qk) ||
        (!c8 && !EachXDtype(BF16, pagedKCache, pagedPeCache))) {
        std::string err_str = DBG_PREFIX + XT_STR(qAbsorb) + XT_STR(qr) + XT_STR(oAbsorb) +
                              XT_STR(pagedKCache) + XT_STR(pagedPeCache) + XT_STR(kDense) +
                              XT_STR(peDense) + XT_STR(qk);
        throw std::runtime_error(err_str + " not supported!");
    }

    // Fused tile path only (no serial fallback; routing contract in op.h).
    // maxSeqLen for the cube dense view == indexTopK (dense cache tokens per query);
    // topK arg == indexTopK feeds gather's output width (gatherTopK).
    auto launch = c8 ? aclrtlaunch_gather_mla_v2_int8_t : aclrtlaunch_gather_mla_v2_bfloat16_t;
    launch(rt.aicNum, rt.stream, qAbsorb.ptr, qr.ptr, kDense.ptr, peDense.ptr, pagedKCache.ptr,
           pagedPeCache.ptr, topkIndices.ptr, qk.ptr, oAbsorb.ptr, queryStartLoc.ptr, queryLens.ptr,
           cachedLens.ptr, blockTables.ptr, nHeads, ropeHeadDim, kvLoraRank, blockSize, batch,
           static_cast<uint32_t>(blockTables.stride[0]), indexTopK, scale, indexTopK,
           static_cast<uint32_t>(pagedKCache.stride[0]),
           c8 ? 0u : static_cast<uint32_t>(pagedPeCache.stride[0]), compressRatio, burstCopySize,
           rt._attnZeroBuffer.ptr);
}

// DSA sparse-gather attention, one call (see op.h). Large prefill fuses whenever eligible;
// small prefill/decode only at/above XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD (at small batch
// the fused kernel measured behind serial, b1 0.77-0.86x — the gather/softmax overlap cannot
// pay at low row counts). Fused math is line-for-line identical to serial (bit-exact A/B +
// poison lock in tests/kernels/test_gather_mla_v2.py). No qk/kDense/peDense zero-fill on
// either route: poison-verified redundant — the softmax's outN = ROUND_UP(calcLen, 4*svk0)
// writeback zeroes RunAicSV's block-padded overread, and gather calcLen == indexTopK
// row-for-row. Workspaces allocate in the same order on both routes (kDense, peDense, then
// qk — pool block cost is request-order sensitive); the sub-ops self-gate on IsDummyRuntime,
// so the pool-sizing probes see the same allocations.
void XliteOpGatherMLA(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache,
                      XTensor &peCache, XTensor &topkIndices, XTensor &blockTables,
                      XTensor &queryStartLoc, XTensor &queryLens, XTensor &cachedLens,
                      XTensor &oAbsorb, uint32_t numQueryTokens, uint32_t batch, uint32_t indexTopK,
                      uint32_t nHeads, uint32_t ropeHeadDim, uint32_t kvLoraRank, uint32_t nKvHeads,
                      uint32_t blockSize, uint32_t maxQueryLen, float scale,
                      const XTensor &kScaleCache)
{
    const bool c8 = kCache.dtype == INT8;
    // maxQueryLen > XLITE_SMALL_PREFILL_THRESHOLD is a tautology for large prefill here:
    // ForwardAttnMLAV2 only routes a large prefill into the gather family when the fused
    // kernel is eligible AND the cost model pays, so this arm only splits small prefill/decode.
    const bool fused =
        !c8 && GatherMlaV2FusedEligible(indexTopK, nHeads, kvLoraRank, ropeHeadDim, blockSize) &&
        (maxQueryLen > XLITE_SMALL_PREFILL_THRESHOLD ||
         batch >= XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD);
    if (fused) {
        const uint32_t tileWsRows =
            XLITE_GATHER_MLA_TILE_WS_PHASES * XLITE_GATHER_MLA_ROW_TILE * rt.aicNum;
        XTensor &kDense = rt.GetTensor({tileWsRows, indexTopK, kvLoraRank}, kCache.dtype, DBG_LOC);
        XTensor &peDense =
            rt.GetTensor({tileWsRows, indexTopK, ropeHeadDim}, kCache.dtype, DBG_LOC);
        XTensor &qk =
            rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, indexTopK}, kCache.dtype, DBG_LOC);
        XliteOpGatherMLAV2(rt, qAbsorb, qr, kCache, peCache, topkIndices, blockTables,
                           queryStartLoc, queryLens, cachedLens, kDense, peDense, qk, oAbsorb,
                           batch, indexTopK, blockSize, kvLoraRank, ropeHeadDim, nHeads, scale);
        rt.PutTensor(qk);
        rt.PutTensor(peDense);
        rt.PutTensor(kDense);
    } else {
        const enum XDtype dtype = c8 ? BF16 : kCache.dtype;
        XTensor &kDense = rt.GetTensor({numQueryTokens, indexTopK, kvLoraRank}, dtype, DBG_LOC);
        XTensor &peDense = rt.GetTensor({numQueryTokens, indexTopK, ropeHeadDim}, dtype, DBG_LOC);
        XliteOpGatherSparseKVCache(rt, kCache, peCache, blockTables, topkIndices, queryStartLoc,
                                   queryLens, cachedLens, kDense, peDense, batch, indexTopK,
                                   blockSize, kvLoraRank, ropeHeadDim, nKvHeads, 1,
                                   GM_UB_BURST_SIZE, kScaleCache);
        XTensor &qk = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, indexTopK}, dtype, DBG_LOC);
        XliteOpMLAV2(rt, qAbsorb, qr, kDense, peDense, qk, oAbsorb, queryStartLoc, queryLens,
                     cachedLens, blockTables, nHeads, ropeHeadDim, kvLoraRank, blockSize, batch,
                     indexTopK, scale, 0, XTensor(), /*dense=*/true);
        rt.PutTensor(qk);
        rt.PutTensor(peDense);
        rt.PutTensor(kDense);
    }
}

// MLA attention without Top-K gather (see op.h): paged when the whole cached KV fits one tile,
// flash otherwise. Chunked prefill goes flash when the fused gather kernel is ineligible or the
// WALK_EQUIV cost walk (auto_tuner.h) stays below break-even — device time grows with length.
void XliteOpMLA(XRuntime &rt, XTensor &qAbsorb, XTensor &qr, XTensor &kCache, XTensor &peCache,
                XTensor &oAbsorb, XTensor &sync, XTensor &queryStartLoc, XTensor &queryLens,
                XTensor &cachedLens, XTensor &blockTables, uint32_t topkWidth,
                const XTensor &topkIndices, uint32_t nHeads, uint32_t ropeHeadDim,
                uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, uint32_t maxSeqLen,
                uint32_t numQueryTokens, uint32_t tileSizeOfCachedKV, float scale,
                const XTensor &kScaleCache)
{
    const bool c8 = kCache.dtype == INT8;
    const enum XDtype dtype = c8 ? BF16 : kCache.dtype;
    XTensor *k = &kCache;
    XTensor *pe = &peCache;
    XTensor noBlockTables;
    XTensor *table = &blockTables;
    if (c8) {
        k = &rt.GetTensor({batch, maxSeqLen, kvLoraRank}, BF16, DBG_LOC);
        pe = &rt.GetTensor({batch, maxSeqLen, ropeHeadDim}, BF16, DBG_LOC);
        table = &noBlockTables;
        XTensor noIndices;
        XliteOpGatherSparseKVCache(rt, kCache, peCache, blockTables, noIndices, queryStartLoc,
                                   queryLens, cachedLens, *k, *pe, batch, maxSeqLen, blockSize,
                                   kvLoraRank, ropeHeadDim, 1, 1, GM_UB_BURST_SIZE, kScaleCache);
    }
    if (maxSeqLen <= tileSizeOfCachedKV) {
        XTensor &qk = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, maxSeqLen}, dtype, DBG_LOC);
        XliteOpMLAV2(rt, qAbsorb, qr, *k, *pe, qk, oAbsorb, queryStartLoc, queryLens, cachedLens,
                     *table, nHeads, ropeHeadDim, kvLoraRank, blockSize, batch, maxSeqLen, scale,
                     topkWidth, topkIndices, c8, !c8);
        rt.PutTensor(qk);
    } else {
        XTensor &qk =
            rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, tileSizeOfCachedKV}, dtype, DBG_LOC);
        XTensor &sv = rt.GetTensor({rt.aicNum * XLITE_MAX_M0 * 2, kvLoraRank}, dtype, DBG_LOC);
        XTensor &max = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
        XTensor &sum = rt.GetTensor({rt.aivNum * XLITE_MAX_M0 * 2}, FP32, DBG_LOC);
        XTensor &lastMax = rt.GetTensor({numQueryTokens, nHeads}, FP32, DBG_LOC);
        XTensor &lastSum = rt.GetTensor({numQueryTokens, nHeads}, FP32, DBG_LOC);
        XliteOpFlashMLAV2(rt, qAbsorb, qr, *k, *pe, qk, sv, max, sum, lastMax, lastSum, sync,
                          oAbsorb, queryStartLoc, queryLens, cachedLens, *table, nHeads,
                          ropeHeadDim, kvLoraRank, blockSize, batch, scale, tileSizeOfCachedKV,
                          topkWidth, topkIndices, c8);
        rt.PutTensor(lastSum);
        rt.PutTensor(lastMax);
        rt.PutTensor(sum);
        rt.PutTensor(max);
        rt.PutTensor(sv);
        rt.PutTensor(qk);
    }
    if (c8) {
        rt.PutTensor(*pe);
        rt.PutTensor(*k);
    }
}

void XliteOpRopeComplex(XRuntime &rt, uint32_t nLocalHeads, uint32_t stepDim, uint32_t outStepDim,
                        uint32_t ropeDim, uint32_t offset, uint32_t outOffset, XTensor &inputWithR,
                        XTensor &freqs, XTensor &position, XTensor &output, bool inverse,
                        bool outInterleaved, uint64_t minPosition, bool doRotate)
{
    // TODO: support 2D [num_dims, num_tokens] `positions` (mrope); only the first row is read.
    if (position.shape.size() == 2 && position.shape[0] > 1) {
        WarnPositions2D("rope_complex");
    }
    if (IsDummyRuntime(rt)) {
        return;
    }

    KERNEL_PTR_TYPE(rope_complex_and_cache) * launchKernel;
    if (inputWithR.dtype == FP16) {
        launchKernel = aclrtlaunch_rope_complex_and_cache_float16_t;
    } else if (inputWithR.dtype == BF16) {
        launchKernel = aclrtlaunch_rope_complex_and_cache_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(inputWithR);
        throw std::runtime_error(err_str + " TODO");
    }
    // rotate_activation: doRotate scales the rope region in place; the caller scales the nope
    // region via muls. rotateScale = 1/sqrt(stepDim) is derived internally.
    float rotateScale = doRotate ? (1.0f / sqrtf(static_cast<float>(stepDim))) : 1.0f;
    uint32_t vdim = 0;
    launchKernel(PickMinBlockNum(rt.aivNum, inputWithR.shape[0]), rt.stream, inputWithR.shape[0],
                 nLocalHeads, stepDim, ropeDim, offset, vdim, inputWithR.ptr, output.ptr,
                 outStepDim, outOffset, freqs.ptr, position.ptr, 0, nullptr, nullptr, 0u,
                 inverse ? 1u : 0u, outInterleaved ? 1u : 0u, minPosition, doRotate ? 1u : 0u,
                 rotateScale);
}

void XliteOpRopeComplexAndCache(XRuntime &rt, uint32_t nLocalHeads, uint32_t stepDim,
                                uint32_t ropeDim, uint32_t offset, uint32_t vdim,
                                XTensor &inputWithR, XTensor &freqs, XTensor &position,
                                uint32_t blockSize, XTensor &vCache, XTensor &slotMapping,
                                bool outInterleaved, bool doRotate)
{
    // TODO: support 2D [num_dims, num_tokens] `positions` (mrope); only the first row is read.
    if (position.shape.size() == 2 && position.shape[0] > 1) {
        WarnPositions2D("rope_complex_and_cache");
    }
    if (IsDummyRuntime(rt)) {
        return;
    }

    KERNEL_PTR_TYPE(rope_complex_and_cache) * launchKernel;
    if (inputWithR.dtype == FP16) {
        launchKernel = aclrtlaunch_rope_complex_and_cache_float16_t;
    } else if (inputWithR.dtype == BF16) {
        launchKernel = aclrtlaunch_rope_complex_and_cache_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(inputWithR);
        throw std::runtime_error(err_str + " TODO");
    }
    // rotate scale = 1/sqrt(vdim), derived internally (not passed from Python).
    float rotateScale = doRotate ? (1.0f / sqrtf(static_cast<float>(vdim))) : 1.0f;
    launchKernel(PickMinBlockNum(rt.aivNum, inputWithR.shape[0]), rt.stream, inputWithR.shape[0],
                 nLocalHeads, stepDim, ropeDim, offset, vdim, inputWithR.ptr, nullptr, 0, 0,
                 freqs.ptr, position.ptr, blockSize, vCache.ptr, slotMapping.ptr, vCache.stride[0],
                 0u, outInterleaved ? 1u : 0u, 0, doRotate ? 1u : 0u, rotateScale);
}

void XliteOpMlaPrepare(XRuntime &rt, XTensor &attnQkvc, const XTensor &qNorm,
                       const XTensor &qNormBias, XTensor &attnNormQc, const XTensor &kvNorm,
                       const XTensor &kvNormBias, const XTensor &freqs, const XTensor &position,
                       uint32_t qLoraRank, uint32_t kvLoraRank, uint32_t ropeHeadDim,
                       uint32_t blockSize, XTensor &kCache, XTensor &peCache,
                       const XTensor &slotMapping, float normEps, const XTensor &attnNormKvc,
                       const XTensor &kScaleCache)
{
    // TODO: support 2D [num_dims, num_tokens] `positions` (mrope); only the first row is read.
    if (position.shape.size() == 2 && position.shape[0] > 1) {
        WarnPositions2D("mla_prepare");
    }
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (kCache.dtype == INT8) {
        if (attnQkvc.dtype != BF16 || slotMapping.dtype != INT32 ||
            !IsPackedMlaC8Cache(kCache, kvLoraRank, ropeHeadDim) || peCache.numel != 0 ||
            kScaleCache.numel != 0) {
            throw std::invalid_argument("mla_prepare: unsupported SFA-C8 configuration");
        }
        if (attnQkvc.shape[0] == 0) {
            return;
        }
        // UB capacity envelope (issue #46): the kernel sizes its ping-pong layout from
        // (latentDim, ropeDim) and only asserts the fit in debug builds, so the supported
        // shape is pinned in kernel_param.h and rejected here before the launch.
        if (kvLoraRank > MlaPrepareC8MaxLatent(rt.hw.ubSize) || ropeHeadDim > MLA_C8_MAX_ROPE_DIM) {
            throw std::runtime_error(
                "mla_prepare_c8: latentDim (" + std::to_string(kvLoraRank) + ") / ropeDim (" +
                std::to_string(ropeHeadDim) + ") exceeds the supported envelope (latentDim <= " +
                std::to_string(MlaPrepareC8MaxLatent(rt.hw.ubSize)) +
                ", ropeDim <= " + std::to_string(MLA_C8_MAX_ROPE_DIM) + "); see issue #46");
        }
        aclrtlaunch_mla_prepare_c8_bfloat16_t(
            rt.aivNum, rt.stream, attnQkvc.ptr, qNorm.ptr, qNormBias.ptr, attnNormQc.ptr,
            kvNorm.ptr, kvNormBias.ptr, attnNormKvc.numel == 0 ? nullptr : attnNormKvc.ptr,
            freqs.ptr, position.ptr, kCache.ptr, slotMapping.ptr, attnQkvc.shape[0], qLoraRank,
            kvLoraRank, ropeHeadDim, normEps, rt.tpSize());
    } else {
        KERNEL_PTR_TYPE(mla_prepare) * launchKernel;
        if (attnQkvc.dtype == FP16) {
            launchKernel = aclrtlaunch_mla_prepare_float16_t;
        } else if (attnQkvc.dtype == BF16) {
            launchKernel = aclrtlaunch_mla_prepare_bfloat16_t;
        } else {
            std::string err_str = DBG_PREFIX + XT_STR(attnQkvc);
            throw std::runtime_error(err_str + "not supported!");
        }
        launchKernel(rt.aivNum, rt.stream, attnQkvc.ptr, qNorm.ptr, qNormBias.ptr, attnNormQc.ptr,
                     kvNorm.ptr, kvNormBias.ptr, attnNormKvc.ptr, freqs.ptr, position.ptr,
                     kCache.ptr, peCache.ptr, slotMapping.ptr, kCache.stride[0], peCache.stride[0],
                     attnQkvc.shape[0], qLoraRank, kvLoraRank, ropeHeadDim, blockSize, normEps,
                     rt.tpSize());
    }
}

void XliteOpMlaCacheC8(XRuntime &rt, XTensor &latent, XTensor &pe, const XTensor &slotMapping,
                       XTensor &cache)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (latent.shape.size() != 2 || pe.shape.size() != 2 || pe.shape[0] != latent.shape[0] ||
        slotMapping.numel != latent.shape[0]) {
        throw std::invalid_argument(
            "mla_cache_c8: expected latent[T,D], pe[T,R] and T slot entries");
    }
    if (latent.shape[0] == 0) {
        return;
    }
    const uint32_t latentDim = latent.shape[1];
    const uint32_t ropeDim = pe.shape[1];
    if (!EachXDtype(BF16, latent, pe) || slotMapping.dtype != INT32 ||
        !IsPackedMlaC8Cache(cache, latentDim, ropeDim)) {
        throw std::invalid_argument("mla_cache_c8: expected a packed INT8 cache");
    }
    // UB capacity envelope (issue #46): the kernel sizes its ping-pong layout from
    // (latentDim, ropeDim) and only asserts the fit in debug builds, so the supported
    // shape is pinned in kernel_param.h and rejected here before the launch.
    if (latentDim > MlaCacheC8MaxLatent(rt.hw.ubSize) || ropeDim > MLA_C8_MAX_ROPE_DIM) {
        throw std::runtime_error(
            "mla_cache_c8: latentDim (" + std::to_string(latentDim) + ") / ropeDim (" +
            std::to_string(ropeDim) + ") exceeds the supported envelope (latentDim <= " +
            std::to_string(MlaCacheC8MaxLatent(rt.hw.ubSize)) +
            ", ropeDim <= " + std::to_string(MLA_C8_MAX_ROPE_DIM) + "); see issue #46");
    }
    aclrtlaunch_mla_cache_c8_bfloat16_t(PickMinBlockNum(rt.aivNum, latent.shape[0]), rt.stream,
                                        latent.ptr, pe.ptr, slotMapping.ptr, cache.ptr,
                                        latent.shape[0], latentDim, ropeDim);
}

void XliteOpQkRmsNorm(XRuntime &rt, XTensor &in, const XTensor &qNorm, const XTensor &qNormBias,
                      const XTensor &kNorm, const XTensor &kNormBias, XTensor &out, float normEps,
                      uint32_t qNormDim, uint32_t qCntPerToken, uint32_t kNormDim,
                      uint32_t kCntPerToken, uint32_t kStartOffset, bool useNorm,
                      const XTensor &qVariance, const XTensor &kVariance)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(qk_rms_norm) * launchKernel;
    if (in.dtype == FP16 && (out.dtype == FP16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_qk_rms_norm_float16_t;
    } else if (in.dtype == BF16 && (out.dtype == BF16 || out.dtype == FP32)) {
        launchKernel = aclrtlaunch_qk_rms_norm_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(out) + XT_STR(qNorm) + XT_STR(kNorm);
        throw std::runtime_error(err_str + "not supported!");
    }
    void *qOutPtr = useNorm ? out.ptr : qVariance.ptr;
    void *kOutPtr = useNorm ? out.ptr : kVariance.ptr;
    void *qVarArg = useNorm ? qVariance.ptr : nullptr;
    void *kVarArg = useNorm ? kVariance.ptr : nullptr;
    uint32_t outStep = useNorm ? out.shape[1] : 1;
    launchKernel(rt.aivNum, rt.stream, in.ptr, qNorm.ptr, qNormBias.ptr, qOutPtr, kNorm.ptr,
                 kNormBias.ptr, kOutPtr, in.shape[0], qNormDim, qCntPerToken, kNormDim,
                 kCntPerToken, in.shape[1], outStep, normEps, kStartOffset, useNorm, qVarArg,
                 kVarArg, rt.tpSize());
}

static void RunIndexerPrepareC8(XRuntime &rt, const XTensor &kw, const XTensor &kNorm,
                                const XTensor &kNormBias, const XTensor &freqs,
                                const XTensor &position, const XTensor &slotMapping,
                                XTensor &kCache, const XTensor &kScaleCache, const XTensor &q,
                                const XTensor &q8, const XTensor &qScale,
                                const XTensor &scaledWeights, uint32_t heads, uint32_t blockSize,
                                bool isLong, float normEps)
{
    if (kw.shape[0] == 0) {
        return;
    }
    // Query tasks are chunked: each token's heads span DIV_ROUND_UP(heads, tile) tasks.
    uint32_t qChunks = DIV_ROUND_UP(heads, INDEXER_C8_TILE_ROWS);
    size_t tasks =
        DIV_ROUND_UP(kw.shape[0], INDEXER_C8_TILE_ROWS) + (isLong ? kw.shape[0] * qChunks : 0);
    uint32_t cores = PickMinBlockNum(rt.aicNum, tasks);
    XTensor &workspace = rt.GetTensor({4, cores, INDEXER_C8_TILE_ROWS, 128}, BF16, DBG_LOC);
    if (!IsDummyRuntime(rt)) {
        rt.InitIndexerHadamard();
        XTensor &hadamard = rt._indexerHadamard;
        aclrtlaunch_indexer_prepare_c8_bfloat16_t(
            cores, rt.stream, kw.ptr, kNorm.ptr, kNormBias.ptr, freqs.ptr, position.ptr,
            slotMapping.ptr, kCache.ptr, kScaleCache.ptr, isLong ? q.ptr : nullptr,
            isLong ? q8.ptr : nullptr, isLong ? qScale.ptr : nullptr,
            isLong ? scaledWeights.ptr : nullptr, hadamard.ptr, workspace.ptr, kCache.stride[0],
            kScaleCache.stride[0], blockSize, kw.shape[0], kw.shape[1], heads, freqs.shape[0],
            kScaleCache.numel, freqs.dtype != BF16, isLong, normEps);
    }
    rt.PutTensor(workspace);
}

void XliteOpIndexerPrepare(XRuntime &rt, XTensor &kw, const XTensor &kNorm,
                           const XTensor &kNormBias, const XTensor &freqs, const XTensor &position,
                           uint32_t indexHeadDim, uint32_t indexNHeads, uint32_t ropeHeadDim,
                           uint32_t blockSize, XTensor &indexKCache, const XTensor &slotMapping,
                           float normEps, const XTensor &q, float scale, uint32_t topK, bool isLong,
                           uint32_t tpSize, const XTensor &kScaleCache, const XTensor &q8,
                           const XTensor &qScale, const XTensor &scaledWeights)
{
    // TODO: support 2D [num_dims, num_tokens] `positions` (mrope); only the first row is read.
    if (position.shape.size() == 2 && position.shape[0] > 1) {
        WarnPositions2D("indexer_prepare");
    }
    if (IsDummyRuntime(rt)) {
        if (indexKCache.dtype == INT8) {
            RunIndexerPrepareC8(rt, kw, kNorm, kNormBias, freqs, position, slotMapping, indexKCache,
                                kScaleCache, q, q8, qScale, scaledWeights, indexNHeads, blockSize,
                                isLong, normEps);
        }
        return;
    }
    if (tpSize != 1) {
        throw std::runtime_error(std::string(__func__) + ": tpSize should be 1, got " +
                                 std::to_string(tpSize));
    }
    if (indexKCache.dtype == INT8) {
        if (kw.shape[0] == 0) {
            return;
        }
        if (kScaleCache.ptr == nullptr ||
            (isLong && (q.ptr == nullptr || q8.ptr == nullptr || qScale.ptr == nullptr ||
                        scaledWeights.ptr == nullptr))) {
            throw std::invalid_argument("indexer_prepare: missing LI-C8 buffers");
        }
        // The query path tiles heads in INDEXER_C8_TILE_ROWS chunks; the Top-K consumer
        // additionally requires heads to be a multiple of 16 and at most XLITE_MAX_M0.
        if (indexHeadDim != 128 || ropeHeadDim != 64 || indexNHeads == 0 || indexNHeads % 16 != 0 ||
            indexNHeads > XLITE_MAX_M0 || kw.dtype != BF16 || !EachXDtype(FP32, kNorm, kNormBias) ||
            (isLong && q.dtype != BF16)) {
            throw std::invalid_argument("indexer_prepare: unsupported LI-C8 inputs");
        }
        RunIndexerPrepareC8(rt, kw, kNorm, kNormBias, freqs, position, slotMapping, indexKCache,
                            kScaleCache, q, q8, qScale, scaledWeights, indexNHeads, blockSize,
                            isLong, normEps);
        return;
    }

    // The float path stages whole kw rows through 32B-aligned DMA windows addressed by
    // indexHeadDim + indexNHeads: a width that is not a 32B multiple misaligns the row
    // addresses and reads past the row end (device 507035). C8 needs no check (DataCopyPad).
    if ((indexHeadDim + indexNHeads) % 16 != 0) {  // 32B / 2B dtype = 16 elements
        throw std::runtime_error(std::string(__func__) +
                                 ": kw row width (indexHeadDim + indexNHeads) must be a "
                                 "multiple of 16 (32B) for fp16/bf16 rows, got " +
                                 std::to_string(indexHeadDim + indexNHeads));
    }

    KERNEL_PTR_TYPE(indexer_prepare) * launchKernel;
    if (kw.dtype == FP16 &&
        (EachXDtype(FP16, kNorm, kNormBias) || EachXDtype(FP32, kNorm, kNormBias))) {
        launchKernel = aclrtlaunch_indexer_prepare_float16_t;
    } else if (kw.dtype == BF16 &&
               (EachXDtype(BF16, kNorm, kNormBias) || EachXDtype(FP32, kNorm, kNormBias))) {
        launchKernel = aclrtlaunch_indexer_prepare_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(kw) + XT_STR(kNorm) + XT_STR(kNormBias);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(rt.aivNum, rt.stream, kw.ptr, kNorm.ptr, kNormBias.ptr, freqs.ptr, position.ptr,
                 kw.shape[0], indexHeadDim, indexNHeads, ropeHeadDim, blockSize, normEps,
                 kNorm.dtype == FP32, indexKCache.ptr, slotMapping.ptr, indexKCache.stride[0],
                 q.ptr, scale, topK, isLong);
}

void XliteOpIndexerKCacheC8(XRuntime &rt, const XTensor &k, const XTensor &kNorm,
                            const XTensor &kNormBias, const XTensor &freqs, const XTensor &position,
                            const XTensor &slotMapping, XTensor &kCache, const XTensor &scaleCache,
                            float normEps)
{
    // TODO: support 2D [num_dims, num_tokens] `positions` (mrope); only the first row is read.
    if (position.shape.size() == 2 && position.shape[0] > 1) {
        WarnPositions2D("indexer_k_cache_c8");
    }
    if (kCache.shape.size() < 2 || kCache.shape[1] == 0) {
        throw std::invalid_argument(
            "indexer_k_cache_c8: kCache must be [blocks, blockSize, 1, headDim]");
    }
    if (IsDummyRuntime(rt)) {
        RunIndexerPrepareC8(rt, k, kNorm, kNormBias, freqs, position, slotMapping, kCache,
                            scaleCache, XTensor(), XTensor(), XTensor(), XTensor(), 0,
                            kCache.shape[1], false, normEps);
        return;
    }
    if (k.dtype != BF16 || !EachXDtype(FP32, kNorm, kNormBias) || kCache.dtype != INT8 ||
        scaleCache.dtype != FP16 ||
        (freqs.dtype != BF16 && freqs.dtype != FP32 && freqs.dtype != CPLXF)) {
        throw std::invalid_argument("indexer_k_cache_c8: unsupported inputs");
    }
    if (k.shape[0] == 0) {
        return;
    }
    RunIndexerPrepareC8(rt, k, kNorm, kNormBias, freqs, position, slotMapping, kCache, scaleCache,
                        XTensor(), XTensor(), XTensor(), XTensor(), 0, kCache.shape[1], false,
                        normEps);
}

void XliteOpQuantCacheC8(XRuntime &rt, const XTensor &x, const XTensor &slotMapping,
                         XTensor &kCache, XTensor &kScaleCache, uint32_t blockSize)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    const std::string fnName = "XliteOpQuantCacheC8: ";
    auto quantCheck = [&](bool ok, const std::string &what) {
        if (!ok) {
            throw std::runtime_error(fnName + "check tensor failed! " + what + ", " + XT_STR(x) +
                                     XT_STR(slotMapping) + XT_STR(kCache) + XT_STR(kScaleCache));
        }
    };
    quantCheck(x.dtype == BF16 && x.shape.size() == 2, "x must be bf16 [rows, dim]");
    uint32_t dim = x.shape[1];
    quantCheck(dim != 0 && dim % 64 == 0 && dim <= QUANT_CACHE_C8_MAX_DIM,
               "dim must be a nonzero multiple of 64, at most QUANT_CACHE_C8_MAX_DIM");
    quantCheck(slotMapping.dtype == INT32 && slotMapping.numel == x.shape[0],
               "slotMapping must be int32 [rows]");
    quantCheck(kScaleCache.dtype == FP16, "kScaleCache must be fp16 [capacity]");
    quantCheck(kCache.dtype == INT8 && kCache.numel == kScaleCache.numel * dim,
               "kCache must be int8 [capacity, dim]");
    quantCheck(blockSize != 0 && kScaleCache.numel % blockSize == 0,
               "blockSize must divide the cache capacity");
    // Paged pool (rank > 2): block pitch from stride[0]. Flat pool: one
    // synthetic block per blockSize rows (stride defaults to blockSize*dim).
    uint32_t kCacheStride = blockSize * dim;
    if (kCache.shape.size() > 2) {
        quantCheck(kCache.stride[1] == dim, "kCache rows must be contiguous inside a block");
        kCacheStride = static_cast<uint32_t>(kCache.stride[0]);
    } else if (kCache.shape.size() == 2) {
        quantCheck(kCache.stride[0] == dim, "2-D kCache must be row-contiguous");
    } else if (kCache.shape.size() == 1) {
        quantCheck(kCache.stride[0] == 1, "1-D kCache must be contiguous");
    }
    uint32_t kScaleCacheStride = blockSize;
    if (kScaleCache.shape.size() > 1) {
        quantCheck(kScaleCache.stride[1] == 1, "kScaleCache must be contiguous inside a block");
        kScaleCacheStride = static_cast<uint32_t>(kScaleCache.stride[0]);
    } else if (kScaleCache.shape.size() == 1) {
        quantCheck(kScaleCache.stride[0] == 1, "1-D kScaleCache must be contiguous");
    }
    if (x.shape[0] == 0) {
        return;
    }
    aclrtlaunch_quant_cache_c8_bfloat16_t(PickMinBlockNum(rt.aivNum, x.shape[0]), rt.stream, x.ptr,
                                          slotMapping.ptr, kCache.ptr, kScaleCache.ptr, x.shape[0],
                                          dim, static_cast<uint32_t>(kScaleCache.numel), blockSize,
                                          kCacheStride, kScaleCacheStride);
}

void XliteOpQuantQC8(XRuntime &rt, const XTensor &q, const XTensor &headWeight, XTensor &q8,
                     XTensor &scaledWeights, float rotateScale)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    const std::string fnName = "XliteOpQuantQC8: ";
    auto quantCheck = [&](bool ok, const std::string &what) {
        if (!ok) {
            throw std::runtime_error(fnName + "check tensor failed! " + what + ", " + XT_STR(q) +
                                     XT_STR(headWeight) + XT_STR(q8) + XT_STR(scaledWeights));
        }
    };
    quantCheck(q.dtype == BF16 && q.shape.size() == 2, "q must be bf16 [rows, dim]");
    uint32_t dim = q.shape[1];
    quantCheck(dim != 0 && dim % 64 == 0 && dim <= QUANT_Q_C8_MAX_DIM,
               "dim must be a nonzero multiple of 64, at most QUANT_Q_C8_MAX_DIM");
    quantCheck(headWeight.dtype == BF16 && headWeight.numel == q.shape[0],
               "headWeight must be bf16 [rows]");
    quantCheck(q8.dtype == INT8 && q8.numel == q.shape[0] * dim, "q8 must be int8 [rows, dim]");
    quantCheck(scaledWeights.dtype == FP16 && scaledWeights.numel == q.shape[0],
               "scaledWeights must be fp16 [rows]");
    if (q.shape[0] == 0) {
        return;
    }
    aclrtlaunch_quant_q_c8_bfloat16_t(PickMinBlockNum(rt.aivNum, q.shape[0]), rt.stream, q.ptr,
                                      headWeight.ptr, q8.ptr, scaledWeights.ptr, q.shape[0], dim,
                                      rotateScale);
}

void XliteOpCompressorSlot(XRuntime &rt, const XTensor &kvBlockTable, const XTensor &cachedLens,
                           const XTensor &qLens, XTensor &outSlots, uint32_t batch, uint32_t ratio,
                           uint32_t storageBs)
{
    CHECK_ACL(aclrtlaunch_compressor_slot_int32(
        rt.aivNum, rt.stream, kvBlockTable.ptr, static_cast<uint32_t>(kvBlockTable.stride[0]),
        cachedLens.ptr, qLens.ptr, outSlots.ptr, batch, ratio, storageBs));
}

void XliteOpCompressor(XRuntime &rt, XTensor &kv, const XTensor &score, const XTensor &ape,
                       const XTensor &norm, const XTensor &freqs, XTensor &weightedSum,
                       const XTensor &queryStartLoc, const XTensor &queryLens,
                       const XTensor &cachedLens, uint32_t batch, uint32_t nTotalBlocks,
                       uint32_t ratio, uint32_t overlap, uint32_t headDim, uint32_t ropeHeadDim,
                       float normEps, XTensor &compressKv, const XTensor &compressPositions,
                       const XTensor &compressSlotMapping, uint32_t compressBlockSize,
                       XTensor &state, const XTensor &stateSlotMapping,
                       const XTensor &stateBlockTable, uint32_t stateBlockSize, bool doRotate)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    uint64_t stateCacheStrideDim0 =
        state.ptr != nullptr ? static_cast<uint64_t>(state.stride[0])
                             : static_cast<uint64_t>(stateBlockSize) * 2 * (1 + overlap) * headDim;
    const std::string fnName = "XliteOpCompressor: ";
    auto compCheck = [&](bool ok, const std::string &what) {
        if (!ok) {
            throw std::runtime_error(fnName + "check tensor failed! " + what + ", " + XT_STR(kv) +
                                     XT_STR(score) + XT_STR(ape) + XT_STR(norm) + XT_STR(freqs) +
                                     XT_STR(weightedSum) + XT_STR(compressKv) + XT_STR(state));
        }
    };
    compCheck(kv.dtype == FP32, "kv must be fp32");
    compCheck(score.dtype == FP32, "score must be fp32");
    compCheck(kv.numel == score.numel && kv.shape == score.shape, "kv/score shape mismatch");
    compCheck(ape.ptr == nullptr || ape.dtype == FP32, "ape must be fp32");
    compCheck(freqs.ptr == nullptr || freqs.dtype == CPLXF, "freqs must be complex64");
    // weightedSum dtype contract (issue #42): with compressKv present the instantiation
    // follows compressKv.dtype and writes head_dim*sizeof(Dtype) per row, so weightedSum
    // must match it; C8 (compressKv null) keeps bf16/fp16 (instantiation follows weightedSum).
    compCheck(
        weightedSum.numel == nTotalBlocks * headDim &&
            (compressKv.ptr == nullptr ? (weightedSum.dtype == BF16 || weightedSum.dtype == FP16)
                                       : weightedSum.dtype == compressKv.dtype),
        "weightedSum must be [nTotalBlocks, headDim] with dtype matching compressKv "
        "(bf16/fp16 when compressKv is absent, issue #42)");
    compCheck(compressPositions.dtype == INT64 && compressPositions.numel == nTotalBlocks,
              "compressPositions must be int64 [nTotalBlocks]");
    compCheck(compressSlotMapping.dtype == INT32 && compressSlotMapping.numel == nTotalBlocks,
              "compressSlotMapping must be int32 [nTotalBlocks]");
    // queryStartLoc may be [batch] (v0/v1 per-batch starts) or [batch+1] (v2
    // cu_seqlens). The compressor kernel only reads the first `batch` entries, so
    // either layout is valid.
    compCheck(queryStartLoc.dtype == INT32 && queryStartLoc.numel >= batch,
              "queryStartLoc must be int32 [batch] or [batch+1]");
    compCheck(queryLens.dtype == INT32 && queryLens.numel == batch,
              "queryLens must be int32 [batch]");
    compCheck(cachedLens.ptr == nullptr || (cachedLens.dtype == INT32 && cachedLens.numel == batch),
              "cachedLens must be int32 [batch]");
    compCheck(stateSlotMapping.ptr == nullptr || stateSlotMapping.dtype == INT32,
              "stateSlotMapping must be int32 [batchedTokens]");
    compCheck(stateBlockTable.ptr == nullptr ||
                  (stateBlockTable.dtype == INT32 && stateBlockTable.shape.size() == 2 &&
                   stateBlockTable.shape[0] == batch),
              "stateBlockTable must be int32 [batch, maxStateBlocks]");
    compCheck(state.ptr == nullptr ||
                  stateCacheStrideDim0 >=
                      static_cast<uint64_t>(stateBlockSize) * 2 * (1 + overlap) * headDim,
              "stateCacheStrideDim0 must cover stateBlockSize * 2*coff*headDim elements");
    compCheck(state.ptr == nullptr || state.dtype == FP32,
              "state must be fp32 [blocks, stateBlockSize, 1, 2*coff*headDim]");
    compCheck(compressKv.ptr == nullptr ||
                  (compressKv.shape.size() == 4 && compressKv.shape[3] == headDim),
              "compressKv must be [blocks, compressBlockSize, 1, headDim]");
    compCheck(ratio == 2 || ratio == 4 || ratio == 128, "ratio must be 2, 4 or 128");

    // C8 mode: compressKv is null (a Python None leaves the default-constructed XTensor with
    // ptr == nullptr), so the kernel ropes weightedSum in place and the caller feeds it to
    // XliteOpQuantCacheC8; the instantiation follows weightedSum instead of compressKv.
    KERNEL_PTR_TYPE(compressor) * launchKernel;
    if (compressKv.ptr == nullptr) {
        if (weightedSum.dtype == BF16) {
            launchKernel = aclrtlaunch_compressor_bfloat16_t;
        } else if (weightedSum.dtype == FP16) {
            launchKernel = aclrtlaunch_compressor_float16_t;
        } else {
            std::string err_str = DBG_PREFIX + XT_STR(weightedSum) + XT_STR(compressKv);
            throw std::runtime_error(err_str + "not supported!");
        }
    } else if (compressKv.dtype == FP16) {
        launchKernel = aclrtlaunch_compressor_float16_t;
    } else if (compressKv.dtype == BF16) {
        launchKernel = aclrtlaunch_compressor_bfloat16_t;
    } else if (compressKv.dtype == FP32) {
        // fp32 compressKv + fp32 weightedSum (enforced by the dtype-contract compCheck
        // above): the write side converts and writes back head_dim*sizeof(float) per row.
        launchKernel = aclrtlaunch_compressor_float;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(kv) + XT_STR(score) + XT_STR(weightedSum) + XT_STR(compressKv);
        throw std::runtime_error(err_str + "not supported!");
    }
    float rotateScale = doRotate ? (1.0f / sqrtf(static_cast<float>(headDim))) : 1.0f;
    launchKernel(
        rt.aivNum, rt.stream, kv.ptr, score.ptr, ape.ptr, norm.ptr, freqs.ptr, weightedSum.ptr,
        queryStartLoc.ptr, queryLens.ptr, cachedLens.ptr, batch, nTotalBlocks, ratio, overlap,
        headDim, ropeHeadDim, normEps, compressKv.ptr, compressPositions.ptr,
        compressSlotMapping.ptr, compressBlockSize,
        compressKv.ptr == nullptr ? 0u : static_cast<uint32_t>(compressKv.stride[0]), state.ptr,
        stateSlotMapping.ptr, stateBlockTable.ptr, stateBlockSize,
        stateBlockTable.ptr == nullptr ? 0u : static_cast<uint32_t>(stateBlockTable.stride[0]),
        stateCacheStrideDim0, doRotate ? 1u : 0u, rotateScale);
}

void XliteOpAddBias(XRuntime &rt, XTensor &input, XTensor &weight, XTensor &output)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(add_bias) * launchKernel;
    if (EachXDtype(FP32, input, weight, output)) {
        launchKernel = aclrtlaunch_add_bias_float;
    } else if (EachXDtype(FP16, input, weight, output)) {
        launchKernel = aclrtlaunch_add_bias_float16_t;
    } else if (EachXDtype(BF16, input, weight, output)) {
        launchKernel = aclrtlaunch_add_bias_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(input) + XT_STR(weight) + XT_STR(output);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(PickMinBlockNum(rt.aivNum, output.shape[0]), rt.stream, input.ptr, weight.ptr,
                 output.ptr, output.shape[0] * output.shape[1], output.shape[1]);
}

void XliteOpSoftmaxTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &outWeights,
                        XTensor &outRouting, uint32_t topK, bool normTopKProb,
                        const XTensor &expertReplicaRoutingTable)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(softmax_topk) * launchKernel;
    if (scores.dtype == FP32 && indices.dtype == INT32 && outWeights.dtype == FP32 &&
        outRouting.dtype == BIT1) {
        launchKernel = aclrtlaunch_softmax_topk_float;
    } else if (scores.dtype == BF16 && indices.dtype == INT32 && outWeights.dtype == BF16 &&
               outRouting.dtype == BIT1) {
        launchKernel = aclrtlaunch_softmax_topk_bfloat16_t;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(scores) + XT_STR(indices) + XT_STR(outWeights) + XT_STR(outRouting);
        throw std::runtime_error(err_str + "not supported!");
    }
    EplbTableArgs tableArgs =
        ResolveEplbTable(scores, outWeights, outRouting, expertReplicaRoutingTable);
    launchKernel(PickMinBlockNum(rt.aivNum, scores.shape[0]), rt.stream, scores.ptr, indices.ptr,
                 outWeights.ptr, outRouting.ptr, tableArgs.ptr, scores.shape[0], indices.shape[0],
                 tableArgs.nOut, tableArgs.numRows, topK, normTopKProb);
}

void XliteOpSigmoidTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &bias, float scale,
                        XTensor &outWeights, XTensor &outRouting, uint32_t nGroup,
                        uint32_t nTopkGroup, uint32_t topK, bool normTopKProb,
                        const XTensor &expertReplicaRoutingTable)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // Weight-gather contract: the kernel's SelectTopK gather idiom only routes
    // indicesTopK[0..7] into the weights (Muls srcBlkStride=0 block repeat), so a larger
    // topK would silently duplicate the first 8 experts' weights and poison the
    // ReduceSum(topK) normalization denominator (kernel_param.h MOE_GATE_MAX_TOPK,
    // issue #70).
    if (topK > MOE_GATE_MAX_TOPK) {
        throw std::runtime_error(
            std::string(__func__) + ": topK=" + std::to_string(topK) +
            " exceeds the weight-gather contract topK <= " + std::to_string(MOE_GATE_MAX_TOPK) +
            "; a larger topK gathers duplicated wrong weights (issue #70)");
    }
    KERNEL_PTR_TYPE(sigmoid_topk) * launchKernel;
    if (scores.dtype == FP32 && indices.dtype == INT32 && outWeights.dtype == FP32 &&
        outRouting.dtype == BIT1) {
        launchKernel = aclrtlaunch_sigmoid_topk_float;
    } else if (scores.dtype == BF16 && indices.dtype == INT32 && outWeights.dtype == BF16 &&
               outRouting.dtype == BIT1) {
        launchKernel = aclrtlaunch_sigmoid_topk_bfloat16_t;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(scores) + XT_STR(indices) + XT_STR(outWeights) + XT_STR(outRouting);
        throw std::runtime_error(err_str + "not supported!");
    }
    EplbTableArgs tableArgs =
        ResolveEplbTable(scores, outWeights, outRouting, expertReplicaRoutingTable);
    launchKernel(PickMinBlockNum(rt.aivNum, scores.shape[0]), rt.stream, scores.ptr, indices.ptr,
                 bias.ptr, scale, outWeights.ptr, outRouting.ptr, tableArgs.ptr, scores.shape[0],
                 indices.shape[0], tableArgs.nOut, tableArgs.numRows, nGroup, nTopkGroup, topK,
                 normTopKProb);
}

void XliteOpSqrtsoftplusHashTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &bias,
                                 XTensor &inputIds, const XTensor &tid2eid, XTensor &outWeights,
                                 XTensor &routingMap, float scale, uint32_t topK, bool hash,
                                 const XTensor &expertReplicaRoutingTable)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // Weight-gather contract: the kernel's GatherWeights idiom only routes indicesTopK[0..7]
    // into the weights (Muls srcBlkStride=0 block repeat), so a larger topK would silently
    // duplicate the first 8 experts' weights and poison the ReduceSum(topK) normalization
    // denominator (kernel_param.h MOE_GATE_MAX_TOPK, issue #70). Applies to both the hash
    // and non-hash paths: both feed the same GatherWeights.
    if (topK > MOE_GATE_MAX_TOPK) {
        throw std::runtime_error(
            std::string(__func__) + ": topK=" + std::to_string(topK) +
            " exceeds the weight-gather contract topK <= " + std::to_string(MOE_GATE_MAX_TOPK) +
            "; a larger topK gathers duplicated wrong weights (issue #70)");
    }
    // dtype dispatch mirrors sigmoid_topk/softmax_topk: TWO outputs (sparse [M,N] weights + [M,N]
    // BIT1 routing bitmap); no dense indices output.
    KERNEL_PTR_TYPE(sqrtsoftplus_hash_topk) * launchKernel;
    if (scores.dtype == FP32 && indices.dtype == INT32 && outWeights.dtype == FP32 &&
        routingMap.dtype == BIT1) {
        launchKernel = aclrtlaunch_sqrtsoftplus_hash_topk_float;
    } else if (scores.dtype == BF16 && indices.dtype == INT32 && outWeights.dtype == BF16 &&
               routingMap.dtype == BIT1) {
        launchKernel = aclrtlaunch_sqrtsoftplus_hash_topk_bfloat16_t;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(scores) + XT_STR(indices) + XT_STR(outWeights) + XT_STR(routingMap);
        throw std::runtime_error(err_str + " unsupported!");
    }
    // hash path gathers from pre-bias scores, so bias is dead work; pass null and the device
    // kernel gates the bias add + DMA on `biasGm != nullptr`. Non-hash needs the real bias.
    void *biasPtr = hash ? nullptr : bias.ptr;
    void *tid2eidPtr = hash ? tid2eid.ptr : nullptr;
    EplbTableArgs tableArgs =
        ResolveEplbTable(scores, outWeights, routingMap, expertReplicaRoutingTable);
    launchKernel(PickMinBlockNum(rt.aivNum, scores.shape[0]), rt.stream, scores.ptr, indices.ptr,
                 biasPtr, inputIds.ptr, tid2eidPtr, outWeights.ptr, routingMap.ptr, tableArgs.ptr,
                 scale, scores.shape[0], indices.shape[0], tableArgs.nOut, tableArgs.numRows, topK,
                 hash ? 1 : 0);
}

void XliteOpTopK(XRuntime &rt, XTensor &scores, XTensor &indices, XTensor &outIndices,
                 XTensor &queryLens, XTensor &cachedLens, uint32_t batch, size_t k)
{
    if (IsDummyRuntime(rt)) {
        return;
    }

    uint32_t maxSeqLen = scores.shape[1];
    if (maxSeqLen <= k) {
        return;
    }

    if (k != 2048) {
        throw std::runtime_error(std::string(__func__) + ": only K=2048 is supported, got " +
                                 std::to_string(k));
    }

    KERNEL_PTR_TYPE(topk) * launchKernel;
    if (scores.dtype == BF16 && indices.dtype == INT32) {
        launchKernel = aclrtlaunch_topk_bfloat16_t;
    } else if (scores.dtype == FP32 && indices.dtype == INT32) {
        launchKernel = aclrtlaunch_topk_float;
    } else {
        throw std::runtime_error(std::string(__func__) + ": unsupported!" +
                                 std::to_string(scores.dtype));
    }
    launchKernel(rt.aivNum, rt.stream, scores.ptr, indices.ptr, outIndices.ptr, queryLens.ptr,
                 cachedLens.ptr, maxSeqLen, batch, k);
}

void XliteOpSoftmax(XRuntime &rt, uint32_t calcLen, XTensor &x)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(softmax) * launchKernel;
    if (x.dtype == FP16) {
        launchKernel = aclrtlaunch_softmax_float16_t;
    } else if (x.dtype == BF16) {
        launchKernel = aclrtlaunch_softmax_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(1, rt.stream, x.ptr, x.shape[0], x.shape[1], calcLen);
}

void XliteOpSoftmaxLong(XRuntime &rt, uint32_t calcLen, XTensor &x, XTensor &expBuf)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(softmax_long) * launchKernel;
    if (x.dtype == FP16) {
        launchKernel = aclrtlaunch_softmax_long_float16_t;
    } else if (x.dtype == BF16) {
        launchKernel = aclrtlaunch_softmax_long_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(1, rt.stream, x.ptr, expBuf.ptr, x.shape[0], x.shape[1], calcLen);
}

// out = int8(x / scale + offset), turn scale to 1/scale before calculation
void XliteOpQuant(XRuntime &rt, XTensor &x, XTensor &scale_reciprocal, XTensor &offset,
                  XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (x.ptr == nullptr || scale_reciprocal.ptr == nullptr || offset.ptr == nullptr ||
        out.ptr == nullptr) {
        std::string err_str =
            DBG_PREFIX + XT_STR(x) + XT_STR(scale_reciprocal) + XT_STR(offset) + XT_STR(out);
        throw std::runtime_error(err_str + " null pointer!");
    }
    size_t m = x.shape[0];
    size_t n = x.shape[1];
    if (n % 32 != 0) {
        // The batched engine uses 2D DMA in 32B units; ragged k would silently
        // corrupt the output (the kernel assert is compiled out under NDEBUG).
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + " k (=shape[1]) must be a multiple of 32!");
    }
    if (x.dtype == BF16) {
        aclrtlaunch_quant_static_bfloat16_t(PickMinBlockNum(rt.aivNum, x.shape[0]), rt.stream,
                                            x.ptr, scale_reciprocal.ptr, offset.ptr, out.ptr, m, n);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpQuantDyn(XRuntime &rt, XTensor &x, XTensor &scale, XTensor &out, const XTensor &num)
{
    if (IsDummyRuntime(rt) || x.numel == 0) {
        return;
    }
    if (x.ptr == nullptr || scale.ptr == nullptr || out.ptr == nullptr) {
        std::string err_str = DBG_PREFIX + XT_STR(x) + XT_STR(scale) + XT_STR(out);
        throw std::runtime_error(err_str + " null pointer!");
    }
    size_t m = x.shape[0];
    size_t n = x.shape[1];
    if (n % 32 != 0) {
        // The batched engine uses 2D DMA in 32B units; ragged k would silently
        // corrupt the output (the kernel assert is compiled out under NDEBUG).
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + " k (=shape[1]) must be a multiple of 32!");
    }
    if (x.dtype == BF16) {
        aclrtlaunch_quant_dynamic_bfloat16_t(PickMinBlockNum(rt.aivNum, x.shape[0]), rt.stream,
                                             x.ptr, scale.ptr, out.ptr, num.ptr, m, n);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + "not supported!");
    }
}

// MXFP8 dynamic activation quant (issue #47 T5 Phase B1, dav_3510): CEIL scale,
// one e8m0 byte per (row, 32-element group); k%64 keeps the scale rows pair-even.
void XliteOpQuantDynMx(XRuntime &rt, XTensor &x, XTensor &scale, XTensor &out)
{
    if (IsDummyRuntime(rt) || x.numel == 0) {
        return;
    }
    if (x.ptr == nullptr || scale.ptr == nullptr || out.ptr == nullptr) {
        std::string err_str = DBG_PREFIX + XT_STR(x) + XT_STR(scale) + XT_STR(out);
        throw std::runtime_error(err_str + " null pointer!");
    }
    if (scale.dtype != E8M0 && scale.dtype != UINT8) {
        std::string err_str = DBG_PREFIX + XT_STR(x) + XT_STR(scale);
        throw std::runtime_error(err_str + "scale must be 1-byte e8m0 codes!");
    }
    size_t m = x.shape[0];
    size_t n = x.shape[1];
    if (n % 64 != 0) {
        // Pair-packed e8m0 scales need an even group count per row.
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str +
                                 " k (=shape[1]) must be a multiple of 64 for the mx path!");
    }
#ifndef XLITE_DISABLE_FP8_MATMUL
    if (x.dtype == BF16) {
        aclrtlaunch_quant_dynamic_mx_bfloat16_t(PickMinBlockNum(rt.aivNum, x.shape[0]), rt.stream,
                                                x.ptr, scale.ptr, out.ptr, m, n);
    } else if (x.dtype == FP16) {
        aclrtlaunch_quant_dynamic_mx_float16_t(PickMinBlockNum(rt.aivNum, x.shape[0]), rt.stream,
                                               x.ptr, scale.ptr, out.ptr, m, n);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + "not supported!");
    }
#else
    (void)m;
    (void)scale;
    (void)out;
    throw std::runtime_error("mx quant not supported on this SoC!");
#endif
}

void XliteOpMSDMergeDequant(XRuntime &rt, XTensor &yMerged, XTensor &scaleBiasPtrs, XTensor &counts,
                            uint32_t start, uint32_t end, XTensor &perTokenScale, XTensor &out)
{
    if (IsDummyRuntime(rt) || yMerged.numel == 0) {
        return;
    }

    std::string err_str =
        DBG_PREFIX + XT_STR(yMerged) + XT_STR(scaleBiasPtrs) + XT_STR(perTokenScale) + XT_STR(out);

    if (yMerged.dtype == FP16 && perTokenScale.dtype == FP32 && out.dtype == BF16) {
        if (yMerged.shape.size() != 2 || yMerged.shape[0] % 2 == 1) {
            throw std::runtime_error(err_str + " yMerged.shape is invalid!");
        }
        uint32_t m = yMerged.shape[0] / 2;
        uint32_t n = yMerged.shape[1];
        if (n > MSD_MERGE_DEQUANT_MAX_N(rt.hw.ubSize)) {
            // Single-row UB layout is 24B/elem on n_pad + a 32B counts slice.
            throw std::runtime_error(err_str + " n (=shape[1]) " + std::to_string(n) +
                                     " exceeds the single-row UB budget " +
                                     std::to_string(MSD_MERGE_DEQUANT_MAX_N(rt.hw.ubSize)));
        }
        aclrtlaunch_msd_merge_dequant_int8_t(
            PickMinBlockNum(rt.aivNum, yMerged.shape[0] / 2), rt.stream, yMerged.ptr,
            scaleBiasPtrs.ptr, perTokenScale.ptr, out.ptr, nullptr, m, n, counts.ptr, start, end);
    } else {
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpDeQuant(XRuntime &rt, XTensor &in, XTensor &out, const XTensor &scale,
                    const XTensor &num)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    size_t m = in.shape[0];
    size_t n = in.numel / in.shape[0];
    if (in.dtype == FP16) {
        aclrtlaunch_dequant_float16_t(PickMinBlockNum(rt.aivNum, in.shape[0]), rt.stream, in.ptr,
                                      scale.ptr, out.ptr, num.ptr, m, n);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpMatmulDeQuant(XRuntime &rt, XTensor &in, XTensor &weight, XTensor &out,
                          const XTensor &quantBias, const XTensor &weightScale, bool transpose,
                          const XTensor &outScale, const XTensor &num)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    if (in.dtype == INT8 && weight.dtype == INT8 && out.dtype == BF16) {
        bool enableFused =
            in.shape.size() == 2 && out.shape.size() == 2 && weightScale.ptr != nullptr &&
            FusedMatmulDeQuantBeneficial(in.shape[0], in.shape[1], outScale.ptr != nullptr);

        if (enableFused) {
            XliteOpFusionOperatorMatmulDequantPipeline(rt, in, weight, out, quantBias, weightScale,
                                                       transpose, outScale, num);
        } else {
            out.View(FP16);
            XliteOpMatmul(rt, in, weight, out, quantBias, weightScale, transpose);
            XliteOpDeQuant(rt, out, out, outScale, num);
            out.View(BF16);
        }
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(weight) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpFusionOperatorMatmulDequantPipeline(XRuntime &rt, XTensor &in, XTensor &weight,
                                                XTensor &out, const XTensor &quantBias,
                                                const XTensor &weightScale, bool transpose,
                                                const XTensor &outScale, const XTensor &num,
                                                uint64_t m0, uint64_t n0, uint64_t k0)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }

    const bool weightNZ = weight.nz;
    uint64_t m = in.shape[0];
    uint64_t k = in.shape[1];
    uint64_t n = transpose ? weight.shape[1] : weight.shape[0];
    uint32_t aicNum;

    // Keep the AIC matmul tiling identical to XliteOpMatmul so the fused
    // kernel never changes matmul's tiling policy.
    PickMatmulTiling(rt.hw.aicNum, rt.hw.l0cBytes, rt.hw.biasBufBytes, rt.hw.deqBufBytes, m, n, k,
                     XDtypeBit(weight.dtype), quantBias.ptr != nullptr, weightScale.ptr != nullptr,
                     m0, n0, k0, aicNum);

    if (in.dtype == INT8 && weight.dtype == INT8 && out.dtype == BF16) {
        aclrtlaunch_fusion_operator_matmul_dequant_pipeline_int8_t(
            aicNum, rt.stream, in.ptr, weight.ptr, out.ptr, quantBias.ptr, weightScale.ptr,
            outScale.ptr, num.ptr, m, n, k, weightNZ, transpose, m0, n0, k0);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(weight) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpFusedQuantMatmulDequant(XRuntime &rt, XTensor &x, const XTensor &quantScaleRec,
                                    const XTensor &quantOffset, XTensor &weight, XTensor &out,
                                    const XTensor &quantBias, const XTensor &weightScale,
                                    XTensor &xQuant, XTensor &outScale, const XTensor &num,
                                    bool dynQuant, bool transpose, uint64_t m0, uint64_t n0,
                                    uint64_t k0)
{
    if (IsDummyRuntime(rt) || x.numel == 0) {
        return;
    }

    const bool weightNZ = weight.nz;
    uint64_t m = x.shape[0];
    uint64_t k = x.shape[1];
    uint64_t n = transpose ? weight.shape[1] : weight.shape[0];
    uint32_t aicNum;

    if (k % 32 != 0) {
        // Both the static and dyn-quant stages are batched-engine only (2D DMA
        // needs 32B units); ragged k is rejected on the host in both entries.
        std::string err_str = DBG_PREFIX + XT_STR(x);
        throw std::runtime_error(err_str + " k (=shape[1]) must be a multiple of 32!");
    }

    // Keep the AIC matmul tiling identical to XliteOpMatmul so the fused
    // kernel never changes matmul's tiling policy.
    PickMatmulTiling(rt.hw.aicNum, rt.hw.l0cBytes, rt.hw.biasBufBytes, rt.hw.deqBufBytes, m, n, k,
                     XDtypeBit(weight.dtype), quantBias.ptr != nullptr, weightScale.ptr != nullptr,
                     m0, n0, k0, aicNum);

    if (x.dtype == BF16 && weight.dtype == INT8 && out.dtype == BF16 && xQuant.dtype == INT8 &&
        (!dynQuant || (outScale.dtype == FP32 && outScale.ptr != nullptr)) &&
        (dynQuant || (quantScaleRec.ptr != nullptr && quantOffset.ptr != nullptr &&
                      quantScaleRec.dtype == BF16 && quantOffset.dtype == BF16))) {
        // In dyn mode, quantScaleRec is null so the kernel infers the mode
        // from the pointer; in static mode, quantScaleRec is always non-null.
        aclrtlaunch_fused_quant_matmul_dequant_int8_t(
            aicNum, rt.stream, x.ptr, quantScaleRec.ptr, quantOffset.ptr, weight.ptr, xQuant.ptr,
            out.ptr, quantBias.ptr, weightScale.ptr, outScale.ptr, num.ptr, m, n, k, weightNZ,
            transpose, m0, n0, k0);
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(x) + XT_STR(weight) + XT_STR(out) + XT_STR(xQuant);
        throw std::runtime_error(err_str + "not supported!");
    }
}
void XliteOpDequantSwiGLUQuant(XRuntime &rt, const XTensor &in, const XTensor &inScale,
                               XTensor &out, XTensor &outScale, const XTensor &num,
                               float swigluLimit)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    if (in.nz || inScale.nz || out.nz || outScale.nz || num.nz) {
        throw std::invalid_argument(std::string(__func__) + ": requires ND storage");
    }
    if (in.dtype != FP16 || out.dtype != INT8 || inScale.dtype != FP32 || outScale.dtype != FP32 ||
        in.shape.size() != 2 || out.shape.size() != 2 || in.shape[0] != out.shape[0] ||
        in.shape[1] != 2 * out.shape[1] || inScale.numel != in.shape[0] ||
        outScale.numel != in.shape[0] || out.shape[1] > DEQUANT_SWIGLU_QUANT_MAX_DIM ||
        out.shape[1] % UB_BLOCK_SIZE != 0 ||
        (num.ptr != nullptr && (num.dtype != INT32 || num.numel != 1))) {
        throw std::invalid_argument(std::string(__func__) + ": invalid input or output");
    }
    const uint32_t rows = in.shape[0];
    aclrtlaunch_dequant_swiglu_quant_bfloat16_t(PickMinBlockNum(rt.aivNum, rows), rt.stream, in.ptr,
                                                inScale.ptr, out.ptr, outScale.ptr, num.ptr, rows,
                                                out.shape[1], swigluLimit);
}

void XliteOpFusedGroupMatmulDequant(XRuntime &rt, XTensor &in, XTensor &weights, XTensor &deqScales,
                                    XTensor &counts, uint32_t start, uint32_t end,
                                    XDtype weightDtype, long outDim, long inDim, XTensor &output,
                                    XTensor &outScale, bool weightNZ, bool transpose)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    if (in.dtype == INT8 && weightDtype == INT8 && output.dtype == BF16 &&
        (outScale.ptr == nullptr || outScale.dtype == FP32)) {
        // The fused shell requires explicit tiling identical on both sides: resolve the
        // defaults GroupMatmul::Init would apply (m0=128, n0=256, k0=128*8/bits) so the AIV
        // mirror walk cannot disagree with the AIC clamps (no Matmul on the AIV side).
        uint64_t weightBits = XDtypeBit(weightDtype);
        uint64_t m0 = 128;
        uint64_t n0 = 256;
        uint64_t k0 = 128 * 8 / weightBits;  // the K extent of one Mmad, as Matmul::Init
        aclrtlaunch_fused_group_matmul_dequant_int8_t(rt.aicNum, rt.stream, in.ptr, weights.ptr,
                                                      deqScales.ptr, counts.ptr, output.ptr,
                                                      outScale.ptr, counts.shape[0], outDim, inDim,
                                                      m0, n0, k0, start, end, weightNZ, transpose);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(in) + XT_STR(output) + XT_STR(outScale);
        err_str += std::string("weight dtype:") + XDtypeStr(weightDtype);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpGroupMatmulDeQuant(XRuntime &rt, XTensor &in, XTensor &weights, XTensor &deqScales,
                               XTensor &counts, uint32_t start, uint32_t end, XDtype weightDtype,
                               long outDim, long inDim, XTensor &output, XTensor &outScale,
                               const XTensor &num, bool weightNZ, bool transpose,
                               uint64_t expectedRows)
{
    if (IsDummyRuntime(rt) || in.numel == 0) {
        return;
    }
    if (in.dtype == INT8 && weightDtype == INT8 && output.dtype == BF16) {
        // Benefit-based dispatch: expectedRows is the caller's host-side
        // estimate of sum(counts[start:end)); 0 (unknown) stays serial.
        if (deqScales.ptr != nullptr &&
            FusedGroupMatmulDequantBeneficial(expectedRows, outDim, inDim)) {
            XliteOpFusedGroupMatmulDequant(rt, in, weights, deqScales, counts, start, end,
                                           weightDtype, outDim, inDim, output, outScale, weightNZ,
                                           transpose);
            return;
        }
        output.View(FP16);
        XliteOpGroupMatmul(rt, in, weights, deqScales, counts, start, end, weightDtype, outDim,
                           inDim, output, weightNZ, transpose);
        XliteOpDeQuant(rt, output, output, outScale, num);
        output.View(BF16);
    } else {
        std::string err_str = DBG_PREFIX;
        err_str += XT_STR(in) + XT_STR(output) + "weight dtype:" + XDtypeStr(weightDtype);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpIndexerExpandPoolTopk(XRuntime &rt, XTensor &gathered, XTensor &positions,
                                  XTensor &identity, XTensor &out,
                                  const std::vector<uint32_t> &bounds, uint32_t capacity)
{
    const bool positionsRankOk =
        positions.shape.size() == 1 || (positions.shape.size() == 2 && positions.shape[0] == 1);
    if (bounds.size() != rt.tpSize() + 1 || bounds.size() < 3 || bounds.size() > 9 ||
        bounds.front() != 0 || gathered.shape.size() != 2 || out.shape.size() != 2 ||
        identity.dtype != INT32 || identity.numel < 2048 || bounds.back() != out.shape[0] ||
        gathered.dtype != INT32 || out.dtype != INT32 || positions.dtype != INT64 ||
        !positionsRankOk || positions.numel < out.shape[0] ||
        gathered.shape[0] != capacity * (bounds.size() - 1) || gathered.shape[1] != 512 ||
        out.shape[1] != 2176) {
        throw std::invalid_argument("IndexerExpandPoolTopk requires GLM pool4/top512 TP rows");
    }
    for (uint32_t i = 1; i < bounds.size(); ++i) {
        if (bounds[i] <= bounds[i - 1] || bounds[i] - bounds[i - 1] > capacity) {
            throw std::invalid_argument("Invalid indexer TP row bounds");
        }
    }
    if (IsDummyRuntime(rt)) {
        return;
    }
    uint32_t ends[7];
    for (uint32_t i = 0; i < 7; ++i) {
        ends[i] = i + 1 < bounds.size() ? bounds[i + 1] : bounds.back();
    }
    aclrtlaunch_indexer_expand_pool_topk(PickMinBlockNum(rt.aivNum, out.shape[0]), rt.stream,
                                         gathered.ptr, positions.ptr, out.ptr, identity.ptr,
                                         out.shape[0], capacity, ends[0], ends[1], ends[2], ends[3],
                                         ends[4], ends[5], ends[6]);
}

void XliteOpConcat(XRuntime &rt, const std::vector<XTensor> &inputs, XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }

    constexpr uint32_t maxInputs = 8;

    if (inputs.size() <= maxInputs) {
        void *ptrs[maxInputs] = {nullptr};
        uint64_t sizes[maxInputs] = {0};
        uint64_t totalBytes = 0;
        for (uint32_t i = 0; i < inputs.size(); i++) {
            ptrs[i] = inputs[i].ptr;
            sizes[i] = inputs[i].bytes;
            totalBytes += sizes[i];
        }
        // Scale block count to data size: small transfers use few blocks to avoid
        // multi-core launch+barrier overhead; large transfers saturate all cores.
        uint32_t numBlocks = CopyKernelBlockNum(rt, totalBytes);
        aclrtlaunch_concat(numBlocks, rt.stream, out.ptr, ptrs[0], ptrs[1], ptrs[2], ptrs[3],
                           ptrs[4], ptrs[5], ptrs[6], ptrs[7], sizes[0], sizes[1], sizes[2],
                           sizes[3], sizes[4], sizes[5], sizes[6], sizes[7],
                           static_cast<uint32_t>(inputs.size()), totalBytes);
        return;
    }

    // Fallback for the rare > maxInputs case
    size_t offset = 0;
    for (const auto &tensor : inputs) {
        size_t bytes = tensor.bytes;
        void *dst = static_cast<uint8_t *>(out.ptr) + offset;
        CHECK_ACL(aclrtMemcpyAsync(dst, bytes, tensor.ptr, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                                   rt.stream));
        offset += bytes;
    }
}
void XliteOpConcatCol(XRuntime &rt, const std::vector<XTensor> &inputs, XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    size_t times =
        std::accumulate(inputs[0].shape.begin(), inputs[0].shape.end() - 1, 1, std::multiplies());

    // The kernel/memcpy paths index every input as [times, lastDim] and the
    // output as [times, totalLastDim]; mismatched shapes or dtypes would be
    // silent memory corruption, so validate up front.
    size_t totalLastDim = 0;
    for (const auto &tensor : inputs) {
        size_t t =
            std::accumulate(tensor.shape.begin(), tensor.shape.end() - 1, 1, std::multiplies());
        if (t != times || tensor.dtype != inputs[0].dtype) {
            throw std::runtime_error("XliteOpConcatCol: inputs must share dtype and leading dims");
        }
        totalLastDim += tensor.shape.back();
    }
    size_t outTimes = std::accumulate(out.shape.begin(), out.shape.end() - 1, 1, std::multiplies());
    if (outTimes != times || out.shape.back() != totalLastDim) {
        throw std::runtime_error("XliteOpConcatCol: out must be [times, sum(inputs last dim)]");
    }
    size_t elemSize = XDtypeBit(inputs[0].dtype) / 8;
    size_t outRowStride = totalLastDim * elemSize;

    constexpr uint32_t maxInputs = 8;
    // Column concat == concat_col kernel: out is [times, outRowStride]; each row
    // gathers per-input column chunks (sizes[i] = inputs[i] row bytes) from the
    // strided inputs. Single kernel launch replaces the per-row memcpy storm.
    if (inputs.size() <= maxInputs && times > 0) {
        void *ptrs[maxInputs] = {nullptr};
        uint64_t s[maxInputs] = {0};
        for (uint32_t i = 0; i < inputs.size(); i++) {
            ptrs[i] = inputs[i].ptr;
            s[i] = static_cast<uint64_t>(inputs[i].shape.back()) * elemSize;
        }
        uint32_t numBlocks = CopyKernelBlockNum(rt, static_cast<uint64_t>(times) * outRowStride);
        aclrtlaunch_concat_col(numBlocks, rt.stream, out.ptr, ptrs[0], ptrs[1], ptrs[2], ptrs[3],
                               ptrs[4], ptrs[5], ptrs[6], ptrs[7], s[0], s[1], s[2], s[3], s[4],
                               s[5], s[6], s[7], static_cast<uint32_t>(inputs.size()),
                               static_cast<uint32_t>(times), static_cast<uint64_t>(outRowStride));
        return;
    }

    // Fallback for the rare > maxInputs case: per-row memcpy.
    for (size_t h = 0; h < times; ++h) {
        size_t dstOffset = h * outRowStride;
        for (const auto &tensor : inputs) {
            size_t rowBytes = tensor.shape.back() * elemSize;
            CHECK_ACL(aclrtMemcpyAsync(static_cast<uint8_t *>(out.ptr) + dstOffset, rowBytes,
                                       static_cast<uint8_t *>(tensor.ptr) + h * rowBytes, rowBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream));
            dstOffset += rowBytes;
        }
    }
}

void XliteOpSplitCol(XRuntime &rt, XTensor &in, const std::vector<XTensor> &outputs)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    size_t height = std::accumulate(in.shape.begin(), in.shape.end() - 1, 1, std::multiplies());
    size_t elemSize = XDtypeBit(in.dtype) / 8;

    // The kernel/memcpy paths index every output as [height, lastDim] and the
    // input as [height, sum(lastDim)]; validate before any device access.
    size_t sumLastDim = 0;
    for (const auto &o : outputs) {
        size_t h = std::accumulate(o.shape.begin(), o.shape.end() - 1, 1, std::multiplies());
        if (h != height || o.dtype != in.dtype) {
            throw std::runtime_error("XliteOpSplitCol: outputs must share dtype and leading dims");
        }
        sumLastDim += o.shape.back();
    }
    if (sumLastDim != in.shape.back()) {
        throw std::runtime_error("XliteOpSplitCol: sum(outputs last dim) != in last dim");
    }

    constexpr uint32_t maxOutputs = 8;
    // Column split == split kernel with numPackets=height: each row (packet) of
    // totalSize bytes is cut into per-output column chunks of sizes[i] bytes. One kernel
    // launch replaces the per-row memcpy storm.
    if (outputs.size() <= maxOutputs && height > 0) {
        void *ptrs[maxOutputs] = {nullptr};
        uint64_t s[maxOutputs] = {0};
        uint64_t totalSize = 0;
        for (uint32_t i = 0; i < outputs.size(); i++) {
            ptrs[i] = outputs[i].ptr;
            s[i] = static_cast<uint64_t>(outputs[i].shape.back()) * elemSize;
            totalSize += s[i];
        }
        uint32_t numBlocks = CopyKernelBlockNum(rt, static_cast<uint64_t>(height) * totalSize);
        aclrtlaunch_split(numBlocks, rt.stream, in.ptr, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4],
                          ptrs[5], ptrs[6], ptrs[7], s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                          static_cast<uint32_t>(outputs.size()), static_cast<uint32_t>(height),
                          totalSize);
        return;
    }

    // Fallback for the rare > maxOutputs case: per-row memcpy.
    for (size_t h = 0; h < height; ++h) {
        size_t srcOffset = h * in.shape.back() * elemSize;
        for (auto cur : outputs) {
            size_t rowBytes = cur.shape.back() * elemSize;
            CHECK_ACL(aclrtMemcpyAsync(static_cast<uint8_t *>(cur.ptr) + h * rowBytes, rowBytes,
                                       static_cast<uint8_t *>(in.ptr) + srcOffset, rowBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream));
            srcOffset += rowBytes;
        }
    }
}

void XliteOpSplit(XRuntime &rt, XTensor &in, const std::vector<XTensor> &outputs,
                  const std::vector<size_t> &sizes, uint32_t numPackets)
{
    if (IsDummyRuntime(rt)) {
        return;
    }

    size_t totalSize = 0;
    for (size_t size : sizes) {
        totalSize += size;
    }

    constexpr uint32_t maxOutputs = 8;

    if (outputs.size() <= maxOutputs && sizes.size() == outputs.size()) {
        void *ptrs[maxOutputs] = {nullptr};
        uint64_t s[maxOutputs] = {0};
        for (uint32_t i = 0; i < outputs.size(); i++) {
            ptrs[i] = outputs[i].ptr;
            s[i] = sizes[i];
        }
        // Total bytes the kernel copies = numPackets * totalSize; scale block count
        // to data size to avoid multi-core launch+barrier overhead on tiny transfers.
        uint32_t numBlocks = CopyKernelBlockNum(rt, static_cast<uint64_t>(numPackets) * totalSize);
        aclrtlaunch_split(numBlocks, rt.stream, in.ptr, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4],
                          ptrs[5], ptrs[6], ptrs[7], s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                          static_cast<uint32_t>(outputs.size()), numPackets,
                          static_cast<uint64_t>(totalSize));
        return;
    }

    // Fallback for the rare > maxOutputs case
    for (uint32_t i = 0; i < numPackets; i++) {
        uint8_t *srcBase = static_cast<uint8_t *>(in.ptr) + i * totalSize;
        size_t srcOffset = 0;

        for (size_t j = 0; j < outputs.size(); j++) {
            CHECK_ACL(aclrtMemcpyAsync(static_cast<uint8_t *>(outputs[j].ptr) + i * sizes[j],
                                       sizes[j], srcBase + srcOffset, sizes[j],
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, rt.stream));
            srcOffset += sizes[j];
        }
    }
}

void XliteOpIndexerScores(XRuntime &rt, XTensor &q, XTensor &kCache, XTensor &weight,
                          XTensor &scores, XTensor &queryStartLoc, XTensor &lens,
                          XTensor &cachedLens, XTensor &blockTables, uint32_t nHeads,
                          uint32_t headDim, uint32_t blockSize, uint32_t batch)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(indexer_scores) * launchKernel;
    if (EachXDtype(FP16, q, kCache, weight, scores)) {
        launchKernel = aclrtlaunch_indexer_scores_float16_t;
    } else if (EachXDtype(BF16, q, kCache, weight, scores)) {
        launchKernel = aclrtlaunch_indexer_scores_bfloat16_t;
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(q) + XT_STR(kCache) + XT_STR(weight) + XT_STR(scores);
        throw std::runtime_error(err_str + "not supported!");
    }
    blockTables.AtLeast2D();
    launchKernel(rt.aicNum, rt.stream, q.ptr, kCache.ptr, weight.ptr, scores.ptr, queryStartLoc.ptr,
                 lens.ptr, cachedLens.ptr, blockTables.ptr, kCache.stride[0], nHeads, headDim,
                 blockSize, batch, static_cast<uint32_t>(blockTables.stride[0]),
                 static_cast<uint32_t>(blockTables.shape[1]));
}

void XliteOpIndexerTopK(XRuntime &rt, XTensor &q, XTensor &kCache, XTensor &weight, XTensor &scores,
                        XTensor &lastTopk, XTensor &seqPositions, XTensor &topkIndices,
                        XTensor &queryStartLoc, XTensor &lens, XTensor &cachedLens,
                        XTensor &blockTables, XTensor &sync, uint32_t nHeads, uint32_t headDim,
                        uint32_t blockSize, uint32_t batch, uint32_t topK, uint8_t skipDenseTopk,
                        const XTensor &kScaleCache, uint32_t compressRatio, uint8_t kvSplit,
                        uint8_t qTile, uint8_t packTail, uint8_t reluQk, uint32_t outStride,
                        const XTensor &candidates, const XTensor &candidateRelay,
                        uint32_t candidateMode, uint32_t candidateTopkBlocks,
                        uint32_t candidateBlockSize)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (candidateMode > 2 ||
        (candidateMode > 0 && (candidates.shape.size() != 2 || candidates.dtype != INT32 ||
                               candidateTopkBlocks == 0 || candidateBlockSize == 0))) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": candidate mode requires an int32 [T, candidateTopkBlocks] "
                                    "buffer, topk_blocks and block_size");
    }
    // The kernel indexes candidates/relay by absolute query-token row, so the buffer must
    // hold one row per query token. Derive T from q's 2D layout — C8 flattens q to
    // [T*nHeads, headDim], non-C8 keeps [T, nHeads*headDim] — since `batch` == T only in decode.
    const uint32_t qRows = !q.shape.empty() ? static_cast<uint32_t>(q.shape[0]) : 0;
    const bool c8Layout = q.shape.size() == 2 && nHeads > 1 && q.shape[1] == headDim;
    const uint32_t queryTokens = c8Layout ? qRows / nHeads : qRows;
    if (candidateMode > 0 &&
        (candidates.shape[0] < queryTokens || candidates.shape[1] < candidateTopkBlocks)) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": candidates buffer must hold one row per query token and "
                                    "be at least candidateTopkBlocks wide");
    }
    // Both candidate modes hardcode 8 rows per group in the kernel: the consumer's mask
    // broadcast maps position p to group p/8 (vbrcb emits 8 lanes per source element), and
    // bs must divide one KV chunk so groups never straddle chunk boundaries.
    if (candidateMode > 0 &&
        (candidateBlockSize != 8 || MAX_INDEXER_KV_TILE_LEN % candidateBlockSize != 0)) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": candidate modes require candidateBlockSize 8 "
                                    "(the kernel hardcodes 8 rows per group in both the "
                                    "source and consumer paths)");
    }
    // Mode 1 (source) additionally needs the relay workspace width to fit the kernel's sort
    // machinery: candidateTopkBlocks is capped by MAX_TOPK_NUM and must be a multiple of 8
    // (the emit's VEC scratch bases must stay 32B-aligned).
    if (candidateMode == 1 &&
        (candidateRelay.shape.size() != 2 || candidateRelay.dtype != INT32 ||
         candidateRelay.shape[0] < queryTokens ||
         candidateRelay.shape[1] < 2 * candidateTopkBlocks || candidateTopkBlocks > MAX_TOPK_NUM ||
         candidateTopkBlocks % 8 != 0)) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": candidate source mode requires an int32 "
                                    "[batchedTokens, 2*candidateTopkBlocks] relay workspace "
                                    "(one row per query token), "
                                    "candidateTopkBlocks <= MAX_TOPK_NUM and a multiple of 8");
    }
    if (candidateMode == 1) {
        // The block-level candidate topk relays through candidateRelay with the same-core
        // GM ping the serial mode uses for lastTopk; extending the cross-core ring to a
        // second payload is not worth it for one source layer per forward.
        kvSplit = 0;
    }
    // Mask route (this variant): mode-2 consumer scores ALL KV on cube (candidate-unaware),
    // so every [0, kvLen) row gets a real score before the VEC degrades non-candidates to
    // NEG_HUGE. No launch-time Memset: score-all writes every row the VEC reads.
    if (qTile > MAX_INDEXER_Q_TILE_LEN) {
        throw std::runtime_error(std::string(__func__) + ": qTile must be in [0, " +
                                 std::to_string(MAX_INDEXER_Q_TILE_LEN) + "], got " +
                                 std::to_string(qTile));
    }
    // packTail expands each compressed block into kpool token slots; kpool=1
    // has no causal tail and would disagree with the kernel's MAX(ratio, 2).
    if (packTail && compressRatio < 2) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": packTail requires compressRatio >= 2 (kpool)");
    }
    // packTail output contract: row width = topK*kpool + kpool-1 (block→token expansion +
    // causal tail), rows padded to a TOPK_RUN_ALIGN-slot stride so every GM row base is
    // aligned. Keep the widened row within the UB carve.
    uint32_t outWidth = packTail ? topK * compressRatio + compressRatio - 1 : topK;
    if (packTail && outWidth > MAX_TOPK_RUN_NUM) {
        throw std::invalid_argument(std::string(__func__) + ": packTail output width must be <= " +
                                    std::to_string(MAX_TOPK_RUN_NUM));
    }
    uint32_t expectedStride =
        packTail ? DIV_ROUND_UP(outWidth, TOPK_RUN_ALIGN) * TOPK_RUN_ALIGN : outWidth;
    if (outStride && outStride != expectedStride) {
        throw std::invalid_argument(std::string(__func__) + ": outStride must be " +
                                    std::to_string(expectedStride) +
                                    " when packTail=" + std::to_string(packTail));
    }
    outStride = expectedStride;
    if (packTail && topkIndices.shape[1] != outStride) {
        throw std::invalid_argument(std::string(__func__) + ": topkIndices.shape[1] must be " +
                                    std::to_string(outStride) + " when packTail is enabled");
    }
    blockTables.AtLeast2D();
    uint32_t blockTableStride = static_cast<uint32_t>(blockTables.stride[0]);
    uint32_t maxNumBlocks = static_cast<uint32_t>(blockTables.shape[1]);
    // packTail's per-position causal tail cannot be produced by host D2D copy;
    // the kernel's dense template + BuildTail produce it.
    if (topK >= maxNumBlocks * blockSize && !skipDenseTopk && !packTail) {
        // this kernel should not even be fired --- but let's pad the output anyways (inefficiently)
        // the dense-row template is the first `outWidth` entries of `seqPositions`
        if (candidateMode == 1) {
            // The dense template path skips the kernel entirely, so the candidates rows
            // would never be emitted and later consumer layers would read garbage. V4.1
            // cache capacities are far above topK, so this is a config error.
            throw std::runtime_error(std::string(__func__) +
                                     ": candidate source mode is incompatible with the dense-row "
                                     "path (topK >= cache capacity)");
        }
        size_t topkPosBytes = DIV_ROUND_UP(outWidth * XDtypeBit(topkIndices.dtype), 8);
        for (uint64_t i = 0; i < topkIndices.shape[0]; i++) {
            aclrtMemcpyAsync(static_cast<char *>(topkIndices.ptr) + i * topkPosBytes, topkPosBytes,
                             seqPositions.ptr, topkPosBytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                             rt.stream);
        }
        return;
    }
    if (topK > MAX_TOPK_NUM) {
        throw std::runtime_error(std::string(__func__) + ": topK should be less than or equal to " +
                                 std::to_string(MAX_TOPK_NUM));
    }
    // weight layout: [T, nHeads] (int8 scaledWeights / CXA bf16 head weights)
    // or DSA's fused kw [T, headDim + nHeads] with head weights tail-aligned
    // at column headDim.
    uint32_t weightCols = weight.shape.size() == 2 ? static_cast<uint32_t>(weight.shape[1]) : 0;
    if (weightCols != nHeads && weightCols != headDim + nHeads) {
        throw std::invalid_argument(std::string(__func__) +
                                    ": weight must be [T, nHeads] or [T, headDim+nHeads]");
    }
    if (nHeads == 0 || nHeads % 16 != 0 || nHeads > 64 || blockSize == 0 || blockSize % 16 != 0 ||
        blockSize > 128 || MAX_INDEXER_KV_TILE_LEN % blockSize != 0 || headDim == 0 ||
        headDim % 16 != 0 || headDim > 128) {
        throw std::invalid_argument("indexer_topk: unsupported indexer topk configuration");
    }
    if (kCache.dtype == INT8) {
        if (headDim % 32 != 0) {
            throw std::invalid_argument("indexer_topk: INT8 K cache requires headDim % 32 == 0");
        }
        if (kScaleCache.shape.empty() || q.dtype != INT8 ||
            !EachXDtype(FP16, weight, kScaleCache) || scores.dtype != FP32) {
            throw std::invalid_argument("indexer_topk: unsupported LI-C8 inputs");
        }
        if (q.shape[0] != 0) {
            // Packed pages give the scale cache its own block stride; an empty
            // (dense) stride falls back to flat addressing in the kernel's MAX guard.
            uint32_t kScaleCacheStride =
                kScaleCache.stride.empty() ? 0 : static_cast<uint32_t>(kScaleCache.stride[0]);
            aclrtlaunch_indexer_topk_int8_t(
                rt.aicNum, rt.stream, q.ptr, kCache.ptr, weight.ptr, queryStartLoc.ptr, lens.ptr,
                cachedLens.ptr, blockTables.ptr, scores.ptr, lastTopk.ptr, seqPositions.ptr,
                topkIndices.ptr, sync.ptr, kCache.stride[0], nHeads, headDim, blockSize, batch,
                blockTableStride, maxNumBlocks, topK, skipDenseTopk, kScaleCache.ptr,
                kScaleCacheStride, compressRatio, weightCols, kvSplit, qTile, packTail, reluQk,
                outStride, candidates.shape.empty() ? nullptr : candidates.ptr,
                candidateRelay.shape.empty() ? nullptr : candidateRelay.ptr, candidateMode,
                candidateTopkBlocks, candidateBlockSize);
        }
        return;
    }
    if (!kScaleCache.shape.empty()) {
        throw std::invalid_argument("indexer_topk: scale cache requires INT8 K cache");
    }
    KERNEL_PTR_TYPE(indexer_topk) * launchKernel;
    if (EachXDtype(FP16, q, kCache, weight, scores)) {
        launchKernel = aclrtlaunch_indexer_topk_float16_t;
    } else if (EachXDtype(BF16, q, kCache, weight, scores)) {
        launchKernel = aclrtlaunch_indexer_topk_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(q) + XT_STR(kCache) + XT_STR(weight) +
                              XT_STR(scores) + XT_STR(seqPositions) + XT_STR(topkIndices);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(rt.aicNum, rt.stream, q.ptr, kCache.ptr, weight.ptr, queryStartLoc.ptr, lens.ptr,
                 cachedLens.ptr, blockTables.ptr, scores.ptr, lastTopk.ptr, seqPositions.ptr,
                 topkIndices.ptr, sync.ptr, kCache.stride[0], nHeads, headDim, blockSize, batch,
                 blockTableStride, maxNumBlocks, topK, skipDenseTopk, compressRatio, weightCols,
                 kvSplit, qTile, packTail, reluQk, outStride,
                 candidates.shape.empty() ? nullptr : candidates.ptr,
                 candidateRelay.shape.empty() ? nullptr : candidateRelay.ptr, candidateMode,
                 candidateTopkBlocks, candidateBlockSize);
}

void XliteOpMuls(XRuntime &rt, XTensor &input, float scale, XTensor &output, uint32_t calcOffset,
                 uint32_t calcNum)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(muls) * launchKernel;
    if (EachXDtype(FP16, input, output)) {
        launchKernel = aclrtlaunch_muls_float16_t;
    } else if (EachXDtype(BF16, input, output)) {
        launchKernel = aclrtlaunch_muls_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(input) + XT_STR(output);
        throw std::runtime_error(err_str + "not supported!");
    }
    uint32_t shape0 = input.shape[0];
    uint32_t shape1 = input.shape.size() >= 2 ? input.shape[1] : 1;
    if (calcOffset >= shape1) {
        throw std::runtime_error(std::string(__func__) + ": calcOffset " +
                                 std::to_string(calcOffset) + " >= shape1 " +
                                 std::to_string(shape1));
    }
    if (calcNum > shape1 - calcOffset) {
        calcNum = shape1 - calcOffset;
    }
    if (calcNum == 0) {
        throw std::runtime_error(std::string(__func__) + ": calcNum should be > 0");
    } else if (calcNum > MAX_MULS_CALC_NUM) {
        throw std::runtime_error(std::string(__func__) +
                                 ": calcNum should be <= " + std::to_string(MAX_MULS_CALC_NUM));
    }
    // Task count mirrors the kernel's packing; the core cap is left to PickMinBlockNum.
    const uint64_t elemBytes = XDtypeBit(input.dtype) / 8;
    const uint64_t tasks = MULS_CHUNK_ELIGIBLE(shape1, calcOffset, calcNum, elemBytes)
                               ? DIV_ROUND_UP(shape0, MULS_ROWS_PER_CHUNK(calcNum))
                               : shape0;
    launchKernel(PickMinBlockNum(rt.aivNum, tasks), rt.stream, input.ptr, scale, output.ptr, shape0,
                 shape1, calcOffset, calcNum);
}

void XliteOpExpertsCountsSum(XRuntime &rt, XTensor &expertsCountsInput, XTensor &tokensPerEpgroup,
                             XTensor &expertsCountsOutput, uint32_t nRoutedExperts)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // Component-bound envelope, decoupled from the kernel's UB layout: experts_counts_sum.cpp
    // static_asserts that the envelope corner's UB need fits UB_SIZE (monotone in both
    // arguments, so component bounds suffice). Deliberately conservative for unbalanced shapes.
    uint32_t epSize = tokensPerEpgroup.shape[0];
    if (nRoutedExperts > EXPERTS_COUNTS_SUM_MAX_EXPERTS ||
        epSize > EXPERTS_COUNTS_SUM_MAX_EP_SIZE) {
        throw std::runtime_error(std::string(__func__) +
                                 ": n_routed_experts=" + std::to_string(nRoutedExperts) +
                                 ", ep_size=" + std::to_string(epSize) +
                                 " exceeds the supported envelope (n_routed_experts <= " +
                                 std::to_string(EXPERTS_COUNTS_SUM_MAX_EXPERTS) +
                                 ", ep_size <= " + std::to_string(EXPERTS_COUNTS_SUM_MAX_EP_SIZE) +
                                 "); the kernel's UB budget is compile-time checked in "
                                 "csrc/kernels/experts_counts_sum.cpp"
                                 " (issue #45)");
    }
    aclrtlaunch_experts_counts_sum(rt.aivNum, rt.stream, expertsCountsInput.ptr,
                                   tokensPerEpgroup.ptr, expertsCountsOutput.ptr, nRoutedExperts,
                                   tokensPerEpgroup.shape[0]);
}

void XliteOpReorderMoE(XRuntime &rt, XTensor &in, XTensor &out, const XTensor &counts,
                       uint32_t hiddenSize, uint32_t localStart, uint32_t localEnd, bool forward)
{
    if (IsDummyRuntime(rt)) {
        return;
    }

    if (in.numel == 0 || localStart >= localEnd) {
        return;
    }

    uint32_t moeEpSize = counts.shape[0];
    uint32_t nRoutedExperts = counts.shape[1];
    uint32_t elemBytes = XDtypeBit(in.dtype) / 8;

    aclrtlaunch_reorder_moe(rt.aivNum, rt.stream, in.ptr, out.ptr, counts.ptr, moeEpSize,
                            nRoutedExperts, hiddenSize, localStart, localEnd, forward ? 1 : 0,
                            elemBytes);
}
void XliteOpTranspose_1_2(XRuntime &rt, XTensor &input, XTensor &output)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    KERNEL_PTR_TYPE(transpose_1_2) * launchKernel;
    if (EachXDtype(FP16, input, output)) {
        launchKernel = aclrtlaunch_transpose_1_2_float16_t;
    } else if (EachXDtype(BF16, input, output)) {
        launchKernel = aclrtlaunch_transpose_1_2_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(input) + XT_STR(output);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(rt.aivNum, rt.stream, input.ptr, output.ptr, input.shape[0], input.shape[1],
                 input.shape[2]);
}

// Row stride and column count of a GDN page table. 1D tables (legacy resolved
// indices) report one column with stride 1; widened 2D tables ([batch, C],
// C >= 1) report their own geometry.
static void GdnTableGeometry(const XTensor &indices, uint64_t &rowStride, uint32_t &columns)
{
    if (indices.shape.size() == 2) {
        rowStride = indices.stride[0];
        columns = static_cast<uint32_t>(indices.shape[1]);
    } else {
        rowStride = 1;
        columns = 1;
    }
}

static void CheckGdnPageMetadata(const XTensor &indices, const XTensor *cachedLens, uint32_t batch,
                                 uint32_t blockSize)
{
    const bool table1d = indices.shape.size() == 1 && indices.numel >= batch &&
                         indices.stride == std::vector<size_t>{1};
    const bool table2d = indices.shape.size() == 2 && indices.shape[0] >= batch &&
                         indices.shape[1] > 0 && indices.shape[1] <= UINT32_MAX &&
                         indices.stride.size() == 2 && indices.stride[1] == 1 &&
                         indices.stride[0] >= indices.shape[1];
    bool valid = indices.dtype == INT32 && (table1d || table2d);
    if (valid && cachedLens != nullptr && table2d && indices.shape[1] >= 5) {
        throw std::runtime_error(
            "GDN decode: cached_lens is unsupported for widened MTP tables (C >= 5)");
    }
    if (cachedLens != nullptr) {
        valid = valid && table2d && blockSize != 0 && cachedLens->dtype == INT32 &&
                cachedLens->shape.size() == 1 && cachedLens->numel >= batch &&
                cachedLens->stride == std::vector<size_t>{1};
    }
    if (!valid) {
        throw std::runtime_error(
            "GDN requires resolved 1D indices or raw block tables (2D, or 2D with cached lens)");
    }
}

void XliteOpConv1dAndSiLUPaged(XRuntime &rt, XTensor &state, XTensor &input, XTensor &weight,
                               XTensor &output, XTensor &stateIndices, XTensor *cachedLens,
                               uint32_t stateBlockSize, bool aligned, uint32_t stateLayout,
                               uint32_t chanOffset)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (input.shape.size() != 2 || input.shape[0] == 0 || input.shape[1] == 0 ||
        (weight.shape.size() != 2 && weight.shape.size() != 3) ||
        (weight.shape.size() == 3 && weight.shape[1] != 1)) {
        throw std::runtime_error("conv decode: invalid activation/weight shape");
    }
    if (stateLayout != 1 && stateLayout != 2) {
        throw std::runtime_error("conv decode: unsupported stateLayout (1=split, 2=SD merged)");
    }
    CheckGdnPageMetadata(stateIndices, cachedLens, input.shape.at(0), stateBlockSize);
    uint32_t channels = input.shape.at(1);
    uint32_t width = weight.shape.back();
    // stateLayout 1: split page, per-stream [width-1, channels] rows; 2: vLLM SD merged page
    // [width-1, 3*channels], q|k|v interleaved per timestep row, with chanOffset selecting
    // the stream's column slice (kernel: r*stateRowStride + c).
    uint32_t stateRowStride = stateLayout == 2 ? channels * 3u : channels;
    uint32_t stateChannels = stateLayout == 2 ? channels * 3u : channels;
    if (input.shape.size() != 2 || output.shape != input.shape || width < 2 || width > 4 ||
        input.stride != std::vector<size_t>{channels, 1} ||
        output.stride != std::vector<size_t>{channels, 1} ||
        weight.stride != (weight.shape.size() == 2 ? std::vector<size_t>{width, 1}
                                                   : std::vector<size_t>{width, width, 1}) ||
        channels == 0 || channels % 64 != 0 || state.shape.size() != 3 ||
        state.shape[1] < width - 1 || state.shape[0] < 2 || state.shape[0] > UINT32_MAX ||
        state.shape[2] != stateChannels || state.stride.size() != 3 || state.stride[2] != 1 ||
        state.stride[1] != stateRowStride || state.stride[0] < state.shape[1] * stateRowStride ||
        stateIndices.dtype != INT32 || weight.shape[0] != channels ||
        (stateLayout == 1 && chanOffset != 0) || chanOffset > stateChannels - channels ||
        chanOffset % 64 != 0) {
        throw std::runtime_error("conv: unsupported native SD page descriptor");
    }
    KERNEL_PTR_TYPE(conv1d_and_silu_paged) * launchKernel;
    if (EachXDtype(BF16, state, input, weight, output)) {
        launchKernel = aclrtlaunch_conv1d_and_silu_paged_bfloat16_t;
    } else if (EachXDtype(FP16, state, input, weight, output)) {
        launchKernel = aclrtlaunch_conv1d_and_silu_paged_float16_t;
    } else if (EachXDtype(FP32, state, input, weight, output)) {
        launchKernel = aclrtlaunch_conv1d_and_silu_paged_float;
    } else {
        throw std::runtime_error("conv: unsupported state dtype");
    }
    void *stateBase = static_cast<uint8_t *>(state.ptr) +
                      static_cast<size_t>(chanOffset) * (XDtypeBit(state.dtype) / 8);
    uint64_t tableRowStride;
    uint32_t tableColumns;
    GdnTableGeometry(stateIndices, tableRowStride, tableColumns);
    launchKernel(rt.aivNum, rt.stream, stateBase, input.ptr, weight.ptr, output.ptr,
                 static_cast<uint32_t>(input.shape[0]), channels, width, 1u, stateIndices.ptr,
                 state.stride[0], stateLayout, static_cast<uint32_t>(state.shape[0]),
                 cachedLens == nullptr ? nullptr : cachedLens->ptr, tableRowStride, tableColumns,
                 stateBlockSize, aligned ? 1u : 0u);
}

void XliteOpBetaDecay(XRuntime &rt, XTensor &b, XTensor &a, XTensor &A_log, XTensor &dt_bias,
                      XTensor &beta, XTensor &g, uint32_t bsz, uint32_t seqlen,
                      uint32_t num_v_heads)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // The kernel derives its zero-based UB layout (11 slots on fp16/bf16, 7 on
    // fp32) and its uint8 Level-0 repeat counts from num_v_heads; a wider head
    // count silently overflows the UB budget, so reject it before launch
    // (issue #69).
    if (num_v_heads > BETA_DECAY_MAX_V_HEADS) {
        throw std::runtime_error(
            std::string(__func__) + ": num_v_heads=" + std::to_string(num_v_heads) +
            " exceeds the supported envelope (num_v_heads <= " +
            std::to_string(BETA_DECAY_MAX_V_HEADS) +
            "); the fp16/bf16 UB layout peaks at 184320B at the corner (issue #69)");
    }
    if (g.dtype == FP32 && b.dtype != FP32) {
        if (a.dtype != b.dtype || beta.dtype != b.dtype ||
            (A_log.dtype != a.dtype && A_log.dtype != FP32) ||
            (dt_bias.dtype != a.dtype && dt_bias.dtype != FP32)) {
            throw std::runtime_error("native GDN gating: unsupported dtype combination");
        }
        KERNEL_PTR_TYPE(beta_decay_native) * kernel;
        if (b.dtype == BF16) {
            kernel = aclrtlaunch_beta_decay_native_bfloat16_t;
        } else if (b.dtype == FP16) {
            kernel = aclrtlaunch_beta_decay_native_float16_t;
        } else {
            throw std::runtime_error("native GDN gating: unsupported activation dtype");
        }
        kernel(rt.aivNum, rt.stream, b.ptr, a.ptr, A_log.ptr, dt_bias.ptr, beta.ptr, g.ptr, bsz,
               seqlen, num_v_heads, A_log.dtype == FP32, dt_bias.dtype == FP32);
        return;
    }
    if (!EachXDtype(a.dtype, b, A_log, dt_bias, beta, g)) {
        throw std::runtime_error("GDN gating requires matching dtypes or FP32 native gates");
    }
    KERNEL_PTR_TYPE(beta_decay) * launchKernel;
    if (EachXDtype(FP32, b, a)) {
        launchKernel = aclrtlaunch_beta_decay_float;
    } else if (EachXDtype(FP16, b, a)) {
        launchKernel = aclrtlaunch_beta_decay_float16_t;
    } else if (EachXDtype(BF16, b, a)) {
        launchKernel = aclrtlaunch_beta_decay_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(b) + XT_STR(a);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(rt.aivNum, rt.stream, b.ptr, a.ptr, A_log.ptr, dt_bias.ptr, beta.ptr, g.ptr, bsz,
                 seqlen, num_v_heads);
}

void XliteOpRmsNormSigmoidGate(XRuntime &rt, XTensor &in, XTensor &gate, const XTensor &norm,
                               XTensor &out, uint32_t headDim, float normEps)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if ((headDim != 64 && headDim != 128 && headDim != 256) ||
        headDim > RMS_NORM_SIGMOID_GATE_MAX_HEAD_DIM) {
        throw std::runtime_error("rms norm sigmoid gate: head_dim must be 64, 128 or 256");
    }
    if (in.shape.size() != 2 || in.shape[1] == 0 || in.shape[1] % headDim != 0 ||
        gate.shape != in.shape || out.shape != in.shape ||
        norm.shape != std::vector<size_t>{headDim}) {
        throw std::runtime_error(
            "rms norm sigmoid gate: expected matching [T, H*D] tensors and [D] weight");
    }
    if (!std::isfinite(normEps) || normEps <= 0.0f) {
        throw std::runtime_error("rms norm sigmoid gate: norm_eps must be finite and positive");
    }
    RequireContiguous(in, "rms norm sigmoid gate input");
    RequireContiguous(gate, "rms norm sigmoid gate gate");
    RequireContiguous(norm, "rms norm sigmoid gate weight");
    RequireContiguous(out, "rms norm sigmoid gate output");
    KERNEL_PTR_TYPE(rms_norm_sigmoid_gate) * launchKernel;
    if (EachXDtype(BF16, in, gate, norm, out)) {
        launchKernel = aclrtlaunch_rms_norm_sigmoid_gate_bfloat16_t;
    } else if (EachXDtype(FP16, in, gate, norm, out)) {
        launchKernel = aclrtlaunch_rms_norm_sigmoid_gate_float16_t;
    } else {
        throw std::runtime_error(
            "rms norm sigmoid gate: input/gate/weight/output must share BF16 or FP16 dtype");
    }
    const uint64_t rows = static_cast<uint64_t>(in.shape[0]) * (in.shape[1] / headDim);
    if (rows == 0) {
        return;
    }
    const uint32_t tileRows = std::min<uint32_t>(RMS_NORM_SIGMOID_GATE_TILE_ROWS, 4096 / headDim);
    uint32_t rowsPerTile = tileRows;
    if (rows <= 256) {
        rowsPerTile = 1;
    } else if (rows <= 768) {
        rowsPerTile = 8;
    }
    const uint32_t blocks =
        static_cast<uint32_t>(std::min<uint64_t>(rt.aivNum, DIV_ROUND_UP(rows, rowsPerTile)));
    launchKernel(blocks, rt.stream, in.ptr, gate.ptr, norm.ptr, out.ptr, rows, headDim, normEps);
}

void XliteOpSigmoidGateMul(XRuntime &rt, XTensor &attn, XTensor &gate, XTensor &out, XTensor *add)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (attn.shape.size() < 2 || gate.shape.size() < 2 || out.shape.size() < 2) {
        throw std::runtime_error(std::string(__func__) + ": attn/gate/out must be 2D");
    }
    if (attn.shape[0] != gate.shape[0] || attn.shape[0] != out.shape[0] ||
        attn.shape[1] != out.shape[1]) {
        throw std::runtime_error(std::string(__func__) + ": attn/gate/out shape mismatch");
    }
    if (gate.shape[1] != 1 && gate.shape[1] != attn.shape[1]) {
        throw std::runtime_error(std::string(__func__) +
                                 ": gate last dim must be 1 (broadcast) or match attn dim");
    }
    if (add != nullptr && (add->shape.size() != 2 || add->shape[0] != attn.shape[0] ||
                           add->shape[1] != attn.shape[1])) {
        throw std::runtime_error(std::string(__func__) + ": add must be 2D and match attn shape");
    }
    KERNEL_PTR_TYPE(sigmoid_gate_mul) * launchKernel;
    if (EachXDtype(FP16, attn, gate, out) && (add == nullptr || add->dtype == FP16)) {
        launchKernel = aclrtlaunch_sigmoid_gate_mul_float16_t;
    } else if (EachXDtype(BF16, attn, gate, out) && (add == nullptr || add->dtype == BF16)) {
        launchKernel = aclrtlaunch_sigmoid_gate_mul_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(attn) + XT_STR(gate) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    launchKernel(PickMinBlockNum(rt.aivNum, attn.shape[0]), rt.stream, attn.ptr, gate.ptr, out.ptr,
                 add != nullptr ? add->ptr : nullptr, static_cast<uint32_t>(attn.shape[0]),
                 static_cast<uint32_t>(attn.shape[1]), static_cast<uint32_t>(gate.shape[1]));
}

void XliteOpRecurrentGatedDeltaRulePaged(XRuntime &rt, XTensor &query, XTensor &key, XTensor &value,
                                         XTensor &beta, XTensor &g, XTensor &state, XTensor &out,
                                         XTensor *stateIndices, uint32_t batch, uint32_t kHeads,
                                         uint32_t vHeads, uint32_t kDim, uint32_t vDim,
                                         XTensor *cachedLens, uint32_t stateBlockSize, bool aligned)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (batch == 0 || kHeads == 0 || vHeads == 0 || vHeads % kHeads != 0 || kDim == 0 ||
        kDim > 128 || kDim % 16 != 0 || vDim == 0 || vDim > 128 || vDim % 64 != 0) {
        throw std::runtime_error("paged recurrent: unsupported dimensions/head grouping");
    }
    auto matrixMatches = [batch](const XTensor &t, uint32_t features) {
        return t.shape.size() == 2 && t.shape[0] == batch && t.shape[1] == features &&
               t.stride == std::vector<size_t>{features, 1};
    };
    if (!matrixMatches(query, kHeads * kDim) || !matrixMatches(key, kHeads * kDim) ||
        !matrixMatches(value, vHeads * vDim) || !matrixMatches(out, vHeads * vDim) ||
        !matrixMatches(beta, vHeads) || !matrixMatches(g, vHeads)) {
        throw std::runtime_error("paged recurrent: activation shape/stride mismatch");
    }
    if (state.shape.size() != 4 || state.shape[0] < 2 || state.shape[0] > UINT32_MAX ||
        state.shape[1] != vHeads || state.shape[2] != vDim || state.shape[3] != kDim ||
        state.stride.size() != 4 || state.stride[3] != 1 || state.stride[2] != kDim ||
        state.stride[1] != vDim * kDim ||
        state.stride[0] < static_cast<uint64_t>(vHeads) * vDim * kDim || stateIndices == nullptr) {
        throw std::runtime_error("paged recurrent: unsupported native page descriptor");
    }
    CheckGdnPageMetadata(*stateIndices, cachedLens, batch, stateBlockSize);
    if (g.dtype != query.dtype && g.dtype != FP32) {
        throw std::runtime_error("paged GDN: unsupported gate dtype");
    }
    if (state.dtype != query.dtype && state.dtype != FP32) {
        throw std::runtime_error("paged recurrent: unsupported state dtype");
    }
    KERNEL_PTR_TYPE(recurrent_gated_delta_rule_paged) * launchKernel;
    if (EachXDtype(FP32, query, key, value, beta, out)) {
        launchKernel = aclrtlaunch_recurrent_gated_delta_rule_paged_float;
    } else if (EachXDtype(FP16, query, key, value, beta, out)) {
        launchKernel = aclrtlaunch_recurrent_gated_delta_rule_paged_float16_t;
    } else if (EachXDtype(BF16, query, key, value, beta, out)) {
        launchKernel = aclrtlaunch_recurrent_gated_delta_rule_paged_bfloat16_t;
    } else {
        throw std::runtime_error("paged recurrent: unsupported activation dtype");
    }
    uint64_t tableRowStride;
    uint32_t tableColumns;
    GdnTableGeometry(*stateIndices, tableRowStride, tableColumns);
    launchKernel(std::min(rt.aivNum, batch * vHeads), rt.stream, query.ptr, key.ptr, value.ptr,
                 beta.ptr, g.ptr, state.ptr, out.ptr, stateIndices->ptr, batch, kHeads, vHeads,
                 kDim, vDim, state.stride[0], static_cast<uint32_t>(state.shape[0]),
                 state.dtype == FP32 ? 1u : 0u, 1.0f / sqrtf(static_cast<float>(kDim)),
                 cachedLens == nullptr ? nullptr : cachedLens->ptr, tableRowStride, tableColumns,
                 stateBlockSize, aligned ? 1u : 0u, g.dtype == FP32 ? 1u : 0u);
}

// KDA safe-gate decode: raw beta/gate sigmoid'd in-kernel, per-k decay,
// q/k L2-normed in-kernel. Raw inputs: beta [T, Hv], gate [T, Hk*K];
// aLog [Hk] / dtBias [Hk*K] are fp32 parameters.
void XliteOpRecurrentGatedDeltaRuleKdaPaged(
    XRuntime &rt, XTensor &query, XTensor &key, XTensor &value, XTensor &beta, XTensor &gate,
    XTensor &aLog, XTensor &dtBias, XTensor &state, XTensor &out, XTensor *stateIndices,
    uint32_t batch, uint32_t kHeads, uint32_t vHeads, uint32_t kDim, uint32_t vDim, float scale,
    float lowerBound, float normEps, XTensor *cachedLens, uint32_t stateBlockSize, bool aligned)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (batch == 0 || kHeads == 0 || vHeads == 0 || vHeads % kHeads != 0 || kDim == 0 ||
        kDim > 128 || kDim % 16 != 0 || vDim == 0 || vDim > 128 || vDim % 64 != 0) {
        throw std::runtime_error("KDA paged recurrent: unsupported dimensions/head grouping");
    }
    auto matrixMatches = [batch](const XTensor &t, uint32_t features) {
        return t.shape.size() == 2 && t.shape[0] == batch && t.shape[1] == features &&
               t.stride == std::vector<size_t>{features, 1};
    };
    if (!matrixMatches(query, kHeads * kDim) || !matrixMatches(key, kHeads * kDim) ||
        !matrixMatches(value, vHeads * vDim) || !matrixMatches(out, vHeads * vDim) ||
        !matrixMatches(beta, vHeads) || !matrixMatches(gate, kHeads * kDim)) {
        throw std::runtime_error("KDA paged recurrent: activation shape/stride mismatch");
    }
    if (gate.dtype != query.dtype) {
        throw std::runtime_error("KDA paged recurrent: gate dtype must match activation dtype");
    }
    if (aLog.dtype != FP32 || aLog.shape.size() != 1 || aLog.numel != kHeads ||
        dtBias.dtype != FP32 || dtBias.shape.size() != 1 || dtBias.numel != kHeads * kDim) {
        throw std::runtime_error("KDA paged recurrent: A_log/dt_bias must be fp32 [Hk]/[Hk*K]");
    }
    if (state.shape.size() != 4 || state.shape[0] < 2 || state.shape[0] > UINT32_MAX ||
        state.shape[1] != vHeads || state.shape[2] != vDim || state.shape[3] != kDim ||
        state.stride.size() != 4 || state.stride[3] != 1 || state.stride[2] != kDim ||
        state.stride[1] != vDim * kDim ||
        state.stride[0] < static_cast<uint64_t>(vHeads) * vDim * kDim || stateIndices == nullptr) {
        throw std::runtime_error("KDA paged recurrent: unsupported native page descriptor");
    }
    CheckGdnPageMetadata(*stateIndices, cachedLens, batch, stateBlockSize);
    if (state.dtype != query.dtype && state.dtype != FP32) {
        throw std::runtime_error("KDA paged recurrent: unsupported state dtype");
    }
    KERNEL_PTR_TYPE(recurrent_gated_delta_rule_kda_paged) * launchKernel;
    if (EachXDtype(FP32, query, key, value, beta, out)) {
        launchKernel = aclrtlaunch_recurrent_gated_delta_rule_kda_paged_float;
    } else if (EachXDtype(FP16, query, key, value, beta, out)) {
        launchKernel = aclrtlaunch_recurrent_gated_delta_rule_kda_paged_float16_t;
    } else if (EachXDtype(BF16, query, key, value, beta, out)) {
        launchKernel = aclrtlaunch_recurrent_gated_delta_rule_kda_paged_bfloat16_t;
    } else {
        throw std::runtime_error("KDA paged recurrent: unsupported activation dtype");
    }
    uint64_t tableRowStride;
    uint32_t tableColumns;
    GdnTableGeometry(*stateIndices, tableRowStride, tableColumns);
    launchKernel(std::min(rt.aivNum, batch * vHeads), rt.stream, query.ptr, key.ptr, value.ptr,
                 beta.ptr, gate.ptr, aLog.ptr, dtBias.ptr, state.ptr, out.ptr, stateIndices->ptr,
                 batch, kHeads, vHeads, kDim, vDim, state.stride[0],
                 static_cast<uint32_t>(state.shape[0]), state.dtype == FP32 ? 1u : 0u, scale,
                 lowerBound, normEps, cachedLens == nullptr ? nullptr : cachedLens->ptr,
                 tableRowStride, tableColumns, stateBlockSize, aligned ? 1u : 0u);
}

void XliteOpEinsumMhtHdtMhd(XRuntime &rt, XTensor &mht, XTensor &hdt, XTensor &mhd, uint32_t m,
                            uint32_t h, uint32_t t, uint32_t d, int T, int D)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    const bool weightNZ = hdt.nz;
    KERNEL_PTR_TYPE(einsum_mht_hdt_mhd) * launchKernel;
    if (EachXDtype(FP16, mht, hdt, mhd)) {
        launchKernel = aclrtlaunch_einsum_mht_hdt_mhd_float16_t;
    } else if (EachXDtype(BF16, mht, hdt, mhd)) {
        launchKernel = aclrtlaunch_einsum_mht_hdt_mhd_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(mht) + XT_STR(hdt) + XT_STR(mhd);
        throw std::runtime_error(err_str + "not supported!");
    }
    uint64_t swizzle = rt.defaultMatmulSwizzle;
    if (!rt.disableSwizzleTable) {
        XlitePickSwizzle(d, t, &swizzle);
    }
    launchKernel(rt.aicNum, rt.stream, mht.ptr, hdt.ptr, mhd.ptr, m, h, t, d,
                 MATMUL_M0_N0_K0_DEFAULT_VALUE, MATMUL_M0_N0_K0_DEFAULT_VALUE,
                 MATMUL_M0_N0_K0_DEFAULT_VALUE, weightNZ, swizzle, T, D);
}

void XliteOpEinsumMhtHtdMhd(XRuntime &rt, XTensor &mht, XTensor &htd, XTensor &mhd, uint32_t m,
                            uint32_t h, uint32_t t, uint32_t d, int T, int D)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    const bool weightNZ = htd.nz;
    KERNEL_PTR_TYPE(einsum_mht_htd_mhd) * launchKernel;
    if (EachXDtype(FP16, mht, htd, mhd)) {
        launchKernel = aclrtlaunch_einsum_mht_htd_mhd_float16_t;
    } else if (EachXDtype(BF16, mht, htd, mhd)) {
        launchKernel = aclrtlaunch_einsum_mht_htd_mhd_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(mht) + XT_STR(htd) + XT_STR(mhd);
        throw std::runtime_error(err_str + "not supported!");
    }
    uint64_t swizzle = rt.defaultMatmulSwizzle;
    if (!rt.disableSwizzleTable) {
        XlitePickSwizzle(d, t, &swizzle);
    }
    launchKernel(rt.aicNum, rt.stream, mht.ptr, htd.ptr, mhd.ptr, m, h, t, d,
                 MATMUL_M0_N0_K0_DEFAULT_VALUE, MATMUL_M0_N0_K0_DEFAULT_VALUE,
                 MATMUL_M0_N0_K0_DEFAULT_VALUE, weightNZ, swizzle, T, D);
}

void XliteOpUnpackActivation(XRuntime &rt, XTensor &input, XTensor &output)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (input.dtype == INT8 && input.shape.size() == 2 && input.shape[1] % 2 == 0) {
        // The k_pad-scaled UB layout (11 x rows x k_pad bytes at rows=1) must
        // fit the usable UB for every k the launch accepts; wider rows would
        // silently overflow (the device assert is compiled out under NDEBUG).
        const uint64_t kPad = ROUND_UP(input.shape[1], 256);
        if (kPad > UnpackMaxRowBytes(rt.hw.ubSize)) {
            throw std::runtime_error(
                std::string(__func__) + ": k (=shape[1]) " + std::to_string(input.shape[1]) +
                " exceeds the UB layout bound " + std::to_string(UnpackMaxRowBytes(rt.hw.ubSize)));
        }
        // Task count mirrors the kernel's packing; the core cap is left to PickMinBlockNum.
        const uint64_t chunkBytes = UnpackChunkBytes(rt.hw.ubSize);
        const uint64_t tasks =
            UNPACK_CHUNK_ELIGIBLE(chunkBytes, input.shape[1])
                ? DIV_ROUND_UP(input.shape[0], UNPACK_ROWS_PER_CHUNK(chunkBytes, input.shape[1]))
                : input.shape[0];
        aclrtlaunch_unpack_activation_int8_t(PickMinBlockNum(rt.aivNum, tasks), rt.stream,
                                             input.ptr, output.ptr, input.shape[0], input.shape[1]);
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(input) + XT_STR(output);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpHcAct(XRuntime &rt, XTensor &mixes, const XTensor &hcScale, const XTensor &hcBase,
                  XTensor &post, XTensor &comb, uint32_t hcMult, float eps, uint32_t sinkhornIters,
                  bool headOnly, XTensor &xResid, XTensor &output)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    // head mode: hcBase is [hcMult] (pre bias only); attn/ffn is [(2+hcMult)*hcMult].
    if (!headOnly) {
        headOnly = (hcBase.numel == hcMult);
    }
    // All operands fp32. In head mode post/comb are empty XTensor() (kernel skips them).
    if (headOnly) {
        if (!EachXDtype(FP32, mixes, hcBase) || hcScale.dtype != FP32) {
            std::string err_str = DBG_PREFIX + XT_STR(mixes) + XT_STR(hcScale) + XT_STR(hcBase);
            throw std::runtime_error(err_str + " (head) must all be FP32!");
        }
    } else if (!EachXDtype(FP32, mixes, hcBase, post, comb) || hcScale.dtype != FP32) {
        std::string err_str = DBG_PREFIX + XT_STR(mixes) + XT_STR(hcScale) + XT_STR(hcBase) +
                              XT_STR(post) + XT_STR(comb);
        throw std::runtime_error(err_str + " must all be FP32!");
    }
    // Pre-merge: y[m, hidden] = sum_h pre[h]*x[m,h,hidden]. bf16 I/O, folded into the kernel.
    if (xResid.dtype != BF16 || output.dtype != BF16) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(xResid) + XT_STR(output) +
                                 " (merge) must be BF16!");
    }

    // Gather Level-2 masks lower to AscendCUtils::SetMask<float>(hcMult); hcMult == 8 hits
    // the len == typeLen special case and becomes a full mask, so the gathers would collect
    // 64 lanes instead of 8. Routed configs use hcMult == 4; reject the special-case value.
    if (hcMult == 8) {
        throw std::runtime_error(DBG_PREFIX +
                                 "hcMult == 8 hits the SetMask full-mask special case");
    }

    uint32_t m = mixes.shape[0];
    uint32_t hidden = output.shape[1];
    aclrtlaunch_hc_act_float(PickMinBlockNum(rt.aivNum, m), rt.stream, mixes.ptr, hcBase.ptr,
                             post.ptr, comb.ptr, hcScale.ptr, m, hcMult, eps, sinkhornIters,
                             headOnly ? 1u : 0u, 1u /*preSum*/, nullptr /*pre*/, xResid.ptr,
                             output.ptr, hidden);
}

void XliteOpHcPost(XRuntime &rt, XTensor &x, XTensor &post, XTensor &comb, XTensor &residual,
                   XTensor &y, uint32_t m, uint32_t hcMult, uint32_t hidden)
{
    if (IsDummyRuntime(rt) || x.numel == 0) {
        return;
    }
    if (x.dtype == BF16 && post.dtype == FP32 && comb.dtype == FP32 && residual.dtype == BF16 &&
        y.dtype == BF16) {
        // hc_post stages the H residual streams as UB rows at a dTile (= min(hidden, 2048))
        // element stride: a non-32B row stride misaligns the UB row base (DataCopyPad needs
        // 32B-aligned) and aborts with 507035. The issue #53 row contract is enforced uniformly.
        if (hidden * (XDtypeBit(x.dtype) / 8) % UB_BLOCK_SIZE != 0) {
            throw std::runtime_error(std::string(__func__) + ": hidden (" + std::to_string(hidden) +
                                     ") * sizeof(" + XDtypeStr(x.dtype) +
                                     ") must be a 32B multiple for the hc_post row addressing, "
                                     "i.e. hidden must be a multiple of " +
                                     std::to_string(UB_BLOCK_SIZE / (XDtypeBit(x.dtype) / 8)) +
                                     " elements; a misaligned row violates the 32B row contract "
                                     "(UB staging misalignment and device abort 507035 when hidden "
                                     "< 2048, issue #53)");
        }
        aclrtlaunch_hc_post_bfloat16_t(PickMinBlockNum(rt.aivNum, m), rt.stream, x.ptr, post.ptr,
                                       comb.ptr, residual.ptr, y.ptr, m, hcMult, hidden);
    } else {
        std::string err_str =
            DBG_PREFIX + XT_STR(x) + XT_STR(post) + XT_STR(comb) + XT_STR(residual) + XT_STR(y);
        throw std::runtime_error(err_str + "not supported!");
    }
}

void XliteOpHcSplitSinkhorn(XRuntime &rt, XTensor &mixes, const XTensor &hcScale,
                            const XTensor &hcBase, XTensor &pre, XTensor &post, XTensor &comb,
                            uint32_t hcMult, float eps, uint32_t sinkhornIters, bool headOnly)
{
    if (IsDummyRuntime(rt) || mixes.numel == 0) {
        return;
    }
    // hc_split_sinkhorn has no head path: hcBase is always [(2+hcMult)*hcMult] (attn/ffn),
    // all of pre/post/comb run, and the kernel runs with headOnly=0.
    (void)headOnly;
    if (!EachXDtype(FP32, mixes, hcBase, post, comb, pre) || hcScale.dtype != FP32) {
        std::string err_str = DBG_PREFIX + XT_STR(mixes) + XT_STR(hcScale) + XT_STR(hcBase) +
                              XT_STR(post) + XT_STR(comb) + XT_STR(pre);
        throw std::runtime_error(err_str + " must all be FP32!");
    }

    uint32_t m = mixes.shape[0];
    // hc_split_sinkhorn is hc_act with preSum=0: the gate/post/comb paths are shared, and the
    // pre gate is written to GM (the merge is done out-of-kernel by hc_pre).  xResid/yOut are
    // unused (null), hidden=0.
    aclrtlaunch_hc_act_float(PickMinBlockNum(rt.aivNum, m), rt.stream, mixes.ptr, hcBase.ptr,
                             post.ptr, comb.ptr, hcScale.ptr, m, hcMult, eps, sinkhornIters,
                             0u /*headOnly*/, 0u /*preSum*/, pre.ptr /*pre*/, nullptr /*xResid*/,
                             nullptr /*yOut*/, 0u);
}

void XliteOpHcPre(XRuntime &rt, XTensor &xResid, const XTensor &pre, XTensor &output, uint32_t m,
                  uint32_t hcMult, uint32_t hidden)
{
    if (IsDummyRuntime(rt) || xResid.numel == 0) {
        return;
    }
    // Merge: y[m, hidden] = sum_h pre[h]*x[m,h,hidden]. bf16 I/O, pre is fp32 from GM.
    if (xResid.dtype != BF16 || output.dtype != BF16 || pre.dtype != FP32) {
        std::string err_str = DBG_PREFIX + XT_STR(xResid) + XT_STR(pre) + XT_STR(output);
        throw std::runtime_error(err_str + " (merge) must be BF16 (x,y) / FP32 (pre)!");
    }
    aclrtlaunch_hc_pre_bfloat16_t(PickMinBlockNum(rt.aivNum, m), rt.stream, pre.ptr, xResid.ptr,
                                  output.ptr, m, hcMult, hidden);
}

void XliteOpHcPreFused(XRuntime &rt, XTensor &x, const XTensor &hcFn, const XTensor &hcScale,
                       const XTensor &hcBase, XTensor &post, XTensor &comb, XTensor &output,
                       uint32_t hcMult, float normEps, float hcEps, uint32_t sinkhornIters,
                       uint32_t mergeMode, const XTensor *pre, const XTensor &preMix)
{
    if (x.numel == 0) {
        return;
    }
    if (hcMult == 0 || x.shape.size() != 2) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(x) +
                                 " must be 2-D [m, hcMult*hidden] with hcMult > 0!");
    }
    const uint32_t m = x.shape[0];
    const uint32_t hcDim = x.shape[1];
    // hc_act's gather Level-2 masks lower to AscendCUtils::SetMask<float>(hcMult);
    // hcMult == 8 hits the len == typeLen special case and becomes a full mask, so the
    // gathers would collect 64 lanes instead of 8. Routed configs use hcMult == 4.
    if (hcMult > 7) {
        throw std::runtime_error(DBG_PREFIX + "hcMult must be in [1, 7] (hcMult == 8 hits the "
                                              "SetMask full-mask special case)");
    }
    if (hcDim % hcMult != 0) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(x) +
                                 " shape[1] must be a multiple of hcMult!");
    }
    if (mergeMode > 2) {
        throw std::runtime_error(DBG_PREFIX + "mergeMode must be 0 (split pre out), 1 (in-kernel "
                                              "pre merge) or 2 (external preMix merge)");
    }
    // head mode: hcFn is [hcMult, hcDim] (hc_head weight); attn/ffn is
    // [(2 + hcMult) * hcMult, hcDim]. Same derivation as the hc_act model path.
    const uint32_t mixHc = hcFn.shape[0];
    const bool headOnly = mixHc == hcMult;
    const bool doMerge = mergeMode != 0;
    const bool writePre = mergeMode != 1;

    // Dtype path (matches the composed chain): x bf16 (norm in / merge I/O); hcFn /
    // hcScale / hcBase / post / comb / pre / preMix fp32; output bf16 (merge).
    if (x.dtype != BF16) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(x) + " must be BF16!");
    }
    if (!EachXDtype(FP32, hcFn, hcScale, hcBase)) {
        std::string err_str = DBG_PREFIX + XT_STR(hcFn) + XT_STR(hcScale) + XT_STR(hcBase);
        throw std::runtime_error(err_str + " must all be FP32!");
    }
    if (!headOnly &&
        (post.ptr == nullptr || comb.ptr == nullptr || !EachXDtype(FP32, post, comb))) {
        std::string err_str = DBG_PREFIX + XT_STR(post) + XT_STR(comb);
        throw std::runtime_error(err_str + " must all be non-empty FP32!");
    }
    if (mergeMode == 0 && (pre == nullptr || pre->ptr == nullptr)) {
        throw std::runtime_error(DBG_PREFIX + "mergeMode 0 needs an FP32 pre output tensor");
    }
    if (pre != nullptr && pre->ptr != nullptr && pre->dtype != FP32) {
        throw std::runtime_error(DBG_PREFIX + "pre (mergeMode 0/2) must be FP32");
    }
    if (mergeMode == 2 && (preMix.ptr == nullptr || preMix.dtype != FP32)) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(preMix) +
                                 " (mergeMode 2) must be FP32 routing weights");
    }
    if (doMerge && (output.ptr == nullptr || output.dtype != BF16)) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(output) + " (merge) must be BF16!");
    }

    // Keep the AIC matmul tiling identical to XliteOpMatmul so the fused kernel never
    // changes matmul's tiling policy (and the mixes stay bitwise-equal to the chain:
    // same k0 -> same L0C accumulation order). nLoop == 1 is required by the per-tile
    // pipeline: one tile must cover a whole mixes row (PickMatmulTiling's n0 floors at
    // 64 >= mixHc for every hcMult <= 7 shape, so this never triggers in practice).
    uint64_t m0 = MATMUL_M0_N0_K0_DEFAULT_VALUE;
    uint64_t n0 = MATMUL_M0_N0_K0_DEFAULT_VALUE;
    uint64_t k0 = MATMUL_M0_N0_K0_DEFAULT_VALUE;
    uint32_t aicLaunch;
    PickMatmulTiling(rt.hw.aicNum, rt.hw.l0cBytes, rt.hw.biasBufBytes, rt.hw.deqBufBytes, m, mixHc,
                     hcDim, XDtypeBit(hcFn.dtype), false, false, m0, n0, k0, aicLaunch);
    // m > 32 keeps PickMatmulTiling's tiling verbatim (bitwise vs the chain: same
    // k0 -> same L0C accumulation order); the m <= 32 path below overrides m0/n0 and
    // split-K re-associates the k-sum (tolerance vs bitwise, see the UT). The launch
    // is the FULL AIC/AIV grid regardless of the tile count: the kernel's two SyncAll
    // barriers count the whole core array (a partial-grid launch hangs the barrier),
    // and the norm/act phases spread rows across every AIV instead of scaling with
    // mTiles.
    aicLaunch = rt.aicNum;
    // Decode split-K: for a single m-tile (m <= 32) the GEMM is bound by the per-AIC
    // B-matrix DMA + k-loop pipeline latency (~50us at hcDim=16384 for ANY k0).
    // Split the K range across splitK AICs (one slice each; the AIV act sums the
    // per-slice partials): the per-AIC B traffic and k-step count shrink
    // proportionally. Changes the fp32 k-accumulation order vs the single-slice GEMM
    // -> tolerance vs bitwise for these shapes (see the UT). Large m keeps the
    // single-slice path (throughput-bound, bitwise vs the chain).
    uint32_t splitK = 1;
    if (m <= 32) {
        // n0 stays >= 64: the B Nd2Nz fractal footprint is
        // ceil(n/16) * nActualBlockPad * kRem * 4B (= 32KB at n=24/kRem=128), so the
        // l1BTile (n0 * k4Tile * 4B) underflows at n0=32. L1 at m0=32/n0=64/k0=32:
        // A 2*32KB + B 2*32KB (ping-pong), within the default tiling budget.
        m0 = 32;
        n0 = 64;
        // k0 stays 32 (deep-k tilings trip 507057 in the hand-rolled Matmul); the
        // split-K latency win comes from the per-AIC kLoop shrinking to kSlice/32.
        // Cap the slices so each keeps a multi-tile k range (per-slice pipeline
        // amortization) and fits the AIC array; the re-derivation normalizes splitK
        // so every slice is non-empty (the kernel relies on that host contract).
        splitK = static_cast<uint32_t>(
            std::min<uint64_t>(rt.aicNum, std::max<uint64_t>(2ULL, hcDim / 1024)));
        const uint64_t kSlice = DIV_ROUND_UP(hcDim, (uint64_t)splitK);
        splitK = static_cast<uint32_t>(DIV_ROUND_UP(hcDim, kSlice));
        // AICs beyond splitK join the barriers without slicing.
    }
    if (DIV_ROUND_UP(mixHc, n0) != 1) {
        throw std::runtime_error(DBG_PREFIX + "hc_pre_fused requires n0 (" + std::to_string(n0) +
                                 ") >= mixHc (" + std::to_string(mixHc) +
                                 ") so one matmul tile covers a whole mixes row");
    }

    // Inter-stage workspaces (same fp32 xNorm/mixes footprint the composed chain
    // materializes): AIV norm -> fp32 ws -> AIC GEMM -> fp32 ws -> AIV act. In split-K
    // mode the kernel ABI budget is fixed, so the per-slice fp32 partials are carved
    // from the tail of mixesWs (final mixes rows [0, m), partials rows
    // [m, (1+splitK)*m)) -- the kernel derives the partials base from the encoded
    // splitK.
    XTensor &xNormWs = rt.GetTensor({m, hcDim}, FP32, DBG_LOC);
    XTensor &mixesWs = rt.GetTensor({(splitK > 1 ? splitK + 1 : 1) * m, mixHc}, FP32, DBG_LOC);
    // mergeMode 2 scratch for the sinkhorn pre when the caller doesn't keep it
    // (mirrors ForwardHcPre's throwaway preSink).
    const bool preGiven = pre != nullptr && pre->ptr != nullptr;
    const bool preScratch = writePre && !preGiven;
    XTensor *preSink = nullptr;
    if (preScratch) {
        preSink = &rt.GetTensor({m, hcMult}, FP32, DBG_LOC);
    }
    if (IsDummyRuntime(rt)) {
        // Accounted, not launched: the pool-sizing dummy pass only measures
        // maxUsedSize (InitTensorPoolFor sizes the fixed arena from it), so these
        // workspaces must be measured here — dropping them under-sizes the HC
        // model pool (xNorm alone is m*hcDim*4B) and real prefill peaks would
        // throw "no free tensor". PutTensor order mirrors the launch path.
        if (preSink != nullptr) {
            rt.PutTensor(*preSink);
        }
        rt.PutTensor(mixesWs);
        rt.PutTensor(xNormWs);
        return;
    }
    // De-nested for clang-tidy (readability-avoid-nested-conditional-operator).
    XTensor const *preSel = preGiven ? pre : preSink;
    const XTensor *preOut = writePre ? preSel : nullptr;

    // splitK rides m0's high bits (the kernel ABI delivers a fixed arg budget; see the
    // kernel Init comment). The kernel decodes m0 &= 0xffff.
    const uint64_t m0Enc = m0 | (static_cast<uint64_t>(splitK) << 16);
    aclrtlaunch_hc_pre_fused_bfloat16_t(
        aicLaunch, rt.stream, x.ptr, hcFn.ptr, hcScale.ptr, hcBase.ptr, xNormWs.ptr, mixesWs.ptr,
        headOnly ? nullptr : post.ptr, headOnly ? nullptr : comb.ptr,
        writePre ? preOut->ptr : nullptr, mergeMode == 2 ? preMix.ptr : nullptr,
        doMerge ? output.ptr : nullptr, m, mixHc, hcDim, hcMult, normEps, hcEps, sinkhornIters,
        mergeMode, m0Enc, n0, k0);

    if (preSink != nullptr) {
        rt.PutTensor(*preSink);
    }
    rt.PutTensor(mixesWs);
    rt.PutTensor(xNormWs);
}

// Empty-kernel launch-overhead probes
uint32_t XliteOpBenchEmpty(XRuntime &rt, const std::string &variant, uint32_t blockNum)
{
    if (IsDummyRuntime(rt)) {
        return 0;
    }
    if (variant == "aiv") {
        blockNum = (blockNum == 0 || blockNum > rt.aivNum) ? rt.aivNum : blockNum;
        aclrtlaunch_bench_aiv(blockNum, rt.stream, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                              0, 0, 0, 0, BENCH_OP_EMPTY);
    } else if (variant == "aic") {
        blockNum = (blockNum == 0 || blockNum > rt.aicNum) ? rt.aicNum : blockNum;
        aclrtlaunch_bench_aic(blockNum, rt.stream, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                              0, 0, 0, 0, BENCH_OP_EMPTY);
    } else if (variant == "mix") {
        blockNum = (blockNum == 0 || blockNum > rt.aicNum) ? rt.aicNum : blockNum;
        aclrtlaunch_bench_mix(blockNum, rt.stream, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                              0, 0, 0, 0, BENCH_OP_EMPTY);
    } else {
        throw std::runtime_error("bench_empty: unknown variant '" + variant +
                                 "', expected 'aiv', 'aic', or 'mix'");
    }
    return blockNum;
}

// Scalar micro-benchmark launches
uint32_t XliteOpBenchScalar(XRuntime &rt, const std::string &variant, XTensor &out, double seed,
                            uint32_t iters, uint32_t blockNum)
{
    if (IsDummyRuntime(rt)) {
        return 0;
    }
    const std::string suffix = variant.size() > 4 ? variant.substr(variant.size() - 4) : "";
    const bool aiv = suffix == "_aiv";
    const bool aic = suffix == "_aic";
    if (!aiv && !aic) {
        throw std::runtime_error("bench_scalar: unknown variant '" + variant +
                                 "', expected '<op>_aiv' or '<op>_aic'");
    }
    const std::string opStr = variant.substr(0, variant.size() - 4);
    const enum XDtype dtype = (opStr == "fadd") ? FP32 : INT32;
    if (out.dtype != dtype || out.numel < 1) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(out) +
                                 "scalar bench expects a 1-element tensor of dtype " +
                                 XDtypeStr(dtype));
    }
    if (opStr == "div" && seed == 0) {
        throw std::runtime_error("scalar_div: seed (divisor) must not be 0");
    }
    if (opStr == "add_unroll4" && iters % 4 != 0) {
        throw std::runtime_error("scalar_add_unroll4: iters must be divisible by 4");
    }
    const uint32_t coreNum = aiv ? rt.aivNum : rt.aicNum;
    blockNum = (blockNum == 0 || blockNum > coreNum) ? 1 : blockNum;
    // seed crosses host->device as a uint32_t bit pattern (see microbench.h);
    // fadd carries the float's bits.
    uint32_t seedArg;
    if (opStr == "fadd") {
        float f = static_cast<float>(seed);
        union {
            uint32_t u;
            float f;
        } cv;
        cv.f = f;
        seedArg = cv.u;
    } else {
        seedArg = static_cast<uint32_t>(seed);
    }
    uint32_t op;
    if (opStr == "add") {
        op = BENCH_OP_SCALAR_ADD;
    } else if (opStr == "xor") {
        op = BENCH_OP_SCALAR_XOR;
    } else if (opStr == "mul") {
        op = BENCH_OP_SCALAR_MUL;
    } else if (opStr == "div") {
        op = BENCH_OP_SCALAR_DIV;
    } else if (opStr == "fadd") {
        op = BENCH_OP_SCALAR_FADD;
    } else if (opStr == "add_unroll4") {
        op = BENCH_OP_SCALAR_ADD_UNROLL4;
    } else {
        throw std::runtime_error("bench_scalar: unknown op '" + opStr + "'");
    }
    if (aiv) {
        aclrtlaunch_bench_aiv(blockNum, rt.stream, out.ptr, nullptr, nullptr, nullptr, nullptr,
                              seedArg, 0, 0, 0, iters, op);
    } else {
        aclrtlaunch_bench_aic(blockNum, rt.stream, out.ptr, nullptr, nullptr, nullptr, nullptr,
                              seedArg, 0, 0, 0, iters, op);
    }
    return blockNum;
}

#ifdef MICROBENCH_TIMED
// Timed scalar micro-benchmark dispatch
uint32_t XliteOpBenchTimed(XRuntime &rt, const std::string &variant, XTensor &out, XTensor &ticks,
                           double seed, uint32_t iters, uint32_t blockNum)
{
    if (IsDummyRuntime(rt)) {
        return 0;
    }
    if (ticks.dtype != INT64 || ticks.numel < 3) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(ticks) +
                                 "bench_timed expects an INT64 ticks tensor with >= 3 elements");
    }
    const std::string suffix = variant.size() > 4 ? variant.substr(variant.size() - 4) : "";
    const bool aiv = suffix == "_aiv";
    const bool aic = suffix == "_aic";
    if (!aiv && !aic) {
        throw std::runtime_error("bench_timed: unknown variant '" + variant +
                                 "', expected '<op>_aiv' or '<op>_aic'");
    }
    const std::string opStr = variant.substr(0, variant.size() - 4);
    const enum XDtype dtype = (opStr == "fadd") ? FP32 : INT32;
    if (out.dtype != dtype || out.numel < 1) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(out) +
                                 "scalar bench expects a 1-element tensor of dtype " +
                                 XDtypeStr(dtype));
    }
    if (opStr == "div" && seed == 0) {
        throw std::runtime_error("scalar_div: seed (divisor) must not be 0");
    }
    if (opStr == "add_unroll4" && iters % 4 != 0) {
        throw std::runtime_error("scalar_add_unroll4: iters must be divisible by 4");
    }
    {
        const uint32_t coreNum = aiv ? rt.aivNum : rt.aicNum;
        blockNum = (blockNum == 0 || blockNum > coreNum) ? 1 : blockNum;
    }
    uint32_t seedArg;
    if (opStr == "fadd") {
        float f = static_cast<float>(seed);
        union {
            uint32_t u;
            float f;
        } cv;
        cv.f = f;
        seedArg = cv.u;
    } else {
        seedArg = static_cast<uint32_t>(seed);
    }
    uint32_t op;
    if (opStr == "add") {
        op = BENCH_OP_SCALAR_ADD_TIMED;
    } else if (opStr == "xor") {
        op = BENCH_OP_SCALAR_XOR_TIMED;
    } else if (opStr == "mul") {
        op = BENCH_OP_SCALAR_MUL_TIMED;
    } else if (opStr == "div") {
        op = BENCH_OP_SCALAR_DIV_TIMED;
    } else if (opStr == "fadd") {
        op = BENCH_OP_SCALAR_FADD_TIMED;
    } else if (opStr == "add_unroll4") {
        op = BENCH_OP_SCALAR_ADD_UNROLL4_TIMED;
    } else {
        throw std::runtime_error("bench_timed: unknown op '" + opStr + "'");
    }
    if (aiv) {
        aclrtlaunch_bench_aiv(blockNum, rt.stream, out.ptr, nullptr, nullptr, nullptr, ticks.ptr,
                              seedArg, 0, 0, 0, iters, op);
    } else {
        aclrtlaunch_bench_aic(blockNum, rt.stream, out.ptr, nullptr, nullptr, nullptr, ticks.ptr,
                              seedArg, 0, 0, 0, iters, op);
    }
    return blockNum;
}

// MTE memory micro-benchmark dispatch
uint32_t XliteOpBenchMte(XRuntime &rt, const std::string &variant, const XTensor &src, XTensor &dst,
                         XTensor &ticks, uint64_t bytes, uint32_t iters, uint32_t blockNum)
{
    if (IsDummyRuntime(rt)) {
        return 0;
    }
    const std::string suffix = variant.size() > 4 ? variant.substr(variant.size() - 4) : "";
    if (suffix != "_aiv") {
        throw std::runtime_error("bench_mte: unknown variant '" + variant +
                                 "', expected '<op>_aiv' with op in read / write / copy / chase");
    }
    const std::string op = variant.substr(0, variant.size() - 4);
    const bool readOp = op == "read";
    const bool writeOp = op == "write";
    const bool copyOp = op == "copy";
    const bool chaseOp = op == "chase";
    if (!readOp && !writeOp && !copyOp && !chaseOp) {
        throw std::runtime_error("bench_mte: unknown op '" + op + "'");
    }
    if (iters < 1) {
        throw std::runtime_error("bench_mte: iters must be >= 1");
    }
    if (bytes == 0 || bytes % 32 != 0 || (chaseOp && bytes % 64 != 0)) {
        throw std::runtime_error(
            "bench_mte: bytes must be a non-zero multiple of 32 (64 for chase)");
    }
    // A dependent chain has no parallelism to exploit, so chase always runs on
    // one block; the streaming variants grid-stride the working set over the
    // launched blocks (0 = all AIV blocks).
    blockNum = chaseOp ? 1 : ((blockNum == 0 || blockNum > rt.aivNum) ? rt.aivNum : blockNum);
    // Ticks / acc outputs are strided BENCH_MTE_STRIDE (64B) per block: scalar
    // GM stores from different cores sharing a 64B line race line-granularly
    // (microbench.h BENCH_MTE_STRIDE). 64B = 8 int64 = 16 int32 elements.
    if (ticks.dtype != INT64 || ticks.numel < 8 * blockNum) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(ticks) +
                                 "bench_mte expects an INT64 ticks tensor with >= 8 * block_num "
                                 "elements (64B per block)");
    }
    // Keep in sync with BENCH_MTE_TILE (UB_SIZE / 2) in csrc/kernels/microbench.h:
    // write fills a single UB tile from src before streaming it out.
    const uint64_t tileBytes = 98304;
    const uint64_t srcNeed = writeOp ? (bytes < tileBytes ? bytes : tileBytes) : bytes;
    if (src.dtype != INT8 || src.numel < srcNeed) {
        std::string err_str = DBG_PREFIX + XT_STR(src);
        throw std::runtime_error(err_str + "bench_mte expects an INT8 src with >= " +
                                 std::to_string(srcNeed) + " elements (" + op + ")");
    }
    if (readOp || chaseOp) {
        if (dst.dtype != INT32 || dst.numel < 16 * blockNum) {
            std::string err_str = DBG_PREFIX + XT_STR(dst);
            throw std::runtime_error(err_str + "bench_mte " + op +
                                     " expects an INT32 dst with >= 16 * block_num elements "
                                     "(acc word at 64B stride per block)");
        }
    } else if (dst.dtype != INT8 || dst.numel < bytes) {
        std::string err_str = DBG_PREFIX + XT_STR(dst);
        throw std::runtime_error(err_str + "bench_mte " + op +
                                 " expects an INT8 dst with >= bytes elements");
    }
    uint32_t benchOp;
    if (readOp) {
        benchOp = BENCH_OP_MTE_READ;
    } else if (writeOp) {
        benchOp = BENCH_OP_MTE_WRITE;
    } else if (copyOp) {
        benchOp = BENCH_OP_MTE_COPY;
    } else {
        benchOp = BENCH_OP_MTE_CHASE;
    }
    // p0=src, p1=dst, ticks, sz0=bytes
    aclrtlaunch_bench_aiv(blockNum, rt.stream, src.ptr, dst.ptr, nullptr, nullptr, ticks.ptr, 0,
                          bytes, 0, 0, iters, benchOp);
    return blockNum;
}

// Vector-op micro-benchmarks
uint32_t XliteOpBenchVec(XRuntime &rt, const std::string &variant, const XTensor &src, XTensor &out,
                         XTensor &ticks, uint64_t elems, uint32_t iters, uint32_t blockNum)
{
    if (IsDummyRuntime(rt)) {
        return 0;
    }
    const std::string suffix = variant.size() > 4 ? variant.substr(variant.size() - 4) : "";
    if (suffix != "_aiv") {
        throw std::runtime_error("bench_vec: unknown variant '" + variant +
                                 "', expected '<op>_aiv' with op in add_f32 / mul_f32 / add_i32 / "
                                 "add_f16 / sqrt_f32 / exp_f32");
    }
    const std::string op = variant.substr(0, variant.size() - 4);
    const bool addF32 = op == "add_f32";
    const bool mulF32 = op == "mul_f32";
    const bool addI32 = op == "add_i32";
    const bool addF16 = op == "add_f16";
    const bool sqrtF32 = op == "sqrt_f32";
    const bool expF32 = op == "exp_f32";
    if (!addF32 && !mulF32 && !addI32 && !addF16 && !sqrtF32 && !expF32) {
        throw std::runtime_error("bench_vec: unknown op '" + op + "'");
    }
    const XDtype dtype = addF16 ? FP16 : (addI32 ? INT32 : FP32);
    const uint64_t itemBytes = addF16 ? 2 : 4;
    if (iters < 1) {
        throw std::runtime_error("bench_vec: iters must be >= 1");
    }
    // Whole 256B repeats only: the kernels run with a full mask and no tail
    // handling. Keep in sync with VECTOR_MAX_BYTESIZE in csrc/kernels/microbench.h.
    const uint64_t quantum = 256 / itemBytes;
    if (elems == 0 || elems % quantum != 0) {
        throw std::runtime_error("bench_vec: elems must be a non-zero multiple of " +
                                 std::to_string(quantum) + " (" + op + ")");
    }
    // UB budget (microbench.h): dst + cst (2 * bytes) plus the transcendental scratch tile
    // (BENCH_VEC_TMP_BYTES = 255 * 256) must fit in the 196608B UB. Binary variants never
    // touch the scratch tile, but one uniform cap keeps the kernel/host/Python contract simple.
    const uint64_t bytes = elems * itemBytes;
    if (2 * bytes + 65280 > 196608) {
        throw std::runtime_error("bench_vec: elems too large for UB - max 16384 at 4B dtypes, "
                                 "32768 at 2B (" +
                                 op + ")");
    }
    // Every block runs the same chain (per-core throughput probe); each block
    // copies its dst to a disjoint out region (>= 256B, 64B aligned) and its
    // ticks to its own 64B line (BENCH_MTE_STRIDE contract).
    blockNum = (blockNum == 0 || blockNum > rt.aivNum) ? rt.aivNum : blockNum;
    if (ticks.dtype != INT64 || ticks.numel < 8 * blockNum) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(ticks) +
                                 "bench_vec expects an INT64 ticks tensor with >= 8 * block_num "
                                 "elements (64B per block)");
    }
    if (src.dtype != dtype || src.numel < 2 * elems) {
        std::string err_str = DBG_PREFIX + XT_STR(src);
        throw std::runtime_error(err_str + "bench_vec " + op +
                                 " expects an src tensor of matching dtype with >= 2 * elems "
                                 "elements ([x0; c])");
    }
    if (out.dtype != dtype || out.numel < (uint64_t)blockNum * elems) {
        std::string err_str = DBG_PREFIX + XT_STR(out);
        throw std::runtime_error(err_str + "bench_vec " + op +
                                 " expects an out tensor of matching dtype with >= block_num * "
                                 "elems elements (per-block regions)");
    }
    uint32_t benchOp;
    if (addF32) {
        benchOp = BENCH_OP_VEC_ADD_F32;
    } else if (mulF32) {
        benchOp = BENCH_OP_VEC_MUL_F32;
    } else if (addI32) {
        benchOp = BENCH_OP_VEC_ADD_I32;
    } else if (addF16) {
        benchOp = BENCH_OP_VEC_ADD_F16;
    } else if (sqrtF32) {
        benchOp = BENCH_OP_VEC_SQRT_F32;
    } else {
        benchOp = BENCH_OP_VEC_EXP_F32;
    }
    // p0=src, p1=out, ticks, sz0=elems
    aclrtlaunch_bench_aiv(blockNum, rt.stream, src.ptr, out.ptr, nullptr, nullptr, ticks.ptr, 0,
                          elems, 0, 0, iters, benchOp);
    return blockNum;
}

uint32_t XliteOpBenchCube(XRuntime &rt, const std::string &variant, const XTensor &a,
                          const XTensor &b, XTensor &c, XTensor &ticks, uint64_t m0, uint64_t n0,
                          uint64_t k0, uint32_t blockNum)
{
    if (IsDummyRuntime(rt)) {
        return 0;
    }
    if (variant != "cube_mmad_aic") {
        throw std::runtime_error("bench_cube: unknown variant '" + variant +
                                 "', expected 'cube_mmad_aic'");
    }
    if (a.dtype != b.dtype || a.dtype != c.dtype) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(a) + XT_STR(b) + XT_STR(c) +
                                 "bench_cube expects matching dtypes");
    }
    uint64_t dtypeSize = XDtypeBit(a.dtype) / 8;
    // Double-buffered L0/L1 staging, same value as kernels/kernel_macro.h's PINGPONG_BUF_NUM.
    // That header is device-only (it pulls kernel_operator.h and uses namespace AscendC), so the
    // host build keeps its own copy rather than including it.
    constexpr uint64_t PINGPONG_BUF_NUM = 2;
    // L0/L1 budget (from Matmul::Init; the bench k0 IS Matmul's k0 with kLoop=1, so the
    // formulas are in bench k0): L0A/L0B = 2 bufs * {m,n}0*k0*dtypeSize <= 64KB each;
    // L0C = m0*n0*4 (fp32/int32 accumulate) <= 64KB; L1 = (8*m0 + 4*n0)*k0*dtypeSize*2 <= 512KB.
    uint64_t l0a = m0 * k0 * dtypeSize * PINGPONG_BUF_NUM;
    uint64_t l0b = n0 * k0 * dtypeSize * PINGPONG_BUF_NUM;
    uint64_t l0c = m0 * n0 * 4;  // sizeof(float) or sizeof(int32_t) for the accumulate buffer
    uint64_t l1Bytes = (8 * m0 + 4 * n0) * k0 * dtypeSize * PINGPONG_BUF_NUM;
    if (l0a > 64 * 1024 || l0b > 64 * 1024 || l0c > 64 * 1024 || l1Bytes > 512 * 1024) {
        std::stringstream ss;
        ss << "bench_cube: tile " << m0 << "x" << n0 << "x" << k0
           << " exceeds L0/L1 budget (L0A=" << l0a << "B/64KB, L0B=" << l0b << "B/64KB, L0C=" << l0c
           << "B/64KB, L1=" << l1Bytes << "B/512KB)";
        throw std::runtime_error(ss.str());
    }
    if (m0 == 0 || m0 % 16 || n0 % 16 || k0 % 16) {
        throw std::runtime_error("bench_cube: m0/n0/k0 must be non-zero multiples of 16");
    }
    blockNum = blockNum == 0 ? 1 : blockNum;
    if (blockNum != 1) {
        throw std::runtime_error("bench_cube: blockNum must be 0 (auto=1) or 1 (serial chain)");
    }
    if (a.dtype != FP16 || a.numel < m0 * k0) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(a) +
                                 "bench_cube expects an FP16 a tensor with >= m0*k0 elements");
    }
    if (b.dtype != FP16 || b.numel < n0 * k0) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(b) +
                                 "bench_cube expects an FP16 b tensor with >= n0*k0 elements");
    }
    if (c.dtype != FP16 || c.numel < m0 * n0) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(c) +
                                 "bench_cube expects an FP16 c tensor with >= m0*n0 elements");
    }
    if (ticks.dtype != INT64 || ticks.numel < 8) {
        throw std::runtime_error(DBG_PREFIX + XT_STR(ticks) +
                                 "bench_cube expects an INT64 ticks tensor with >= 8 elements");
    }
    // p0=a, p1=b, p2=c, ticks, sz0=m0, sz1=n0, sz2=k0; iters unused (host re-issues
    // for the dependent chain).
    aclrtlaunch_bench_aic(blockNum, rt.stream, a.ptr, b.ptr, c.ptr, nullptr, ticks.ptr, 0, m0, n0,
                          k0, 0, BENCH_OP_CUBE_MMAD);
    return blockNum;
}
#endif  // MICROBENCH_TIMED

void XliteOpSiluGateMul(XRuntime &rt, XTensor &normed, XTensor &gate, XTensor &out)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (normed.dtype != FP32 || normed.shape.size() != 2 || gate.shape != normed.shape ||
        out.shape != normed.shape || gate.dtype != out.dtype ||
        normed.stride != std::vector<size_t>{normed.shape[1], 1} || gate.stride != normed.stride ||
        out.stride != normed.stride) {
        throw std::runtime_error(
            "GDN output gate requires contiguous FP32 norm and matching gate/output");
    }
    KERNEL_PTR_TYPE(silu_gate_mul) * kernel;
    if (gate.dtype == BF16) {
        kernel = aclrtlaunch_silu_gate_mul_bfloat16_t;
    } else if (gate.dtype == FP16) {
        kernel = aclrtlaunch_silu_gate_mul_float16_t;
    } else {
        throw std::runtime_error("GDN output gate: unsupported activation dtype");
    }
    // Grid rows mirror the kernel's arch-branched chunking, keyed on the runtime UB size.
    const uint64_t gateRows = SiluGateMulGridRows(rt.hw.ubSize, normed.shape[0], normed.shape[1]);
    kernel(PickMinBlockNum(rt.aivNum, gateRows), rt.stream, normed.ptr, gate.ptr, out.ptr,
           normed.shape[0], normed.shape[1]);
}

static void Conv1dPrefillImpl(XRuntime &rt, XTensor &state, XTensor &input, XTensor &weight,
                              XTensor &output, XTensor &stateIndices, XTensor *starts,
                              XTensor *initial, uint32_t stateLayout, uint32_t chanOffset)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (input.shape.size() != 2 || (weight.shape.size() != 2 && weight.shape.size() != 3) ||
        (weight.shape.size() == 3 && weight.shape[1] != 1)) {
        throw std::runtime_error("conv: invalid activation/weight rank");
    }
    if (stateLayout != 1 && stateLayout != 2) {
        throw std::runtime_error("conv prefill: unsupported stateLayout (1=split, 2=SD merged)");
    }
    uint32_t batch = starts ? starts->numel - 1 : input.shape.at(0);
    if (starts &&
        (starts->dtype != INT32 || starts->shape.size() != 1 || starts->numel < 2 ||
         starts->stride != std::vector<size_t>{1} || !initial || initial->dtype != INT32 ||
         initial->numel != batch || initial->stride != std::vector<size_t>{1})) {
        throw std::runtime_error("conv prefill: invalid sequence metadata");
    }
    uint32_t channels = input.shape.at(1);
    uint32_t width = weight.shape.back();
    // Same page layouts as the decode variant; with layout 2, chanOffset selects
    // the stream's column slice of the merged page.
    uint32_t stateRowStride = stateLayout == 2 ? channels * 3u : channels;
    uint32_t stateChannels = stateLayout == 2 ? channels * 3u : channels;
    if (input.shape.size() != 2 || output.shape != input.shape || width < 2 || width > 4 ||
        input.stride != std::vector<size_t>{channels, 1} ||
        output.stride != std::vector<size_t>{channels, 1} ||
        weight.stride != (weight.shape.size() == 2 ? std::vector<size_t>{width, 1}
                                                   : std::vector<size_t>{width, width, 1}) ||
        channels == 0 || channels % 64 != 0 || state.shape.size() != 3 ||
        state.shape[1] < width - 1 || state.shape[0] < 2 || state.shape[0] > UINT32_MAX ||
        state.shape[2] != stateChannels || state.stride.size() != 3 || state.stride[2] != 1 ||
        state.stride[1] != stateRowStride || state.stride[0] < state.shape[1] * stateRowStride ||
        stateIndices.dtype != INT32 || stateIndices.shape.size() != 2 ||
        stateIndices.shape[0] < batch || stateIndices.shape[1] > UINT32_MAX ||
        (stateIndices.shape[1] != 1 && stateIndices.shape[1] < 3) ||
        stateIndices.stride != std::vector<size_t>{stateIndices.shape[1], 1} ||
        weight.shape[0] != channels || (stateLayout == 1 && chanOffset != 0) ||
        chanOffset > stateChannels - channels || chanOffset % 64 != 0) {
        throw std::runtime_error("conv: unsupported native SD page descriptor");
    }
    if (starts) {
        KERNEL_PTR_TYPE(conv1d_and_silu_prefill_paged) * kernel;
        if (EachXDtype(BF16, state, input, weight, output)) {
            kernel = aclrtlaunch_conv1d_and_silu_prefill_paged_bfloat16_t;
        } else if (EachXDtype(FP16, state, input, weight, output)) {
            kernel = aclrtlaunch_conv1d_and_silu_prefill_paged_float16_t;
        } else if (EachXDtype(FP32, state, input, weight, output)) {
            kernel = aclrtlaunch_conv1d_and_silu_prefill_paged_float;
        } else {
            throw std::runtime_error("conv prefill: unsupported dtype");
        }
        void *stateBase = static_cast<uint8_t *>(state.ptr) +
                          static_cast<size_t>(chanOffset) * (XDtypeBit(state.dtype) / 8);
        uint64_t tableRowStride;
        uint32_t tableColumns;
        GdnTableGeometry(stateIndices, tableRowStride, tableColumns);
        kernel(std::min(rt.aivNum, batch * (channels / 64)), rt.stream, stateBase, input.ptr,
               weight.ptr, output.ptr, batch, channels, width, stateIndices.ptr, state.stride[0],
               stateLayout, state.shape[0], starts->ptr, initial->ptr, tableRowStride, tableColumns,
               input.shape[0]);
        return;
    }
}

static void RecurrentPrefillImpl(XRuntime &rt, XTensor &query, XTensor &key, XTensor &value,
                                 XTensor &beta, XTensor &g, XTensor &state, XTensor &out,
                                 XTensor *stateIndices, uint32_t batch, uint32_t kHeads,
                                 uint32_t vHeads, uint32_t kDim, uint32_t vDim, XTensor *starts,
                                 XTensor *initial)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (batch == 0 || kHeads == 0 || vHeads == 0 || vHeads > XLITE_GDN_GATE_CAP ||
        vHeads % kHeads != 0 || kDim == 0 || kDim > 128 || kDim % 16 != 0 || vDim == 0 ||
        vDim > 128 || vDim % 64 != 0) {
        throw std::runtime_error("paged recurrent: unsupported dimensions/head grouping");
    }
    if (starts &&
        (starts->dtype != INT32 || starts->shape.size() != 1 || starts->numel != batch + 1 ||
         starts->stride != std::vector<size_t>{1} || !initial || initial->dtype != INT32 ||
         initial->numel != batch || initial->stride != std::vector<size_t>{1})) {
        throw std::runtime_error("GDN prefill: invalid sequence metadata");
    }
    uint32_t tokens = starts ? query.shape.at(0) : batch;
    auto matrixMatches = [tokens](const XTensor &t, uint32_t features) {
        return t.shape.size() == 2 && t.shape[0] == tokens && t.shape[1] == features &&
               t.stride == std::vector<size_t>{features, 1};
    };
    if (!matrixMatches(query, kHeads * kDim) || !matrixMatches(key, kHeads * kDim) ||
        !matrixMatches(value, vHeads * vDim) || !matrixMatches(out, vHeads * vDim) ||
        !matrixMatches(beta, vHeads) || !matrixMatches(g, vHeads)) {
        throw std::runtime_error("paged recurrent: activation shape/stride mismatch");
    }
    if (state.shape.size() != 4 || state.shape[0] < 2 || state.shape[0] > UINT32_MAX ||
        state.shape[1] != vHeads || state.shape[2] != vDim || state.shape[3] != kDim ||
        state.stride.size() != 4 || state.stride[3] != 1 || state.stride[2] != kDim ||
        state.stride[1] != vDim * kDim ||
        state.stride[0] < static_cast<uint64_t>(vHeads) * vDim * kDim || stateIndices == nullptr ||
        stateIndices->dtype != INT32 ||
        (stateIndices->shape.size() == 1 &&
         (stateIndices->numel < batch || stateIndices->stride != std::vector<size_t>{1})) ||
        (stateIndices->shape.size() == 2 &&
         (stateIndices->shape[0] < batch || stateIndices->shape[1] > UINT32_MAX ||
          (stateIndices->shape[1] != 1 && stateIndices->shape[1] < 5) ||
          stateIndices->stride.size() != 2 || stateIndices->stride[1] != 1 ||
          stateIndices->stride[0] != stateIndices->shape[1])) ||
        (stateIndices->shape.size() != 1 && stateIndices->shape.size() != 2)) {
        throw std::runtime_error(
            "paged recurrent: unsupported native page descriptor (indices 1D, or 2D with "
            "C == 1 / C >= 5 for MTP snapshot columns)");
    }
    if (g.dtype != query.dtype && g.dtype != FP32) {
        throw std::runtime_error("paged GDN: unsupported gate dtype");
    }
    if (state.dtype != query.dtype && state.dtype != FP32) {
        throw std::runtime_error("paged recurrent: unsupported state dtype");
    }
    if (starts) {
        KERNEL_PTR_TYPE(recurrent_gated_delta_rule_prefill_paged) * kernel;
        if (EachXDtype(FP32, query, key, value, beta, out)) {
            kernel = aclrtlaunch_recurrent_gated_delta_rule_prefill_paged_float;
        } else if (EachXDtype(FP16, query, key, value, beta, out)) {
            kernel = aclrtlaunch_recurrent_gated_delta_rule_prefill_paged_float16_t;
        } else if (EachXDtype(BF16, query, key, value, beta, out)) {
            kernel = aclrtlaunch_recurrent_gated_delta_rule_prefill_paged_bfloat16_t;
        } else {
            throw std::runtime_error("GDN prefill: unsupported activation dtype");
        }
        uint64_t tableRowStride;
        uint32_t tableColumns;
        GdnTableGeometry(*stateIndices, tableRowStride, tableColumns);
        kernel(std::min(rt.aivNum, batch * vHeads * (vDim / 64)), rt.stream, query.ptr, key.ptr,
               value.ptr, beta.ptr, g.ptr, state.ptr, out.ptr, stateIndices->ptr, batch, kHeads,
               vHeads, kDim, vDim, state.stride[0], state.shape[0], state.dtype == FP32 ? 1u : 0u,
               1.0f / sqrtf(static_cast<float>(kDim)), g.dtype == FP32 ? 1u : 0u, starts->ptr,
               initial->ptr, tableRowStride, tableColumns, tokens);
        return;
    }
}

void XliteOpConv1dAndSiLUPrefillPaged(XRuntime &rt, XTensor &state, XTensor &input, XTensor &weight,
                                      XTensor &output, XTensor &indices, XTensor &starts,
                                      XTensor &initial, uint32_t stateLayout, uint32_t chanOffset)
{
    Conv1dPrefillImpl(rt, state, input, weight, output, indices, &starts, &initial, stateLayout,
                      chanOffset);
}

void XliteOpRecurrentGatedDeltaRulePrefillPaged(XRuntime &rt, XTensor &query, XTensor &key,
                                                XTensor &value, XTensor &beta, XTensor &g,
                                                XTensor &state, XTensor &out, XTensor &indices,
                                                XTensor &starts, XTensor &initial, uint32_t kHeads,
                                                uint32_t vHeads, uint32_t kDim, uint32_t vDim)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (starts.shape.size() != 1 || starts.numel < 2 || starts.numel > UINT32_MAX) {
        throw std::runtime_error("GDN prefill requires starts[B+1] with a nonempty batch");
    }
    RecurrentPrefillImpl(rt, query, key, value, beta, g, state, out, &indices, starts.numel - 1,
                         kHeads, vHeads, kDim, vDim, &starts, &initial);
}

// KDA safe-gate prefill: same in-kernel contracts as the decode variant.
void XliteOpRecurrentGatedDeltaRuleKdaPrefillPaged(XRuntime &rt, XTensor &query, XTensor &key,
                                                   XTensor &value, XTensor &beta, XTensor &gate,
                                                   XTensor &aLog, XTensor &dtBias, XTensor &state,
                                                   XTensor &out, XTensor &indices, XTensor &starts,
                                                   XTensor &initial, uint32_t kHeads,
                                                   uint32_t vHeads, uint32_t kDim, uint32_t vDim,
                                                   float scale, float lowerBound, float normEps)
{
    if (IsDummyRuntime(rt)) {
        return;
    }
    if (starts.shape.size() != 1 || starts.numel < 2 || starts.numel > UINT32_MAX) {
        throw std::runtime_error("KDA GDN prefill requires starts[B+1] with a nonempty batch");
    }
    uint32_t batch = starts.numel - 1;
    if (batch == 0 || kHeads == 0 || vHeads == 0 || vHeads % kHeads != 0 || kDim == 0 ||
        kDim > 128 || kDim % 16 != 0 || vDim == 0 || vDim > 128 || vDim % 64 != 0) {
        throw std::runtime_error("KDA paged recurrent: unsupported dimensions/head grouping");
    }
    if (starts.dtype != INT32 || starts.stride != std::vector<size_t>{1} ||
        initial.dtype != INT32 || initial.numel != batch ||
        initial.stride != std::vector<size_t>{1}) {
        throw std::runtime_error("KDA GDN prefill: invalid sequence metadata");
    }
    uint32_t tokens = query.shape.at(0);
    auto matrixMatches = [tokens](const XTensor &t, uint32_t features) {
        return t.shape.size() == 2 && t.shape[0] == tokens && t.shape[1] == features &&
               t.stride == std::vector<size_t>{features, 1};
    };
    if (!matrixMatches(query, kHeads * kDim) || !matrixMatches(key, kHeads * kDim) ||
        !matrixMatches(value, vHeads * vDim) || !matrixMatches(out, vHeads * vDim) ||
        !matrixMatches(beta, vHeads) || !matrixMatches(gate, kHeads * kDim)) {
        throw std::runtime_error("KDA paged recurrent: activation shape/stride mismatch");
    }
    if (gate.dtype != query.dtype) {
        throw std::runtime_error("KDA paged recurrent: gate dtype must match activation dtype");
    }
    if (aLog.dtype != FP32 || aLog.shape.size() != 1 || aLog.numel != kHeads ||
        dtBias.dtype != FP32 || dtBias.shape.size() != 1 || dtBias.numel != kHeads * kDim) {
        throw std::runtime_error("KDA paged recurrent: A_log/dt_bias must be fp32 [Hk]/[Hk*K]");
    }
    if (state.shape.size() != 4 || state.shape[0] < 2 || state.shape[0] > UINT32_MAX ||
        state.shape[1] != vHeads || state.shape[2] != vDim || state.shape[3] != kDim ||
        state.stride.size() != 4 || state.stride[3] != 1 || state.stride[2] != kDim ||
        state.stride[1] != vDim * kDim ||
        state.stride[0] < static_cast<uint64_t>(vHeads) * vDim * kDim || indices.dtype != INT32 ||
        (indices.shape.size() == 1 &&
         (indices.numel < batch || indices.stride != std::vector<size_t>{1})) ||
        (indices.shape.size() == 2 &&
         (indices.shape[0] < batch || indices.shape[1] > UINT32_MAX ||
          (indices.shape[1] != 1 && indices.shape[1] < 5) || indices.stride.size() != 2 ||
          indices.stride[1] != 1 || indices.stride[0] != indices.shape[1])) ||
        (indices.shape.size() != 1 && indices.shape.size() != 2)) {
        throw std::runtime_error(
            "KDA paged recurrent: unsupported native page descriptor (indices 1D, or 2D "
            "with C == 1 / C >= 5 for MTP snapshot columns)");
    }
    if (state.dtype != query.dtype && state.dtype != FP32) {
        throw std::runtime_error("KDA paged recurrent: unsupported state dtype");
    }
    KERNEL_PTR_TYPE(recurrent_gated_delta_rule_kda_prefill_paged) * kernel;
    if (EachXDtype(FP32, query, key, value, beta, out)) {
        kernel = aclrtlaunch_recurrent_gated_delta_rule_kda_prefill_paged_float;
    } else if (EachXDtype(FP16, query, key, value, beta, out)) {
        kernel = aclrtlaunch_recurrent_gated_delta_rule_kda_prefill_paged_float16_t;
    } else if (EachXDtype(BF16, query, key, value, beta, out)) {
        kernel = aclrtlaunch_recurrent_gated_delta_rule_kda_prefill_paged_bfloat16_t;
    } else {
        throw std::runtime_error("KDA GDN prefill: unsupported activation dtype");
    }
    uint64_t tableRowStride;
    uint32_t tableColumns;
    GdnTableGeometry(indices, tableRowStride, tableColumns);
    kernel(std::min(rt.aivNum, batch * vHeads * (vDim / 64)), rt.stream, query.ptr, key.ptr,
           value.ptr, beta.ptr, gate.ptr, aLog.ptr, dtBias.ptr, state.ptr, out.ptr, indices.ptr,
           batch, kHeads, vHeads, kDim, vDim, state.stride[0], state.shape[0],
           state.dtype == FP32 ? 1u : 0u, scale, lowerBound, normEps, starts.ptr, initial.ptr,
           tableRowStride, tableColumns, tokens);
}
// HcMeanCollapse: y[m,hidden] = (1/hcMult) * Σ_{h} x[m, h*hidden + j]. invHcMult is
// host-computed and passed as float (CCE forbids uint->float cast inside aicore); accumulation
// is fp32 (mirrors PyTorch bf16 .mean() upcast), so only bf16/f16 hidden-state dtypes are wired.
void XliteOpHcMeanCollapse(XRuntime &rt, XTensor &input, XTensor &output, uint32_t m,
                           uint32_t hcMult, uint32_t hidden)
{
    if (IsDummyRuntime(rt) || input.numel == 0) {
        return;
    }
    if (hcMult == 0 || hidden == 0 || m == 0) {
        throw std::runtime_error(std::string(__func__) + ": invalid dims");
    }
    // Kernel converts in 64-element repeats with no tail handling.
    if (hidden % 64 != 0) {
        throw std::runtime_error(std::string(__func__) + ": hidden must be a multiple of 64, got " +
                                 std::to_string(hidden));
    }
    // Host mirror of the kernel's InitUB budget.
    const uint64_t dSize = input.dtype == FP32 ? 4 : 2;
    if (HcMeanUbNeed(hcMult, hidden, dSize) + 512 > rt.hw.ubSize) {
        throw std::runtime_error(std::string(__func__) + ": exceeds kernel UB budget");
    }
    if (input.shape.size() < 2 || input.shape[0] != m || input.shape[1] != hcMult * hidden ||
        output.shape.size() < 2 || output.shape[0] != m || output.shape[1] != hidden) {
        throw std::runtime_error(std::string(__func__) + ": shape mismatch");
    }
    if (input.dtype != output.dtype) {
        throw std::runtime_error(std::string(__func__) + ": input/output dtype must match");
    }
    KERNEL_PTR_TYPE(hc_mean_collapse) * launchKernel;
    if (EachXDtype(BF16, input, output)) {
        launchKernel = aclrtlaunch_hc_mean_collapse_bfloat16_t;
    } else if (EachXDtype(FP16, input, output)) {
        launchKernel = aclrtlaunch_hc_mean_collapse_float16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(input) + XT_STR(output);
        throw std::runtime_error(err_str + "not supported! (only BF16/FP16 hidden state)");
    }
    launchKernel(PickMinBlockNum(rt.aivNum, m), rt.stream, input.ptr, output.ptr, m, hcMult, hidden,
                 1.0f / static_cast<float>(hcMult));
}
void XliteOpKpoolTailCompressAndSpill(XRuntime &rt, XTensor &tailCache, XTensor &indexerCache,
                                      XTensor &k, XTensor &gate, const XTensor &ape,
                                      XTensor &positions, XTensor &queryStartLoc, XTensor &lens,
                                      XTensor &cachedLens, XTensor &slotMapping,
                                      XTensor &tailBlockTable, uint32_t headDim, uint32_t kpool,
                                      uint32_t mainBlockSize)
{
    if (IsDummyRuntime(rt) || k.numel == 0) {
        return;
    }
    if (tailCache.dtype != FP32 || ape.dtype != FP32) {
        throw std::runtime_error(std::string(__func__) + ": tailCache and ape must be FP32");
    }
    // Native contract: keys and gate scores are FP32 (upstream computes them in
    // fp32 end-to-end); the Dtype template only selects the indexerCache width.
    if (k.dtype != FP32 || gate.dtype != FP32) {
        throw std::runtime_error(std::string(__func__) + ": k and gate must be FP32");
    }
    if (positions.dtype != INT64 || queryStartLoc.dtype != INT32 || lens.dtype != INT32 ||
        cachedLens.dtype != INT32 || slotMapping.dtype != INT32 || tailBlockTable.dtype != INT32) {
        throw std::runtime_error(std::string(__func__) +
                                 ": positions must be INT64, int tensors INT32");
    }
    if (queryStartLoc.numel == 0) {
        throw std::runtime_error(std::string(__func__) + ": empty queryStartLoc");
    }
    // Rank checks precede any shape[] indexing.
    if (tailCache.shape.size() < 3 || indexerCache.shape.size() < 4 || k.shape.size() < 2 ||
        gate.shape.size() < 2 || ape.shape.size() < 2) {
        throw std::runtime_error(std::string(__func__) + ": rank mismatch");
    }
    uint32_t numTokens = static_cast<uint32_t>(k.shape[0]);
    // queryStartLoc[r] is request r's absolute start; lens[r] its query length.
    uint32_t numReqs = static_cast<uint32_t>(queryStartLoc.numel) - 1;
    uint32_t cap = static_cast<uint32_t>(tailCache.shape[1]);
    uint32_t tailBlocks = static_cast<uint32_t>(tailCache.shape[0]);
    uint32_t indexerBlockSize = static_cast<uint32_t>(indexerCache.shape[1]);
    uint32_t idxBlocks = static_cast<uint32_t>(indexerCache.shape[0]);
    if (headDim == 0 || kpool == 0 || numReqs == 0 || mainBlockSize == 0) {
        throw std::runtime_error(std::string(__func__) + ": invalid dims");
    }
    // Host mirrors of the kernel's silent early-returns.
    if (headDim > KPOOL_TAIL_MAX_HEAD_DIM || kpool > KPOOL_TAIL_MAX_KPOOL) {
        throw std::runtime_error(std::string(__func__) + ": headDim/kpool exceed kernel budget");
    }
    if (headDim % 64 != 0) {
        throw std::runtime_error(std::string(__func__) + ": headDim must be a multiple of 64");
    }
    // Ring must hold one compress window; pooled slots stay integral.
    if (cap < kpool || mainBlockSize % kpool != 0) {
        throw std::runtime_error(std::string(__func__) +
                                 ": cap/mainBlockSize incompatible with kpool");
    }
    if (tailBlockTable.numel < numReqs) {
        throw std::runtime_error(std::string(__func__) + ": tailBlockTable too small");
    }
    if (tailCache.shape[2] != 2 * headDim || indexerCache.shape[3] != headDim ||
        k.shape[1] != headDim || gate.shape[1] != headDim || ape.shape[0] != kpool ||
        ape.shape[1] != headDim || positions.numel < numTokens || cachedLens.numel < numReqs ||
        lens.numel < numReqs || slotMapping.numel < numTokens) {
        throw std::runtime_error(std::string(__func__) + ": shape mismatch");
    }
    // Pool views carry a dim-0 page pitch the kernels consume via stride; per-step
    // tensors stay strictly contiguous.
    RequireDim0Pitched(tailCache, "kpool_tail_compress.tailCache");
    RequireDim0Pitched(indexerCache, "kpool_tail_compress.indexerCache");
    RequireContiguous(k, "kpool_tail_compress.k");
    RequireContiguous(gate, "kpool_tail_compress.gate");
    RequireContiguous(ape, "kpool_tail_compress.ape");
    RequireContiguous(positions, "kpool_tail_compress.positions");
    RequireContiguous(queryStartLoc, "kpool_tail_compress.queryStartLoc");
    RequireContiguous(lens, "kpool_tail_compress.lens");
    RequireContiguous(cachedLens, "kpool_tail_compress.cachedLens");
    RequireContiguous(slotMapping, "kpool_tail_compress.slotMapping");
    RequireContiguous(tailBlockTable, "kpool_tail_compress.tailBlockTable");
    KERNEL_PTR_TYPE(kpool_tail_compress) * launchCompress;
    KERNEL_PTR_TYPE(kpool_tail_spill) * launchSpill;
    if (indexerCache.dtype == FP32) {
        launchCompress = aclrtlaunch_kpool_tail_compress_float;
        launchSpill = aclrtlaunch_kpool_tail_spill_float;
    } else if (indexerCache.dtype == FP16) {
        launchCompress = aclrtlaunch_kpool_tail_compress_float16_t;
        launchSpill = aclrtlaunch_kpool_tail_spill_float16_t;
    } else if (indexerCache.dtype == BF16) {
        launchCompress = aclrtlaunch_kpool_tail_compress_bfloat16_t;
        launchSpill = aclrtlaunch_kpool_tail_spill_bfloat16_t;
    } else {
        std::string err_str = DBG_PREFIX + XT_STR(indexerCache);
        throw std::runtime_error(err_str + "not supported!");
    }
    uint32_t tailStride = static_cast<uint32_t>(tailCache.stride[0]);
    uint32_t idxStride = static_cast<uint32_t>(indexerCache.stride[0]);
    launchCompress(PickMinBlockNum(rt.aivNum, numTokens), rt.stream, tailCache.ptr,
                   indexerCache.ptr, k.ptr, gate.ptr, ape.ptr, positions.ptr, queryStartLoc.ptr,
                   lens.ptr, cachedLens.ptr, slotMapping.ptr, tailBlockTable.ptr, numReqs,
                   numTokens, headDim, kpool, cap, tailBlocks, indexerBlockSize, idxBlocks,
                   mainBlockSize, k.shape[1], gate.shape[1], tailStride, idxStride);
    launchSpill(PickMinBlockNum(rt.aivNum, numReqs * cap), rt.stream, tailCache.ptr, k.ptr,
                gate.ptr, queryStartLoc.ptr, lens.ptr, tailBlockTable.ptr, positions.ptr, numReqs,
                numTokens, headDim, cap, tailBlocks, k.shape[1], gate.shape[1], tailStride);
}

void XliteOpEngramGate(XRuntime &rt, XTensor &hidden, XTensor &hiddenResidual, XTensor &kv,
                       XTensor &qWeight, XTensor &kWeight, XTensor &mask, XTensor &out,
                       uint32_t hcMult, uint32_t dim, float eps)
{
    if (IsDummyRuntime(rt) || hidden.numel == 0) {
        return;
    }
    // hidden/out: [T, HC, DIM] bf16; kv: [T, (HC+1)*DIM] bf16; qw/kw: [HC, DIM] bf16;
    // mask: [T] int32. hiddenResidual: same shape as hidden, or empty (ptr==nullptr) to
    // alias hidden (unrotated path).
    if (hidden.shape.size() != 3 || out.shape.size() != 3 || kv.shape.size() != 2) {
        throw std::runtime_error(std::string(__func__) + ": hidden/out must be 3D, kv 2D");
    }
    if (hidden.shape[1] != hcMult || hidden.shape[2] != dim) {
        throw std::runtime_error(std::string(__func__) + ": hidden shape mismatch with hcMult/dim");
    }
    if (hidden.shape[0] != out.shape[0] || hidden.shape[1] != out.shape[1] ||
        hidden.shape[2] != out.shape[2]) {
        throw std::runtime_error(std::string(__func__) + ": hidden/out shape mismatch");
    }
    if (kv.shape[0] != hidden.shape[0] || kv.shape[1] != (hcMult + 1) * dim) {
        throw std::runtime_error(std::string(__func__) + ": kv shape mismatch");
    }
    if (qWeight.shape.size() != 2 || qWeight.shape[0] != hcMult || qWeight.shape[1] != dim ||
        kWeight.shape.size() != 2 || kWeight.shape[0] != hcMult || kWeight.shape[1] != dim) {
        throw std::runtime_error(std::string(__func__) + ": q/k weight must be [hcMult, dim]");
    }
    if (mask.shape.size() != 1 || mask.shape[0] != hidden.shape[0]) {
        throw std::runtime_error(std::string(__func__) + ": mask must be [numTokens]");
    }
    if (mask.dtype != INT32) {
        throw std::runtime_error(std::string(__func__) + ": mask must be INT32");
    }
    // When provided, hiddenResidual must match hidden's shape/dtype (residual-stream basis
    // for the inject add). An empty XTensor (ptr==nullptr) aliases hidden.
    const bool hasResid = hiddenResidual.ptr != nullptr;
    if (hasResid) {
        if (hiddenResidual.shape != hidden.shape || hiddenResidual.dtype != hidden.dtype) {
            throw std::runtime_error(std::string(__func__) +
                                     ": hiddenResidual must match hidden shape/dtype");
        }
    }
    // The kernel converts in 64-element vector repeats with no tail handling and loads each
    // DIM row whole into UB. Mirror the kernel's UB budget so a non-aligned or oversized dim
    // is diagnosed here instead of corrupting UB.
    if (dim % 64 != 0) {
        throw std::runtime_error(std::string(__func__) + ": dim must be a multiple of 64, got " +
                                 std::to_string(dim));
    }
    if (EngramGateUbNeed(dim, 2) + 512 > rt.hw.ubSize) {
        throw std::runtime_error(std::string(__func__) + ": exceeds kernel UB budget");
    }
    if (!EachXDtype(BF16, hidden, kv, qWeight, kWeight, out)) {
        std::string err_str = DBG_PREFIX + XT_STR(hidden) + XT_STR(kv) + XT_STR(qWeight) +
                              XT_STR(kWeight) + XT_STR(out);
        throw std::runtime_error(err_str + "not supported!");
    }
    const uint32_t numTokens = static_cast<uint32_t>(hidden.shape[0]);
    // Work = numTokens * hcMult (one block per (token, branch) pair). hiddenResidual.ptr
    // is forwarded as-is; the kernel treats nullptr as "alias hidden" (no extra GM load).
    const uint32_t totalWork = numTokens * hcMult;
    const uint32_t blockNum = PickMinBlockNum(rt.aivNum, totalWork);
    aclrtlaunch_engram_gate_bfloat16_t(blockNum, rt.stream, hidden.ptr,
                                       hasResid ? hiddenResidual.ptr : nullptr, kv.ptr, qWeight.ptr,
                                       kWeight.ptr, mask.ptr, out.ptr, numTokens, hcMult, dim, eps);
}
