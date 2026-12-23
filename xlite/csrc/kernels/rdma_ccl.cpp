/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Standalone allreduce / allgather / reduce-scatter on the in-die RoCE
 * WQE engine (HCCP RaAiQpCreate links; no host in the steady-state loop, no
 * comm-compute fusion). Correctness-first: full-mesh one-shot algorithms over
 * per-peer QPs, static pre-registered scratch, copy-in/copy-out.
 *
 * Topology contract (RdmaParam, host-filled at comm init):
 *   sq[p]/cq[p]   my QP toward peer p (p != me); WQEs for p post on sq[p]
 *   localMr       my scratch MR base; remoteMr[p] = peer p's scratch MR
 *   capBytes      send-area capacity; chunkCap = capBytes / rankSize
 *
 * Scratch layout (kernel_param.h): slots/forensics[256B] | sendArea | rsRecv | agRecv.
 * Stamp = 2*generation+phase SGE'd to peer's slot[me] AFTER the data WQE on the
 * SAME QP (per-QP ordering makes the stamp imply data arrival); receivers MTE2-
 * poll slot[p] >= expected stamp. Copy-in first makes in==out aliasing safe.
 *
 * Algorithms (all one-shot writes, no relay):
 *   AG  = N-1 (chunk -> peer.agRecv[me]) + copy-out of all chunks
 *   RS  = N-1 (my slice r -> rank r.rsRecv[me]) + local atomic-add reduce
 *   AR  = RS + AG (two phases; reduced chunk recopied to sendArea between)
 *
 * The RS/AR reduce is self-priming (first contribution plain-copies the whole
 * chunk, the rest SetAtomicAdd<T>() + MTE3-writes) — no host pre-zeroing.
 * Requires 32B-
 * aligned chunkBytes/chunkCap (host-enforced; unaligned falls back to HCCL).
 */

#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

using namespace AscendC;

constexpr uint32_t RDMA_COPY_TILE = COPY_SIZE;  // 32KB UB tile
constexpr uint32_t RDMA_WQE_STAGE_SLOTS = 16;   // UB descriptor stage: 16 x 64B WQE slots
// Completion-wait deadlines are CYCLE-BUDGETED, not spin-counted: each poll
// iteration's cost varies with pipeline state, and a lagging partner rank's
// stamps legitimately arrive seconds late in loosely synchronized sequences
// (a fixed spin bound misjudges exactly these waits). shmem, the production
// reference for this WQE engine, budgets 60s per poll on all backends; mirror
// that.
constexpr uint64_t RDMA_CYCLES_PER_US = 50ULL;  // on-box cycle clock
constexpr uint64_t RDMA_WAIT_TIMEOUT_US = 60ULL * 1000 * 1000;
constexpr uint64_t RDMA_WAIT_TIMEOUT_CYCLES = RDMA_WAIT_TIMEOUT_US * RDMA_CYCLES_PER_US;
constexpr uint32_t RDMA_RECV_SPIN_MILESTONE = 1000000U;      // recovery re-post interval
constexpr uint32_t RDMA_RECV_MAX_RECOVER = 3;                // self-heal re-posts per wait
constexpr uint32_t RDMA_DRAIN_BOUND = 64;                    // max CQEs per drain
constexpr uint32_t RDMA_WQE_MAX = XLITE_RDMA_WQE_MAX_BYTES;  // max bytes per RDMA-WRITE WQE
                                                             // (32MB single WQE wedged the NIC)
constexpr uint32_t RDMA_FAIL_OFF = XLITE_RDMA_FAIL_OFF;      // scratch: master failure flag

template <typename T>
class RdmaCclT
{
public:
    __aicore__ inline RdmaCclT()
    {
    }

    __aicore__ inline void Init(GM_ADDR param, GM_ADDR inPtr, GM_ADDR outPtr, uint64_t bytes,
                                uint32_t myRankId, uint32_t rankSize, uint64_t generation)
    {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
        this->param = (__gm__ struct RdmaParam *)param;
        this->inPtr = (__gm__ uint8_t *)inPtr;
        this->outPtr = (__gm__ uint8_t *)outPtr;
        this->bytes = bytes;
        this->myRankId = myRankId;
        this->rankSize = rankSize;
        this->generation = (uint32_t)generation;
        this->coreIdx = block_idx;
        this->cores = GetBlockNum();
        this->chunkBytes = bytes / rankSize;  // RS/AR only; the host gates divisibility there
        this->chunkElems = chunkBytes / sizeof(T);
        uint64_t off = 0;
        ub64.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
        ub64.address_.bufferAddr = off;
        off += UB_BUF_ALIGN_SIZE;
        ub32.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
        ub32.address_.bufferAddr = off;
        off += UB_BUF_ALIGN_SIZE;
        ubRecv.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
        ubRecv.address_.bufferAddr = off;
        off += UB_BUF_ALIGN_SIZE;
        ubTile.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
        ubTile.address_.bufferAddr = off;
        ubTile8.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
        ubTile8.address_.bufferAddr = off;  // same UB buffer, byte-granularity view
        off += RDMA_COPY_TILE;
        ubWqe.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
        ubWqe.address_.bufferAddr = off;
        ubWqe.address_.dataLen = RDMA_WQE_STAGE_SLOTS * 64U;
        ubWqe32.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
        ubWqe32.address_.bufferAddr = off;  // word view over the same stage
        off += RDMA_WQE_STAGE_SLOTS * 64U;  // 16 x 64B WQE slots = 1KB
    }

    // ── WQE engine primitives (per-peer QP) ─────────────────────────────────

    // dcci one cache line (shmem-style 3-operand CACHELINE_OUT)
    __aicore__ inline void Dcci(__gm__ void *gm)
    {
        __asm__ __volatile__("");
        AscendC::GlobalTensor<uint8_t> gmView;
        gmView.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(gm));
        AscendC::DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE,
                                          DcciDst::CACHELINE_OUT>(gmView[0]);
        __asm__ __volatile__("");
    }

    // Flush/invalidate a byte range line by line. Hardware model: the in-die
    // RoCE NIC does NOT snoop the vector cores' dirty L2 lines on its DMA
    // READS — MTE3-written send data must be CLEANed before a WQE posts
    // (512B payloads tore without the clean) — while its DMA WRITES are
    // always visible to subsequent core reads (NIC-written stamp slots poll
    // bare; the AG strided copy-out ran green with core0-only invalidates).
    // Read-side invalidates are defensive belt-and-suspenders, not
    // load-bearing — keep them on the big receive regions until the matrix
    // proves removal.
    __aicore__ inline void DcciRange(__gm__ void *base, uint64_t bytes)
    {
        const uint64_t lines = (bytes + 63) / 64;
        for (uint64_t i = 0; i < lines; i++) {
            Dcci(reinterpret_cast<__gm__ uint8_t *>(base) + i * 64);
        }
        // The clean INITIATES the HBM write-back without waiting for it; the NIC
        // fetches the WQE payload immediately after the doorbell (empty SQ), so
        // the write-back must be given a settle window before we post. Calibrated
        // on-box: 512B payloads tore without it, 1500 cycles held over 9000
        // back-to-back iterations (fp16+bf16).
        const uint64_t t0 = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - t0 < 1500ULL) {
        }
    }

    // Publish a 4B scalar to GM with NIC visibility (UB -> MTE3 -> Dcci): a
    // direct store + Dcci RACES — the Dcci can write the OLD value back to HBM
    // before the store lands, and the NIC (no L2 snooping) fetches it stale.
    // A peer's stamp published without this ordering lags a phase forever
    // (the receiving side never sees the value advance).
    // No settle window after the Dcci (unlike DcciRange): the NIC reads this
    // word only AFTER fetching the WQE descriptor from HBM — the descriptor
    // writeback races the same window and has never torn in ~100k collected
    // iterations, so the strictly-later SGE read is a fortiori safe; WQE
    // assembly (UB writes, per-line Dccis, pipe flags) sits between this Dcci
    // and the first doorbell; and a residual miss self-heals via the WaitStamp
    // recovery re-post (which re-reads the same HBM word after milestone
    // spins). A DcciRange-style settle here would add ~30us to every stamp on
    // the hot path for a race that never fired.
    __aicore__ inline void StoreWordGmNicVisible(__gm__ void *gm, uint32_t val)
    {
        ub32.SetValue(0, val);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::GlobalTensor<uint32_t> wGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(gm));
        DataCopyExtParams cp{1, sizeof(uint32_t), 0, 0, 0};
        DataCopyPad(wGm, ub32, cp);
        PipeBarrier<PIPE_MTE3>();
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        Dcci(gm);
    }

    // Ring the SQ doorbell with PI=head and publish head (one GM write each).
    __aicore__ inline void RingSq(uint32_t qpIdx, uint32_t head)
    {
        // doorbell: [0:23] wqn | [24:27] cmd=0 (SQ) | [32:47] PI | [48:50] SL
        uint64_t db = 0;
        db |= (uint64_t)param->sq[qpIdx].wqn;
        db |= ((uint64_t)(head % 65536)) << 32;
        db |= (uint64_t)param->sq[qpIdx].sl << 48;
        ub64.SetValue(0, db);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
        GlobalTensor<uint64_t> dbGm;
        dbGm.SetGlobalBuffer((__gm__ uint64_t *)param->sq[qpIdx].dbHwVa);
        DataCopyExtParams cp{1, sizeof(uint64_t), 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
        DataCopyPad(dbGm, ub64, cp);
        ub32.SetValue(0, head);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
        GlobalTensor<uint32_t> headGm;
        headGm.SetGlobalBuffer((__gm__ uint32_t *)param->sq[qpIdx].headAddr);
        DataCopyExtParams cpH{1, sizeof(uint32_t), 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
        DataCopyPad(headGm, ub32, cpH);
        PipeBarrier<PIPE_MTE3>();
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }

    // Fill one 64B WQE slot in the UB descriptor stage (layout:
    // 32B control ctx + 16B SGE, padded to the 64B WQE stride). `slot` is the
    // stage slot index; `wqeIdx` the SQ ring index (drives the owner bit).
    __aicore__ inline void FillWqeUb(uint32_t qpIdx, uint32_t slot, uint32_t wqeIdx,
                                     uint64_t srcAddr, uint64_t dstAddr, uint32_t msgLen)
    {
        const uint32_t owner = (wqeIdx & param->sq[qpIdx].depth) == 0U ? 1U : 0U;
        const uint32_t dw0 = 3U | (owner << 7) | (1U << 8);  // OP_RDMA_WRITE + solicited
        const uint32_t base = slot * 16U;                    // 16 words = 64B
        ubWqe32.SetValue(base + 0, dw0);
        ubWqe32.SetValue(base + 1, msgLen);
        ubWqe32.SetValue(base + 2, 0);
        ubWqe32.SetValue(base + 3, 1U << 24);  // num_sge = 1
        ubWqe32.SetValue(base + 4, 0);
        ubWqe32.SetValue(base + 5, curRkey);
        ubWqe32.SetValue(base + 6, (uint32_t)dstAddr);
        ubWqe32.SetValue(base + 7, (uint32_t)(dstAddr >> 32));
        ubWqe32.SetValue(base + 8, msgLen);   // SGE: length
        ubWqe32.SetValue(base + 9, curLkey);  // SGE: lkey
        ubWqe32.SetValue(base + 10, (uint32_t)srcAddr);
        ubWqe32.SetValue(base + 11, (uint32_t)(srcAddr >> 32));
    }

    // Bulk-commit `count` staged descriptors UB -> SQ ring (shmem
    // commit_rma_wqes): the scalar core waits for the MTE3 engine to finish
    // every descriptor before any Dcci/doorbell — closing the direct-store
    // scalar/Dcci race ("stamp arrived, data never landed"). Ring wrap = two
    // segment copies (see CopyWqeSegment).
    __aicore__ inline void WriteUbWqeToGmWithSync(uint32_t qpIdx, uint32_t head, uint32_t count)
    {
        const uint64_t sqBufAddr = param->sq[qpIdx].bufAddr;
        const uint32_t sqWqeSize = param->sq[qpIdx].wqeSize;
        const uint32_t depth = param->sq[qpIdx].depth;
        const uint32_t ringOff = head & (depth - 1);
        const uint32_t firstCount = depth - ringOff;
        const uint32_t firstCopy = count < firstCount ? count : firstCount;
        CopyWqeSegment(0, sqBufAddr + (uint64_t)ringOff * sqWqeSize, firstCopy * sqWqeSize);
        if (firstCopy < count) {
            CopyWqeSegment(firstCopy * 64U, sqBufAddr, (count - firstCopy) * sqWqeSize);
        }
    }

    // One synchronized UB->GM descriptor-segment copy (shmem's
    // write_ub_to_gm_with_sync). AscendC intrinsics do not expand inside lambda
    // bodies, so this is a member function.
    __aicore__ inline void CopyWqeSegment(uint32_t ubByteOff, uint64_t gmAddr, uint32_t bytes)
    {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(gmAddr));
        DataCopyExtParams cp{1, bytes, 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        DataCopyPad(gm, ubWqe[ubByteOff], cp);
        PipeBarrier<PIPE_MTE3>();
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    }

    // Batched post for one edge: the peer's data WQEs + the stamp WQE on the
    // edge's QP, with one head read + one doorbell per QP. In-order SQ
    // execution preserves stamp-implies-data (data slice then stamp).
    __aicore__ inline void PostDataSplitsAndStamp(uint32_t peer, uint64_t srcAddr, uint64_t dstAddr,
                                                  uint32_t msgLen)
    {
        const uint32_t qUse = QpUseCount();
        const uint32_t slice = msgLen / qUse;
        // The stamp VALUE lives in my own slot (written by StoreMyStamp); this
        // helper only SGEs that slot's address to the peer — it never takes
        // the value itself.
        const uint64_t stampSrc = (uint64_t)param->localMr.addr + (uint64_t)myRankId * 4;
        const uint64_t stampDst =
            param->remoteMrQp[peer * XLITE_RDMA_QPS_MAX].addr + (uint64_t)myRankId * 4;
        for (uint32_t q = 0; q < qUse; q++) {
            const uint32_t qpIdx = peer * XLITE_RDMA_QPS_MAX + q;
            const uint32_t len = (q + 1U == qUse) ? (msgLen - slice * q) : slice;
            if (len == 0) {
                continue;
            }
            const uint64_t off = (uint64_t)slice * q;
            const uint32_t pieces = (len + RDMA_WQE_MAX - 1U) / RDMA_WQE_MAX;
            Dcci((__gm__ void *)param->sq[qpIdx].headAddr);
            uint32_t head = *(__gm__ uint32_t *)param->sq[qpIdx].headAddr;
            curRkey = param->remoteMrQp[qpIdx].rkey;  // per (peer, qp)
            curLkey = param->localLkeyQp[qpIdx];
            // Assemble this QP's descriptors in the UB stage (shmem's
            // commit_rma_wqes pattern): pieces of the slice, then the duplicate
            // stamp pair on QP 0.
            uint32_t posted = 0;
            for (uint32_t done = 0; done < len; done += RDMA_WQE_MAX) {
                const uint32_t piece = (len - done) > RDMA_WQE_MAX ? RDMA_WQE_MAX : (len - done);
                FillWqeUb(qpIdx, posted, head + posted, srcAddr + off + done, dstAddr + off + done,
                          piece);
                posted++;
            }
            if (q == 0) {
                // Stamp posted TWICE (idempotent duplicates): the self-heal only
                // re-posts MY outbound, so a PEER-sent stamp lost in flight has
                // no re-sender — source redundancy is the only recovery.
                FillWqeUb(qpIdx, posted, head + posted, stampSrc, stampDst, sizeof(uint32_t));
                posted++;
                FillWqeUb(qpIdx, posted, head + posted, stampSrc, stampDst, sizeof(uint32_t));
                posted++;
            }
            // One synchronized bulk copy lands every descriptor in GM (see
            // WriteUbWqeToGmWithSync), then clean their lines for the NIC and
            // keep the calibrated settle as margin over the Dcci write-back
            // window on multi-piece posts (single-piece held 9000 iterations
            // bare; multi-piece tore under fabric saturation).
            WriteUbWqeToGmWithSync(qpIdx, head, posted);
            const uint64_t sqBufAddr = param->sq[qpIdx].bufAddr;
            const uint32_t sqWqeSize = param->sq[qpIdx].wqeSize;
            const uint32_t depth = param->sq[qpIdx].depth;
            for (uint32_t i = 0; i < posted; i++) {
                Dcci((__gm__ void *)(sqBufAddr + (uint64_t)sqWqeSize * ((head + i) & (depth - 1))));
            }
            // Settle window only for genuine multi-piece posts (where the
            // tearing was measured); a single data piece + the stamp pair stays
            // in the proven-bare regime (9000 iterations) — settling there cost
            // ~200us on every small collective.
            if (pieces > 1U) {
                const uint64_t t0 = AscendC::GetSystemCycle();
                while (AscendC::GetSystemCycle() - t0 < 1500ULL) {
                }
            }
            RingSq(qpIdx, head + posted);
        }
    }

    // Drain one peer's send CQ until empty (owner bit + status), advance cqTail,
    // ring the CQ doorbell once if anything was consumed. Call AFTER the stamps
    // are known to have arrived: all of my posted WQEs executed at the peer by
    // then, so their CQEs are present and this never blocks. Leftover CQEs (e.g.
    // from recovery re-posts) drain next phase. Bounded; error status fails loud.
    __aicore__ inline bool DrainPeer(uint32_t peer, uint32_t qUse, uint32_t lenBytes,
                                     uint32_t reposts)
    {
        for (uint32_t q = 0; q < qUse; q++) {
            // QuietOne waits for the CQEs of EVERY WQE this phase posted (a
            // queued WQE's source must not be overwritten before the NIC
            // fetched it): ceil(len/RDMA_WQE_MAX) data WQEs + the stamp pair on
            // QP 0, repeated per recovery re-post. The len split must mirror
            // PostDataSplitsAndStamp exactly.
            const uint32_t slice = lenBytes / qUse;
            const uint32_t len = (q + 1U == qUse) ? (lenBytes - slice * q) : slice;
            const uint32_t pieces = (len + RDMA_WQE_MAX - 1) / RDMA_WQE_MAX;
            const uint32_t stamps = (q == 0) ? 2U : 0U;  // duplicate stamp WQEs
            const uint32_t minCount = (pieces + stamps) * (1U + reposts);
            if (!QuietOne(peer * XLITE_RDMA_QPS_MAX + q, minCount)) {
                return false;
            }
        }
        return true;
    }

    // Blocking quiet for one QP: wait until at least `minCount` CQEs arrived
    // (the WQEs this phase posted on it — a queued WQE's source buffer must not
    // be overwritten before the NIC fetched it), then drain extras without
    // waiting. Bounded; error status fails loud.
    __aicore__ inline bool QuietOne(uint32_t qpIdx, uint32_t minCount)
    {
        const uint32_t cqCqn = param->cq[qpIdx].cqn;
        const uint64_t cqBufAddr = param->cq[qpIdx].bufAddr;
        const uint32_t cqCqeSize = param->cq[qpIdx].cqeSize;
        const uint32_t cqDepth = param->cq[qpIdx].depth;
        const uint64_t cqTailAddr = param->cq[qpIdx].cqTailAddr;
        const uint64_t cqDbHwVa = param->cq[qpIdx].dbHwVa;

        Dcci((__gm__ void *)cqTailAddr);
        uint32_t cqTail = *(__gm__ uint32_t *)cqTailAddr;
        const uint32_t shift = 7;
        const uint64_t t0 = AscendC::GetSystemCycle();
        uint32_t consumed = 0;
        // `consumed` counts CQEs ACTUALLY consumed (incremented on the ready
        // path only). Counting loop iterations here instead let three empty
        // polls satisfy minCount=2 and declare quiet with zero completions —
        // the next phase then overwrote a queued WQE's source buffer.
        for (;;) {
            __gm__ uint32_t *cqeAddr =
                (__gm__ uint32_t *)(cqBufAddr + (uint64_t)cqCqeSize * (cqTail & (cqDepth - 1)));
            Dcci((__gm__ void *)cqeAddr);
            uint32_t cqe0 = *cqeAddr;
            bool ready = (((cqe0 >> shift) & 1U) != 0) != (((cqTail & cqDepth) != 0));
            if (!ready) {
                if (consumed >= minCount ||
                    AscendC::GetSystemCycle() - t0 >= RDMA_WAIT_TIMEOUT_CYCLES) {
                    if (consumed < minCount) {
                        Mark(0xC0DE1U, cqe0, cqTail, consumed);
                        return false;
                    }
                    break;  // extras drained; CQ momentarily empty
                }
                // keep waiting for the posted WQEs to complete
                continue;
            }
            uint32_t status = (cqe0 >> 8) & 0xFF;
            if (status != 0) {
                Mark(0xC0DE2U, cqe0, cqTail, consumed);
                return false;
            }
            cqTail++;
            consumed++;
            if (consumed >= RDMA_DRAIN_BOUND) {
                break;
            }
        }
        if (consumed == 0) {
            return true;
        }
        // ring CQ doorbell: cqn | cmd=3 (CQ_DB_PTR) | CI | cmd_sn=1
        uint64_t cdb = 0;
        cdb |= (uint64_t)cqCqn;
        cdb |= (uint64_t)3 << 24;
        cdb |= (uint64_t)(cqTail & 0xFFFFFF) << 32;
        cdb |= (uint64_t)1 << 56;
        ub64.SetValue(0, cdb);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
        GlobalTensor<uint64_t> cdbGm;
        cdbGm.SetGlobalBuffer((__gm__ uint64_t *)cqDbHwVa);
        DataCopyExtParams cp{1, sizeof(uint64_t), 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
        DataCopyPad(cdbGm, ub64, cp);
        ub32.SetValue(0, cqTail);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
        GlobalTensor<uint32_t> ctailGm;
        ctailGm.SetGlobalBuffer((__gm__ uint32_t *)cqTailAddr);
        DataCopyExtParams cpT{1, sizeof(uint32_t), 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
        DataCopyPad(ctailGm, ub32, cpT);
        PipeBarrier<PIPE_MTE3>();
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        return true;
    }

    // MTE2-poll slot[peer] until >= expect. Self-heal: an RC flow can drop a
    // packet under fabric contention — every RDMA_RECV_SPIN_MILESTONE spins,
    // re-post (data, stamp) idempotently to the pending peer. chunkIndexedSrc:
    // RS data src = SendBase + peer*chunkBytes, else SendBase; recoverDstOff/
    // recoverLen locate the peer-side buffer for those re-posts.
    __aicore__ inline bool WaitStamp(uint32_t peer, uint32_t expect, bool chunkIndexedSrc,
                                     uint64_t recoverDstOff, uint32_t recoverLen)
    {
        GlobalTensor<uint32_t> slotGm;
        slotGm.SetGlobalBuffer(
            (__gm__ uint32_t *)((__gm__ uint8_t *)param->localMr.addr + (uint64_t)peer * 4));
        DataCopyParams cp;
        cp.blockLen = sizeof(uint32_t);
        cp.blockCount = 1;
        DataCopyPadParams padParams;
        padParams.isPad = false;
        uint32_t v = 0;
        uint32_t spins = 0;
        uint32_t recoveries = 0;
        const uint64_t t0 = AscendC::GetSystemCycle();
        do {
            DataCopyPad(ubRecv, slotGm, cp, padParams);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
            v = ubRecv.GetValue(0);
            if (v >= expect) {
                return true;
            }
            spins++;
            if (spins % RDMA_RECV_SPIN_MILESTONE == 0 && recoveries < RDMA_RECV_MAX_RECOVER) {
                recoveries++;
                repostCnt[peer]++;
                const uint64_t src =
                    chunkIndexedSrc ? SendBase() + (uint64_t)peer * chunkBytes : SendBase();
                PostDataSplitsAndStamp(
                    peer, src, param->remoteMrQp[peer * XLITE_RDMA_QPS_MAX].addr + recoverDstOff,
                    recoverLen);
            }
        } while (v < expect && AscendC::GetSystemCycle() - t0 < RDMA_WAIT_TIMEOUT_CYCLES);
        Mark(0xC0DE3U, v, expect, spins);
        return false;
    }

    // Publish MY stamp value into my own slot (peers read it from THEIR poll of
    // slot[myRankId] which we SGE via the batched data+stamp WQE pairs).
    __aicore__ inline void StoreMyStamp(uint32_t stamp)
    {
        StoreWordGmNicVisible(
            (__gm__ void *)((__gm__ uint8_t *)param->localMr.addr + (uint64_t)myRankId * 4), stamp);
    }

    __aicore__ inline void Mark(uint32_t tag, uint32_t p0, uint32_t p1, uint32_t p2)
    {
        __gm__ void *d =
            (__gm__ void *)((__gm__ uint8_t *)param->localMr.addr + XLITE_RDMA_DIAG_OFF);
        ub32.SetValue(0, tag);
        ub32.SetValue(1, p0);
        ub32.SetValue(2, p1);
        ub32.SetValue(3, p2);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::GlobalTensor<uint32_t> wGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(d));
        DataCopyExtParams cp{1, 4U * sizeof(uint32_t), 0, 0, 0};
        DataCopyPad(wGm, ub32, cp);
        PipeBarrier<PIPE_MTE3>();
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        Dcci(d);  // 16B at DIAG_OFF=64: one cache line
    }

    // ── Local copies ────────────────────────────────────────────────────────

    // GM → GM copy through the UB tile (input/output tensors are NOT registered;
    // only the scratch MR is). Tail handled by DataCopyPad byte semantics.
    __aicore__ inline void CopyGmGm(__gm__ uint8_t *dst, __gm__ uint8_t *src, uint64_t moveBytes)
    {
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer(src);
        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer(dst);
        DataCopyParams cp;
        cp.blockCount = 1;
        DataCopyPadParams padParams;
        padParams.isPad = false;
        uint64_t off = 0;
        while (off < moveBytes) {
            uint32_t tile =
                (moveBytes - off) > RDMA_COPY_TILE ? RDMA_COPY_TILE : (uint32_t)(moveBytes - off);
            cp.blockLen = tile;
            DataCopyPad(ubTile8, srcGm[off], cp, padParams);  // GM → UB (MTE2)
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(dstGm[off], ubTile8, cp);  // UB → GM (MTE3)
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            off += tile;
        }
        // MTE3→scalar sync before returning: the MTE3_MTE2 flag above only
        // orders the MTE2 pipe, so a scalar op issued right after (the
        // caller's DcciRange) could clean lines BEFORE the last MTE3 tile
        // lands in L2 — the write would then re-dirty them and NIC DMA reads
        // (no L2 snooping) would fetch stale HBM. The multicore path gets the
        // same guarantee from CrossCoreSetFlag<PIPE_MTE3> in CoreBarrier.
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    // ── Region bases (absolute, within MY scratch MR) ───────────────────────
    __aicore__ inline uint64_t SendBase()
    {
        return param->localMr.addr + XLITE_RDMA_OFF_SEND;
    }

    // Parity double-buffering: rsRecv/agRecv hold two sub-slots per peer slot;
    // this collective's data lives in parity = generation & 1 on BOTH sides
    // (sender computes the dst offset from its own generation — same value).
    __aicore__ inline uint64_t Parity()
    {
        return generation & 1ULL;
    }

    // QPs per edge actually used. Pinned to one: slices posted on QP q>0
    // would carry no completion signal (stamps ride QP 0 only), breaking
    // stamp-implies-data; re-enable multi-QP only with a per-slice arrival
    // signal.
    __aicore__ inline uint32_t QpUseCount()
    {
        return 1U;
    }
    __aicore__ inline uint64_t RsBase(uint32_t slotIdx)
    {
        const uint64_t cc = param->capBytes / rankSize;
        return param->localMr.addr + XLITE_RDMA_OFF_RS(param->capBytes) +
               (uint64_t)slotIdx * (2 * cc) + Parity() * cc;
    }
    __aicore__ inline uint64_t AgBase(uint32_t slotIdx)
    {
        const uint64_t cc = param->capBytes / rankSize;
        return param->localMr.addr + XLITE_RDMA_OFF_AG(param->capBytes) +
               (uint64_t)slotIdx * (2 * cc) + Parity() * cc;
    }

    // ── Stage timing: uint32 cycle stamps at scratch+96..159 (16 slots). RS/AG
    //    use 0..5; AR uses 0..5 for phase 1 and 6..11 for phase 2. Host divides
    //    by 50 (cyc/us) after D2H. Always-on, ~50ns per call.
    __aicore__ inline void Stage(uint32_t idx)
    {
        if (coreIdx != 0) {
            return;
        }
        *(__gm__ uint32_t *)((__gm__ uint8_t *)param->localMr.addr + XLITE_RDMA_STAGE_OFF +
                             idx * 4) = (uint32_t)AscendC::GetSystemCycle();
    }

    // Cross-core barrier (all launched cores must reach it). No-op single-core.
    __aicore__ inline void CoreBarrier()
    {
        if (cores > 1) {
            CrossCoreSetFlag<0x0, PIPE_MTE3>(1);
            CrossCoreWaitFlag(1);
        }
    }

    // Publish/observe the master's failure flag (scratch+84, NIC-visibly written).
    __aicore__ inline void SetFail(void)
    {
        StoreWordGmNicVisible(
            (__gm__ void *)((__gm__ uint8_t *)param->localMr.addr + RDMA_FAIL_OFF), 1U);
        StoreWordGmNicVisible((__gm__ void *)&param->hostFail, 1U);
    }
    __aicore__ inline bool FailFlagged(void)
    {
        Dcci((__gm__ void *)((__gm__ uint8_t *)param->localMr.addr + RDMA_FAIL_OFF));
        return *(__gm__ uint32_t *)((__gm__ uint8_t *)param->localMr.addr + RDMA_FAIL_OFF) != 0U;
    }

    // Data-parallel GM copy: each core moves its contiguous slice, then all
    // cores barrier. Single-core degenerates to the plain copy.
    __aicore__ inline void ParallelCopy(__gm__ uint8_t *dst, __gm__ uint8_t *src,
                                        uint64_t moveBytes)
    {
        if (cores == 1) {
            CopyGmGm(dst, src, moveBytes);
            return;
        }
        const uint64_t slice = moveBytes / cores;
        const uint64_t myOff = (uint64_t)coreIdx * slice;
        const uint64_t myLen = (coreIdx + 1U == cores) ? (moveBytes - myOff) : slice;
        if (myLen > 0) {
            CopyGmGm(dst + myOff, src + myOff, myLen);
        }
        CoreBarrier();
    }

    // Data-parallel self-priming reduce of my chunk slice: contribution s==0
    // plain-copies (primes the slice), s>0 atomic-adds. Callers must have
    // barrier-released before this (rsRecv contents final).
    __aicore__ inline void ParallelReduce(uint64_t reduceDstOff)
    {
        const uint64_t tileElems = RDMA_COPY_TILE / sizeof(T);
        const uint64_t elemsPerCore = chunkElems / cores;
        const uint64_t myStart = (uint64_t)coreIdx * elemsPerCore;
        const uint64_t myElems = (coreIdx + 1U == cores) ? (chunkElems - myStart) : elemsPerCore;
        if (myElems == 0) {
            return;
        }
        GlobalTensor<T> outGm;
        outGm.SetGlobalBuffer((__gm__ T *)((__gm__ uint8_t *)outPtr + reduceDstOff));
        // Pad-form DataCopy, not plain DataCopy: the host contract only pins
        // chunkBytes%32==0, so multicore slices are not 32B multiples — a
        // plain DataCopy on such a tail is UB. Pad-free transfers exactly
        // elems elements (atomic-add tail semantics unchanged).
        DataCopyParams cp;
        cp.blockCount = 1;
        DataCopyPadParams padParams;
        padParams.isPad = false;
        for (uint32_t s = 0; s < rankSize; s++) {
            if (s == 1) {
                SetAtomicAdd<T>();  // s==0 tiles were plain (primed the slice)
            }
            const uint64_t srcBase =
                (s == myRankId) ? SendBase() + (uint64_t)myRankId * chunkBytes : RsBase(s);
            GlobalTensor<T> srcGm;
            srcGm.SetGlobalBuffer((__gm__ T *)srcBase);
            for (uint64_t e = myStart; e < myStart + myElems; e += tileElems) {
                const uint32_t elems = (myStart + myElems - e) > tileElems
                                           ? (uint32_t)tileElems
                                           : (uint32_t)(myStart + myElems - e);
                cp.blockLen = elems * sizeof(T);  // DataCopyPad blockLen is BYTES
                DataCopyPad(ubTile, srcGm[e], cp, padParams);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopyPad(outGm[e], ubTile, cp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        SetAtomicNone();
    }

    // ── Collectives ─────────────────────────────────────────────────────────

    // AG: in = my chunk (bytes); out = full (rankSize*bytes). No reduce needed.
    __aicore__ inline bool RunAllGather()
    {
        const uint32_t stamp = generation * 2U;
        Stage(0);
        ParallelCopy((__gm__ uint8_t *)SendBase(), inPtr, bytes);
        Stage(1);
        DcciRange((__gm__ void *)SendBase(), bytes);  // MTE3 copy-in -> NIC-visible
        const uint64_t agDstOff = XLITE_RDMA_OFF_AG(param->capBytes) +
                                  (uint64_t)myRankId * (2 * param->capBytes / rankSize) +
                                  Parity() * (param->capBytes / rankSize);
        bool ok = true;
        if (coreIdx == 0) {
            StoreMyStamp(stamp);
            for (uint32_t p = 0; p < rankSize; p++) {
                if (p == myRankId) {
                    continue;
                }
                PostDataSplitsAndStamp(p, SendBase(),
                                       param->remoteMrQp[p * XLITE_RDMA_QPS_MAX].addr + agDstOff,
                                       (uint32_t)bytes);
            }
            Stage(2);
            // Stage(3) anchors the wait-start boundary for the stage-timing
            // dump (s4 = pure wait duration): the CQ drain runs after the
            // wait, so the s3->s4 window is the wait itself.
            Stage(3);
            ok = WaitThenDrain(stamp, false, agDstOff, (uint32_t)bytes);
            Stage(4);
            if (!ok) {
                SetFail();
            }
        }
        CoreBarrier();
        if (!FailFlagged()) {  // strided chunk copy-out (chunk me from inPtr)
            for (uint32_t j = coreIdx; j < rankSize; j += cores) {
                __gm__ uint8_t *src = (j == myRankId) ? inPtr : (__gm__ uint8_t *)AgBase(j);
                // No read-side invalidate: NIC DMA writes are always visible to
                // core reads (see DcciRange's hardware-model note) — polls of
                // NIC-written slots ran bare across 11k+ iterations.
                CopyGmGm(outPtr + (uint64_t)j * bytes, src, bytes);
            }
        }
        Stage(5);
        return ok && !FailFlagged();
    }

    // Sync all peers: wait for every peer's stamp first (one network round trip
    // on the critical path), THEN drain the send CQs — once the stamps arrived,
    // my own WQEs have executed at each peer, so their CQEs are already present
    // and the drain never blocks. chunkIndexedSrc/recoverDstOff/recoverLen feed
    // the WaitStamp recovery re-posts (see WaitStamp).
    __aicore__ inline bool WaitThenDrain(uint32_t stamp, bool chunkIndexedSrc,
                                         uint64_t recoverDstOff, uint32_t recoverLen)
    {
        if (coreIdx == 0) {
            for (uint32_t p = 0; p < rankSize; p++) {
                repostCnt[p] = 0;
            }
        }
        for (uint32_t p = 0; p < rankSize; p++) {
            if (p != myRankId && !WaitStamp(p, stamp, chunkIndexedSrc, recoverDstOff, recoverLen)) {
                return false;
            }
        }
        // Blocking quiet: wait for every WQE THIS phase posted (data+stamp, plus
        // recovery re-posts) to complete before the caller reuses the source
        // buffer or returns — "drain until empty" alone cannot prove that.
        for (uint32_t p = 0; p < rankSize; p++) {
            if (p != myRankId && !DrainPeer(p, QpUseCount(), recoverLen, repostCnt[p])) {
                return false;
            }
        }
        return true;
    }

    // RS: in = full (rankSize*bytes); out = my reduced chunk (bytes).
    // reduceDstOff = where the reduced chunk lands in outPtr: 0 for the RS entry
    // (out is the chunk tensor), myRankId*chunkBytes for the AR entry (out is the
    // full buffer). Self-priming — the host does not pre-zero the output.
    __aicore__ inline bool RunReduceScatter(uint64_t reduceDstOff)
    {
        const uint32_t stamp = generation * 2U;
        Stage(0);
        ParallelCopy((__gm__ uint8_t *)SendBase(), inPtr, bytes);
        Stage(1);
        DcciRange((__gm__ void *)SendBase(), bytes);  // MTE3 copy-in -> NIC-visible
        const uint64_t rsDstOff = XLITE_RDMA_OFF_RS(param->capBytes) +
                                  (uint64_t)myRankId * (2 * param->capBytes / rankSize) +
                                  Parity() * (param->capBytes / rankSize);
        bool ok = true;
        if (coreIdx == 0) {
            StoreMyStamp(stamp);
            for (uint32_t r = 0; r < rankSize; r++) {
                if (r == myRankId) {
                    continue;
                }
                PostDataSplitsAndStamp(r, SendBase() + (uint64_t)r * chunkBytes,
                                       param->remoteMrQp[r * XLITE_RDMA_QPS_MAX].addr + rsDstOff,
                                       (uint32_t)chunkBytes);
            }
            Stage(2);
            // Wait-start boundary anchor — see the RunAllGather note above.
            Stage(3);
            ok = WaitThenDrain(stamp, true, rsDstOff, (uint32_t)chunkBytes);
            Stage(4);
            if (!ok) {
                SetFail();
            }
        }
        // No read-side invalidate on rsRecv (NIC writes are read-visible).
        CoreBarrier();  // release: rsRecv contents final (and L2-invalidated)
        const bool failed = FailFlagged();
        if (!failed) {
            ParallelReduce(reduceDstOff);
        }
        Stage(5);
        return ok && !failed;
    }

    // AR = RS + AG. Zero-fill + atomic-add reduce, then recopy the reduced chunk
    // through sendArea for the AG phase.
    __aicore__ inline bool RunAllReduce()
    {
        if (!RunReduceScatter((uint64_t)myRankId * chunkBytes)) {
            return false;
        }
        const uint32_t stamp = generation * 2U + 1U;
        Stage(6);
        // reduced chunk → sendArea, partitioned by the SAME elems formula as
        // ParallelReduce so each core re-copies exactly the slice it reduced
        const uint64_t elemsPerCore = chunkElems / cores;
        const uint64_t myStart = (uint64_t)coreIdx * elemsPerCore;
        const uint64_t myElems = (coreIdx + 1U == cores) ? (chunkElems - myStart) : elemsPerCore;
        if (myElems > 0) {
            CopyGmGm((__gm__ uint8_t *)SendBase() + myStart * sizeof(T),
                     outPtr + (uint64_t)myRankId * chunkBytes + myStart * sizeof(T),
                     myElems * sizeof(T));
        }
        CoreBarrier();
        Stage(7);
        DcciRange((__gm__ void *)SendBase(), chunkBytes);  // reduced chunk -> NIC-visible
        const uint64_t ag2DstOff = XLITE_RDMA_OFF_AG(param->capBytes) +
                                   (uint64_t)myRankId * (2 * param->capBytes / rankSize) +
                                   Parity() * (param->capBytes / rankSize);
        bool ok = true;
        if (coreIdx == 0) {
            StoreMyStamp(stamp);
            for (uint32_t p = 0; p < rankSize; p++) {
                if (p == myRankId) {
                    continue;
                }
                PostDataSplitsAndStamp(p, SendBase(),
                                       param->remoteMrQp[p * XLITE_RDMA_QPS_MAX].addr + ag2DstOff,
                                       (uint32_t)chunkBytes);
            }
            Stage(8);
            // Wait-start boundary anchor — see the RunAllGather note above.
            Stage(9);
            ok = WaitThenDrain(stamp, false, ag2DstOff, (uint32_t)chunkBytes);
            Stage(10);
            if (!ok) {
                SetFail();
            }
        }
        // No read-side invalidate on agRecv (NIC writes are read-visible).
        CoreBarrier();
        const bool failed = FailFlagged();
        if (!failed) {  // strided chunk copy-out (chunk me already reduced in place)
            for (uint32_t j = coreIdx; j < rankSize; j += cores) {
                if (j == myRankId) {
                    continue;
                }
                CopyGmGm(outPtr + (uint64_t)j * chunkBytes, (__gm__ uint8_t *)AgBase(j),
                         chunkBytes);
            }
        }
        Stage(11);
        return ok && !failed;
    }

    __aicore__ inline void Finish()
    {
        StoreWordGmNicVisible(
            (__gm__ void *)((__gm__ uint8_t *)param->localMr.addr + XLITE_RDMA_MARK_OFF),
            0x600D01U);
        Dcci((__gm__ void *)((__gm__ uint8_t *)param->localMr.addr +
                             XLITE_RDMA_STAGE_OFF));  // flush stage stamps
    }

private:
    __gm__ struct RdmaParam *param;
    __gm__ uint8_t *inPtr;
    __gm__ uint8_t *outPtr;
    uint64_t bytes;
    uint64_t chunkBytes;
    uint64_t chunkElems;
    uint32_t myRankId;
    uint32_t rankSize;
    uint32_t generation;
    uint32_t coreIdx;
    uint32_t cores;
    uint32_t repostCnt[XLITE_CCL_MAX_RANK_SIZE];  // self-healing re-posts per peer, this phase
    LocalTensor<uint64_t> ub64;
    LocalTensor<uint32_t> ub32;
    LocalTensor<uint32_t> ubRecv;
    LocalTensor<T> ubTile;
    LocalTensor<uint8_t> ubTile8;   // byte view over the same UB tile
    LocalTensor<uint8_t> ubWqe;     // descriptor stage: assembled in UB, bulk-copied
    LocalTensor<uint32_t> ubWqe32;  // word-granularity view over the stage
    uint32_t curRkey;               // per-post keys staged for FillWqeUb
    uint32_t curLkey;
};

// ── Kernel entries ──────────────────────────────────────────────────────────

// Entry-contract violation marker (defense in depth — the host gates cover
// these contracts, so this should never fire). The rank returns without
// posting stamps, so its peers hit the 60s budget and fail loud; the flag
// keeps the forensics page truthful about why. Best-effort visibility (a
// scalar store + Dcci, the pre-UB-bulk pattern): fine for a never-fire path.
__aicore__ inline void RdmaEntryReject(__gm__ struct RdmaParam *param)
{
    __gm__ uint32_t *f = (__gm__ uint32_t *)((__gm__ uint8_t *)param->localMr.addr + RDMA_FAIL_OFF);
    *f = 1U;
    __asm__ __volatile__("");
    AscendC::GlobalTensor<uint8_t> gmView;
    gmView.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(f));
    AscendC::DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE,
                                      DcciDst::CACHELINE_OUT>(gmView[0]);
    __asm__ __volatile__("");
    __gm__ uint32_t *hf = &param->hostFail;
    *hf = 1U;
    __asm__ __volatile__("");
    AscendC::GlobalTensor<uint8_t> hfView;
    hfView.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hf));
    AscendC::DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE,
                                      DcciDst::CACHELINE_OUT>(hfView[0]);
    __asm__ __volatile__("");
}

#define RDMA_CCL_CHECK(x)                                  \
    if (!(x)) {                                            \
        RdmaEntryReject((__gm__ struct RdmaParam *)param); \
        return;                                            \
    }

extern "C" __global__ __aicore__ void rdma_allgather(GM_ADDR param, GM_ADDR input, GM_ADDR output,
                                                     uint64_t bytes, uint32_t rankId,
                                                     uint32_t rankSize, uint64_t generation)
{
    // bytes (the AG chunk) must fit the peer's agRecv slot — oversize would
    // write past the peer's MR and wedge the NIC (fail safe, no WQEs posted).
    // Byte granularity is fine: AG addressing uses bytes and the chunkCap slot
    // math only; chunkBytes (bytes/rankSize) is an RS/AR quantity.
    RDMA_CCL_CHECK(rankSize > 1 && bytes > 0 &&
                   bytes <= ((__gm__ struct RdmaParam *)param)->capBytes / rankSize);
    RdmaCclT<uint8_t> op;
    op.Init(param, input, output, bytes, rankId, rankSize, generation);
    if (op.RunAllGather()) {
        op.Finish();
    }
}

// RS/AR dtype-tagged entries; chunkBytes must be 32B-aligned and dtype-sized
// (host rejects unaligned sizes and falls back to HCCL).
#define RDMA_RS_AR_FUNC_DEFINE(suffix, cpptype)                                                 \
    extern "C" __global__ __aicore__ void rdma_reduce_scatter_##suffix(                         \
        GM_ADDR param, GM_ADDR input, GM_ADDR output, uint64_t bytes, uint32_t rankId,          \
        uint32_t rankSize, uint64_t generation)                                                 \
    {                                                                                           \
        RDMA_CCL_CHECK(rankSize > 1 && bytes > 0 && bytes % rankSize == 0 &&                    \
                       bytes / rankSize % 32 == 0 && bytes / rankSize % sizeof(cpptype) == 0 && \
                       bytes <= ((__gm__ struct RdmaParam *)param)->capBytes);                  \
        RdmaCclT<cpptype> op;                                                                   \
        op.Init(param, input, output, bytes, rankId, rankSize, generation);                     \
        if (op.RunReduceScatter(0)) {                                                           \
            op.Finish();                                                                        \
        }                                                                                       \
    }                                                                                           \
    extern "C" __global__ __aicore__ void rdma_allreduce_##suffix(                              \
        GM_ADDR param, GM_ADDR input, GM_ADDR output, uint64_t bytes, uint32_t rankId,          \
        uint32_t rankSize, uint64_t generation)                                                 \
    {                                                                                           \
        RDMA_CCL_CHECK(rankSize > 1 && bytes > 0 && bytes % rankSize == 0 &&                    \
                       bytes / rankSize % 32 == 0 && bytes / rankSize % sizeof(cpptype) == 0 && \
                       bytes <= ((__gm__ struct RdmaParam *)param)->capBytes);                  \
        RdmaCclT<cpptype> op;                                                                   \
        op.Init(param, input, output, bytes, rankId, rankSize, generation);                     \
        if (op.RunAllReduce()) {                                                                \
            op.Finish();                                                                        \
        }                                                                                       \
    }

RDMA_RS_AR_FUNC_DEFINE(float16_t, float16_t)
RDMA_RS_AR_FUNC_DEFINE(bfloat16_t, bfloat16_t)
RDMA_RS_AR_FUNC_DEFINE(float, float)
RDMA_RS_AR_FUNC_DEFINE(int32_t, int32_t)
