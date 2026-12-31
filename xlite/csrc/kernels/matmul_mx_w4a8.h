/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "matmul.h"
#include "group_tile_walker.h"
using namespace AscendC;

#if defined(__DAV_C310__)

// W4A8 MXFP fused kernel (issue #47 T5 Phase B, dav_3510): a single
// KERNEL_TYPE_MIX_AIC_1_2 launch where an AIV prologue expands the packed
// fp4x2_e2m1 checkpoint bytes to fp8 e4m3 in UB and writes them straight into
// L1 (B1 position — no GM round trip), while the AIC side runs the
// f8 x f8 MmadMx over each L1B window under a CrossCore double-buffer
// handshake (catlass example 59's architecture, adapted to the xlite Matmul
// driver's tiling and event discipline).
//
// Numerics: the bit-splice expansion (nibble e2e1m -> e4m3 exponent field)
// yields value x 2^-6 exactly for every e2m1 code (e2m1 bias 1 -> e4m3 bias 7).
// The +6 exponent is pre-added by the caller into the B-side e8m0 scale
// bytes (E8M0 is a pure power of two; adding a constant to the byte scales
// the group by 2^6 losslessly), so the GM weight/scale contract stays the raw
// checkpoint layout and the in-cube math matches the W4A8 semantics bit for
// bit: C = sum_k (SA[m,g] A[m,k]) (SB[n,g] B[n,k]).
//
// Operand contract (per the vllm-ascend W4A8-MXFP consumer face):
//   x      (m, k)     fp8_e4m3fn ND row-major (npu_dynamic_mx_quant output)
//   xScale (m, k/32)  e8m0 bytes, flat row-major (the pair layout flattened)
//   w      (n, k/2)   packed fp4x2_e2m1 bytes, ND row-major, low nibble first
//   wScale (n, k/32)  e8m0 bytes, flat row-major
//   z      (m, n)     fp16 ND
//   bias   (n)        fp32 or absent (BiasTable, AIC-side like Matmul)
//   k % 64 == 0 (pair-packed scale rows), m/n arbitrary (tile padded).
class MatmulMxW4A8
{
public:
    __aicore__ inline MatmulMxW4A8()
    {
    }

    // L1 layout (contiguous, A1/B1/C1 software labels share one physical L1 —
    // the a1/b1-same-buffer hazard from the mx L1 probe):
    //   [0, l1ASize)         A data tiles (k8 window, ping-pong)
    //   [l1ASize, +l1BSize)  B data tiles (k4 window, ping-pong, fp8 after expand)
    //   [.., +l1AScaleSize)  A e8m0 scale tiles (ping-pong)
    //   [.., +l1BScaleSize)  B e8m0 scale tiles (ping-pong, caller +6 pre-added)
    //   [.., +biasSize)      fp32 bias staging (C1)
    // UB layout (AIV side, per ping-pong slot):
    //   [0, ubInBytes)   packed fp4 staging window
    //   [ubInBytes, +ubOutBytes)  expanded fp8 window (2x)
    // The A-side path (GM->L1 Nd2Nz, L1->L0A Mx LoadData) is the existing
    // Matmul<fp8, float, half, MxScale=true> machinery driven by this class.
    __aicore__ inline void Init(uint64_t m0, uint64_t n0, uint64_t k0, bool hasBias)
    {
        SetHF32Mode(false);
        SetMaskNorm();
        SetAtomicNone();

        if (m0 == (uint64_t)-1) {
            m0 = 128;
            n0 = 256;
            k0 = 64;
        }
        this->m0 = m0;
        this->n0 = n0;
        this->k0 = k0;
        this->hasBias = hasBias;
        // Pair-packed e8m0 scale windows and the 16-row NZ fractal both need
        // these granularities; the host tiling honours them (n0 <= 256,
        // k0 = 64 for the w4a8 route).
        assert(k0 % 64 == 0);
        assert(n0 % 16 == 0);

        this->k8TileSize = k0 << 3;
        this->k4TileSize = k0 << 2;

        int l1ATileBytes = m0 * k8TileSize;  // fp8 A data
        int l1BTileBytes = n0 * k4TileSize;  // fp8 B data (expanded)
        int l1AScaleTileBytes = m0 * (k8TileSize / 64) * 2;
        int l1BScaleTileBytes = n0 * (k4TileSize / 64) * 2;
        int l1BiasTileBytes = hasBias ? n0 * sizeof(float) : 0;

        uint64_t off = 0;
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l1aBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A1);
            l1aBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l1ATileBytes;
        }
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l1bBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::B1);
            l1bBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l1BTileBytes;
        }
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l1AScaleBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A1);
            l1AScaleBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l1AScaleTileBytes;
        }
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l1BScaleBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::B1);
            l1BScaleBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l1BScaleTileBytes;
        }
        if (hasBias) {
            l1BiasBuf.address_.logicPos = static_cast<uint8_t>(TPosition::C1);
            l1BiasBuf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l1BiasTileBytes;
        }
        assert(off <= TOTAL_L1_SIZE);

        // AIV UB windows: packed fp4 staging + expanded fp8, two ping-pong
        // slots (the B scale rides the AIC's GM dn2nz path).
        // +128B tail pad: the expand's LoadAlign is full-width (256B) per
        // row, so the last row reads one row-pitch past its tail.
        this->ubInBytes = ROUND_UP(n0 * k4TileSize / 2, 128) + 128;
        this->ubOutBytes = ROUND_UP(n0 * k4TileSize, 128);
        uintptr_t ubOff = 0;
        this->ubWinBase = (__ubuf__ uint8_t *)ubOff;
        ubOff += (this->ubInBytes + this->ubOutBytes) * PINGPONG_BUF_NUM;
        assert(ubOff <= UB_SIZE);

        // L0 layout mirrors Matmul (fp8 A/B data, Mx scale companions ride the
        // 5-arg LoadData; L0A_MX/L0B_MX addressed as data/16 by hardware).
        int l0ATileBytes = m0 * k0;
        int l0BTileBytes = n0 * k0;
        off = 0;
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l0aBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A2);
            l0aBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l0ATileBytes;
        }
        off = 0;
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l0bBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::B2);
            l0bBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l0BTileBytes;
        }
        l0BiasBuf.address_.logicPos = static_cast<uint8_t>(TPosition::C2);
        l0BiasBuf.address_.bufferAddr = 0;
        l0cBuf.address_.logicPos = static_cast<uint8_t>(TPosition::CO1);
        l0cBuf.address_.bufferAddr = 0;
    }

    // Per-pipe initial flags. Event ids follow the Matmul scheme; the B-window
    // CrossCore handshake uses ids 6/7 (AIV->AIC data-ready) and 8/9 (AIC->AIV
    // buffer-free) paired per ping-pong slot, each side owning one flag id.
    __aicore__ inline void SetFlags()
    {
#if defined(__DAV_C310_CUBE__)
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::FIX_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        // Pre-arm the buffer-free flags: each L1B slot starts "free", one
        // credit per AIV sub-block (the intra-block flag id +FLAG_ID_MAX maps
        // to sub-block 1). The AIV's per-window unconditional buffer-free
        // wait consumes these on first use, and the closing waits in
        // WaitFlags balance the ledger.
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            CrossCoreSetFlag<0x4, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + i);
            CrossCoreSetFlag<0x4, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX + i);
        }
#elif defined(__DAV_C310_VEC__)
        // AIV: both UB windows start "free for MTE2" and "free for the V-pipe
        // expand" (the Reg ops run on the V pipe; see W4A8ExpandWindow).
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            SetFlag<HardEvent::V_MTE2>(W4A8_UB_EVENT + i);
            SetFlag<HardEvent::MTE3_V>(W4A8_UB_EVENT + i);
        }
#endif
    }

    __aicore__ inline int64_t TaskTilesInit(GM_ADDR x, GM_ADDR w, GM_ADDR z, GM_ADDR xScale,
                                            GM_ADDR wScale, GM_ADDR bias, uint64_t m, uint64_t n,
                                            uint64_t k)
    {
        this->xGmBuf.SetGlobalBuffer((__gm__ fp8_e4m3fn_t *)x);
        this->cGmBuf.SetGlobalBuffer((__gm__ half *)z);
        this->xScaleGmBuf.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(xScale));
        this->wScaleGmBuf.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wScale));
        this->wU8Gm = reinterpret_cast<__gm__ uint8_t *>(w);
        this->biasGmBuf.SetGlobalBuffer((__gm__ float *)bias);
        this->m = m;
        this->n = n;
        this->k = k;
        this->nLoop = DIV_ROUND_UP(n, n0);
        this->mLoop = DIV_ROUND_UP(m, m0);
        return static_cast<int64_t>(nLoop) * mLoop;
    }

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR z, GM_ADDR xScale, GM_ADDR wScale,
                               GM_ADDR bias, uint64_t m, uint64_t n, uint64_t k)
    {
        SetFlags();
        int64_t tiles = TaskTilesInit(x, w, z, xScale, wScale, bias, m, n, k);
        // AIC and AIV mirror the same flattened (block_idx, stride block_num)
        // tile stream — the CrossCore handshake pairs each AIC with the AIV
        // sub-blocks of its own physical block over the mode-0x4 intra-block
        // channel: each AIV sub sets/waits its own hardware id, so the AIC
        // addresses both ids explicitly (base and +FLAG_ID_MAX).
        for (int64_t idx = block_idx; idx < tiles; idx += block_num) {
            RunTileByIdx(idx);
        }
        WaitFlags();
    }

    __aicore__ inline void WaitFlags()
    {
#if defined(__DAV_C310_CUBE__)
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
#elif defined(__DAV_C310_VEC__)
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            WaitFlag<HardEvent::MTE3_V>(W4A8_UB_EVENT + i);
            WaitFlag<HardEvent::V_MTE2>(W4A8_UB_EVENT + i);
            // Close the buffer-free ledger: the AIC pre-armed one credit per
            // slot at init, and this sub consumed exactly one per window —
            // the leftover credit per slot fires here once the AIC's last
            // release lands (also guarantees the AIC has drained its final
            // L1B LoadData before the kernel exits).
            CrossCoreWaitFlag<0x4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + i);
        }
#endif
    }

private:
    static constexpr uint16_t AIV_SYNC_AIC_FLAG = 6;  // data-ready, per slot +i
    static constexpr uint16_t AIC_SYNC_AIV_FLAG = 8;  // buffer-free, per slot +i
    // Intra-block channel: the AIV sub-blocks' hardware ids are the base id
    // and base+FLAG_ID_MAX (the AIC addresses each sub explicitly; an AIV's
    // own wait/set auto-maps to its sub-block id).
    static constexpr uint16_t FLAG_ID_MAX = 16;
    static constexpr uint16_t W4A8_UB_EVENT = 2;  // UB window lifecycle ids

    // GM operands (the e8m0 scale rows ride the half view, mirroring Matmul:
    // the dn2nz DataCopy counts halves).
    GlobalTensor<fp8_e4m3fn_t> xGmBuf;
    GlobalTensor<half> cGmBuf;
    GlobalTensor<half> xScaleGmBuf;
    GlobalTensor<half> wScaleGmBuf;
    __gm__ uint8_t *wU8Gm = nullptr;  // AIV: packed weight bytes
    GlobalTensor<float> biasGmBuf;

    // L1 tiles (AIC consumes; the AIV produces the B ones).
    LocalTensor<fp8_e4m3fn_t> l1aBuf[PINGPONG_BUF_NUM];
    LocalTensor<fp8_e4m3fn_t> l1bBuf[PINGPONG_BUF_NUM];
    LocalTensor<fp8_e8m0_t> l1AScaleBuf[PINGPONG_BUF_NUM];
    LocalTensor<fp8_e8m0_t> l1BScaleBuf[PINGPONG_BUF_NUM];
    LocalTensor<float> l1BiasBuf;
    LocalTensor<fp8_e4m3fn_t> l0aBuf[PINGPONG_BUF_NUM];
    LocalTensor<fp8_e4m3fn_t> l0bBuf[PINGPONG_BUF_NUM];
    LocalTensor<float> l0BiasBuf;
    LocalTensor<float> l0cBuf;
    LocalTensor<uint64_t> fixpipeDummy;  // type carrier for the no-dequant fixpipe call

    // AIV UB windows (vec build only).
    __ubuf__ uint8_t *ubWinBase = nullptr;
    int ubInBytes = 0;   // one slot's packed fp4 staging
    int ubOutBytes = 0;  // one slot's expanded fp8 window

    uint64_t m = 0, n = 0, k = 0;
    uint64_t m0 = 0, n0 = 0, k0 = 0;
    uint64_t nBlockSize = 16;
    uint64_t mBlockSize = 16;
    uint64_t kBlockSize = 32;  // fp8 elements per 32B L0 block
    int k8TileSize = 0;
    int k4TileSize = 0;
    int mLoop = 0, nLoop = 0;
    bool hasBias = false;

    __aicore__ inline void RunTileByIdx(int64_t idx)
    {
        int64_t midx = idx / nLoop;
        int64_t nidx = idx % nLoop;
        RunTileBody(midx, nidx);
    }

    __aicore__ inline void RunTileBody(int64_t midx, int64_t nidx);
};

// ---------------------------------------------------------------------------
// AIC side (cube): the A path is Matmul's (GM Nd2Nz -> L1 -> Mx LoadData);
// the B path consumes the AIV-written L1B windows under the CrossCore
// handshake instead of loading from GM.
// ---------------------------------------------------------------------------
#if defined(__DAV_C310_CUBE__)
__aicore__ inline void MatmulMxW4A8::RunTileBody(int64_t midx, int64_t nidx)
{
    int kTileBlockNum = k0 / kBlockSize;
    int kLoop = DIV_ROUND_UP(k, k0);

    int nOffset = nidx * n0;
    int mOffset = midx * m0;
    int mActual = MIN(m0, m - mOffset);
    int mActualBlockPad = ROUND_UP(mActual, mBlockSize);
    int mActualBlockNum = DIV_ROUND_UP(mActual, mBlockSize);
    int nActual = MIN(n0, n - nOffset);
    int nActualBlockPad = ROUND_UP(nActual, nBlockSize);
    int nActualBlockNum = DIV_ROUND_UP(nActual, nBlockSize);

    GlobalTensor<half> outGm = cGmBuf[mOffset * n + nOffset];
    bool loadBias = false;

    // Bias GM -> L1 -> BiasTable (C2), the Matmul recipe. The leading M_MTE1
    // wait consumes the PREVIOUS tile's end-of-tile release of l0BiasBuf
    // (M finished reading it) — without it the MTE1 restage races the prior
    // tile's CalMmadWithBias.
    if (hasBias) {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        DataCopy(l1BiasBuf, biasGmBuf[nOffset], nActualBlockPad);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        DataCopy(
            l0BiasBuf, l1BiasBuf,
            {1, (uint16_t)(DIV_ROUND_UP(nActualBlockPad * sizeof(float), C2_DATABLOCK)), 0, 0});
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        loadBias = true;
    }

    int pingpongL1A = 0;
    int pingpongL1B = 0;
    int aScaleWinPairs[PINGPONG_BUF_NUM] = {0, 0};
    int bScaleWinPairs[PINGPONG_BUF_NUM] = {0, 0};

    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    int kOffset = 0;
    for (int kIdx = 0; kIdx < kLoop; kIdx++) {
        int kIdx8 = kIdx % 8;
        int kIdx4 = kIdx % 4;
        int kIdx2 = kIdx % 2;

        /* A GM -> L1 (data + e8m0 scale), the Matmul Mx recipe. */
        if (kIdx8 == 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + pingpongL1A);
            int kRemSize = MIN(k8TileSize, k - kOffset);
            CopyGmToL1Nd2Nz(l1aBuf[pingpongL1A],
                            xGmBuf[static_cast<uint64_t>(mOffset) * k + kOffset], mActual, kRemSize,
                            k, mActualBlockPad);
            int kRemPairs = kRemSize / 64;
            aScaleWinPairs[pingpongL1A] = kRemPairs;
            Dn2NzParams scaleParams;
            scaleParams.dnNum = 1;
            scaleParams.dValue = mActual;
            scaleParams.nValue = kRemPairs;
            scaleParams.srcDnMatrixStride = 0;
            scaleParams.srcDValue = static_cast<uint64_t>(k / 64);
            scaleParams.dstNzC0Stride = kRemPairs;
            scaleParams.dstNzNStride = 1;
            scaleParams.dstNzMatrixStride = 0;
            DataCopy(l1AScaleBuf[pingpongL1A].template ReinterpretCast<half>(),
                     xScaleGmBuf[static_cast<uint64_t>(mOffset) * (k / 64) + kOffset / 64],
                     scaleParams);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + pingpongL1A);
        }

        /* B window: the data comes from the AIV prologue (handshake below);
         * the e8m0 scale rides the regular GM->L1 dn2nz staging like
         * Matmul's B scale (the +2^6 compensation folded by the host into
         * the GM scale bytes — see the op guard note). */
        if (kIdx4 == 0) {
            // MTE1_MTE2 handshake around the B-scale dn2nz (the Matmul B
            // recipe): wait the slot's prior MTE1 LoadData drain before the
            // MTE2 overwrite, then arm + wait the completion before the
            // LoadData below reads it.
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2 + pingpongL1B);
            int kRemSize = MIN(k4TileSize, k - kOffset);
            bScaleWinPairs[pingpongL1B] = kRemSize / 64;
            Dn2NzParams bScaleParams;
            bScaleParams.dnNum = 1;
            bScaleParams.dValue = nActual;
            bScaleParams.nValue = kRemSize / 64;
            bScaleParams.srcDnMatrixStride = 0;
            bScaleParams.srcDValue = static_cast<uint64_t>(k / 64);
            bScaleParams.dstNzC0Stride = kRemSize / 64;
            bScaleParams.dstNzNStride = 1;
            bScaleParams.dstNzMatrixStride = 0;
            DataCopy(l1BScaleBuf[pingpongL1B].template ReinterpretCast<half>(),
                     wScaleGmBuf[static_cast<uint64_t>(nOffset) * (k / 64) + kOffset / 64],
                     bScaleParams);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2 + pingpongL1B);
            // Data-ready wait: the AIV finished writing this L1B window.
            // Mode 0x4 is the intra-block channel; each AIV sub-block sets its
            // own hardware id, so the AIC waits both ids explicitly.
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(AIV_SYNC_AIC_FLAG + pingpongL1B);
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(AIV_SYNC_AIC_FLAG + FLAG_ID_MAX + pingpongL1B);
        }

        int kActual = MIN(k0, k - kOffset);
        int kActualBlockPad = ROUND_UP(kActual, kBlockSize);
        int kActualBlockNum = DIV_ROUND_UP(kActual, kBlockSize);

        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0 + kIdx2);

        /* A L1 -> L0A + L0A_MX (5-arg Mx LoadData). */
        if (kIdx8 == 0) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + pingpongL1A);
        }
        CopyToL0AColMx(l0aBuf[kIdx2], l1aBuf[pingpongL1A], l1AScaleBuf[pingpongL1A],
                       mActualBlockNum, kIdx8 * kTileBlockNum, kActualBlockNum,
                       aScaleWinPairs[pingpongL1A]);
        if (kIdx8 == 7 || kIdx == kLoop - 1) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + pingpongL1A);
            pingpongL1A = 1 - pingpongL1A;
        }

        /* B L1 -> L0B + L0B_MX: the expanded fp8 sits in L1 in the k-major NZ
         * pitch the Matmul B path uses (AIV wrote it that way); the B scale
         * (already +6) rides the same 5-arg load. */
        if (kIdx4 == 0) {
            // The B-scale MTE2 landing must precede the 5-arg LoadData that
            // consumes it (same event pair as the staging above).
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2 + pingpongL1B);
        }
        // (The AIV's data-ready CrossCore flag rides PIPE_MTE3, so it fires
        // only after its UB->L1 writes land; the wait above already orders
        // this MTE1 load behind the B DATA. The scale ordering is the local
        // pair just waited.)
        CopyToL0BColMx(l0bBuf[kIdx2], l1bBuf[pingpongL1B], l1BScaleBuf[pingpongL1B],
                       nActualBlockNum, kIdx4 * kTileBlockNum, kActualBlockNum,
                       bScaleWinPairs[pingpongL1B]);
        if (kIdx4 == 3 || kIdx == kLoop - 1) {
            // Slot flip: release the L1B slot to the AIV (fires after the
            // CopyToL0BColMx above drains — the flag rides PIPE_MTE1) and
            // re-arm the local MTE1->MTE2 handoff so the next window's scale
            // staging can overwrite the slot (the Matmul B flip recipe).
            // Mode 0x4 intra-block: one set per AIV sub-block, so both ids.
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2 + pingpongL1B);
            CrossCoreSetFlag<0x4, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + pingpongL1B);
            CrossCoreSetFlag<0x4, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX + pingpongL1B);
            pingpongL1B = 1 - pingpongL1B;
        }

        /* Mmad L0A L0B -> L0C (f8 x f8, in-cube e8m0 scales). */
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + kIdx2);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0 + kIdx2);
        if (mActualBlockNum * nActualBlockNum < 10) {
            AicPipeBarrier<PIPE_M>();
        }
        if (hasBias && kIdx == 0) {
            if (loadBias) {
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
            }
            CalMmadWithBias<true>(l0cBuf, l0aBuf[kIdx2], l0bBuf[kIdx2], l0BiasBuf, mActualBlockPad,
                                  nActualBlockPad, kActualBlockPad);
        } else {
            CalMmad<true>(l0cBuf, l0aBuf[kIdx2], l0bBuf[kIdx2], mActualBlockPad, nActualBlockPad,
                          kActualBlockPad, kIdx == 0);
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0 + kIdx2);
        kOffset += kActual;
    }

    /* C L0C -> GM (fixpipe F322F16, no dequant — MmadMx already scaled). */
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    CopyToGmWithDequant(outGm, l0cBuf, mActual, nActual, mActualBlockPad, static_cast<int>(n),
                        false, fixpipeDummy);
    if (hasBias) {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
    }
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
}
#endif  // __DAV_C310_CUBE__

// ---------------------------------------------------------------------------
// AIV side (vec): the W4 expansion prologue. Per (n tile, k4 window): stage
// the packed fp4x2 rows from GM into UB (MTE2), expand each byte into two
// e4m3 bytes with register-level SIMD (Reg:: — 8-bit lanes, lane-aligned ops
// plus the Interleave shuffle), and write the fp8 window straight into the
// L1B slot via MTE3. Event chain: V_MTE2/MTE2_V bracket the fill->expand
// handoff, V_MTE3/MTE3_V bracket the expand->scatter handoff (the Reg ops
// run on the V pipe; the flash fast-path idioms).
// ---------------------------------------------------------------------------
#if defined(__DAV_C310_VEC__)

#include "reg_compute/kernel_reg_compute_vec_data_reorder_intf.h"

// Expand one k4 window of packed fp4x2 bytes into source-order e4m3 (UB->UB)
// with the register-level SIMD ops (the classic value ops are lane-aligned
// and cannot express the 1->2 byte doubling; Reg::Interleave provides the
// shuffle, and the bit ops take 8-bit lanes there). Per 256B load (one row's
// packed bytes + trailing in-window padding):
//   even plane = ((v << 2) & 0x1C) | ((v << 4) & 0x80)
//   odd  plane = ((v >> 2) & 0x1C) | (v & 0x80)
//   Interleave(dst0, dst1, even, odd) — dst0 is the source-order first half,
//   dst1 the second half (the shuffle splits the interleaved stream across
//   the two dsts); each byte is e4m3(v x 2^-6) exactly, all 16 nibbles
//   Python-verified; the +6 rides the B-side e8m0 scale bytes (the caller
//   pre-adds). The trailing garbage expands to bytes that stay inside the
//   out-window row (the scatter copies only the window's live bytes per row).
// src: rows at pitch kBytesPad; dst: rows at pitch kBytesPad*2 (= one full
// StoreAlign per row, so the whole row-pitch window moves as one op).
__simd_vf__ inline void W4A8ExpandWindow(__ubuf__ uint8_t *srcBase, __ubuf__ uint8_t *dstBase,
                                         uint32_t rows, uint32_t kBytesPad)
{
    Reg::RegTensor<uint8_t> wLoad, wShr, wShl, sAnd0, sAnd1, wOr0, wOr1, wD0, wD1, cEm, cSign;
    Reg::RegTensor<int8_t> cShr2, cShl2, cShl4;  // shift amounts: int8 lanes
    Reg::MaskReg maskAll = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    // Shift amounts ride constant tensors (the Reg shift takes a register
    // operand, and its lane type must be int8); the bit-op constants stay on
    // the data lanes.
    Reg::Duplicate<int8_t, Reg::MaskMergeMode::ZEROING>(cShr2, 2, maskAll);
    Reg::Duplicate<int8_t, Reg::MaskMergeMode::ZEROING>(cShl2, 2, maskAll);
    Reg::Duplicate<int8_t, Reg::MaskMergeMode::ZEROING>(cShl4, 4, maskAll);
    Reg::Duplicate<uint8_t, Reg::MaskMergeMode::ZEROING>(cEm, 0x1C, maskAll);
    Reg::Duplicate<uint8_t, Reg::MaskMergeMode::ZEROING>(cSign, 0x80, maskAll);
    for (uint32_t row = 0; row < rows; row++) {
        Reg::LoadAlign<uint8_t>(wLoad, srcBase + row * kBytesPad);
        // E/M planes per nibble half.
        Reg::ShiftRight<uint8_t>(wShr, wLoad, cShr2, maskAll);
        Reg::And(wShr, wShr, cEm, maskAll);
        Reg::ShiftLeft<uint8_t>(wShl, wLoad, cShl2, maskAll);
        Reg::And(wShl, wShl, cEm, maskAll);
        // Sign planes: odd takes the byte's own bit7, even shifts it up.
        Reg::And(sAnd1, wLoad, cSign, maskAll);
        Reg::ShiftLeft<uint8_t>(sAnd0, wLoad, cShl4, maskAll);
        Reg::And(sAnd0, sAnd0, cSign, maskAll);
        Reg::Or(wOr0, wShr, sAnd1, maskAll);  // odd-nibble splice
        Reg::Or(wOr1, wShl, sAnd0, maskAll);  // even-nibble splice
        Reg::Interleave(wD0, wD1, wOr1, wOr0);
        Reg::StoreAlign<uint8_t>(dstBase + row * kBytesPad * 2, wD0, maskAll);
    }
}

// AIV-side driver: produce the L1B windows for one (midx, nidx) tile — the
// AIV walks the same tile stream as the AIC and re-produces the B windows per
// tile (one-shot CrossCore events forbid sharing one production across
// multiple consumer tiles). Shares MatmulMxW4A8's members.
__aicore__ inline void MatmulMxW4A8::RunTileBody(int64_t midx, int64_t nidx)
{
    // The AIV re-produces the B windows for EVERY (midx, nidx) tile (the
    // CrossCore data-ready/release events are one-shot, so a second consumer
    // of the same nidx cannot re-wait them; per-tile reproduction trades the
    // cross-m B reuse for a correct handshake — the AIC's own L1B data
    // residency tracking still dedupes the loads when m-tiles run back to
    // back on one AIC). BOTH AIV sub-blocks run this body: the window rows
    // are split between them (nPad is a multiple of 16, so the split is
    // even), and each sub emits its own data-ready set on its own
    // intra-block id — the AIC waits both ids explicitly.
    (void)midx;
    int kLoop = DIV_ROUND_UP(k, k0);
    int k4Loop = DIV_ROUND_UP(kLoop, 4);
    int nOffset = nidx * n0;
    int nActual = MIN(n0, n - nOffset);
    int nPad = ROUND_UP(nActual, nBlockSize);
    int kBytesPad = ROUND_UP(k4TileSize / 2, 128);
    uint32_t subIdx = GetSubBlockIdx();
    int subRows = nPad / 2;
    int rowLo = static_cast<int>(subIdx) * subRows;
    int rowHi = rowLo + subRows;

    // UB layout (both ping-pong slots): [inWin | outWin]
    __ubuf__ uint8_t *ubBase = ubWinBase;
    for (int k4Idx = 0; k4Idx < k4Loop; k4Idx++) {
        int slot = k4Idx % PINGPONG_BUF_NUM;
        int kOffset = k4Idx * k4TileSize;
        int kRemSize = MIN(k4TileSize, k - kOffset);
        int kRemBytes = kRemSize / 2;

        // Buffer-free handshake with the AIC: the AIC releases a slot after
        // its LoadData of that window drains, and the AIC pre-arms one credit
        // per slot at init (SetFlags), so the wait is unconditional per
        // window — credits strictly pair 1:1 with AIC releases in issue
        // order, across tiles too (the flag is counted per L1B slot, and the
        // set/wait streams advance in lockstep). Mode 0x4 is the intra-block
        // channel: this sub's wait maps to its own hardware id automatically.
        CrossCoreWaitFlag<0x4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + slot);

        __ubuf__ uint8_t *ubIn = ubBase + slot * (ubInBytes + ubOutBytes);
        __ubuf__ uint8_t *ubOut = ubIn + ubInBytes;

        // GM packed fp4 rows -> UB staging for THIS sub's row range. Rows past
        // nActual skip the GM read (past the tensor end); their stale staging
        // only feeds L1B pad lanes, which stay outside the fixpipe's
        // nActual-bounded store — no zero-fill needed.
        WaitFlag<HardEvent::V_MTE2>(W4A8_UB_EVENT + slot);
        for (int r = rowLo; r < rowHi; r++) {
            if (nOffset + r < nOffset + nActual) {
                uint64_t rowOff = static_cast<uint64_t>(nOffset + r) * (k / 2) + kOffset / 2;
                __ubuf__ uint8_t *dst = ubIn + r * kBytesPad;
                CopyGmToUbufAligned(UbView<uint8_t>(dst, kBytesPad), GmView(this->wU8Gm + rowOff),
                                    kRemBytes);
            }
        }
        // Drain the fill before the S-pipe reads it (the conv1d DmaIn recipe:
        // barrier + MTE2->consumer event pair).
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_V>(W4A8_UB_EVENT + slot);
        WaitFlag<HardEvent::MTE2_V>(W4A8_UB_EVENT + slot);

        // Expand packed fp4 -> source-order e4m3 (this sub's rows). The prior
        // slot use's MTE3 scatter may still be reading ubOut: wait its drain
        // before the rewrite.
        WaitFlag<HardEvent::MTE3_V>(W4A8_UB_EVENT + slot);
        W4A8ExpandWindow(ubIn + rowLo * kBytesPad, ubOut + rowLo * kBytesPad * 2, subRows,
                         kBytesPad);
        // The expand is done reading ubIn: re-arm the slot for the next MTE2
        // fill.
        SetFlag<HardEvent::V_MTE2>(W4A8_UB_EVENT + slot);

        // Order the MTE3 scatter behind the scalar writes (S->MTE3 event
        // pair, the conv1d table idiom).
        SetFlag<HardEvent::V_MTE3>(W4A8_UB_EVENT + slot);
        WaitFlag<HardEvent::V_MTE3>(W4A8_UB_EVENT + slot);

        // Data window UB -> L1 (this sub's rows): the plain DataCopyParams
        // UB->L1 path (the bare copy_ubuf_to_cbuf intrinsic — the Nd2NzParams
        // overload routes through TPipe/KFC framework state this
        // manual-layout kernel does not carry). The per-row scatter
        // replicates CANN's own DataCopyUB2L1ND2NZImplV2 by-row recipe
        // verbatim: row i's base is i*dstNzNStride*32B (dstNzNStride=1,
        // Matmul's GM B value) and its rowBlocks consecutive 32B blocks land
        // dstNzC0Stride*32B apart (dstNzC0Stride=nPad, Matmul's GM B value),
        // producing the k-major NZ rectangle the AIC's CopyToL0BColMx
        // addressing expects.
        for (int row = rowLo; row < rowHi; row++) {
            __ubuf__ fp8_e4m3fn_t *s =
                reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(ubOut) + row * (kBytesPad * 2);
            uint32_t rowBlocks = kRemBytes * 2 / 32;
            LocalTensor<fp8_e4m3fn_t> dstRow = l1bBuf[slot][row * 32];
            DataCopyParams rowParams(rowBlocks, 1, 0, static_cast<uint16_t>(nPad - 1));
            DataCopy(dstRow, UbView<fp8_e4m3fn_t>(s, kRemBytes * 2), rowParams);
        }
        // (No MTE3 drain barrier: the data-ready set below and the MTE3_V re-arm
        // both ride the MTE3 queue and fire only after the scatter lands — a
        // full drain here would stall the V issue stream and defeat the
        // fill/scatter overlap across slots.)
        // Each sub emits its own data-ready set on its own intra-block id:
        // the AIC waits both ids explicitly (one per sub-block).
        CrossCoreSetFlag<0x4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + slot);
        // The scatter is done reading ubOut: re-arm it for the next scalar
        // rewrite.
        SetFlag<HardEvent::MTE3_V>(W4A8_UB_EVENT + slot);
    }
}
#endif  // __DAV_C310_VEC__

// Entry: one MIX_AIC_1_2 launch; the cube TU runs the AIC body, the vec TU
// the AIV prologue. Both bind the same GM operands and tiling.
#define MATMUL_MX_W4A8_FUNC_DEFINE()                                                               \
    extern "C" __global__ __aicore__ void matmul_mx_w4a8_mxfp_t(                                   \
        GM_ADDR x, GM_ADDR w, GM_ADDR z, GM_ADDR xScale, GM_ADDR wScale, GM_ADDR bias, uint64_t m, \
        uint64_t n, uint64_t k, uint64_t m0, uint64_t n0, uint64_t k0)                             \
    {                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                         \
        MatmulMxW4A8 op;                                                                           \
        op.Init(m0, n0, k0, bias != nullptr);                                                      \
        op.Run(x, w, z, xScale, wScale, bias, m, n, k);                                            \
    }

#endif  // __DAV_C310__
