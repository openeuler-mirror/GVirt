/*
 * @file matmul.h
 *
 * Copyright (C) 2025-2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#ifndef _XLITE_MATMUL_H_
#define _XLITE_MATMUL_H_

#include "kernel_operator.h"
#include "kernel_macro.h"
#include "group_tile_walker.h"  // GetSwizzledMNBlockIdx (RunTileByIdx decode)
using namespace AscendC;

// out = ((A * B) + bias) * deqScale
// bias: int32 or float; deqScale: TF32 (1 sign, 8 exponent, 10 mantissa bits),
// remaining 13 bits ignored. The entry kernel must set KERNEL_TASK_TYPE_DEFAULT.
// MxScale=true (MXFP8, dav_3510 only): per-32-group e8m0 scales ride LoadData into
// the L0A_MX/L0B_MX companions and are applied by MmadMx in-cube; no deqScale.
template <typename Dtype, typename MatDtype, typename OutDtype, bool MxScale = false>
class Matmul
{
public:
    __aicore__ inline Matmul()
    {
    }

    // Compute tile-shape-derived L1/L0 buffer layout, then set the HF32/mask/atomic
    // modes and the initial flags.  Must be called before TaskTilesInit / RunTileByIdx.
    __aicore__ inline void Init(uint64_t m0, uint64_t n0, uint64_t k0, bool hasBias,
                                bool hasDeqScale, uint64_t transpose, uint64_t nz, uint64_t swizzle,
                                bool residency = true)
    {
        SetHF32Mode(false);
        SetMaskNorm();
        SetAtomicNone();

        int dtypeBits = GetDTypeBits(Dtype);

        if (m0 == (uint64_t)-1) {
            m0 = 128;
            n0 = 256;
            k0 = 128 * BYTE_BITS / dtypeBits;
            if constexpr (MxScale) {
                k0 = 64;  // the (128,256,128) mx layout with scale tiles exceeds the 512KB L1
            }
        }
        // C2 BiasTable / fixpipe FB deqTensor staging capacity: n0 beyond this
        // overflows the one-shot staging windows (256 on A2/A3; 512,
        // A5-measured, on A5/950 — see kernel_macro.h's MATMUL_N0_MAX).
        if ((hasBias || hasDeqScale) && n0 > MATMUL_N0_MAX) {
            n0 = MATMUL_N0_MAX;
        }

        this->m0 = m0;
        this->n0 = n0;
        this->k0 = k0;
        this->hasBias = hasBias;
        this->hasDeqScale = hasDeqScale;
        this->residency = residency;
        this->transpose = transpose;
        this->nz = nz;
        this->swizzle = swizzle;
        this->swizzlCount = static_cast<int32_t>(swizzle >> 8);
        this->swizzleDirection = static_cast<int32_t>(swizzle & 0xFF);

        this->mBlockSize = 16;
        if (transpose) {
            // When the B matrix is the transpose matrix of the int8 data type, the
            // unit of the fractal during the L1 to L0 data conversion is 32*32*1B.
            this->nBlockSize = 32 * BYTE_BITS / dtypeBits;
        } else {
            this->nBlockSize = 16;
        }
        this->kBlockSize = 32 * BYTE_BITS / dtypeBits;

        // k0 is the K extent of one Mmad. The L1 prefetch windows are whole
        // reload periods: k8TileSize spans 8 Mmads (kIdx8), k4TileSize spans 4
        // (kIdx4); each L0A/L0B ping-pong slot (kIdx2) holds one k0.
        k8TileSize = k0 << 3;
        k4TileSize = k0 << 2;

        int l1ATileBytes = m0 * k8TileSize * dtypeBits / BYTE_BITS;
        int l1BTileBytes = n0 * k4TileSize * dtypeBits / BYTE_BITS;
        int l1BiasTileBytes = n0 * sizeof(MatDtype);
        int l1DeqScaleTileBytes = n0 * sizeof(uint64_t);
        int l0ATileBytes = m0 * k0 * dtypeBits / BYTE_BITS;
        int l0BTileBytes = n0 * k0 * dtypeBits / BYTE_BITS;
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
        // l1BiasBuf & l1DeqScaleBuf are shared with l1bBuf
        off = l1ATileBytes * PINGPONG_BUF_NUM;
        if (hasBias) {
            l1BiasBuf.address_.logicPos = static_cast<uint8_t>(TPosition::C1);
            l1BiasBuf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l1BiasTileBytes;
        }
        if (hasDeqScale) {
            l1DeqScaleBuf.address_.logicPos = static_cast<uint8_t>(TPosition::C1);
            l1DeqScaleBuf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += l1DeqScaleTileBytes;
        }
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
        off = 0;
        if (hasBias) {
            l0BiasBuf.address_.logicPos = static_cast<uint8_t>(TPosition::C2);
            l0BiasBuf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off = 0;
        }
        if (hasDeqScale) {
            fixpipeBuf.address_.logicPos = static_cast<uint8_t>(TPosition::C2PIPE2GM);
            fixpipeBuf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off = 0;
        }
        l0cBuf.address_.logicPos = static_cast<uint8_t>(TPosition::CO1);
        l0cBuf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
        if constexpr (MxScale) {
            assert(k0 % 64 == 0);  // scale window starts must land on pair boundaries
            // E8M0 scale L1 tiles (rows * kWin/64 pairs * 2B): a fresh region after
            // the four data tiles — bias/deq alias l1bBuf[0] and must not extend.
            int l1AScaleTileBytes = m0 * (k8TileSize / 64) * 2;
            int l1BScaleTileBytes = n0 * (k4TileSize / 64) * 2;
            uint64_t scaleOff =
                (static_cast<uint64_t>(l1ATileBytes) + l1BTileBytes) * PINGPONG_BUF_NUM;
            for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
                l1AScaleBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A1);
                l1AScaleBuf[i].address_.bufferAddr = scaleOff;
                scaleOff += l1AScaleTileBytes;
            }
            for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
                l1BScaleBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::B1);
                l1BScaleBuf[i].address_.bufferAddr = scaleOff;
                scaleOff += l1BScaleTileBytes;
            }
            assert(scaleOff <= TOTAL_L1_SIZE);
        }
    }

    __aicore__ inline void SetFlags()
    {
        pingpongL1A = 0;
        pingpongL1B = 0;
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::FIX_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    }

    // Bind GM addresses + shape for one GEMM batch and return the number of
    // (m0 x n0) output tiles to dispatch.  Call between the (once) Init and
    // the per-tile RunTileByIdx calls.  xSrcDValue/bSrcDValue override the A/B
    // GM row pitches (split-K slices read a column range of a [., k]-major
    // matrix: base pointer + kOffset, pitch = the parent k); -1 keeps the k
    // pitch.  zDstDValue overrides the C row pitch the same way.
    __aicore__ inline int64_t TaskTilesInit(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR bias,
                                            GM_ADDR deqScale, uint64_t m, uint64_t n, uint64_t k,
                                            int xSrcDValue = -1, int zDstDValue = -1,
                                            int bSrcDValue = -1, GM_ADDR scaleA = nullptr,
                                            GM_ADDR scaleB = nullptr)
    {
        this->aGmBuf.SetGlobalBuffer((__gm__ Dtype *)x);
        this->bGmBuf.SetGlobalBuffer((__gm__ Dtype *)y);
        this->biasGmBuf.SetGlobalBuffer((__gm__ MatDtype *)bias);
        this->deqScaleGmBuf.SetGlobalBuffer((__gm__ uint64_t *)deqScale);
        this->cGmBuf.SetGlobalBuffer((__gm__ OutDtype *)z);
        if constexpr (MxScale) {
            assert(k % 64 == 0);  // pair-packed scale rows (the host guards this too)
            // e8m0 scales as half rows (2 scales = 1 half); pitch k/32 bytes =
            // k/64 halves; windows shift by kOffset/64 halves.
            this->aScaleGmBuf.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scaleA));
            this->bScaleGmBuf.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scaleB));
        }
        this->m = m;
        this->n = n;
        this->k = k;
        this->srcDValue = xSrcDValue == -1 ? static_cast<int>(k) : xSrcDValue;
        this->bSrcDValue = bSrcDValue == -1 ? static_cast<int>(k) : bSrcDValue;
        // The B pitch override is only wired into the transpose==0 && nz==0 load
        // branch; the NZ/transposed branches still derive their pitches from the
        // sliced k, so honoring the override there would pair a parent-pitch base
        // offset with sliced-k row pitches. Reject the untested combinations.
        assert((nz == 0 && transpose == 0) || this->bSrcDValue == static_cast<int>(k));
        this->dstDValue = zDstDValue == -1 ? static_cast<int>(n) : zDstDValue;
        this->nLoop = DIV_ROUND_UP(n, n0);
        this->mLoop = DIV_ROUND_UP(m, m0);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            this->mROffset[i] = -1;
            this->nROffset[i] = -1;
            this->kRAOffset[i] = -1;
            this->kRBOffset[i] = -1;
            this->aScaleWinPairs[i] = 0;
            this->bScaleWinPairs[i] = 0;
        }
        this->biasROffset = -1;
        return static_cast<int64_t>(nLoop) * mLoop;
    }

    __aicore__ inline void WaitFlags()
    {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }

    // Execute one output tile.  `idx` is the linear tile index in [0, tileCount)
    // returned by the preceding TaskTilesInit.
    __aicore__ inline void RunTileByIdx(int64_t idx)
    {
        int64_t midx = idx / nLoop;
        int64_t nidx = idx % nLoop;
        if (this->swizzle != 0) {
            GetMNBlockIdx(static_cast<int32_t>(idx), mLoop, nLoop, swizzleDirection, swizzlCount,
                          midx, nidx);
        }
        RunTileBody(midx, nidx);
    }

    // Execute one output tile addressed directly by (midx, nidx), bypassing
    // the swizzle remap: for drivers that own the tile order (the einsum
    // chunked traversal).  Must be called after TaskTilesInit.
    __aicore__ inline void RunTileByMN(int64_t midx, int64_t nidx)
    {
        RunTileBody(midx, nidx);
    }

    // Rebind the A/B/C GM bases to the next batch (einsum head), keeping the
    // TaskTilesInit geometry.  The residency trackers are keyed by tile offsets
    // only, so they must be reset or a rebind would "hit" stale resident data.
    __aicore__ inline void RebindGm(GM_ADDR x, GM_ADDR y, GM_ADDR z)
    {
        this->aGmBuf.SetGlobalBuffer((__gm__ Dtype *)x);
        this->bGmBuf.SetGlobalBuffer((__gm__ Dtype *)y);
        this->cGmBuf.SetGlobalBuffer((__gm__ OutDtype *)z);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            this->mROffset[i] = -1;
            this->nROffset[i] = -1;
            this->kRAOffset[i] = -1;
            this->kRBOffset[i] = -1;
        }
        this->biasROffset = -1;
    }

    __aicore__ inline int MLoop() const
    {
        return mLoop;
    }

    __aicore__ inline int NLoop() const
    {
        return nLoop;
    }

    // Whether B's two l1bBuf ping-pong slots (k4TileSize = 4 * k0 each) can
    // hold the whole K range at once.  Only then do all of a tile's B window
    // keys survive into the next tile of the same (head, nidx) group; beyond
    // it the k ping-pong recycles a slot, decaying cross-tile reuse to the
    // last two windows.  Drivers gate reuse on this; call after Init.
    __aicore__ inline bool BWholeKResident(uint64_t k) const
    {
        return k <= static_cast<uint64_t>(k4TileSize) * PINGPONG_BUF_NUM;
    }

    // Convenience: TaskTilesInit + tile dispatch + WaitFlags
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR bias, GM_ADDR deqScale,
                               uint64_t m, uint64_t n, uint64_t k, int xSrcDValue = -1,
                               int zDstDValue = -1, GM_ADDR scaleA = nullptr,
                               GM_ADDR scaleB = nullptr)
    {
        SetFlags();
        int64_t tiles = TaskTilesInit(x, y, z, bias, deqScale, m, n, k, xSrcDValue, zDstDValue, -1,
                                      scaleA, scaleB);
        for (int64_t idx = block_idx; idx < tiles; idx += block_num) {
            RunTileByIdx(idx);
        }
        WaitFlags();
    }

private:
    __aicore__ inline void RunTileBody(int64_t midx, int64_t nidx)
    {
        int kTileBlockNum = k0 / kBlockSize;
        int kLoop = DIV_ROUND_UP(k, k0);
        int nStride = ROUND_UP(n, nBlockSize);
        int kStride = ROUND_UP(k, kBlockSize);

        int nOffset = nidx * n0;
        int mOffset = midx * m0;

        int mActual = m0;
        if (mOffset + m0 > m) {
            mActual = m - mOffset;
        }
        int mActualBlockPad = ROUND_UP(mActual, mBlockSize);
        int mActualBlockNum = DIV_ROUND_UP(mActual, mBlockSize);

        int nActual = n0;
        if (nOffset + n0 > n) {
            nActual = n - nOffset;
        }
        int nActualBlockPad = ROUND_UP(nActual, nBlockSize);
        int nActualBlockNum = DIV_ROUND_UP(nActual, nBlockSize);

        bool loadBias = false;

        GlobalTensor<OutDtype> outGm = cGmBuf[mOffset * dstDValue + nOffset];

        if (hasBias) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        }
        if (hasDeqScale) {
            WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID5);
        }
        if (!residency || biasROffset != nOffset) {
            if (hasBias) {
                // Bias GM -> L1
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                DataCopy(l1BiasBuf, biasGmBuf[nOffset], nActualBlockPad);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                DataCopy(
                    l0BiasBuf, l1BiasBuf,
                    {1,
                     (uint16_t)(DIV_ROUND_UP((nActualBlockPad * sizeof(MatDtype)), C2_DATABLOCK)),
                     0, 0});

                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
                loadBias = true;
            }
            if (hasDeqScale) {
                // DeqScale GM -> L1
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                DataCopy(l1DeqScaleBuf, deqScaleGmBuf[nOffset], nActualBlockPad);
                SetFlag<HardEvent::MTE2_FIX>(EVENT_ID5);

                // DeqScale L1 -> fbuf
                WaitFlag<HardEvent::MTE2_FIX>(EVENT_ID5);
                // fixpipe hardware requirements: DataBlock is 128B for a C2PIPE2GM dst;
                // fp32 is stored as uint64_t (upper bits 0, lower bits the fp32 binary
                // value); the L1->fbuf DataCopy belongs to the fixpipe barrier.
                DataCopy(fixpipeBuf, l1DeqScaleBuf,
                         {1,
                          (uint16_t)(DIV_ROUND_UP((nActualBlockPad * sizeof(uint64_t)),
                                                  FIXPIPE_DATABLOCK)),
                          0, 0});
                // Drain the FIX pipe so the deqScale copy L1->fbuf lands before
                // any later fixpipe instruction reads fbuf (the L0C->GM dequant
                // copy) and before MTE2 refills l1DeqScaleBuf. A5: FIX is cube-only.
                AicPipeBarrier<PIPE_FIX>();
                SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
                WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            }
            biasROffset = nOffset;
            // l1BiasBuf / l1DeqScaleBuf alias the head of l1bBuf[0] (L1 layout in
            // Init): staging them through L1 overwrites buf0's resident B tile, so
            // its residency must be invalidated — a later B "hit" reads bias bytes.
            nROffset[0] = -1;
        }

        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        int kOffset = 0;
        for (int kIdx = 0; kIdx < kLoop; kIdx++) {
            int kIdx8 = kIdx % 8;
            int kIdx4 = kIdx % 4;
            int kIdx2 = kIdx % 2;

            /* A GM -> L1 */
            if (kIdx8 == 0) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + pingpongL1A);
                if (!residency || mROffset[pingpongL1A] != mOffset ||
                    kRAOffset[pingpongL1A] != kOffset) {
                    int kRemSize = k8TileSize;
                    if (kOffset + kRemSize > k) {
                        kRemSize = k - kOffset;
                    }
                    CopyGmToL1Nd2Nz(l1aBuf[pingpongL1A],
                                    aGmBuf[static_cast<uint64_t>(mOffset) * srcDValue + kOffset],
                                    mActual, kRemSize, srcDValue, mActualBlockPad);
                    if constexpr (MxScale) {
#if __NPU_ARCH__ == 3510
                        // Same MTE2 slot lifecycle as its data tile. dn2nz, not nd2nz —
                        // the two ISA variants swap nValue/dValue source roles (GetGMLen).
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
                                 aScaleGmBuf[mOffset * (k / 64) + kOffset / 64], scaleParams);
#endif
                    }
                    if (residency) {
                        mROffset[pingpongL1A] = mOffset;
                        kRAOffset[pingpongL1A] = kOffset;
                    }
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + pingpongL1A);
            }

            /* B GM -> L1 */
            if (kIdx4 == 0) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2 + pingpongL1B);
                if (!residency || nROffset[pingpongL1B] != nOffset ||
                    kRBOffset[pingpongL1B] != kOffset) {
                    int kRemSize = k4TileSize;
                    if (kOffset + kRemSize > k) {
                        kRemSize = k - kOffset;
                    }
                    k4TileActualBlockNum[pingpongL1B] = DIV_ROUND_UP(kRemSize, kBlockSize);
                    if constexpr (MxScale) {
#if __NPU_ARCH__ == 3510
                        int kRemPairs = kRemSize / 64;
                        bScaleWinPairs[pingpongL1B] = kRemPairs;
                        Dn2NzParams scaleParams;
                        scaleParams.dnNum = 1;
                        scaleParams.dValue = nActual;
                        scaleParams.nValue = kRemPairs;
                        scaleParams.srcDnMatrixStride = 0;
                        scaleParams.srcDValue = static_cast<uint64_t>(k / 64);
                        scaleParams.dstNzC0Stride = kRemPairs;
                        scaleParams.dstNzNStride = 1;
                        scaleParams.dstNzMatrixStride = 0;
                        DataCopy(l1BScaleBuf[pingpongL1B].template ReinterpretCast<half>(),
                                 bScaleGmBuf[nOffset * (k / 64) + kOffset / 64], scaleParams);
#endif
                    }
                    if (transpose == 0 && nz == 0) {
                        // Pitch is bSrcDValue (the parent k for split-K slices), NOT the
                        // sliced k: they differ whenever a caller overrides bSrcDValue.
                        // packed fp4x2 GM operands index in elements; GlobalTensor
                        // operator[] halves the element offset into bytes.
                        CopyGmToL1Nd2Nz(
                            l1bBuf[pingpongL1B],
                            bGmBuf[static_cast<uint64_t>(nOffset) * bSrcDValue + kOffset], nActual,
                            kRemSize, bSrcDValue, nActualBlockPad);
                    } else if (transpose == 0 && nz == 1) {
                        // Not reachable for packed fp4x2 (the host rejects NZ weights there).
                        CopyGmToL1(l1bBuf[pingpongL1B],
                                   bGmBuf[static_cast<uint64_t>(kOffset) * nStride +
                                          static_cast<uint64_t>(nOffset) * kBlockSize],
                                   nActual, k4TileActualBlockNum[pingpongL1B], nStride);
                    } else if (transpose == 1 && nz == 0) {
                        CopyGmToL1Nd2Nz(l1bBuf[pingpongL1B],
                                        bGmBuf[static_cast<uint64_t>(kOffset) * n + nOffset],
                                        kRemSize, nActual, n, ROUND_UP(kRemSize, kBlockSize));
                    } else if (transpose == 1 && nz == 1) {
                        CopyGmToL1(l1bBuf[pingpongL1B],
                                   bGmBuf[static_cast<uint64_t>(nOffset) * kStride +
                                          static_cast<uint64_t>(kOffset) * nBlockSize],
                                   kRemSize, DIV_ROUND_UP(nActual, nBlockSize), kStride);
                    }
                    if (residency) {
                        nROffset[pingpongL1B] = nOffset;
                        kRBOffset[pingpongL1B] = kOffset;
                    }
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2 + pingpongL1B);
            }

            int kActual = k0;
            if (kOffset + kActual > k) {
                kActual = k - kOffset;
            }
            int kActualBlockPad = ROUND_UP(kActual, kBlockSize);
            int kActualBlockNum = DIV_ROUND_UP(kActual, kBlockSize);

            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0 + kIdx2);

            /* A L1 -> L0A */
            if (kIdx8 == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + pingpongL1A);
            }
            if constexpr (MxScale) {
                CopyToL0AColMx(l0aBuf[kIdx2], l1aBuf[pingpongL1A], l1AScaleBuf[pingpongL1A],
                               mActualBlockNum, kIdx8 * kTileBlockNum, kActualBlockNum,
                               aScaleWinPairs[pingpongL1A]);
            } else {
                CopyToL0ACol(l0aBuf[kIdx2], l1aBuf[pingpongL1A], mActualBlockNum,
                             kIdx8 * kTileBlockNum, kActualBlockNum);
            }
            if (kIdx8 == 7 || kIdx == (kLoop - 1)) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + pingpongL1A);
                pingpongL1A = 1 - pingpongL1A;
            }

            /* B L1 -> L0B */
            if (kIdx4 == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2 + pingpongL1B);
            }
            if (transpose) {
                CopyToL0BTCol(l0bBuf[kIdx2], l1bBuf[pingpongL1B], nActualBlockNum,
                              kIdx4 * kTileBlockNum, kActualBlockNum,
                              k4TileActualBlockNum[pingpongL1B]);
            } else if constexpr (MxScale) {
                CopyToL0BColMx(l0bBuf[kIdx2], l1bBuf[pingpongL1B], l1BScaleBuf[pingpongL1B],
                               nActualBlockNum, kIdx4 * kTileBlockNum, kActualBlockNum,
                               bScaleWinPairs[pingpongL1B]);
            } else {
                CopyToL0BCol(l0bBuf[kIdx2], l1bBuf[pingpongL1B], nActualBlockNum,
                             kIdx4 * kTileBlockNum, kActualBlockNum);
            }
            if (kIdx4 == 3 || kIdx == (kLoop - 1)) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2 + pingpongL1B);
                pingpongL1B = 1 - pingpongL1B;
            }

            /* Mmad L0A L0B -> L0C */
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + kIdx2);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0 + kIdx2);

            // Serialize L0C write-read between consecutive Mmads only for small
            // tiles: the Cube scheduler pipelines large-tile Mmads and resolves
            // the hazard itself. Threshold: (m/16)*(n/16) < 10 in cube-block
            // units; A5: M pipe is cube-only.
            // https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/API/ascendcopapi/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.md
            if (mActualBlockNum * nActualBlockNum < 10) {
                AicPipeBarrier<PIPE_M>();
            }
            if (hasBias && kIdx == 0) {
                if (loadBias) {
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                }
                CalMmadWithBias<MxScale>(l0cBuf, l0aBuf[kIdx2], l0bBuf[kIdx2], l0BiasBuf,
                                         mActualBlockPad, nActualBlockPad, kActualBlockPad);
            } else {
                CalMmad<MxScale>(l0cBuf, l0aBuf[kIdx2], l0bBuf[kIdx2], mActualBlockPad,
                                 nActualBlockPad, kActualBlockPad, kIdx == 0);
            }
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0 + kIdx2);
            kOffset += kActual;
        }

        /* C L0C -> GM */
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        CopyToGmWithDequant(outGm, l0cBuf, mActual, nActual, mActualBlockPad, dstDValue,
                            hasDeqScale, fixpipeBuf);
        if (hasBias) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        }
        if (hasDeqScale) {
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID5);
        }
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    }

    // Delegates to the shared free GetSwizzledMNBlockIdx so the
    // GroupTileWalker AIV mirror can apply the identical traversal remap.
    __aicore__ inline void GetMNBlockIdx(int32_t loopIdx, int32_t mLoop, int32_t nLoop,
                                         int32_t swizzlDirection, int32_t swizzlCount,
                                         int64_t &mIdx, int64_t &nIdx)
    {
        GetSwizzledMNBlockIdx(loopIdx, mLoop, nLoop, swizzlDirection, swizzlCount, mIdx, nIdx);
    }

private:
    GlobalTensor<Dtype> aGmBuf;
    GlobalTensor<Dtype> bGmBuf;
    GlobalTensor<OutDtype> cGmBuf;
    GlobalTensor<MatDtype> biasGmBuf;
    GlobalTensor<uint64_t> deqScaleGmBuf;
    GlobalTensor<half> aScaleGmBuf;
    GlobalTensor<half> bScaleGmBuf;
    LocalTensor<Dtype> l1aBuf[PINGPONG_BUF_NUM];
    LocalTensor<Dtype> l1bBuf[PINGPONG_BUF_NUM];
    LocalTensor<MatDtype> l1BiasBuf;
    LocalTensor<uint64_t> l1DeqScaleBuf;
    LocalTensor<fp8_e8m0_t> l1AScaleBuf[PINGPONG_BUF_NUM];
    LocalTensor<fp8_e8m0_t> l1BScaleBuf[PINGPONG_BUF_NUM];
    LocalTensor<Dtype> l0aBuf[PINGPONG_BUF_NUM];
    LocalTensor<Dtype> l0bBuf[PINGPONG_BUF_NUM];
    LocalTensor<MatDtype> l0BiasBuf;
    LocalTensor<uint64_t> fixpipeBuf;
    LocalTensor<MatDtype> l0cBuf;

    uint64_t m;
    uint64_t n;
    uint64_t k;
    uint64_t nz;
    uint64_t transpose;
    uint64_t m0;
    uint64_t n0;
    uint64_t k0;
    uint64_t mBlockSize;
    uint64_t nBlockSize;
    uint64_t kBlockSize;
    int srcDValue;
    int bSrcDValue;
    int dstDValue;
    int k8TileSize;
    int k4TileSize;
    uint64_t swizzle;
    int32_t swizzlCount;
    int32_t swizzleDirection;
    int mLoop;
    int nLoop;
    bool hasBias = false;
    bool hasDeqScale = false;
    int pingpongL1A;
    int pingpongL1B;

    bool residency = true;
    int mROffset[PINGPONG_BUF_NUM];
    int nROffset[PINGPONG_BUF_NUM];
    int kRAOffset[PINGPONG_BUF_NUM];
    int kRBOffset[PINGPONG_BUF_NUM];
    int biasROffset;
    // Per-L1-slot k-block count of the resident B window (DIV_ROUND_UP of
    // kRemSize), written by the load establishing the slot's (nOffset, kOffset)
    // key. Per-slot: a partial second window (k not a multiple of 4*k0) differs
    // from the first, and a hit with the other's count reads the transpose L1
    // at the wrong n-fractal stride. Consumers: CopyToL0BTCol (srcStride), the
    // nz==1 CopyGmToL1 (block count).
    int k4TileActualBlockNum[PINGPONG_BUF_NUM];
    // Per-L1-slot staged E8M0 scale window width in pairs (kRemSize/64), keyed
    // like k4TileActualBlockNum. Consumed by the Mx LoadData srcStride.
    int aScaleWinPairs[PINGPONG_BUF_NUM];
    int bScaleWinPairs[PINGPONG_BUF_NUM];
};

#define MATMUL_FUNC_DEFINE(dtype)                                                                  \
    extern "C" __global__ __aicore__ void matmul_##dtype(                                          \
        GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t m, uint64_t n, uint64_t k, uint64_t nz,          \
        uint64_t transpose, uint64_t m0, uint64_t n0, uint64_t k0, uint64_t swizzl, GM_ADDR bias,  \
        GM_ADDR deqScale)                                                                          \
    {                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);                                            \
        if constexpr (std::is_same<dtype, int8_t>::value || std::is_same<dtype, int4b_t>::value) { \
            Matmul<dtype, int32_t, half> op;                                                       \
            op.Init(m0, n0, k0, bias != nullptr, deqScale != nullptr, transpose, nz, swizzl);      \
            op.Run(x, y, z, bias, deqScale, m, n, k);                                              \
        } else if constexpr (IsFp8Type<dtype>::value) {                                            \
            /* fp8 (issue #47 T5): fp32 L0C + fp32 bias, fp16 out via fixpipe F322F16 (int8 W8A8   \
             * out dtype); 1-byte geometry from dtypeBits, transpose rejected host-side. */        \
            Matmul<dtype, float, half> op;                                                         \
            op.Init(m0, n0, k0, bias != nullptr, deqScale != nullptr, transpose, nz, swizzl);      \
            op.Run(x, y, z, bias, deqScale, m, n, k);                                              \
        } else {                                                                                   \
            Matmul<dtype, float, dtype> op;                                                        \
            op.Init(m0, n0, k0, bias != nullptr, deqScale != nullptr, transpose, nz, swizzl);      \
            op.Run(x, y, z, bias, deqScale, m, n, k);                                              \
        }                                                                                          \
    }

// MXFP8 entry (issue #47 T5 Phase B1): fp8 operands with per-32-group e8m0
// scales applied in-cube by MmadMx. deqScale is structurally absent; bias stays
// fp32; fp16 out via the shared fixpipe path.
#define MATMUL_MX_FUNC_DEFINE(dtype)                                                              \
    extern "C" __global__ __aicore__ void matmul_mx_##dtype(                                      \
        GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t m, uint64_t n, uint64_t k, uint64_t nz,         \
        uint64_t transpose, uint64_t m0, uint64_t n0, uint64_t k0, uint64_t swizzl, GM_ADDR bias, \
        GM_ADDR scaleA, GM_ADDR scaleB)                                                           \
    {                                                                                             \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);                                           \
        Matmul<dtype, float, half, true> op;                                                      \
        op.Init(m0, n0, k0, bias != nullptr, false, transpose, nz, swizzl);                       \
        op.Run(x, y, z, bias, nullptr, m, n, k, -1, -1, scaleA, scaleB);                          \
    }

#endif
