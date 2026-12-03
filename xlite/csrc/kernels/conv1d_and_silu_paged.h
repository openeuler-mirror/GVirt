/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Native page-indexed SD causal conv1d + SiLU for single-token decode.
 * State is [pages, kernel_width-1, channels], with native page stride.
 * Read the full history and current token, compute SiLU(weighted sum), then
 * shift the history in place. Independent 64-channel tiles use vector ops.
 * Page IDs <=0 produce zero output and never modify cache storage.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "../gdn_metadata.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// Fence vconv UB writeback before a following V-pipe instruction reads it.
#ifndef XLITE_V_FENCE
#define XLITE_V_FENCE()                      \
    do {                                     \
        SetFlag<HardEvent::V_S>(EVENT_ID1);  \
        WaitFlag<HardEvent::V_S>(EVENT_ID1); \
        SetFlag<HardEvent::S_V>(EVENT_ID1);  \
        WaitFlag<HardEvent::S_V>(EVENT_ID1); \
    } while (0)
#endif

template <typename Dtype>
class XliteCausalConv1dSiLUDecode
{
public:
    static constexpr int kBlock = VECTOR_MAX_NUM_OF_FP32;  // 64 fp32 lanes
    static constexpr int kChanTile = 64;                   // channels per tile
    static constexpr int kMaxK = 4;
    static constexpr int kMaxWin = kChanTile * kMaxK;    // 256 elems
    static constexpr int kRawLen = kMaxWin + kChanTile;  // state tile + input row
    static constexpr int kPrefillT = 64;                 // tokens per time-axis block
    static constexpr int kPrefillWin = (kPrefillT + kMaxK - 1) * kChanTile;  // 4288 elems
    static constexpr int kPrefillTile = kPrefillT * kChanTile;               // 4096 elems

    __aicore__ inline XliteCausalConv1dSiLUDecode()
    {
    }

    __aicore__ inline void Init(GM_ADDR state, GM_ADDR input, GM_ADDR weight, GM_ADDR output,
                                uint32_t batch, uint32_t channels, uint32_t kernelDim,
                                uint32_t updateState, GM_ADDR stateIndices,
                                uint64_t statePageStride, uint32_t stateLayout, uint32_t numPages,
                                GM_ADDR cachedLens, uint64_t tableRowStride, uint32_t tableColumns,
                                uint32_t stateBlockSize, uint32_t aligned)
    {
        SetAtomicNone();
        // Pin norm mode + full mask at entry: a previous kernel on this core may
        // leave a count-mode/partial mask residue (mask state never self-restores).
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        stateGm.SetGlobalBuffer((__gm__ Dtype *)state);
        inputGm.SetGlobalBuffer((__gm__ Dtype *)input);
        weightGm.SetGlobalBuffer((__gm__ Dtype *)weight);
        outputGm.SetGlobalBuffer((__gm__ Dtype *)output);
        // cachedLens stays a raw __gm__ pointer (GdnStatePage consumes it); the
        // page table is read through the stateIndicesGm tensor view.
        stateIndicesGm.SetGlobalBuffer((__gm__ int32_t *)stateIndices);
        this->batch = batch;
        this->channels = channels;
        this->kernelDim = kernelDim;
        this->updateState = updateState;
        this->statePageStride = statePageStride;
        this->stateLayout = stateLayout;
        this->stateRowStride = stateLayout == 2u ? channels * 3u : channels;
        this->numPages = numPages;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->tableRowStride = tableRowStride;
        this->tableColumns = tableColumns;
        this->stateBlockSize = stateBlockSize;
        this->aligned = aligned;

        // UB slots bind via the (TPosition, addr, size) LocalTensor ctor at
        // cumulative byte offsets.
        uint64_t off = 0;
        w_raw = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, kMaxWin);
        off += kMaxWin * sizeof(Dtype);
        s_raw = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, kRawLen);
        off += kRawLen * sizeof(Dtype);
        s_raw2 = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, kRawLen);
        off += kRawLen * sizeof(Dtype);
        if (off % 32 != 0) {
            off = (off + 31) / 32 * 32;
        }
        w_f = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kMaxWin);
        off += kMaxWin * sizeof(float);
        s_f = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kRawLen);
        off += kRawLen * sizeof(float);
        s_f2 = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kRawLen);
        off += kRawLen * sizeof(float);
        win_f = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kMaxWin);
        off += kMaxWin * sizeof(float);
        acc_f = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kMaxWin);
        off += kMaxWin * sizeof(float);
        r_f = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kBlock);
        off += kBlock * sizeof(float);
        calc_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kBlock);
        off += kBlock * sizeof(float);
        out_f = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kBlock);
        off += kBlock * sizeof(float);
        out_buf = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, kChanTile);
        off += kChanTile * sizeof(Dtype);
        if (off % 32 != 0) {
            off = (off + 31) / 32 * 32;
        }
        st_stage = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, kMaxWin);
        off += kMaxWin * sizeof(Dtype);
        if (off % 32 != 0) {
            off = (off + 31) / 32 * 32;
        }
        off_win = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, kMaxWin);
        off += kMaxWin * sizeof(uint32_t);
        off_k = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, kBlock);
        off += kBlock * sizeof(uint32_t);
        y_f = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kPrefillWin);
        off += kPrefillWin * sizeof(float);
        inp_raw = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, kPrefillTile);
        off += kPrefillT * kChanTile * sizeof(Dtype);
        pre_acc = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kPrefillTile);
        off += kPrefillTile * sizeof(float);
        pre_calc = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, kPrefillTile);
        off += kPrefillTile * sizeof(float);
    }

    __aicore__ inline void BuildRamps()
    {
        int K = (int)kernelDim;
        int winLen = kChanTile * K;
        // Shifted-window gather table: lane p = c*K+j reads
        //   j < K-1 -> s_f[p+1]      (state tap, shift by one lane in group)
        //   j = K-1 -> s_f[winLen+c] (appended input row)
        for (int p = 0; p < winLen; ++p) {
            int c = p / K;
            int j = p % K;
            off_win.SetValue(p, (uint32_t)((j < K - 1) ? (uint32_t)(p + 1) * sizeof(float)
                                                       : (uint32_t)(winLen + c) * sizeof(float)));
        }
        // Tap-reduction table: lane c reads acc_f[c*K] (base advanced by j*4).
        for (int p = 0; p < kBlock; ++p) {
            off_k.SetValue(p, (uint32_t)((uint32_t)(p * K) * sizeof(float)));
        }
        // Hand the scalar-written tables to the V pipe.
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
    }

    // DMA a contiguous GM slice into a UB staging buffer and make it visible to
    // vector instructions before use.
    template <typename UbT>
    __aicore__ inline void DmaIn(const GlobalTensor<Dtype> &src, const LocalTensor<UbT> &dst,
                                 uint32_t bytes)
    {
        PipeBarrier<PIPE_V>();  // prior V reads of the staging buffer must finish
        CopyGmToUbufAligned(dst, src, bytes);
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }

    // Convert nElem contiguous UB Dtype src to float dst (repeat cap 4096
    // lanes per chunk, same limit as the other conv kernels). Upcasts only
    // support CAST_NONE; call sites pass nElem that is a multiple of 64, so
    // the Level-2 count covers the same lanes as the full-mask repeats.
    // Level-0 under the ambient full window (Init pins it; no vector op in
    // this kernel re-programs the register at f32 granularity): drops the
    // count form's per-call mask dance.
    __aicore__ inline void ConvUbToFloat(const LocalTensor<Dtype> &src, int nElem,
                                         const LocalTensor<float> &dstF)
    {
        constexpr int kChunk = 64 * kBlock;  // 4096
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        int done = 0;
        while (done < nElem) {
            int take = nElem - done;
            if (take > kChunk) {
                take = kChunk;
            }
            Cast<float, Dtype, false>(dstF[done], src[done], RoundMode::CAST_NONE, fullMask,
                                      (uint8_t)(take / kBlock), UnaryRepeatParams(1, 1, 8, 4));
            PipeBarrier<PIPE_V>();
            done += take;
        }
    }

    __aicore__ inline void FinishStore()
    {
        // The next task can reuse the state staging buffer through either
        // MTE2 (FP32 history loads) or V (BF16/FP16 state conversion).
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // silu(out_f) -> 64 Dtype lanes at out_buf (out_f/calc_buf are 64-lane fp32).
    __aicore__ inline void SiLU64(bool roundConv = false)
    {
        if constexpr (!std::is_same<Dtype, float>::value) {
            if (roundConv) {
                // Native Prefill uses conv1d followed by SiLU: the conv output
                // is an activation-dtype tensor before evaluating SiLU.
                ConvertOutput(out_buf, out_f, 1);
                XLITE_V_FENCE();
                ConvertInput(out_f, out_buf, 1);
                XLITE_V_FENCE();
            }
        }
        // Level-0 under the ambient full window: the count forms re-emitted the
        // mask dance per call (count=64 = one full 64-lane repeat).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls<float, false>(calc_buf, out_f, (float)-1.0, fullMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Exp<float, false>(calc_buf, calc_buf, fullMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(calc_buf, calc_buf, (float)1.0, fullMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        if constexpr (std::is_same<Dtype, float>::value) {
            Div<float, false>(out_buf, out_f, calc_buf, fullMask, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        } else {
            Div<float, false>(calc_buf, out_f, calc_buf, fullMask, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            // f32->Dtype downcast: CAST_NONE and CAST_RINT both denote
            // round-to-nearest-even (CANN RoundMode doc), but dav_c220 implements
            // the CAST_NONE spelling only for f32->f16; f32->bf16 must take the
            // CAST_RINT spelling.
            constexpr RoundMode kRound =
                std::is_same<Dtype, float16_t>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
            Cast<Dtype, float, false>(out_buf, calc_buf, kRound, fullMask, (uint8_t)1,
                                      UnaryRepeatParams(1, 1, 4, 8));
        }
        PipeBarrier<PIPE_V>();
        // vconv UB writeback is not covered by pipe_barrier alone (this part's
        // errata); the DMA-out below reads out_buf on MTE3 immediately, so use
        // the proven V->MTE3 event fence (generic conv kernel's SiLU pattern).
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }

    // Gather the weight tile's columns into [K][64] form: dst[j*64 + c] =
    // w_f[c*K + j]. The inner tap loop then reduces with a contiguous
    // multiply-add per tap instead of re-running the same per-tap gather for
    // every batch element (decode) or token (prefill). Caller must have loaded
    // w_f and handed off_k to V before calling.
    __aicore__ inline void GatherWeightCols(const LocalTensor<float> &dst)
    {
        int K = (int)kernelDim;
        for (int j = 0; j < K; ++j) {
            Gather(dst[j * kBlock], w_f, off_k, (uint32_t)(j * sizeof(float)), kBlock);
        }
        PipeBarrier<PIPE_V>();
    }

    // Resolve the page for batch row b and issue the history+input DMA into
    // staging buffer `buf`, leaving the ready event set for the compute step.
    // This MTE2 load of row b overlaps with the V/MTE3 work of row b-1.
    __aicore__ inline int32_t PrefetchWindow(uint32_t b, int buf, uint64_t c0)
    {
        int K = (int)kernelDim;
        int rows = K - 1;
        int id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        LocalTensor<float> &sf = buf == 0 ? s_f : s_f2;
        LocalTensor<Dtype> &sr = buf == 0 ? s_raw : s_raw2;

        // Wait for the b-2 compute/writeback to release this buffer to MTE2.
        WaitFlag<HardEvent::MTE3_MTE2>(id);

        // Full MTP tables keep Conv on its live page, independent of the SSM
        // read/snapshot columns. Single-token decode reads the explicit
        // acceptance row; legacy/narrow tables retain resolved col0, row0.
        uint64_t rowBase = (uint64_t)b * tableRowStride;
        bool widened = cachedLens == nullptr && tableColumns > 4;
        int32_t page = widened ? stateIndicesGm.GetValue(rowBase + tableColumns - 3)
                               : GdnStatePage(stateIndicesGm, cachedLens, b, tableRowStride,
                                              tableColumns, stateBlockSize, aligned != 0);
        int32_t readRow = widened ? stateIndicesGm.GetValue(rowBase + tableColumns - 2) : 0;
        if (page > 0 && (uint32_t)page < numPages) {
            uint64_t pageBase = (uint64_t)page * statePageStride;
            if constexpr (std::is_same<Dtype, float>::value) {
                for (int r = 0; r < rows; ++r) {
                    CopyGmToUbufAligned(
                        sf[r * kChanTile],
                        stateGm[pageBase + (uint64_t)(readRow + r) * stateRowStride + c0],
                        kChanTile * sizeof(float));
                }
                CopyGmToUbufAligned(sf[rows * kChanTile], inputGm[(uint64_t)b * channels + c0],
                                    kChanTile * sizeof(float));
            } else {
                for (int r = 0; r < rows; ++r) {
                    CopyGmToUbufAligned(
                        sr[r * kChanTile],
                        stateGm[pageBase + (uint64_t)(readRow + r) * stateRowStride + c0],
                        kChanTile * sizeof(Dtype));
                }
                CopyGmToUbufAligned(sr[rows * kChanTile], inputGm[(uint64_t)b * channels + c0],
                                    kChanTile * sizeof(Dtype));
            }
        }
        SetFlag<HardEvent::MTE2_V>(id);
        return page;
    }

    // Wait for the staged window, then compute SiLU(conv1d) for row b, store the
    // output and shift the history back. Signals the staging buffer free at the
    // end so the b+2 prefetch can reuse it.
    __aicore__ inline void ComputeWindow(uint32_t b, int buf, int32_t page, uint64_t c0)
    {
        int K = (int)kernelDim;
        int rows = K - 1;
        int id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        LocalTensor<float> &sf = buf == 0 ? s_f : s_f2;
        LocalTensor<Dtype> &sr = buf == 0 ? s_raw : s_raw2;

        WaitFlag<HardEvent::MTE2_V>(id);  // staging loaded

        if (page <= 0 || (uint32_t)page >= numPages) {
            assert(page <= 0 || (uint32_t)page < numPages);
            // Null/corrupt page: zero output, never touch cache storage. Level-0
            // under the ambient full window (count=64 = one full repeat).
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Duplicate<float, false>(out_f, 0.0f, fullMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
            PipeBarrier<PIPE_V>();
            SiLU64();
            CopyUbufToGmAligned(outputGm[(uint64_t)b * channels + c0], out_buf,
                                kChanTile * sizeof(Dtype));
            SetFlag<HardEvent::MTE3_MTE2>(id);  // buffer free (unused)
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            return;
        }

        uint64_t pageBase = (uint64_t)page * statePageStride;
        if constexpr (!std::is_same<Dtype, float>::value) {
            ConvUbToFloat(sr, kChanTile * K, sf);
            XLITE_V_FENCE();
        }

        // acc[c] = sum_j sf[j*64 + c] * win_f[j*64 + c]. Level-0 under the
        // ambient full window (count=64 = one full repeat per tap).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        for (int j = 0; j < K; ++j) {
            if (j == 0) {
                Mul<float, false>(out_f, sf, win_f, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                Mul<float, false>(calc_buf, sf[j * kBlock], win_f[j * kBlock], fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                Add<float, false>(out_f, out_f, calc_buf, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
            PipeBarrier<PIPE_V>();
        }

        SiLU64();
        CopyUbufToGmAligned(outputGm[(uint64_t)b * channels + c0], out_buf,
                            (uint32_t)(kChanTile * sizeof(Dtype)));

        if (updateState) {
            // New page rows are sf[kChanTile .. K*kChanTile) = [row1..,input].
            if constexpr (std::is_same<Dtype, float>::value) {
                for (int r = 0; r < rows; ++r) {
                    CopyUbufToGmAligned(stateGm[pageBase + (uint64_t)r * stateRowStride + c0],
                                        sf[(r + 1) * kChanTile],
                                        (uint32_t)(kChanTile * sizeof(float)));
                }
            } else {
                // f32->Dtype downcast: dav_c220 implements the CAST_NONE spelling
                // only for f32->f16; f32->bf16 must take the CAST_RINT spelling.
                // Level-0 under the ambient full window (count = rows x 64-lane
                // envelope).
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(st_stage, sf[kChanTile], kRound, fullMask, (uint8_t)rows,
                                          UnaryRepeatParams(1, 1, 4, 8));
                XLITE_V_FENCE();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                for (int r = 0; r < rows; ++r) {
                    CopyUbufToGmAligned(stateGm[pageBase + (uint64_t)r * stateRowStride + c0],
                                        st_stage[r * kChanTile],
                                        (uint32_t)(kChanTile * sizeof(Dtype)));
                }
            }
        }

        // Release the staging buffer for the b+2 prefetch, and protect out_buf/
        // st_stage reuse on V from the next element's SiLU/conversion.
        SetFlag<HardEvent::MTE3_MTE2>(id);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // Paged path: vLLM-Ascend GDN conv pages. Per page layout is
    // [stateRows, channels] (stateRows >= K-1) with channels contiguous.
    // Legacy/narrow tables read row0; full MTP tables read their explicit
    // readRow. The shifted K-1 result rows are committed to the page head.
    // All rows/inputs are contiguous 64-channel slices, so no vgather-based
    // window assembly is needed.
    __aicore__ inline void ProcessPaged()
    {
        int K = (int)kernelDim;
        if (K < 2 || K > kMaxK || (channels % kChanTile) != 0 || batch == 0) {
            return;
        }
        int totalTiles = (int)(channels / kChanTile);
        // Weight column-gather table: column j lives at w_f[c*K + j].
        for (int c = 0; c < kBlock; ++c) {
            off_k.SetValue(c, (uint32_t)((uint32_t)(c * K) * sizeof(float)));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);

        for (int t = (int)GetBlockIdx(); t < totalTiles; t += (int)GetBlockNum()) {
            uint64_t c0 = (uint64_t)t * kChanTile;
            // Weight tile [64][K] -> w_f, loaded once per tile, reused across batch.
            if constexpr (std::is_same<Dtype, float>::value) {
                DmaIn(weightGm[c0 * (uint64_t)K], w_f, (uint32_t)(kChanTile * K * sizeof(float)));
            } else {
                DmaIn(weightGm[c0 * (uint64_t)K], w_raw, (uint32_t)(kChanTile * K * sizeof(Dtype)));
                ConvUbToFloat(w_raw, kChanTile * K, w_f);
                XLITE_V_FENCE();
            }
            GatherWeightCols(win_f);

            // Ping-pong staging: prefetch row b+1's history+input (MTE2) while
            // row b computes (V) and stores (MTE3). EVENT_ID3/ID4 gate the two
            // buffers' load/free handshakes.
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);  // buffer 0 free initially
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);  // buffer 1 free initially
            int32_t pages[2] = {0, 0};
            pages[0] = PrefetchWindow(0, 0, c0);
            for (int b = 0; b < (int)batch; ++b) {
                int cur = b & 1;
                int nxt = cur ^ 1;
                if (b + 1 < (int)batch) {
                    pages[nxt] = PrefetchWindow((uint32_t)(b + 1), nxt, c0);
                }
                ComputeWindow((uint32_t)b, cur, pages[cur], c0);
            }
            // Drain the last elements' pending free flags before the next tile.
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        }
    }

    // Each channel tile owns its page rows until every token is computed.
    // This avoids racing a final-state writer against readers of initial history.
    __aicore__ inline void ProcessPrefill(GM_ADDR starts, GM_ADDR initial, uint32_t tokens)
    {
        GlobalTensor<int32_t> boundsGm;
        GlobalTensor<int32_t> hasInitialGm;
        boundsGm.SetGlobalBuffer((__gm__ int32_t *)starts);
        hasInitialGm.SetGlobalBuffer((__gm__ int32_t *)initial);
        uint32_t K = kernelDim, rows = K - 1, tiles = channels / kChanTile;
        for (int c = 0; c < kBlock; ++c) {
            off_k.SetValue(c, (uint32_t)(c * K * sizeof(float)));
        }
        // Hand the scalar-written table to V once for the whole prefill task loop.
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        for (uint32_t task = GetBlockIdx(); task < batch * tiles; task += GetBlockNum()) {
            uint32_t b = task / tiles;
            uint64_t c0 = (task % tiles) * kChanTile;
            // Conv page/row selector: C == 1 uses the legacy col-0 page,
            // readRow 0 and K-1 rows; compact C == 3/C == 4 keep the col-0
            // page but read readRow/writeRows from cols C-2/C-1; C >= 5 owns
            // a dedicated page column at C-3 so its rolling window never
            // follows acceptance, with readRow/writeRows at C-2/C-1.
            uint64_t rowBase = (uint64_t)b * tableRowStride;
            const uint32_t convPageCol = tableColumns > 4 ? tableColumns - 3 : 0;
            int32_t start = boundsGm.GetValue(b);
            int32_t end = boundsGm.GetValue(b + 1);
            int32_t page = stateIndicesGm.GetValue(rowBase + convPageCol);
            int32_t readRow =
                tableColumns > 1 ? stateIndicesGm.GetValue(rowBase + tableColumns - 2) : 0;
            int32_t writeRows = tableColumns > 1
                                    ? stateIndicesGm.GetValue(rowBase + tableColumns - 1)
                                    : (int32_t)(K - 1);
            assert(start >= 0 && end >= start && (uint32_t)end <= tokens);
            if (start < 0 || end < start || (uint32_t)end > tokens || start == end) {
                continue;
            }
            if (page <= 0 || (uint32_t)page >= numPages) {
                assert(page <= 0 || (uint32_t)page < numPages);
                // Null rows are exactly zero, independent of prior tile contents.
                // Level-0 under the ambient full window (count=64 = one repeat).
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Duplicate<float, false>(out_f, 0.0f, fullMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
                XLITE_V_FENCE();
                if constexpr (!std::is_same<Dtype, float>::value) {
                    // f32->Dtype downcast: dav_c220 implements the CAST_NONE
                    // spelling only for f32->f16; f32->bf16 must take CAST_RINT.
                    constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                     ? RoundMode::CAST_NONE
                                                     : RoundMode::CAST_RINT;
                    Cast<Dtype, float, false>(out_buf, out_f, kRound, fullMask, (uint8_t)1,
                                              UnaryRepeatParams(1, 1, 4, 8));
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                for (int32_t t = start; t < end; ++t) {
                    if constexpr (std::is_same<Dtype, float>::value) {
                        CopyUbufToGmAligned(outputGm[(uint64_t)t * channels + c0], out_f,
                                            kChanTile * sizeof(float));
                    } else {
                        CopyUbufToGmAligned(outputGm[(uint64_t)t * channels + c0], out_buf,
                                            kChanTile * sizeof(Dtype));
                    }
                }
                // All stores read the same unchanged zero tile. Wait once,
                // before a following task can overwrite out_f/out_buf on V.
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                continue;
            }
            uint64_t pageBase = (uint64_t)page * statePageStride;
            if constexpr (std::is_same<Dtype, float>::value) {
                DmaIn(weightGm[c0 * K], w_f, kChanTile * K * sizeof(float));
            } else {
                DmaIn(weightGm[c0 * K], w_raw, kChanTile * K * sizeof(Dtype));
                ConvUbToFloat(w_raw, kChanTile * K, w_f);
                XLITE_V_FENCE();
            }
            GatherWeightCols(win_f);
            // Initial history: y_f[0..rows-1] = x[start-(K-1)..start-1].
            if (hasInitialGm.GetValue(b)) {
                if constexpr (std::is_same<Dtype, float>::value) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        DmaIn(stateGm[pageBase + (readRow + r) * stateRowStride + c0],
                              y_f[r * kChanTile], kChanTile * sizeof(float));
                    }
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        DmaIn(stateGm[pageBase + (readRow + r) * stateRowStride + c0],
                              s_raw[r * kChanTile], kChanTile * sizeof(Dtype));
                    }
                    ConvUbToFloat(s_raw, rows * kChanTile, y_f);
                    XLITE_V_FENCE();
                }
            } else {
                // Level-0 under the ambient full window (count = rows x 64-lane
                // envelope).
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Duplicate<float, false>(y_f, 0.0f, fullMask, (uint8_t)rows, (uint16_t)1,
                                        (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }

            // Time-axis blocks: each block stages T input rows into the extended
            // window y_f = [history(K-1), input(T)] and computes the T outputs
            // directly. out[t] only depends on the inputs (no shift dependency),
            // so no per-token state shift or full-pipe drain is needed.
            for (int32_t t0 = start; t0 < end; t0 += kPrefillT) {
                int T = (int)(end - t0);
                if (T > kPrefillT) {
                    T = kPrefillT;
                }
                // Stage T input rows into y_f[rows .. rows+T-1].
                SetFlag<HardEvent::V_MTE2>(EVENT_ID5);  // prior compute/tail-copy released y_f
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                if constexpr (std::is_same<Dtype, float>::value) {
                    for (int i = 0; i < T; ++i) {
                        CopyGmToUbufAligned(y_f[(rows + i) * kChanTile],
                                            inputGm[(uint64_t)(t0 + i) * channels + c0],
                                            kChanTile * sizeof(float));
                    }
                } else {
                    for (int i = 0; i < T; ++i) {
                        CopyGmToUbufAligned(inp_raw[i * kChanTile],
                                            inputGm[(uint64_t)(t0 + i) * channels + c0],
                                            kChanTile * sizeof(Dtype));
                    }
                }
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if constexpr (!std::is_same<Dtype, float>::value) {
                    ConvUbToFloat(inp_raw, T * kChanTile, y_f[rows * kChanTile]);
                    XLITE_V_FENCE();
                }

                // Compute and store the T outputs from the extended window.
                // Batched over the time axis: the win_f[j] weight column is
                // broadcast across the T tokens (src1 repeat stride 0). The
                // repeat-dimension broadcast needs the Level-0 positional form;
                // the Level-2 count API cannot express it (auto canonical
                // strides), and mask[0]=lo/mask[1]=hi. isSetMask=false: the
                // ambient full window (Init pin; no vector op re-programs the
                // register) replaces every call's redundant re-emission.
                uint64_t maskFull[2] = {(uint64_t)-1, (uint64_t)-1};
                for (uint32_t j = 0; j < K; ++j) {
                    if (j == 0) {
                        Mul<float, false>(pre_acc, y_f, win_f, maskFull, (uint8_t)T,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                    } else {
                        Mul<float, false>(pre_calc, y_f[j * kChanTile], win_f[j * kBlock], maskFull,
                                          (uint8_t)T, BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(pre_acc, pre_acc, pre_calc, maskFull, (uint8_t)T,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    }
                    PipeBarrier<PIPE_V>();
                }

                // Prefill computes conv1d then SiLU on the activation dtype, so
                // round-trip pre_acc through Dtype for non-float numerics parity.
                if constexpr (!std::is_same<Dtype, float>::value) {
                    ConvertOutput(inp_raw, pre_acc, (uint16_t)T);
                    XLITE_V_FENCE();
                    ConvertInput(pre_acc, inp_raw, (uint16_t)T);
                    XLITE_V_FENCE();
                }

                // Batched SiLU over the T tokens: pre_acc = pre_acc / (1 + e^-pre_acc)
                // over the T*kChanTile lane envelope. Level-0 under the ambient
                // full window (T repeats x 64 lanes; one repeat per token row).
                Muls<float, false>(pre_calc, pre_acc, (float)-1.0, maskFull, (uint8_t)T,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Exp<float, false>(pre_calc, pre_calc, maskFull, (uint8_t)T,
                                  UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Adds<float, false>(pre_calc, pre_calc, (float)1.0, maskFull, (uint8_t)T,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Div<float, false>(pre_acc, pre_acc, pre_calc, maskFull, (uint8_t)T,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();

                // Store the T outputs.
                if constexpr (std::is_same<Dtype, float>::value) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    for (int i = 0; i < T; ++i) {
                        CopyUbufToGmAligned(outputGm[(uint64_t)(t0 + i) * channels + c0],
                                            pre_acc[i * kChanTile], kChanTile * sizeof(float));
                    }
                } else {
                    ConvertOutput(inp_raw, pre_acc, (uint16_t)T);
                    XLITE_V_FENCE();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    for (int i = 0; i < T; ++i) {
                        CopyUbufToGmAligned(outputGm[(uint64_t)(t0 + i) * channels + c0],
                                            inp_raw[i * kChanTile], kChanTile * sizeof(Dtype));
                    }
                }
                // All output stores read pre_acc/inp_raw; wait once before the
                // next block overwrites them on V/MTE2.
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

                // Verify spans stage every shifted history row. Commit only
                // after the whole input window
                // is loaded, since source and destination may share a page.
                if (writeRows > (int32_t)rows) {
                    int32_t count = (int32_t)rows + T - 1;
                    for (int32_t i = 0; i < count; ++i) {
                        const auto src = y_f[(i + 1) * kChanTile];
                        if constexpr (!std::is_same<Dtype, float>::value) {
                            ConvertOutput(st_stage, src, 1);
                            XLITE_V_FENCE();
                        }
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        uint64_t dstRow = (uint64_t)(t0 - start + i);
                        if constexpr (std::is_same<Dtype, float>::value) {
                            CopyUbufToGmAligned(stateGm[pageBase + dstRow * stateRowStride + c0],
                                                src, kChanTile * sizeof(float));
                        } else {
                            CopyUbufToGmAligned(stateGm[pageBase + dstRow * stateRowStride + c0],
                                                st_stage, kChanTile * sizeof(Dtype));
                        }
                        FinishStore();
                    }
                }

                // Carry the tail as the next block's history:
                // y_f[0..rows-1] = y_f[T .. T+rows-1]. Level-0 under the ambient
                // full window (count=64 = one full repeat).
                for (uint32_t r = 0; r < rows; ++r) {
                    Adds<float, false>(y_f[r * kChanTile], y_f[((uint32_t)T + r) * kChanTile], 0.0f,
                                       maskFull, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                }
            }

            if (writeRows > (int32_t)rows) {
                continue;
            }
            // Commit the final history y_f[0..rows-1] back to the page.
            if constexpr (!std::is_same<Dtype, float>::value) {
                // f32->Dtype downcast: dav_c220 implements the CAST_NONE spelling
                // only for f32->f16; f32->bf16 must take the CAST_RINT spelling.
                // Level-0 under the ambient full window (count = rows x 64-lane
                // envelope).
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Cast<Dtype, float, false>(st_stage, y_f, kRound, fullMask, (uint8_t)rows,
                                          UnaryRepeatParams(1, 1, 4, 8));
                XLITE_V_FENCE();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t r = 0; r < rows; ++r) {
                if constexpr (std::is_same<Dtype, float>::value) {
                    CopyUbufToGmAligned(stateGm[pageBase + r * stateRowStride + c0],
                                        y_f[r * kChanTile], kChanTile * sizeof(float));
                } else {
                    CopyUbufToGmAligned(stateGm[pageBase + r * stateRowStride + c0],
                                        st_stage[r * kChanTile], kChanTile * sizeof(Dtype));
                }
            }
            FinishStore();
        }
    }

    __aicore__ inline void Process()
    {
        ProcessPaged();
    }

private:
    GlobalTensor<Dtype> stateGm;
    GlobalTensor<Dtype> inputGm;
    GlobalTensor<Dtype> weightGm;
    GlobalTensor<Dtype> outputGm;
    // Paged state (vLLM GDN pages), request b at stateIndices[b] * statePageStride.
    // Layout 1: per-page [stateRows, channels] (stateRows = kernelDim-1). Layout 2: vLLM
    // SD merged page [stateRows, 3*channels], q|k|v interleaved per timestep row.
    GlobalTensor<int32_t> stateIndicesGm;
    __gm__ int32_t *cachedLens;
    uint64_t tableRowStride;
    uint32_t tableColumns, stateBlockSize, aligned;

    LocalTensor<Dtype> w_raw;
    LocalTensor<Dtype> s_raw;
    LocalTensor<Dtype> s_raw2;
    LocalTensor<float> w_f;
    LocalTensor<float> s_f;
    LocalTensor<float> s_f2;
    LocalTensor<float> win_f;
    LocalTensor<float> acc_f;
    LocalTensor<float> r_f;
    LocalTensor<float> calc_buf;
    LocalTensor<float> out_f;
    LocalTensor<Dtype> out_buf;
    LocalTensor<Dtype> st_stage;
    LocalTensor<uint32_t> off_win;
    LocalTensor<uint32_t> off_k;
    LocalTensor<float> y_f;
    LocalTensor<Dtype> inp_raw;
    LocalTensor<float> pre_acc;
    LocalTensor<float> pre_calc;

    uint32_t batch;
    uint32_t channels;
    uint32_t kernelDim;
    uint32_t updateState;
    uint64_t statePageStride;
    uint32_t stateRowStride;
    uint32_t numPages;
    uint32_t stateLayout;
};

#define CONV1D_AND_SILU_PAGED_FUNC_DEFINE(dtype)                                                   \
    extern "C" __global__ __aicore__ void conv1d_and_silu_paged_##dtype(                           \
        GM_ADDR state, GM_ADDR input, GM_ADDR weight, GM_ADDR output, uint32_t batch,              \
        uint32_t channels, uint32_t kernelDim, uint32_t updateState, GM_ADDR stateIndices,         \
        uint64_t statePageStride, uint32_t stateLayout, uint32_t numPages, GM_ADDR cachedLens,     \
        uint64_t tableRowStride, uint32_t tableColumns, uint32_t stateBlockSize, uint32_t aligned) \
    {                                                                                              \
        XliteCausalConv1dSiLUDecode<dtype> op;                                                     \
        op.Init(state, input, weight, output, batch, channels, kernelDim, updateState,             \
                stateIndices, statePageStride, stateLayout, numPages, cachedLens, tableRowStride,  \
                tableColumns, stateBlockSize, aligned);                                            \
        op.Process();                                                                              \
    }
#else
#define CONV1D_AND_SILU_PAGED_FUNC_DEFINE(dtype)                                                   \
    extern "C" __global__ __aicore__ void conv1d_and_silu_paged_##dtype(                           \
        GM_ADDR state, GM_ADDR input, GM_ADDR weight, GM_ADDR output, uint32_t batch,              \
        uint32_t channels, uint32_t kernelDim, uint32_t updateState, GM_ADDR stateIndices,         \
        uint64_t statePageStride, uint32_t stateLayout, uint32_t numPages, GM_ADDR cachedLens,     \
        uint64_t tableRowStride, uint32_t tableColumns, uint32_t stateBlockSize, uint32_t aligned) \
    {                                                                                              \
        (void)state;                                                                               \
        (void)input;                                                                               \
        (void)weight;                                                                              \
        (void)output;                                                                              \
        (void)batch;                                                                               \
        (void)channels;                                                                            \
        (void)kernelDim;                                                                           \
        (void)updateState;                                                                         \
        (void)stateIndices;                                                                        \
        (void)statePageStride;                                                                     \
        (void)stateLayout;                                                                         \
        (void)numPages;                                                                            \
        (void)cachedLens;                                                                          \
        (void)tableRowStride;                                                                      \
        (void)tableColumns;                                                                        \
        (void)stateBlockSize;                                                                      \
        (void)aligned;                                                                             \
    }
#endif

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#define CONV1D_AND_SILU_PREFILL_PAGED_BODY(dtype)                                              \
    XliteCausalConv1dSiLUDecode<dtype> op;                                                     \
    op.Init(state, input, weight, output, batch, channels, kernelDim, 1u, indices, pageStride, \
            stateLayout, pages, nullptr, tableRowStride, tableColumns, 0, 0);                  \
    op.ProcessPrefill(starts, initial, tokens);
#else
#define CONV1D_AND_SILU_PREFILL_PAGED_BODY(dtype)
#endif
#define CONV1D_AND_SILU_PREFILL_PAGED_FUNC_DEFINE(dtype)                              \
    extern "C" __global__ __aicore__ void conv1d_and_silu_prefill_paged_##dtype(      \
        GM_ADDR state, GM_ADDR input, GM_ADDR weight, GM_ADDR output, uint32_t batch, \
        uint32_t channels, uint32_t kernelDim, GM_ADDR indices, uint64_t pageStride,  \
        uint32_t stateLayout, uint32_t pages, GM_ADDR starts, GM_ADDR initial,        \
        uint64_t tableRowStride, uint32_t tableColumns, uint32_t tokens)              \
    {                                                                                 \
        CONV1D_AND_SILU_PREFILL_PAGED_BODY(dtype)                                     \
    }
