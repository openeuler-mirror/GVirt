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

#if __NPU_ARCH__ == 3510
// F32 lanes in one full VF repeat (one vector register window); shared by the
// ConvSiluVF template and its call site below.
constexpr uint32_t kSiluVFRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);

// One silu(x) = x / (1 + e^-x) chain over T*kChanTile fp32 lanes as a Reg-base
// Vector Function (dav_c310 only). The membase form pays one UB
// read+write per chain op (Muls/Exp/Adds/Div) plus a PipeBarrier between the
// RAW neighbors; the VF form loads the accumulator tile into a register once,
// keeps every intermediate (negation, exp, 1+exp, the quotient) register
// resident, and stores the result lane back. Register arithmetic is
// dual-issue on 950PR/950DT, so the chain runs at issue rate instead of the
// UB's 2-VL-per-cycle read cap. The loop is HardwareLoop-shaped: uint16_t
// induction from 0, step +1, no branches inside (the mask/address update is
// branchless PLT/AddrReg hardware state). count is the exact element count
// (T*64), so the tail repeat of a short block masks off; full blocks keep the
// full-lane mask, which is the same lane set the membase repeat envelope
// computed. Reg::Div is the same VDIV instruction the membase chain lowers
// to, so per-lane numerics are unchanged (the dav_c310 vdiv input-dependent
// error is shared bit-for-bit by both sides).
template <typename T>
__simd_vf__ inline void ConvSiluVF(__ubuf__ T *dstAddr, __ubuf__ T *srcAddr, uint32_t count,
                                   uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg;
    AscendC::Reg::RegTensor<T> dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addr;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        addr = AscendC::Reg::CreateAddrReg<T>(i, kSiluVFRepeatSize);
        uint32_t remain = count - i * kSiluVFRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, addr);
        AscendC::Reg::Muls(dstReg, srcReg, static_cast<T>(-1.0f), mask);
        AscendC::Reg::Exp(dstReg, dstReg, mask);
        AscendC::Reg::Adds(dstReg, dstReg, static_cast<T>(1.0f), mask);
        // silu = src / (1 + e^-src).
        AscendC::Reg::Div(dstReg, srcReg, dstReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, addr, mask);
    }
}
#endif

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
        stateGm = (__gm__ Dtype *)state;
        inputGm = (__gm__ Dtype *)input;
        weightGm = (__gm__ Dtype *)weight;
        outputGm = (__gm__ Dtype *)output;
        // cachedLens stays a raw __gm__ pointer (GdnStatePage consumes it); the
        // page table is read through GmView bindings.
        stateIndicesGm = (__gm__ int32_t *)stateIndices;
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

        // UB slots are raw __ubuf__ pointers at cumulative byte offsets; use
        // sites pin constant-position views (UbView) so the tensor position
        // stays compile-time.
        uint64_t off = 0;
        w_raw = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += kMaxWin * sizeof(Dtype);
        s_raw = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += kRawLen * sizeof(Dtype);
        s_raw2 = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += kRawLen * sizeof(Dtype);
        if (off % 32 != 0) {
            off = (off + 31) / 32 * 32;
        }
        w_f = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kMaxWin * sizeof(float);
        s_f = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kRawLen * sizeof(float);
        s_f2 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kRawLen * sizeof(float);
        win_f = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kMaxWin * sizeof(float);
        acc_f = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kMaxWin * sizeof(float);
        r_f = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kBlock * sizeof(float);
        calc_buf = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kBlock * sizeof(float);
        out_f = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kBlock * sizeof(float);
        out_buf = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += kChanTile * sizeof(Dtype);
        if (off % 32 != 0) {
            off = (off + 31) / 32 * 32;
        }
        st_stage = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += kMaxWin * sizeof(Dtype);
        if (off % 32 != 0) {
            off = (off + 31) / 32 * 32;
        }
        off_win = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += kMaxWin * sizeof(uint32_t);
        off_k = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += kBlock * sizeof(uint32_t);
        y_f = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kPrefillWin * sizeof(float);
        inp_raw = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += kPrefillT * kChanTile * sizeof(Dtype);
        pre_acc = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kPrefillTile * sizeof(float);
        pre_calc = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += kPrefillTile * sizeof(float);
    }

    __aicore__ inline void BuildRamps()
    {
        int K = (int)kernelDim;
        int winLen = kChanTile * K;
        // Shifted-window gather table: lane p = c*K+j reads s_f[p+1] for
        // state taps (j < K-1), s_f[winLen+c] for the appended input row.
        // Raw UB stores: SetValue would re-arm implicit per-write pipe
        // handling around every element.
        for (int p = 0; p < winLen; ++p) {
            int c = p / K;
            int j = p % K;
            off_win[p] = (j < K - 1) ? (uint32_t)(p + 1) * sizeof(float)
                                     : (uint32_t)(winLen + c) * sizeof(float);
        }
        // Tap-reduction table: lane c reads acc_f[c*K] (base advanced by j*4).
        for (int p = 0; p < kBlock; ++p) {
            off_k[p] = (uint32_t)((uint32_t)(p * K) * sizeof(float));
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

    // Upcasts only support CAST_NONE; call sites pass nElem that is a multiple of 64 and at
    // most 4096 lanes, so one repeat-bounded call covers the whole conversion; Level-0 under
    // the ambient full window (no vector op here re-programs the register) drops the count
    // dance. repeatTimes is a uint8_t field: the assert fails loudly on violations
    // (non-64-multiple nElem silently drops its tail; >VECTOR_MAX_REPEAT wraps the field).
    __aicore__ inline void ConvUbToFloat(const LocalTensor<Dtype> &src, int nElem,
                                         const LocalTensor<float> &dstF)
    {
        assert(nElem % kBlock == 0 && nElem / kBlock <= VECTOR_MAX_REPEAT);
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Cast<float, Dtype, false>(dstF, src, RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)(nElem / kBlock), UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();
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
        LocalTensor<float> outFUb = UbView(out_f, kBlock);
        LocalTensor<float> calcBufUb = UbView(calc_buf, kBlock);
        LocalTensor<Dtype> outBufUb = UbView(out_buf, kChanTile);
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        if constexpr (!std::is_same<Dtype, float>::value) {
            if (roundConv) {
                // Native Prefill uses conv1d followed by SiLU: the conv output
                // is an activation-dtype tensor before evaluating SiLU.
                ConvertOutput(outBufUb, outFUb, 1);
                XLITE_V_FENCE();
                ConvertInput(outFUb, outBufUb, 1);
                XLITE_V_FENCE();
            }
        }
        // Level-0 under the ambient full window (count=64 = one full repeat):
        // drops the count form's per-call mask dance.
        Muls<float, false>(calcBufUb, outFUb, (float)-1.0, fullMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Exp<float, false>(calcBufUb, calcBufUb, fullMask, (uint8_t)1,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(calcBufUb, calcBufUb, (float)1.0, fullMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        if constexpr (std::is_same<Dtype, float>::value) {
            Div<float, false>(outBufUb, outFUb, calcBufUb, fullMask, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        } else {
            Div<float, false>(calcBufUb, outFUb, calcBufUb, fullMask, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            // f32->Dtype downcast: CAST_NONE and CAST_RINT both denote
            // round-to-nearest-even, but dav_c220 implements CAST_NONE only for
            // f32->f16; f32->bf16 must take CAST_RINT.
            constexpr RoundMode kRound =
                std::is_same<Dtype, float16_t>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
            Cast<Dtype, float, false>(outBufUb, calcBufUb, kRound, fullMask, (uint8_t)1,
                                      UnaryRepeatParams(1, 1, 4, 8));
        }
        PipeBarrier<PIPE_V>();
        // vconv UB writeback is not covered by pipe_barrier alone (this part's
        // errata); the DMA-out below reads out_buf on MTE3, so fence V->MTE3.
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }

    // Gather the weight tile's columns into [K][64] form (dst[j*64+c] =
    // w_f[c*K+j]) so the tap loop reduces with one contiguous
    // multiply-add per tap instead of re-running the gather per batch
    // element/token. Caller must have loaded w_f and handed off_k to V.
    __aicore__ inline void GatherWeightCols(const LocalTensor<float> &dst)
    {
        int K = (int)kernelDim;
        LocalTensor<float> wFUb = UbView(w_f, kMaxWin);
        LocalTensor<uint32_t> offKUb = UbView(off_k, kBlock);
        for (int j = 0; j < K; ++j) {
            Gather(dst[j * kBlock], wFUb, offKUb, (uint32_t)(j * sizeof(float)), kBlock);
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
        __ubuf__ float *sf = buf == 0 ? s_f : s_f2;
        __ubuf__ Dtype *sr = buf == 0 ? s_raw : s_raw2;
        LocalTensor<float> sfUb = UbView(sf, kRawLen);
        LocalTensor<Dtype> srUb = UbView(sr, kRawLen);

        // Wait for the b-2 compute/writeback to release this buffer to MTE2.
        WaitFlag<HardEvent::MTE3_MTE2>(id);

        // Full MTP tables keep Conv on its live page, independent of the SSM
        // read/snapshot columns. Single-token decode reads the explicit
        // acceptance row; legacy/narrow tables retain resolved col0, row0.
        uint64_t rowBase = (uint64_t)b * tableRowStride;
        bool widened = cachedLens == nullptr && tableColumns > 4;
        int32_t page = widened ? stateIndicesGm[rowBase + tableColumns - 3]
                               : GdnStatePage(GmView(stateIndicesGm), cachedLens, b, tableRowStride,
                                              tableColumns, stateBlockSize, aligned != 0);
        int32_t readRow = widened ? stateIndicesGm[rowBase + tableColumns - 2] : 0;
        if (page > 0 && (uint32_t)page < numPages) {
            uint64_t pageBase = (uint64_t)page * statePageStride;
            if constexpr (std::is_same<Dtype, float>::value) {
                for (int r = 0; r < rows; ++r) {
                    CopyGmToUbufAligned(
                        sfUb[r * kChanTile],
                        GmView(stateGm + pageBase + (uint64_t)(readRow + r) * stateRowStride + c0),
                        kChanTile * sizeof(float));
                }
                CopyGmToUbufAligned(sfUb[rows * kChanTile],
                                    GmView(inputGm + (uint64_t)b * channels + c0),
                                    kChanTile * sizeof(float));
            } else {
                for (int r = 0; r < rows; ++r) {
                    CopyGmToUbufAligned(
                        srUb[r * kChanTile],
                        GmView(stateGm + pageBase + (uint64_t)(readRow + r) * stateRowStride + c0),
                        kChanTile * sizeof(Dtype));
                }
                CopyGmToUbufAligned(srUb[rows * kChanTile],
                                    GmView(inputGm + (uint64_t)b * channels + c0),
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
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        int K = (int)kernelDim;
        int rows = K - 1;
        int id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        __ubuf__ float *sf = buf == 0 ? s_f : s_f2;
        __ubuf__ Dtype *sr = buf == 0 ? s_raw : s_raw2;
        LocalTensor<float> sfUb = UbView(sf, kRawLen);
        LocalTensor<Dtype> srUb = UbView(sr, kRawLen);
        LocalTensor<float> winFUb = UbView(win_f, kMaxWin);
        LocalTensor<float> calcBufUb = UbView(calc_buf, kBlock);
        LocalTensor<float> outFUb = UbView(out_f, kBlock);
        LocalTensor<Dtype> outBufUb = UbView(out_buf, kChanTile);
        LocalTensor<Dtype> stStageUb = UbView(st_stage, kMaxWin);

        WaitFlag<HardEvent::MTE2_V>(id);  // staging loaded

        if (page <= 0 || (uint32_t)page >= numPages) {
            assert(page <= 0 || (uint32_t)page < numPages);
            // Null/corrupt page: zero output, never touch cache storage. Level-0
            // under the ambient full window (count=64 = one full repeat).
            Duplicate<float, false>(outFUb, 0.0f, fullMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
            PipeBarrier<PIPE_V>();
            SiLU64();
            CopyUbufToGmAligned(GmView(outputGm + (uint64_t)b * channels + c0), outBufUb,
                                kChanTile * sizeof(Dtype));
            SetFlag<HardEvent::MTE3_MTE2>(id);  // buffer free (unused)
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            return;
        }

        uint64_t pageBase = (uint64_t)page * statePageStride;
        if constexpr (!std::is_same<Dtype, float>::value) {
            ConvUbToFloat(srUb, kChanTile * K, sfUb);
            XLITE_V_FENCE();
        }

        // acc[c] = sum_j sf[j*64 + c] * win_f[j*64 + c]. Level-0 under the
        // ambient full window (count=64 = one full repeat per tap).
        for (int j = 0; j < K; ++j) {
            if (j == 0) {
                Mul<float, false>(outFUb, sfUb, winFUb, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                Mul<float, false>(calcBufUb, sfUb[j * kBlock], winFUb[j * kBlock], fullMask,
                                  (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                Add<float, false>(outFUb, outFUb, calcBufUb, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
            PipeBarrier<PIPE_V>();
        }

        SiLU64();
        CopyUbufToGmAligned(GmView(outputGm + (uint64_t)b * channels + c0), outBufUb,
                            (uint32_t)(kChanTile * sizeof(Dtype)));

        if (updateState) {
            // New page rows are sf[kChanTile .. K*kChanTile) = [row1..,input].
            if constexpr (std::is_same<Dtype, float>::value) {
                for (int r = 0; r < rows; ++r) {
                    CopyUbufToGmAligned(
                        GmView(stateGm + pageBase + (uint64_t)r * stateRowStride + c0),
                        sfUb[(r + 1) * kChanTile], (uint32_t)(kChanTile * sizeof(float)));
                }
            } else {
                // f32->Dtype: dav_c220 implements CAST_NONE only for f32->f16;
                // f32->bf16 must take CAST_RINT. Level-0 ambient full window.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(stStageUb, sfUb[kChanTile], kRound, fullMask,
                                          (uint8_t)rows, UnaryRepeatParams(1, 1, 4, 8));
                XLITE_V_FENCE();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                for (int r = 0; r < rows; ++r) {
                    CopyUbufToGmAligned(
                        GmView(stateGm + pageBase + (uint64_t)r * stateRowStride + c0),
                        stStageUb[r * kChanTile], (uint32_t)(kChanTile * sizeof(Dtype)));
                }
            }
        }

        // Release the staging buffer for the b+2 prefetch, and protect out_buf/
        // st_stage reuse on V from the next element's SiLU/conversion.
        SetFlag<HardEvent::MTE3_MTE2>(id);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // Paged path: vLLM-Ascend GDN conv pages, per page [stateRows, channels] with channels
    // contiguous; legacy/narrow tables read row0, full MTP tables their explicit readRow.
    // All rows/inputs are contiguous 64-channel slices, so no vgather window assembly.
    __aicore__ inline void ProcessPaged()
    {
        int K = (int)kernelDim;
        if (K < 2 || K > kMaxK || (channels % kChanTile) != 0 || batch == 0) {
            return;
        }
        int totalTiles = (int)(channels / kChanTile);
        // Weight column-gather table: column j lives at w_f[c*K + j]. Raw UB
        // stores keep the S-pipe table writes free of SetValue's implicit
        // per-write pipe handling.
        for (int c = 0; c < kBlock; ++c) {
            off_k[c] = (uint32_t)((uint32_t)(c * K) * sizeof(float));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);

        for (int t = (int)block_idx; t < totalTiles; t += (int)block_num) {
            uint64_t c0 = (uint64_t)t * kChanTile;
            // Weight tile [64][K] -> w_f, loaded once per tile, reused across batch.
            if constexpr (std::is_same<Dtype, float>::value) {
                DmaIn(GmView(weightGm + c0 * (uint64_t)K), UbView(w_f, kMaxWin),
                      (uint32_t)(kChanTile * K * sizeof(float)));
            } else {
                DmaIn(GmView(weightGm + c0 * (uint64_t)K), UbView(w_raw, kMaxWin),
                      (uint32_t)(kChanTile * K * sizeof(Dtype)));
                ConvUbToFloat(UbView(w_raw, kMaxWin), kChanTile * K, UbView(w_f, kMaxWin));
                XLITE_V_FENCE();
            }
            GatherWeightCols(UbView(win_f, kMaxWin));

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
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        GlobalTensor<int32_t> boundsGm;
        GlobalTensor<int32_t> hasInitialGm;
        boundsGm.SetGlobalBuffer((__gm__ int32_t *)starts);
        hasInitialGm.SetGlobalBuffer((__gm__ int32_t *)initial);
        uint32_t K = kernelDim, rows = K - 1, tiles = channels / kChanTile;
        // Raw UB stores keep the S-pipe table writes free of SetValue's implicit
        // per-write pipe handling.
        for (int c = 0; c < kBlock; ++c) {
            off_k[c] = (uint32_t)(c * K * sizeof(float));
        }
        // Hand the scalar-written table to V once for the whole prefill task loop.
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        for (uint32_t task = block_idx; task < batch * tiles; task += block_num) {
            uint32_t b = task / tiles;
            uint64_t c0 = (task % tiles) * kChanTile;
            // Conv page/row selector: C==1 uses the legacy col-0 page (readRow 0, K-1
            // rows); C==3/4 keep the col-0 page but read readRow/writeRows from cols
            // C-2/C-1; C>=5 owns a dedicated page column at C-3 so the rolling
            // window never follows acceptance.
            uint64_t rowBase = (uint64_t)b * tableRowStride;
            const uint32_t convPageCol = tableColumns > 4 ? tableColumns - 3 : 0;
            int32_t start = boundsGm.GetValue(b);
            int32_t end = boundsGm.GetValue(b + 1);
            int32_t page = stateIndicesGm[rowBase + convPageCol];
            int32_t readRow = tableColumns > 1 ? stateIndicesGm[rowBase + tableColumns - 2] : 0;
            int32_t writeRows =
                tableColumns > 1 ? stateIndicesGm[rowBase + tableColumns - 1] : (int32_t)(K - 1);
            assert(start >= 0 && end >= start && (uint32_t)end <= tokens);
            if (start < 0 || end < start || (uint32_t)end > tokens || start == end) {
                continue;
            }
            if (page <= 0 || (uint32_t)page >= numPages) {
                assert(page <= 0 || (uint32_t)page < numPages);
                // Null rows are exactly zero, independent of prior tile contents.
                // Level-0 under the ambient full window (count=64 = one repeat).
                Duplicate<float, false>(UbView(out_f, kBlock), 0.0f, fullMask, (uint8_t)1,
                                        (uint16_t)1, (uint8_t)8);
                XLITE_V_FENCE();
                if constexpr (!std::is_same<Dtype, float>::value) {
                    // f32->Dtype downcast: dav_c220 implements the CAST_NONE
                    // spelling only for f32->f16; f32->bf16 must take CAST_RINT.
                    constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                     ? RoundMode::CAST_NONE
                                                     : RoundMode::CAST_RINT;
                    Cast<Dtype, float, false>(UbView(out_buf, kChanTile), UbView(out_f, kBlock),
                                              kRound, fullMask, (uint8_t)1,
                                              UnaryRepeatParams(1, 1, 4, 8));
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                for (int32_t t = start; t < end; ++t) {
                    if constexpr (std::is_same<Dtype, float>::value) {
                        CopyUbufToGmAligned(GmView(outputGm + (uint64_t)t * channels + c0),
                                            UbView(out_f, kBlock), kChanTile * sizeof(float));
                    } else {
                        CopyUbufToGmAligned(GmView(outputGm + (uint64_t)t * channels + c0),
                                            UbView(out_buf, kChanTile), kChanTile * sizeof(Dtype));
                    }
                }
                // All stores read the same unchanged zero tile. Wait once,
                // before a following task can overwrite out_f/out_buf on V.
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                continue;
            }
            uint64_t pageBase = (uint64_t)page * statePageStride;
            LocalTensor<float> yFUb = UbView(y_f, kPrefillWin);
            LocalTensor<float> winFUb = UbView(win_f, kMaxWin);
            LocalTensor<Dtype> inpRawUb = UbView(inp_raw, kPrefillTile);
            LocalTensor<float> preAccUb = UbView(pre_acc, kPrefillTile);
            LocalTensor<float> preCalcUb = UbView(pre_calc, kPrefillTile);
            LocalTensor<Dtype> stStageUb = UbView(st_stage, kMaxWin);
            if constexpr (std::is_same<Dtype, float>::value) {
                DmaIn(GmView(weightGm + c0 * K), UbView(w_f, kMaxWin),
                      kChanTile * K * sizeof(float));
            } else {
                DmaIn(GmView(weightGm + c0 * K), UbView(w_raw, kMaxWin),
                      kChanTile * K * sizeof(Dtype));
                ConvUbToFloat(UbView(w_raw, kMaxWin), kChanTile * K, UbView(w_f, kMaxWin));
                XLITE_V_FENCE();
            }
            GatherWeightCols(UbView(win_f, kMaxWin));
            // Initial history: y_f[0..rows-1] = x[start-(K-1)..start-1].
            if (hasInitialGm.GetValue(b)) {
                if constexpr (std::is_same<Dtype, float>::value) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        DmaIn(GmView(stateGm + pageBase + (readRow + r) * stateRowStride + c0),
                              yFUb[r * kChanTile], kChanTile * sizeof(float));
                    }
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        DmaIn(GmView(stateGm + pageBase + (readRow + r) * stateRowStride + c0),
                              UbView(s_raw, kRawLen)[r * kChanTile], kChanTile * sizeof(Dtype));
                    }
                    ConvUbToFloat(UbView(s_raw, kRawLen), rows * kChanTile, yFUb);
                    XLITE_V_FENCE();
                }
            } else {
                // Level-0 under the ambient full window (count = rows x 64-lane
                // envelope).
                Duplicate<float, false>(yFUb, 0.0f, fullMask, (uint8_t)rows, (uint16_t)1,
                                        (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }

            // Time-axis blocks: each block stages T input rows into the extended window
            // y_f = [history(K-1), input(T)] and computes the T outputs directly; out[t]
            // depends only on the inputs (no shift dependency), so no per-token state
            // shift or full-pipe drain is needed.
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
                        CopyGmToUbufAligned(yFUb[(rows + i) * kChanTile],
                                            GmView(inputGm + (uint64_t)(t0 + i) * channels + c0),
                                            kChanTile * sizeof(float));
                    }
                } else {
                    for (int i = 0; i < T; ++i) {
                        CopyGmToUbufAligned(inpRawUb[i * kChanTile],
                                            GmView(inputGm + (uint64_t)(t0 + i) * channels + c0),
                                            kChanTile * sizeof(Dtype));
                    }
                }
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if constexpr (!std::is_same<Dtype, float>::value) {
                    ConvUbToFloat(inpRawUb, T * kChanTile, yFUb[rows * kChanTile]);
                    XLITE_V_FENCE();
                }

                // Compute and store the T outputs, batched over the time
                // axis: the win_f[j] weight column is broadcast across the
                // T tokens (src1 repeat stride 0). The repeat-dimension
                // broadcast needs the Level-0 positional form (the Level-2
                // count API cannot express it; mask[0]=lo/mask[1]=hi);
                // isSetMask=false reads the ambient full window (Init pin).
                uint64_t maskFull[2] = {(uint64_t)-1, (uint64_t)-1};
                for (uint32_t j = 0; j < K; ++j) {
                    if (j == 0) {
                        Mul<float, false>(preAccUb, yFUb, winFUb, maskFull, (uint8_t)T,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                    } else {
                        Mul<float, false>(preCalcUb, yFUb[j * kChanTile], winFUb[j * kBlock],
                                          maskFull, (uint8_t)T,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(preAccUb, preAccUb, preCalcUb, maskFull, (uint8_t)T,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    }
                    PipeBarrier<PIPE_V>();
                }

                // Prefill computes conv1d then SiLU on the activation dtype, so
                // round-trip pre_acc through Dtype for non-float numerics parity.
                if constexpr (!std::is_same<Dtype, float>::value) {
                    ConvertOutput(inpRawUb, preAccUb, (uint16_t)T);
                    XLITE_V_FENCE();
                    ConvertInput(preAccUb, inpRawUb, (uint16_t)T);
                    XLITE_V_FENCE();
                }

#if __NPU_ARCH__ == 3510
                // Batched SiLU over the T tokens: pre_acc = pre_acc / (1 + e^-pre_acc)
                // over the T*kChanTile lanes, as one Reg-base VF call (ConvSiluVF
                // above). count is the exact lane count (T is in 1..64, so
                // count <= 4096 and repeatTimes <= VECTOR_MAX_REPEAT fits
                // uint16_t); the tail repeat of a short block masks off, a full
                // block keeps the full-lane mask -- the same lane set the membase
                // repeat envelope computed. asc_vf_call is a synchronous
                // in-order V-pipe call, so the V_MTE3 flag below still orders the
                // VF stores before the copy-out.
                {
                    const uint32_t count = (uint32_t)T * kChanTile;
                    const uint16_t repeatTimes = (uint16_t)DIV_ROUND_UP(count, kSiluVFRepeatSize);
                    asc_vf_call<ConvSiluVF<float>>(pre_acc, pre_acc, count, repeatTimes);
                }
                // Drain the VF's vector stores: the non-float round-trip Cast
                // below reads pre_acc on the V pipe before any HardEvent fence
                // (V_MTE3 only orders the copy-out) -- the RAW the membase
                // chain's final PipeBarrier covered.
                PipeBarrier<PIPE_V>();
#else
                // Batched SiLU over the T tokens: pre_acc = pre_acc / (1 + e^-pre_acc)
                // over the T*kChanTile lane envelope. Level-0 under the ambient
                // full window (T repeats x 64 lanes; one repeat per token row).
                Muls<float, false>(preCalcUb, preAccUb, (float)-1.0, maskFull, (uint8_t)T,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Exp<float, false>(preCalcUb, preCalcUb, maskFull, (uint8_t)T,
                                  UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Adds<float, false>(preCalcUb, preCalcUb, (float)1.0, maskFull, (uint8_t)T,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Div<float, false>(preAccUb, preAccUb, preCalcUb, maskFull, (uint8_t)T,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
#endif

                // Store the T outputs.
                if constexpr (std::is_same<Dtype, float>::value) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    for (int i = 0; i < T; ++i) {
                        CopyUbufToGmAligned(GmView(outputGm + (uint64_t)(t0 + i) * channels + c0),
                                            preAccUb[i * kChanTile], kChanTile * sizeof(float));
                    }
                } else {
                    ConvertOutput(inpRawUb, preAccUb, (uint16_t)T);
                    XLITE_V_FENCE();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    for (int i = 0; i < T; ++i) {
                        CopyUbufToGmAligned(GmView(outputGm + (uint64_t)(t0 + i) * channels + c0),
                                            inpRawUb[i * kChanTile], kChanTile * sizeof(Dtype));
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
                        const LocalTensor<float> src = yFUb[(i + 1) * kChanTile];
                        if constexpr (!std::is_same<Dtype, float>::value) {
                            ConvertOutput(stStageUb, src, 1);
                            XLITE_V_FENCE();
                        }
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        uint64_t dstRow = (uint64_t)(t0 - start + i);
                        if constexpr (std::is_same<Dtype, float>::value) {
                            CopyUbufToGmAligned(
                                GmView(stateGm + pageBase + dstRow * stateRowStride + c0), src,
                                kChanTile * sizeof(float));
                        } else {
                            CopyUbufToGmAligned(
                                GmView(stateGm + pageBase + dstRow * stateRowStride + c0),
                                stStageUb, kChanTile * sizeof(Dtype));
                        }
                        FinishStore();
                    }
                }

                // Carry the tail as the next block's history:
                // y_f[0..rows-1] = y_f[T .. T+rows-1]. Level-0 under the ambient
                // full window (count=64 = one full repeat).
                for (uint32_t r = 0; r < rows; ++r) {
                    Adds<float, false>(yFUb[r * kChanTile], yFUb[((uint32_t)T + r) * kChanTile],
                                       0.0f, maskFull, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                }
            }

            if (writeRows > (int32_t)rows) {
                continue;
            }
            // Commit the final history y_f[0..rows-1] back to the page.
            if constexpr (!std::is_same<Dtype, float>::value) {
                // f32->Dtype: dav_c220 implements CAST_NONE only for f32->f16;
                // f32->bf16 must take CAST_RINT. Level-0 ambient full window.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(stStageUb, yFUb, kRound, fullMask, (uint8_t)rows,
                                          UnaryRepeatParams(1, 1, 4, 8));
                XLITE_V_FENCE();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t r = 0; r < rows; ++r) {
                if constexpr (std::is_same<Dtype, float>::value) {
                    CopyUbufToGmAligned(GmView(stateGm + pageBase + r * stateRowStride + c0),
                                        yFUb[r * kChanTile], kChanTile * sizeof(float));
                } else {
                    CopyUbufToGmAligned(GmView(stateGm + pageBase + r * stateRowStride + c0),
                                        stStageUb[r * kChanTile], kChanTile * sizeof(Dtype));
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
    __gm__ Dtype *stateGm;
    __gm__ Dtype *inputGm;
    __gm__ Dtype *weightGm;
    __gm__ Dtype *outputGm;
    // Paged state (vLLM GDN pages), request b at stateIndices[b] * statePageStride.
    // Layout 1: per-page [stateRows, channels] (stateRows = kernelDim-1). Layout 2: vLLM
    // SD merged page [stateRows, 3*channels], q|k|v interleaved per timestep row.
    __gm__ int32_t *stateIndicesGm;
    __gm__ int32_t *cachedLens;
    uint64_t tableRowStride;
    uint32_t tableColumns, stateBlockSize, aligned;

    // UB slots as raw __ubuf__ pointers; use sites pin constant-position views
    // (UbView) so the tensor position stays compile-time. off_win/off_k are
    // scalar-written tables and use raw stores/loads.
    __ubuf__ Dtype *w_raw;
    __ubuf__ Dtype *s_raw;
    __ubuf__ Dtype *s_raw2;
    __ubuf__ float *w_f;
    __ubuf__ float *s_f;
    __ubuf__ float *s_f2;
    __ubuf__ float *win_f;
    __ubuf__ float *acc_f;
    __ubuf__ float *r_f;
    __ubuf__ float *calc_buf;
    __ubuf__ float *out_f;
    __ubuf__ Dtype *out_buf;
    __ubuf__ Dtype *st_stage;
    __ubuf__ uint32_t *off_win;
    __ubuf__ uint32_t *off_k;
    __ubuf__ float *y_f;
    __ubuf__ Dtype *inp_raw;
    __ubuf__ float *pre_acc;
    __ubuf__ float *pre_calc;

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
