/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Single-token GDN using vLLM's native [P, Hv, V, K] state (K contiguous).
 * Uses the row-wise matvec / K reduction approach of FLA-NPU's recurrent GDN.
 * No state transpose, private cache, workspace allocation, or host synchronization.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "../gdn_metadata.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
class RecurrentGatedDeltaRulePaged
{
public:
    // Level-0 mask[] pair semantics: mask[0] = lanes 0..63, mask[1] = lanes
    // 64..127. All masked sites here are fp32 64-lane instructions, so only
    // mask[0] gates lanes.
    static __aicore__ inline void VecMask(uint64_t mask[2], uint32_t len)
    {
        uint64_t tail = ((uint64_t)1 << (len % 64)) - 1;
        if (len == 128) {
            mask[0] = (uint64_t)-1;
            mask[1] = (uint64_t)-1;
        } else if (len >= 64) {
            mask[0] = (uint64_t)-1;
            mask[1] = tail;
        } else {
            mask[0] = tail;
            mask[1] = 0;
        }
    }

    // Adapters: element counts -> the shared helpers' fullRepeat/tailLen split;
    // they write exactly `count` lanes (no envelope spill past count). The full
    // repeats read the ambient window, which Init's pin and MatVec's exit keep full.
    __aicore__ inline void ConvertInput(const LocalTensor<float> &dst,
                                        const LocalTensor<Dtype> &src, uint32_t count)
    {
        ::ConvertInput<Dtype>(dst, src, (uint16_t)(count / VECTOR_MAX_NUM_OF_FP32),
                              (uint16_t)(count % VECTOR_MAX_NUM_OF_FP32));
    }

    __aicore__ inline void ConvertOutput(const LocalTensor<Dtype> &dst,
                                         const LocalTensor<float> &src, uint32_t count)
    {
        ::ConvertOutput<Dtype>(dst, src, (uint16_t)(count / VECTOR_MAX_NUM_OF_FP32),
                               (uint16_t)(count % VECTOR_MAX_NUM_OF_FP32));
    }

    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR g,
                                GM_ADDR state, GM_ADDR out, GM_ADDR indices, uint32_t batch,
                                uint32_t kHeads, uint32_t vHeads, uint32_t kDim, uint32_t vDim,
                                uint64_t pageStride, uint32_t numPages, uint32_t stateFp32,
                                float scale, GM_ADDR cachedLens, uint64_t tableRowStride,
                                uint32_t tableColumns, uint32_t stateBlockSize, uint32_t aligned,
                                uint32_t gateFp32 = 0)
    {
        SetAtomicNone();
        // Pin norm mode + full mask at entry: a previous kernel's mask residue
        // never self-restores.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        qGm = (__gm__ Dtype *)query;
        kGm = (__gm__ Dtype *)key;
        vGm = (__gm__ Dtype *)value;
        betaGm = (__gm__ Dtype *)beta;
        gGm = (__gm__ Dtype *)g;
        // gateFp32 keeps g in raw fp32: same-address float view (the cast is
        // trivial when Dtype is float).
        gGmF32 = (__gm__ float *)g;
        // State pages are read/written as fp32 (stateFp32) or activation
        // dtype: two same-address pointers, element offsets are per-view.
        stateFloatGm = (__gm__ float *)state;
        stateDtypeGm = (__gm__ Dtype *)state;
        outGm = (__gm__ Dtype *)out;
        // The page table is read through GmView bindings (GdnStatePage takes
        // one); cachedLens stays a raw __gm__ pointer.
        indicesGm = (__gm__ int32_t *)indices;
        this->batch = batch;
        this->kHeads = kHeads;
        this->vHeads = vHeads;
        this->kDim = kDim;
        this->vDim = vDim;
        this->pageStride = pageStride;
        this->numPages = numPages;
        this->stateFp32 = stateFp32;
        this->scale = scale;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->tableRowStride = tableRowStride;
        this->tableColumns = tableColumns;
        this->stateBlockSize = stateBlockSize;
        this->aligned = aligned;
        this->gateFp32 = gateFp32;

        // 64 V rows keep even K=128 well below the A2 192 KiB UB limit. UB slots
        // are raw __ubuf__ pointers at cumulative byte offsets; use sites pin
        // constant-position UbViews so the tensor position stays compile-time.
        uint64_t off = 0;
        ioTmp = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += 512;
        stateTmp = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += std::is_same<Dtype, float>::value ? 0 : 64 * 128 * sizeof(Dtype);
        stateTmp2 = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += std::is_same<Dtype, float>::value ? 0 : 64 * 128 * sizeof(Dtype);
        qF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        kF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        vF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        stateF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 64 * 128 * 4;
        stateF2 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 64 * 128 * 4;
        product = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 64 * 128 * 4;
        delta = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        deltaU32 = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += 256;
        outF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        reduceTail = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 256;
        deltaBlocks = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        deltaBlocksU32 = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += 64 * 32;
        qF2 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        kF2 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        vF2 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        qStage = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += std::is_same<Dtype, float>::value ? 0 : 128 * sizeof(Dtype);
        kStage = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += std::is_same<Dtype, float>::value ? 0 : 128 * sizeof(Dtype);
        vStage = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += std::is_same<Dtype, float>::value ? 0 : 64 * sizeof(Dtype);
        decayRow = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += GATE_CAP * 4;
        betaRow = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += GATE_CAP * 4;
        assert(off <= UB_SIZE);
    }

    __aicore__ inline void LoadVector(const LocalTensor<float> &dst, const GlobalTensor<Dtype> &src,
                                      uint32_t count)
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(dst, src, count * sizeof(Dtype));
        } else {
            CopyGmToUbufAligned(UbView(ioTmp, IO_ELEMS), src, count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            ConvertInput(dst, UbView(ioTmp, IO_ELEMS), count);
            PipeBarrier<PIPE_V>();
            // The next load reuses ioTmp; a V barrier alone does not prevent
            // its MTE2 write from overtaking this conversion's UB read.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }

    __aicore__ inline void StoreVector(const GlobalTensor<Dtype> &dst,
                                       const LocalTensor<float> &src, uint32_t count)
    {
        if constexpr (!std::is_same<Dtype, float>::value) {
            ConvertOutput(UbView(ioTmp, IO_ELEMS), src, count);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(dst, src, count * sizeof(Dtype));
        } else {
            CopyUbufToGmAligned(dst, UbView(ioTmp, IO_ELEMS), count * sizeof(Dtype));
        }
        FinishStore();
    }

    __aicore__ inline void FinishStore()
    {
        // Reuse of UB staging and subsequent GM reads must wait for DMA writes.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void LoadDecayBetaStage(uint64_t index)
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(decayRow, GATE_CAP), GmView(gGm + index), sizeof(float));
            CopyGmToUbufAligned(UbView(betaRow, GATE_CAP), GmView(betaGm + index), sizeof(float));
        } else if (gateFp32) {
            CopyGmToUbufAligned(UbView(decayRow, GATE_CAP), GmView(gGmF32 + index), sizeof(float));
            CopyGmToUbufAligned(UbView(ioTmp, IO_ELEMS), GmView(betaGm + index), sizeof(Dtype));
        } else {
            CopyGmToUbufAligned(UbView(ioTmp, IO_ELEMS), GmView(gGm + index), sizeof(Dtype));
            CopyGmToUbufAligned(UbView(ioTmp, IO_ELEMS)[64], GmView(betaGm + index), sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            if (gateFp32) {
                ConvertInput(UbView(betaRow, GATE_CAP), UbView(ioTmp, IO_ELEMS), 1);
            } else {
                ConvertInput(UbView(decayRow, GATE_CAP), UbView(ioTmp, IO_ELEMS), 1);
                ConvertInput(UbView(betaRow, GATE_CAP), UbView(ioTmp, IO_ELEMS)[64], 1);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    // exp(g) and finish decay, beta load
    __aicore__ inline void LoadDecayBetaFinish(float &decay, float &beta)
    {
        LocalTensor<float> decayUb = UbView(decayRow, GATE_CAP);
        LocalTensor<float> betaUb = UbView(betaRow, GATE_CAP);
        // count=64 single repeat; Level-0 under the ambient full window
        // instead of the count form's per-call mask dance.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Exp<float, false>(decayUb, decayUb, fullMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the Exp result.
        decay = decayRow[0];
        beta = betaRow[0];
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    // Batch-load exp(g) and beta for a run of `n` tokens of one head into UB.
    __aicore__ inline void LoadGates(int32_t start, uint32_t n, uint32_t h)
    {
        uint32_t count = n * vHeads;
        uint64_t rowBase = (uint64_t)start * vHeads;

        // decay = exp(g)
        if (gateFp32) {
            CopyGmToUbufAligned(UbView(decayRow, GATE_CAP), GmView(gGmF32 + rowBase), count * 4);
        } else {
            CopyGmToUbufAligned(UbView(stateTmp, STATE_ELEMS), GmView(gGm + rowBase),
                                count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!gateFp32) {
            ConvertInput(UbView(decayRow, GATE_CAP), UbView(stateTmp, STATE_ELEMS), count);
            PipeBarrier<PIPE_V>();
            // The beta gather reuses stateTmp below; protect this conversion's UB read.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        // Full-mask repeat envelope (DIV_ROUND_UP(count, 64) x 64 lanes) under
        // the ambient full window; avoids the count form's per-call mask dance.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Exp<float, false>(UbView(decayRow, GATE_CAP), UbView(decayRow, GATE_CAP), fullMask,
                          (uint8_t)DIV_ROUND_UP(count, 64), UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // beta
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(betaRow, GATE_CAP), GmView(betaGm + rowBase), count * 4);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } else {
            CopyGmToUbufAligned(UbView(stateTmp, STATE_ELEMS), GmView(betaGm + rowBase),
                                count * sizeof(Dtype));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ConvertInput(UbView(betaRow, GATE_CAP), UbView(stateTmp, STATE_ELEMS), count);
            PipeBarrier<PIPE_V>();
            // The next chunk's gather reuses stateTmp; protect this conversion's UB read.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    // Issue the q/k/v DMA for token `t` into ping-pong slot `buf`
    __aicore__ inline void PrefetchIssue(uint32_t buf, int32_t t, uint32_t kh, uint32_t h,
                                         uint32_t row)
    {
        uint64_t qo = ((uint64_t)t * kHeads + kh) * kDim;
        uint64_t vo = ((uint64_t)t * vHeads + h) * vDim + row;
        if constexpr (std::is_same<Dtype, float>::value) {
            __ubuf__ float *qDst = buf == 0 ? qF : qF2;
            __ubuf__ float *kDst = buf == 0 ? kF : kF2;
            __ubuf__ float *vDst = buf == 0 ? vF : vF2;
            CopyGmToUbufAligned(UbView(qDst, VEC_ELEMS), GmView(qGm + qo), kDim * 4);
            CopyGmToUbufAligned(UbView(kDst, VEC_ELEMS), GmView(kGm + qo), kDim * 4);
            CopyGmToUbufAligned(UbView(vDst, VEC_ELEMS), GmView(vGm + vo), 64 * 4);
        } else {
            CopyGmToUbufAligned(UbView(qStage, VEC_ELEMS), GmView(qGm + qo), kDim * sizeof(Dtype));
            CopyGmToUbufAligned(UbView(kStage, VEC_ELEMS), GmView(kGm + qo), kDim * sizeof(Dtype));
            CopyGmToUbufAligned(UbView(vStage, ROW_ELEMS), GmView(vGm + vo), 64 * sizeof(Dtype));
        }
    }

    // Wait for the prefetch DMA and (for fp16/bf16) convert the staging into slot `buf`
    __aicore__ inline void PrefetchFinish(uint32_t buf)
    {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            ConvertInput(UbView(buf == 0 ? qF : qF2, VEC_ELEMS), UbView(qStage, VEC_ELEMS), kDim);
            ConvertInput(UbView(buf == 0 ? kF : kF2, VEC_ELEMS), UbView(kStage, VEC_ELEMS), kDim);
            ConvertInput(UbView(buf == 0 ? vF : vF2, VEC_ELEMS), UbView(vStage, ROW_ELEMS), 64);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }

    __aicore__ inline void LoadState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(stateF, STATE_ELEMS), GmView(stateFloatGm + offset),
                                count * 4);
        } else {
            CopyGmToUbufAligned(UbView(stateTmp, STATE_ELEMS), GmView(stateDtypeGm + offset),
                                count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertInput(UbView(stateF, STATE_ELEMS), UbView(stateTmp, STATE_ELEMS), count);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertOutput(UbView(stateTmp, STATE_ELEMS), UbView(stateF, STATE_ELEMS), count);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(GmView(stateFloatGm + offset), UbView(stateF, STATE_ELEMS),
                                count * 4);
        } else {
            CopyUbufToGmAligned(GmView(stateDtypeGm + offset), UbView(stateTmp, STATE_ELEMS),
                                count * sizeof(Dtype));
        }
        FinishStore();
    }

    __aicore__ inline void LoadStateIssue(uint64_t offset, uint32_t buf)
    {
        uint32_t count = 64 * kDim;
        uint32_t id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        __ubuf__ float *sf = buf == 0 ? stateF : stateF2;
        __ubuf__ Dtype *st = buf == 0 ? stateTmp : stateTmp2;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(sf, STATE_ELEMS), GmView(stateFloatGm + offset), count * 4);
        } else {
            CopyGmToUbufAligned(UbView(st, STATE_ELEMS), GmView(stateDtypeGm + offset),
                                count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(id);
    }

    // Wait for the staged state DMA and (fp16/bf16) convert into slot `buf`
    __aicore__ inline void LoadStateFinish(uint32_t buf)
    {
        uint32_t count = 64 * kDim;
        uint32_t id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        __ubuf__ float *sf = buf == 0 ? stateF : stateF2;
        __ubuf__ Dtype *st = buf == 0 ? stateTmp : stateTmp2;
        WaitFlag<HardEvent::MTE2_V>(id);
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertInput(UbView(sf, STATE_ELEMS), UbView(st, STATE_ELEMS), count);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    // Convert + DMA the computed state out of `buf`, then signal it free
    __aicore__ inline void StoreStateIssue(uint64_t offset, uint32_t buf)
    {
        uint32_t count = 64 * kDim;
        uint32_t id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        __ubuf__ float *sf = buf == 0 ? stateF : stateF2;
        __ubuf__ Dtype *st = buf == 0 ? stateTmp : stateTmp2;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertOutput(UbView(st, STATE_ELEMS), UbView(sf, STATE_ELEMS), count);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(GmView(stateFloatGm + offset), UbView(sf, STATE_ELEMS), count * 4);
        } else {
            CopyUbufToGmAligned(GmView(stateDtypeGm + offset), UbView(st, STATE_ELEMS),
                                count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }

    __aicore__ inline void MatVec(const LocalTensor<float> &state, const LocalTensor<float> &vec,
                                  const LocalTensor<float> &dst)
    {
#if __NPU_ARCH__ == 3510
        // Register-resident broadcast-multiply + row reduction; see
        // MatVecRowReduceVF. The kDim dispatch selects the template form whose
        // fold/reduce structure mirrors the Level-0 branch below. The VF
        // carries its own count-parameterized MaskReg, so no ambient entry pin
        // is needed; the exit restore below still returns the full window the
        // post-MatVec Level-0 readers and the cast adapters require.
        __ubuf__ float *stateAddr = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
        __ubuf__ float *vecAddr = reinterpret_cast<__ubuf__ float *>(vec.GetPhyAddr());
        __ubuf__ float *dstAddr = reinterpret_cast<__ubuf__ float *>(dst.GetPhyAddr());
        if (kDim == 128) {
            asc_vf_call<MatVecRowReduceVF<float, true, false>>(stateAddr, vecAddr, dstAddr, 64, 64,
                                                               kDim, 64);
        } else if (kDim > 64) {
            asc_vf_call<MatVecRowReduceVF<float, false, true>>(stateAddr, vecAddr, dstAddr, 64,
                                                               kDim - 64, kDim, 64);
        } else {
            asc_vf_call<MatVecRowReduceVF<float, false, false>>(stateAddr, vecAddr, dstAddr, kDim,
                                                                0, kDim, 64);
        }
        // End-of-call contract: leave the full window (the VF leaves the last
        // row count), and drain the VF scalar stores before the next V-pipe
        // reader of dst.
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        PipeBarrier<PIPE_V>();
#else
        uint32_t rowStride = kDim / 8;
        LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
        LocalTensor<float> reduceTailUb = UbView(reduceTail, ROW_ELEMS);
        // One {full, 0} pin covers the col loop and (kDim == 128) the fold below;
        // the calls read it instead of re-emitting set_vector_mask. Entry paths
        // pin before the first read; the exit restore returns the full window for
        // the cast adapters and the post-MatVec Level-0 readers.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        uint64_t maskArr[2] = {(uint64_t)-1, 0};
        uint32_t fullEnd = kDim & ~(64u - 1);
        if (fullEnd > 0) {
            set_vector_mask(maskArr[1], maskArr[0]);
            for (uint32_t col = 0; col < fullEnd; col += 64) {
                // Repeat-form vec broadcast (src1RepStride=0): the Level-0
                // positional form is non-foldable into the Level-2 count API.
                Mul<float, false>(productUb[col], state[col], vec[col], maskArr, (uint8_t)64,
                                  BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
                PipeBarrier<PIPE_V>();
            }
        }
        if (fullEnd < kDim) {
            uint64_t tailArr[2];
            VecMask(tailArr, kDim - fullEnd);
            set_vector_mask(tailArr[1], tailArr[0]);
            Mul<float, false>(productUb[fullEnd], state[fullEnd], vec[fullEnd], tailArr,
                              (uint8_t)64, BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
            PipeBarrier<PIPE_V>();
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        }
        if (kDim == 128) {
            // Fold into the upper half to avoid multi-repeat src0/dst overlap.
            // mask[] gates the 64 low lanes.
            Add<float, false>(productUb[64], productUb, productUb[64], maskArr, (uint8_t)64,
                              BinaryRepeatParams(1, 1, 1, 16, 16, 16));
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float, false>(dst, productUb[64], maskArr, 64, 1, 1, 16);
        } else {
            uint64_t headArr[2];
            VecMask(headArr, MIN(64u, kDim));
            set_vector_mask(headArr[1], headArr[0]);
            WholeReduceSum<float, false>(dst, productUb, headArr, 64, 1, 1, rowStride);
            if (kDim > 64) {
                PipeBarrier<PIPE_V>();
                uint64_t tailArr[2];
                VecMask(tailArr, kDim - 64);
                set_vector_mask(tailArr[1], tailArr[0]);
                WholeReduceSum<float, false>(reduceTailUb, productUb[64], tailArr, 64, 1, 1,
                                             rowStride);
                // Partial-tail window: restore full for the count=64 fold Add.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                PipeBarrier<PIPE_V>();
                Add<float, false>(dst, dst, reduceTailUb, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                // kDim < 64: the head window above is partial; restored by the
                // common exit below.
            }
        }
        // End-of-call contract: leave the full window. The 64-multiple paths
        // would otherwise keep the {full, 0} pin, which clips mixed-dtype
        // casts whose dst spans 128 mask lanes.
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ inline void ProcessHead(uint32_t b, uint32_t h)
    {
        int32_t page = GdnStatePage(GmView(indicesGm), cachedLens, b, tableRowStride, tableColumns,
                                    stateBlockSize, aligned != 0);
        uint64_t vo = ((uint64_t)b * vHeads + h) * vDim;
        // Doc mask for the Level-0 full-window calls below (they read the
        // ambient register; every in-file reader is a 64-lane fp32 repeat).
        uint64_t fullMaskHead[2] = {(uint64_t)-1, (uint64_t)-1};
        if (page <= 0 || (uint32_t)page >= numPages) {
            // Page zero is vLLM's null block; never dereference or update it.
            assert(page <= 0 || (uint32_t)page < numPages);
            // vDim is a multiple of 64 (host-checked), so the envelope equals
            // vDim; Level-0 under the ambient full window.
            Duplicate<float, false>(UbView(outF, VEC_ELEMS), 0.0f, fullMaskHead,
                                    (uint8_t)(vDim / 64), (uint16_t)1, (uint8_t)8);
            PipeBarrier<PIPE_V>();
            StoreVector(GmView(outGm + vo), UbView(outF, VEC_ELEMS), vDim);
            return;
        }
        uint32_t kh = h / (vHeads / kHeads);
        uint64_t qo = ((uint64_t)b * kHeads + kh) * kDim;
        uint64_t headOffset = (uint64_t)page * pageStride + (uint64_t)h * vDim * kDim;
        uint32_t tiles = vDim / 64;
        LocalTensor<float> qUb = UbView(qF, VEC_ELEMS);
        LocalTensor<float> kUb = UbView(kF, VEC_ELEMS);
        LocalTensor<float> vUb = UbView(vF, VEC_ELEMS);
        LocalTensor<float> deltaUb = UbView(delta, ROW_ELEMS);
        LocalTensor<float> outUb = UbView(outF, VEC_ELEMS);
        LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
        LocalTensor<float> deltaBlocksUb = UbView(deltaBlocks, DBLOCKS_ELEMS);
        LocalTensor<uint32_t> deltaU32Ub = UbView(deltaU32, ROW_ELEMS);
        LocalTensor<uint32_t> deltaBlocksU32Ub = UbView(deltaBlocksU32, DBLOCKS_ELEMS);
        LoadVector(qUb, GmView(qGm + qo), kDim);
        LoadVector(kUb, GmView(kGm + qo), kDim);
        LoadVector(vUb, GmView(vGm + vo), vDim);
        // Full-mask repeat envelope: DIV_ROUND_UP(kDim, 64) x 64 lanes; Level-0
        // under the ambient full window.
        Muls<float, false>(qUb, qUb, scale, fullMaskHead, (uint8_t)DIV_ROUND_UP(kDim, 64),
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        LoadDecayBetaStage((uint64_t)b * vHeads + h);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        LoadStateIssue(headOffset, 0);
        float decay, beta;
        LoadDecayBetaFinish(decay, beta);
        for (uint32_t t = 0; t < tiles; ++t) {
            uint32_t cur = t & 1;
            uint32_t row = t * 64;
            __ubuf__ float *sf = cur == 0 ? stateF : stateF2;
            LocalTensor<float> sfUb = UbView(sf, STATE_ELEMS);
            if (t + 1 < tiles) {
                LoadStateIssue(headOffset + (uint64_t)(row + 64) * kDim, cur ^ 1);
            }
            LoadStateFinish(cur);
            // Whole-tile scale over the 64*kDim lane envelope; Level-0 under
            // the ambient full window.
            Muls<float, false>(sfUb, sfUb, decay, fullMaskHead, (uint8_t)kDim,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            MatVec(sfUb, kUb, deltaUb);
            // count=64 single-repeat ops; Level-0 under the full window
            // MatVec restores on exit.
            Sub<float, false>(deltaUb, vUb[row], deltaUb, fullMaskHead, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Muls<float, false>(deltaUb, deltaUb, beta, fullMaskHead, (uint8_t)1,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
#if __NPU_ARCH__ == 3510
            // The VF carries its own count-parameterized MaskReg, so no ambient
            // pin is needed (MatVec re-pins its window at entry). The trailing
            // PipeBarrier drains the VF stores before MatVec's V-pipe read of
            // the state tile; the StoreStateIssue MTE3 read is fenced by the
            // existing V_MTE3 events.
            uint32_t fullEnd = kDim & ~(64u - 1);
            if (fullEnd > 0) {
                for (uint32_t col = 0; col < fullEnd; col += 64) {
                    asc_vf_call<OuterProductAccVF<float>>(sf + col, delta, kF + col, 64, kDim, 64);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (fullEnd < kDim) {
                asc_vf_call<OuterProductAccVF<float>>(sf + fullEnd, delta, kF + fullEnd,
                                                      kDim - fullEnd, kDim, 64);
                PipeBarrier<PIPE_V>();
            }
#else
            // Each delta scalar becomes one 32B block, reused across K blocks;
            // delta/deltaBlocks carry same-address uint32 views of the fp32
            // buffers.
            Brcb(deltaBlocksU32Ub, deltaU32Ub, (uint8_t)8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            uint32_t rowStride = kDim / 8;
            // One {full, 0} pin covers the full 64-col chunks; an odd-kDim tail
            // chunk pins its own window and restores the full window after.
            uint64_t maskArr[2] = {(uint64_t)-1, 0};
            uint32_t fullEnd = kDim & ~(64u - 1);
            if (fullEnd > 0) {
                set_vector_mask(maskArr[1], maskArr[0]);
                for (uint32_t col = 0; col < fullEnd; col += 64) {
                    // Separate multiply/add avoids the A2 vmadd broadcast hazard.
                    // deltaBlocks block broadcast: src0BlkStride=0, src0RepStride=1.
                    Mul<float, false>(productUb[col], deltaBlocksUb, kUb[col], maskArr, (uint8_t)64,
                                      BinaryRepeatParams(1, 0, 1, rowStride, 1, 0));
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(sfUb[col], sfUb[col], productUb[col], maskArr, (uint8_t)64,
                                      BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride));
                    PipeBarrier<PIPE_V>();
                }
            }
            if (fullEnd < kDim) {
                uint64_t tailArr[2];
                VecMask(tailArr, kDim - fullEnd);
                set_vector_mask(tailArr[1], tailArr[0]);
                Mul<float, false>(productUb[fullEnd], deltaBlocksUb, kUb[fullEnd], tailArr,
                                  (uint8_t)64, BinaryRepeatParams(1, 0, 1, rowStride, 1, 0));
                PipeBarrier<PIPE_V>();
                Add<float, false>(sfUb[fullEnd], sfUb[fullEnd], productUb[fullEnd], tailArr,
                                  (uint8_t)64,
                                  BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride));
                PipeBarrier<PIPE_V>();
            }
#endif
            MatVec(sfUb, qUb, outUb[row]);
            StoreStateIssue(headOffset + (uint64_t)row * kDim, cur);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        StoreVector(GmView(outGm + vo), outUb, vDim);
    }

    // One task owns a sequence/head/V tile; FP32 scratch stays in UB. Token t of
    // span [start, end) snapshots to column 1+(t-start) while within [1, C-4]
    // (0 = skip; C-3 = conv page). The span-final token falls back to col 0 when
    // its target is null/out-of-range, so non-spec rows persist their final state.
    __aicore__ inline void ProcessPrefill(GM_ADDR starts, GM_ADDR initial, uint32_t tokens)
    {
        GlobalTensor<int32_t> boundsGm;
        GlobalTensor<int32_t> hasInitialGm;
        boundsGm.SetGlobalBuffer((__gm__ int32_t *)starts);
        hasInitialGm.SetGlobalBuffer((__gm__ int32_t *)initial);
        uint32_t tiles = vDim / 64;
        for (uint32_t task = block_idx; task < batch * vHeads * tiles; task += block_num) {
            uint32_t row = (task % tiles) * 64;
            uint32_t h = (task / tiles) % vHeads;
            uint32_t b = task / (tiles * vHeads);
            int32_t start = boundsGm.GetValue(b), end = boundsGm.GetValue(b + 1);
            assert(start >= 0 && end >= start && (uint32_t)end <= tokens);
            if (start < 0 || end < start || (uint32_t)end > tokens || start == end) {
                continue;
            }
            int32_t page = indicesGm[(uint64_t)b * tableRowStride];
            if (page <= 0 || (uint32_t)page >= numPages) {
                assert(page <= 0 || (uint32_t)page < numPages);
                // count=64 single repeat; Level-0 under the ambient full window.
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Duplicate<float, false>(UbView(outF, VEC_ELEMS), 0.0f, fullMask, (uint8_t)1,
                                        (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
                for (int32_t t = start; t < end; ++t) {
                    StoreVector(GmView(outGm + ((uint64_t)t * vHeads + h) * vDim + row),
                                UbView(outF, VEC_ELEMS), 64);
                }
                continue;
            }
            uint64_t offset = (uint64_t)page * pageStride + ((uint64_t)h * vDim + row) * kDim;
            if (hasInitialGm.GetValue(b)) {
                LoadState(offset);
                if (!stateFp32) {
                    // stateTmp is reused by LoadGates right after
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
            } else {
                // Whole-tile zero over the 64*kDim lane envelope; Level-0 under
                // the ambient full window.
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Duplicate<float, false>(UbView(stateF, STATE_ELEMS), 0.0f, fullMask, (uint8_t)kDim,
                                        (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }
            uint32_t kh = h / (vHeads / kHeads);
            uint32_t gateChunk = MIN(256u, GATE_CAP / vHeads);
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            LocalTensor<float> stateUb = UbView(stateF, STATE_ELEMS);
            LocalTensor<float> deltaUb = UbView(delta, ROW_ELEMS);
            LocalTensor<float> outUb = UbView(outF, VEC_ELEMS);
            LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
            LocalTensor<float> deltaBlocksUb = UbView(deltaBlocks, DBLOCKS_ELEMS);
            LocalTensor<uint32_t> deltaU32Ub = UbView(deltaU32, ROW_ELEMS);
            LocalTensor<uint32_t> deltaBlocksU32Ub = UbView(deltaBlocksU32, DBLOCKS_ELEMS);
            for (int32_t cs = start; cs < end; cs += gateChunk) {
                uint32_t n = MIN((uint32_t)(end - cs), gateChunk);
                LoadGates(cs, n, h);
                uint32_t cur = 0;
                PrefetchIssue(0, cs, kh, h, row);
                PrefetchFinish(0);
                for (uint32_t i = 0; i < n; ++i) {
                    int32_t t = cs + i;
                    if (i + 1 < n) {
                        PrefetchIssue(1 - cur, t + 1, kh, h, row);
                    }
                    __ubuf__ float *q = cur == 0 ? qF : qF2;
                    __ubuf__ float *k = cur == 0 ? kF : kF2;
                    __ubuf__ float *v = cur == 0 ? vF : vF2;
                    LocalTensor<float> qUb = UbView(q, VEC_ELEMS);
                    LocalTensor<float> kUb = UbView(k, VEC_ELEMS);
                    LocalTensor<float> vUb = UbView(v, VEC_ELEMS);
                    uint64_t vo = ((uint64_t)t * vHeads + h) * vDim + row;
                    // Full-mask repeat envelope: DIV_ROUND_UP(kDim, 64) x 64
                    // lanes; Level-0 under the ambient full window.
                    Muls<float, false>(qUb, qUb, scale, fullMask, (uint8_t)DIV_ROUND_UP(kDim, 64),
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit
                    // per-read pipe handling; LoadGates' chunk-level V_S fence
                    // orders the Exp results these read.
                    float decay = decayRow[i * vHeads + h];
                    float beta = betaRow[i * vHeads + h];
                    // Whole-tile scale over the 64*kDim lane envelope; Level-0
                    // under the ambient full window.
                    Muls<float, false>(stateUb, stateUb, decay, fullMask, (uint8_t)kDim,
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    MatVec(stateUb, kUb, deltaUb);
                    // count=64 single-repeat ops; Level-0 under the low-word-full
                    // window MatVec left (identical gating for a 64-lane repeat).
                    Sub<float, false>(deltaUb, vUb, deltaUb, fullMask, (uint8_t)1,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Muls<float, false>(deltaUb, deltaUb, beta, fullMask, (uint8_t)1,
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
#if __NPU_ARCH__ == 3510
                    // Same VF swap as decode; the trailing PipeBarrier drains
                    // the VF stores before the next MatVec state read (the
                    // snapshot StoreState MTE3 read is fenced by the existing
                    // V_MTE3 events).
                    uint32_t fullEnd = kDim & ~(64u - 1);
                    if (fullEnd > 0) {
                        for (uint32_t col = 0; col < fullEnd; col += 64) {
                            asc_vf_call<OuterProductAccVF<float>>(stateF + col, delta, k + col, 64,
                                                                  kDim, 64);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (fullEnd < kDim) {
                        asc_vf_call<OuterProductAccVF<float>>(stateF + fullEnd, delta, k + fullEnd,
                                                              kDim - fullEnd, kDim, 64);
                        PipeBarrier<PIPE_V>();
                    }
#else
                    uint32_t rowStride = kDim / 8;
                    Brcb(deltaBlocksU32Ub, deltaU32Ub, (uint8_t)8, BrcbRepeatParams(1, 8));
                    PipeBarrier<PIPE_V>();
                    // One {full, 0} pin covers the full 64-col chunks; an
                    // odd-kDim tail chunk pins its own window and restores full.
                    uint64_t maskArr[2] = {(uint64_t)-1, 0};
                    uint32_t fullEnd = kDim & ~(64u - 1);
                    if (fullEnd > 0) {
                        set_vector_mask(maskArr[1], maskArr[0]);
                        for (uint32_t col = 0; col < fullEnd; col += 64) {
                            Mul<float, false>(productUb[col], deltaBlocksUb, kUb[col], maskArr,
                                              (uint8_t)64,
                                              BinaryRepeatParams(1, 0, 1, rowStride, 1, 0));
                            PipeBarrier<PIPE_V>();
                            Add<float, false>(
                                stateUb[col], stateUb[col], productUb[col], maskArr, (uint8_t)64,
                                BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if (fullEnd < kDim) {
                        uint64_t tailArr[2];
                        VecMask(tailArr, kDim - fullEnd);
                        set_vector_mask(tailArr[1], tailArr[0]);
                        Mul<float, false>(productUb[fullEnd], deltaBlocksUb, kUb[fullEnd], tailArr,
                                          (uint8_t)64,
                                          BinaryRepeatParams(1, 0, 1, rowStride, 1, 0));
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(
                            stateUb[fullEnd], stateUb[fullEnd], productUb[fullEnd], tailArr,
                            (uint8_t)64,
                            BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride));
                        PipeBarrier<PIPE_V>();
                    }
#endif
                    MatVec(stateUb, qUb, outUb);
                    StoreVector(GmView(outGm + vo), outUb, 64);
                    // MTP widened table: snapshot to col 1+(t-start) within [1, C-4];
                    // span-final fallback to col 0 (contract: ProcessPrefill header).
                    uint64_t rowBase = (uint64_t)b * tableRowStride;
                    uint32_t col = (uint32_t)(t - start) + 1;
                    int32_t writePage = 0;
                    if (tableColumns > 3 && col < tableColumns - 3) {
                        writePage = indicesGm[rowBase + col];
                    }
                    if (writePage == 0 && t == end - 1) {
                        writePage = indicesGm[rowBase];
                    }
                    if (writePage > 0 && (uint32_t)writePage < numPages) {
                        StoreState((uint64_t)writePage * pageStride +
                                   ((uint64_t)h * vDim + row) * kDim);
                    } else {
                        assert(writePage <= 0 || (uint32_t)writePage < numPages);
                    }
                    if (i + 1 < n) {
                        PrefetchFinish(1 - cur);
                    }
                    cur = 1 - cur;
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        for (uint32_t idx = block_idx; idx < batch * vHeads; idx += block_num) {
            ProcessHead(idx / vHeads, idx % vHeads);
        }
    }

private:
    static constexpr uint32_t GATE_CAP = XLITE_GDN_GATE_CAP;  // fp32 gate-row elements per chunk
    // Fixed UB slot element counts for the UbView bindings (compile-time, the
    // slots never depend on runtime shape).
    static constexpr uint32_t IO_ELEMS = 512 / sizeof(Dtype);  // ioTmp staging (512 B)
    static constexpr uint32_t VEC_ELEMS = 128;                 // qF/kF/vF family vector rows
    static constexpr uint32_t ROW_ELEMS = 64;           // 64-lane rows (delta/reduceTail/vStage)
    static constexpr uint32_t STATE_ELEMS = 64 * 128;   // state tile: 64 V rows x max K 128
    static constexpr uint32_t DBLOCKS_ELEMS = 64 * 32;  // deltaBlocks Brcb spread
    __gm__ Dtype *qGm, *kGm, *vGm, *betaGm, *gGm, *outGm;
    __gm__ float *gGmF32;        // same-address fp32 view of g for gateFp32
    __gm__ float *stateFloatGm;  // state pages as fp32 (stateFp32 / float)
    __gm__ Dtype *stateDtypeGm;  // state pages as activation dtype
    // indicesGm is the raw page-table pointer (GdnStatePage / scalar reads take
    // GmView bindings); cachedLens stays a raw __gm__ pointer (GdnStatePage
    // consumes it).
    __gm__ int32_t *indicesGm, *cachedLens;
    uint64_t tableRowStride;
    uint32_t tableColumns, stateBlockSize, aligned;
    // UB slots as raw __ubuf__ pointers; use sites pin constant-position views
    // (UbView) so the tensor position stays compile-time.
    __ubuf__ Dtype *ioTmp, *stateTmp, *stateTmp2, *qStage, *kStage, *vStage;
    __ubuf__ float *qF, *kF, *vF, *qF2, *kF2, *vF2, *stateF, *stateF2, *product, *delta, *outF;
    __ubuf__ float *reduceTail, *deltaBlocks, *decayRow, *betaRow;
    // Same-address u32 pointers of delta/deltaBlocks for the Brcb lane
    // broadcast.
    __ubuf__ uint32_t *deltaU32, *deltaBlocksU32;
    uint32_t batch, kHeads, vHeads, kDim, vDim, numPages, stateFp32, gateFp32;
    uint64_t pageStride;
    float scale;
};
#define RECURRENT_GATED_DELTA_RULE_PAGED_BODY(dtype)                                            \
    RecurrentGatedDeltaRulePaged<dtype> op;                                                     \
    op.Init(query, key, value, beta, g, state, out, indices, batch, kHeads, vHeads, kDim, vDim, \
            pageStride, numPages, stateFp32, scale, cachedLens, tableRowStride, tableColumns,   \
            stateBlockSize, aligned, gateFp32);                                                 \
    op.Process();
#else
#define RECURRENT_GATED_DELTA_RULE_PAGED_BODY(dtype)
#endif
#define RECURRENT_GATED_DELTA_RULE_PAGED_FUNC_DEFINE(dtype)                                       \
    extern "C" __global__ __aicore__ void recurrent_gated_delta_rule_paged_##dtype(               \
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR g, GM_ADDR state,        \
        GM_ADDR out, GM_ADDR indices, uint32_t batch, uint32_t kHeads, uint32_t vHeads,           \
        uint32_t kDim, uint32_t vDim, uint64_t pageStride, uint32_t numPages, uint32_t stateFp32, \
        float scale, GM_ADDR cachedLens, uint64_t tableRowStride, uint32_t tableColumns,          \
        uint32_t stateBlockSize, uint32_t aligned, uint32_t gateFp32)                             \
    {                                                                                             \
        RECURRENT_GATED_DELTA_RULE_PAGED_BODY(dtype)                                              \
    }

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#define RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_BODY(dtype)                                     \
    RecurrentGatedDeltaRulePaged<dtype> op;                                                      \
    op.Init(query, key, value, beta, g, state, out, indices, batch, kHeads, vHeads, kDim, vDim,  \
            pageStride, numPages, stateFp32, scale, nullptr, tableRowStride, tableColumns, 0, 0, \
            gateFp32);                                                                           \
    op.ProcessPrefill(starts, initial, tokens);
#else
#define RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_BODY(dtype)
#endif
#define RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_FUNC_DEFINE(dtype)                               \
    extern "C" __global__ __aicore__ void recurrent_gated_delta_rule_prefill_paged_##dtype(       \
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR g, GM_ADDR state,        \
        GM_ADDR out, GM_ADDR indices, uint32_t batch, uint32_t kHeads, uint32_t vHeads,           \
        uint32_t kDim, uint32_t vDim, uint64_t pageStride, uint32_t numPages, uint32_t stateFp32, \
        float scale, uint32_t gateFp32, GM_ADDR starts, GM_ADDR initial, uint64_t tableRowStride, \
        uint32_t tableColumns, uint32_t tokens)                                                   \
    {                                                                                             \
        RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_BODY(dtype)                                      \
    }
