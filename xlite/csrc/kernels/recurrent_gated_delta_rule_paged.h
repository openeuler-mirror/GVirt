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

#ifdef __DAV_C220_VEC__
// Route A AscendC migration: same function skeleton, byte-identical UB layout
// (0-based cumulative offsets), event/fence choreography and kernel entry
// macros as the legacy CCE version; only the per-call surface is swapped.
template <typename Dtype>
class RecurrentGatedDeltaRulePaged
{
public:
    // Legacy kernel_macro.h SetMask register semantics as a Level-0 mask[]
    // pair: mask[0] = lanes 0..63, mask[1] = lanes 64..127 (set_vector_mask
    // arg2/arg1 order; migration guide 8.13). All masked sites here are fp32
    // 64-lane instructions, so only mask[0] gates lanes.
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

    // AscendC inline of the legacy kernel_macro.h CopyGmToUbufAligned/
    // CopyUbufToGmAligned dispatch: 32B-multiple byte sizes take the
    // element-count DataCopy (byte-equal to the block-count copy), anything
    // else the byte-granular DataCopyPad (blockLen in BYTES; the GM->UB
    // direction takes the explicit DataCopyPadExtParams 4th arg, UB->GM has
    // none and writes exact bytes only). DataCopyPad picks the b8/b16/b32
    // primitive from sizeof(T); same byte count, byte-identical payload.
    template <typename T>
    __aicore__ inline void DmaGmIn(const LocalTensor<T> &dst, const GlobalTensor<T> &src,
                                   uint32_t bytes)
    {
        if (bytes % BLOCK_SIZE == 0) {
            DataCopy(dst, src, bytes / sizeof(T));
        } else {
            DataCopyPad(dst, src, DataCopyExtParams(1, bytes, 0, 0, 0), DataCopyPadExtParams<T>());
        }
    }

    template <typename T>
    __aicore__ inline void DmaUbOut(const GlobalTensor<T> &dst, const LocalTensor<T> &src,
                                    uint32_t bytes)
    {
        if (bytes % BLOCK_SIZE == 0) {
            DataCopy(dst, src, bytes / sizeof(T));
        } else {
            DataCopyPad(dst, src, DataCopyExtParams(1, bytes, 0, 0, 0));
        }
    }

    // Legacy kernel_macro.h convert_input (tailLen=0 form): one full-mask
    // vconv per 64-lane repeat == a Level-2 Cast over the rounded-up lane
    // envelope (migration guide 8.1), so padding lanes keep their legacy
    // refresh behavior. Upcasts support CAST_NONE only; float is a no-op,
    // exactly like the legacy template.
    __aicore__ inline void ConvertInput(const LocalTensor<float> &dst,
                                        const LocalTensor<Dtype> &src, uint32_t count)
    {
        if constexpr (!std::is_same<Dtype, float>::value) {
            Cast(dst, src, RoundMode::CAST_NONE, (uint32_t)(DIV_ROUND_UP(count, 64) * 64));
        }
    }

    // Legacy kernel_macro.h convert_output (tailLen=0 form) with its dtype
    // fork kept: fp16 truncates (no-suffix vconv == CAST_NONE), bf16 rounds
    // to nearest even (vconv...r == CAST_RINT).
    __aicore__ inline void ConvertOutput(const LocalTensor<Dtype> &dst,
                                         const LocalTensor<float> &src, uint32_t count)
    {
        if constexpr (std::is_same<Dtype, float16_t>::value) {
            Cast(dst, src, RoundMode::CAST_NONE, (uint32_t)(DIV_ROUND_UP(count, 64) * 64));
        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            Cast(dst, src, RoundMode::CAST_RINT, (uint32_t)(DIV_ROUND_UP(count, 64) * 64));
        }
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
        // The mask init stays raw CCE on purpose (conservative retention,
        // migration guide 8.1/8.11): the Level-0 masked calls below only write
        // the mask register value, never the mask mode, so pinning norm mode
        // at entry protects against a count-mode residue left by a previous
        // kernel on this core. Every other vector call self-manages its mask;
        // the legacy per-point mask management drops out.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        qGm.SetGlobalBuffer((__gm__ Dtype *)query);
        kGm.SetGlobalBuffer((__gm__ Dtype *)key);
        vGm.SetGlobalBuffer((__gm__ Dtype *)value);
        betaGm.SetGlobalBuffer((__gm__ Dtype *)beta);
        gGm.SetGlobalBuffer((__gm__ Dtype *)g);
        // gateFp32 keeps g in raw fp32: same-address float view (the cast is
        // trivial when Dtype is float).
        gGmF32.SetGlobalBuffer((__gm__ float *)g);
        // State pages are read/written as fp32 (stateFp32) or activation
        // dtype: two same-address views, element offsets are per-view.
        stateFloatGm.SetGlobalBuffer((__gm__ float *)state);
        stateDtypeGm.SetGlobalBuffer((__gm__ Dtype *)state);
        outGm.SetGlobalBuffer((__gm__ Dtype *)out);
        // indicesGm keeps the raw __gm__ pointer for the shared gdn_metadata.h
        // GdnStatePage helper (CCE signature shell); indicesView mirrors the
        // same address for scalar reads (same-address dual binding).
        indicesGm = (__gm__ int32_t *)indices;
        indicesView.SetGlobalBuffer((__gm__ int32_t *)indices);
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

        // 64 V rows keep even K=128 well below the A2 192 KiB UB limit.
        // UB slots bind via the (TPosition, addr, size) LocalTensor ctor at
        // the same byte offsets the legacy __ubuf__ pointer arithmetic
        // produced; copy assignment overwrites the whole address_ triple.
        uint64_t off = 0;
        ioTmp = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(Dtype));
        off += 512;
        stateTmp = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, 64 * 128);
        off += std::is_same<Dtype, float>::value ? 0 : 64 * 128 * sizeof(Dtype);
        stateTmp2 = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, 64 * 128);
        off += std::is_same<Dtype, float>::value ? 0 : 64 * 128 * sizeof(Dtype);
        qF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 128);
        off += 512;
        kF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 128);
        off += 512;
        vF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 128);
        off += 512;
        stateF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64 * 128);
        off += 64 * 128 * 4;
        stateF2 = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64 * 128);
        off += 64 * 128 * 4;
        product = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64 * 128);
        off += 64 * 128 * 4;
        delta = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64);
        deltaU32 = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, 64);
        off += 256;
        outF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 128);
        off += 512;
        reduceTail = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64);
        off += 256;
        deltaBlocks = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64 * 32);
        deltaBlocksU32 = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, 64 * 32);
        off += 64 * 32;
        qF2 = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 128);
        off += 512;
        kF2 = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 128);
        off += 512;
        vF2 = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 128);
        off += 512;
        qStage = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, 128);
        off += std::is_same<Dtype, float>::value ? 0 : 128 * sizeof(Dtype);
        kStage = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, 128);
        off += std::is_same<Dtype, float>::value ? 0 : 128 * sizeof(Dtype);
        vStage = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, 64);
        off += std::is_same<Dtype, float>::value ? 0 : 64 * sizeof(Dtype);
        decayRow = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, GATE_CAP);
        off += GATE_CAP * 4;
        betaRow = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, GATE_CAP);
        off += GATE_CAP * 4;
        assert(off <= UB_SIZE);
    }

    __aicore__ inline void LoadVector(const LocalTensor<float> &dst, const GlobalTensor<Dtype> &src,
                                      uint32_t count)
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            DmaGmIn(dst, src, count * sizeof(Dtype));
        } else {
            DmaGmIn(ioTmp, src, count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            ConvertInput(dst, ioTmp, count);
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
            ConvertOutput(ioTmp, src, count);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            DmaUbOut(dst, src, count * sizeof(Dtype));
        } else {
            DmaUbOut(dst, ioTmp, count * sizeof(Dtype));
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

    // Load g and beta for one decode head into decayRow[0]/betaRow[0]
    __aicore__ inline void LoadDecayBetaStage(uint64_t index)
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            DmaGmIn(decayRow, gGm[index], sizeof(float));
            DmaGmIn(betaRow, betaGm[index], sizeof(float));
        } else if (gateFp32) {
            DmaGmIn(decayRow, gGmF32[index], sizeof(float));
            DmaGmIn(ioTmp, betaGm[index], sizeof(Dtype));
        } else {
            DmaGmIn(ioTmp, gGm[index], sizeof(Dtype));
            DmaGmIn(ioTmp[64], betaGm[index], sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            if (gateFp32) {
                ConvertInput(betaRow, ioTmp, 1);
            } else {
                ConvertInput(decayRow, ioTmp, 1);
                ConvertInput(betaRow, ioTmp[64], 1);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    // exp(g) and finish decay, beta load
    __aicore__ inline void LoadDecayBetaFinish(float &decay, float &beta)
    {
        Exp(decayRow, decayRow, (int32_t)64);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        decay = decayRow.GetValue(0);
        beta = betaRow.GetValue(0);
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
            DmaGmIn(decayRow, gGmF32[rowBase], count * 4);
        } else {
            DmaGmIn(stateTmp, gGm[rowBase], count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!gateFp32) {
            ConvertInput(decayRow, stateTmp, count);
            PipeBarrier<PIPE_V>();
            // The beta gather reuses stateTmp below; protect this conversion's UB read.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        // Legacy full-mask repeat envelope: DIV_ROUND_UP(count, 64) repeats x
        // 64 fp32 lanes.
        Exp(decayRow, decayRow, (int32_t)(DIV_ROUND_UP(count, 64) * 64));
        PipeBarrier<PIPE_V>();

        // beta
        if constexpr (std::is_same<Dtype, float>::value) {
            DmaGmIn(betaRow, betaGm[rowBase], count * 4);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } else {
            DmaGmIn(stateTmp, betaGm[rowBase], count * sizeof(Dtype));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ConvertInput(betaRow, stateTmp, count);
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
            LocalTensor<float> &qDst = buf == 0 ? qF : qF2;
            LocalTensor<float> &kDst = buf == 0 ? kF : kF2;
            LocalTensor<float> &vDst = buf == 0 ? vF : vF2;
            DmaGmIn(qDst, qGm[qo], kDim * 4);
            DmaGmIn(kDst, kGm[qo], kDim * 4);
            DmaGmIn(vDst, vGm[vo], 64 * 4);
        } else {
            DmaGmIn(qStage, qGm[qo], kDim * sizeof(Dtype));
            DmaGmIn(kStage, kGm[qo], kDim * sizeof(Dtype));
            DmaGmIn(vStage, vGm[vo], 64 * sizeof(Dtype));
        }
    }

    // Wait for the prefetch DMA and (for fp16/bf16) convert the staging into slot `buf`
    __aicore__ inline void PrefetchFinish(uint32_t buf)
    {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            LocalTensor<float> &qDst = buf == 0 ? qF : qF2;
            LocalTensor<float> &kDst = buf == 0 ? kF : kF2;
            LocalTensor<float> &vDst = buf == 0 ? vF : vF2;
            ConvertInput(qDst, qStage, kDim);
            ConvertInput(kDst, kStage, kDim);
            ConvertInput(vDst, vStage, 64);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }

    __aicore__ inline void LoadState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            DmaGmIn(stateF, stateFloatGm[offset], count * 4);
        } else {
            DmaGmIn(stateTmp, stateDtypeGm[offset], count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertInput(stateF, stateTmp, count);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertOutput(stateTmp, stateF, count);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            DmaUbOut(stateFloatGm[offset], stateF, count * 4);
        } else {
            DmaUbOut(stateDtypeGm[offset], stateTmp, count * sizeof(Dtype));
        }
        FinishStore();
    }

    // Issue the state DMA for `buf`
    __aicore__ inline void LoadStateIssue(uint64_t offset, uint32_t buf)
    {
        uint32_t count = 64 * kDim;
        uint32_t id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        LocalTensor<float> &sf = buf == 0 ? stateF : stateF2;
        LocalTensor<Dtype> &st = buf == 0 ? stateTmp : stateTmp2;
        WaitFlag<HardEvent::MTE3_MTE2>(id);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            DmaGmIn(sf, stateFloatGm[offset], count * 4);
        } else {
            DmaGmIn(st, stateDtypeGm[offset], count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(id);
    }

    // Wait for the staged state DMA and (fp16/bf16) convert into slot `buf`
    __aicore__ inline void LoadStateFinish(uint32_t buf)
    {
        uint32_t count = 64 * kDim;
        uint32_t id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        LocalTensor<float> &sf = buf == 0 ? stateF : stateF2;
        LocalTensor<Dtype> &st = buf == 0 ? stateTmp : stateTmp2;
        WaitFlag<HardEvent::MTE2_V>(id);
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertInput(sf, st, count);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    // Convert + DMA the computed state out of `buf`, then signal it free
    __aicore__ inline void StoreStateIssue(uint64_t offset, uint32_t buf)
    {
        uint32_t count = 64 * kDim;
        uint32_t id = buf == 0 ? EVENT_ID3 : EVENT_ID4;
        LocalTensor<float> &sf = buf == 0 ? stateF : stateF2;
        LocalTensor<Dtype> &st = buf == 0 ? stateTmp : stateTmp2;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                ConvertOutput(st, sf, count);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            DmaUbOut(stateFloatGm[offset], sf, count * 4);
        } else {
            DmaUbOut(stateDtypeGm[offset], st, count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE3_MTE2>(id);
    }

    __aicore__ inline void MatVec(const LocalTensor<float> &state, const LocalTensor<float> &vec,
                                  const LocalTensor<float> &dst)
    {
        uint32_t rowStride = kDim / 8;
        for (uint32_t col = 0; col < kDim; col += 64) {
            // SetMask(MIN(64u, kDim - col)) + repeat-form vmul (vec broadcast,
            // src1RepStride=0) == Level-0 with the same register mask and
            // positional strides (non-foldable per migration guide 8.11/8.12).
            uint64_t mask[2];
            VecMask(mask, MIN(64u, kDim - col));
            Mul(product[col], state[col], vec[col], mask, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
            PipeBarrier<PIPE_V>();
        }
        if (kDim == 128) {
            // Fold into the upper half to avoid multi-repeat src0/dst overlap.
            // Register state here is the legacy SetMask(64) pair.
            uint64_t mask[2] = {(uint64_t)-1, 0};
            Add(product[64], product, product[64], mask, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, 16, 16, 16));
            PipeBarrier<PIPE_V>();
            ReduceRepeat<ReduceType::SUM>(dst, product[64], mask, 64, 1, 1, 16);
        } else {
            uint64_t mask[2];
            VecMask(mask, MIN(64u, kDim));
            ReduceRepeat<ReduceType::SUM>(dst, product, mask, 64, 1, 1, rowStride);
            if (kDim > 64) {
                PipeBarrier<PIPE_V>();
                VecMask(mask, kDim - 64);
                ReduceRepeat<ReduceType::SUM>(reduceTail, product[64], mask, 64, 1, 1, rowStride);
                PipeBarrier<PIPE_V>();
                Add(dst, dst, reduceTail, (int32_t)64);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessHead(uint32_t b, uint32_t h)
    {
        int32_t page = GdnStatePage(indicesView, cachedLens, b, tableRowStride, tableColumns,
                                    stateBlockSize, aligned != 0);
        uint64_t vo = ((uint64_t)b * vHeads + h) * vDim;
        if (page <= 0 || (uint32_t)page >= numPages) {
            // Page zero is vLLM's null block; never dereference or update it.
            assert(page <= 0 || (uint32_t)page < numPages);
            Duplicate(outF, 0.0f, (int32_t)vDim);
            PipeBarrier<PIPE_V>();
            StoreVector(outGm[vo], outF, vDim);
            return;
        }
        uint32_t kh = h / (vHeads / kHeads);
        uint64_t qo = ((uint64_t)b * kHeads + kh) * kDim;
        uint64_t headOffset = (uint64_t)page * pageStride + (uint64_t)h * vDim * kDim;
        uint32_t tiles = vDim / 64;
        LoadVector(qF, qGm[qo], kDim);
        LoadVector(kF, kGm[qo], kDim);
        LoadVector(vF, vGm[vo], vDim);
        Muls(qF, qF, scale, (int32_t)(DIV_ROUND_UP(kDim, 64) * 64));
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
            LocalTensor<float> &sf = cur == 0 ? stateF : stateF2;
            if (t + 1 < tiles) {
                LoadStateIssue(headOffset + (uint64_t)(row + 64) * kDim, cur ^ 1);
            }
            LoadStateFinish(cur);
            // Whole-tile scale: legacy repeat=kDim x 64 lanes = 64*kDim count.
            Muls(sf, sf, decay, (int32_t)(kDim * 64));
            PipeBarrier<PIPE_V>();
            MatVec(sf, kF, delta);
            Sub(delta, vF[row], delta, (int32_t)64);
            PipeBarrier<PIPE_V>();
            Muls(delta, delta, beta, (int32_t)64);
            PipeBarrier<PIPE_V>();
            // Each delta scalar becomes one 32B block, reused across K blocks.
            // Legacy vbrcb(dst, src, dstBlk=1, dstRep=8, rep=8) == Brcb with
            // the same params; delta/deltaBlocks carry same-address uint32
            // views of the fp32 buffers.
            Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            uint32_t rowStride = kDim / 8;
            for (uint32_t col = 0; col < kDim; col += 64) {
                // Separate multiply/add avoids the A2 vmadd broadcast hazard.
                // deltaBlocks block broadcast: src0BlkStride=0, src0RepStride=1.
                uint64_t mask[2];
                VecMask(mask, MIN(64u, kDim - col));
                Mul(product[col], deltaBlocks, kF[col], mask, (uint8_t)64,
                    BinaryRepeatParams(1, 0, 1, rowStride, 1, 0));
                PipeBarrier<PIPE_V>();
                Add(sf[col], sf[col], product[col], mask, (uint8_t)64,
                    BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride));
                PipeBarrier<PIPE_V>();
            }
            MatVec(sf, qF, outF[row]);
            StoreStateIssue(headOffset + (uint64_t)row * kDim, cur);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        StoreVector(outGm[vo], outF, vDim);
    }

    // One task owns a sequence/head/V tile throughout the query. FP32 scratch
    // remains in UB; only the final state is committed to the native page.
    __aicore__ inline void ProcessPrefill(GM_ADDR starts, GM_ADDR initial, uint32_t tokens)
    {
        GlobalTensor<int32_t> boundsGm;
        GlobalTensor<int32_t> hasInitialGm;
        boundsGm.SetGlobalBuffer((__gm__ int32_t *)starts);
        hasInitialGm.SetGlobalBuffer((__gm__ int32_t *)initial);
        uint32_t tiles = vDim / 64;
        for (uint32_t task = GetBlockIdx(); task < batch * vHeads * tiles; task += GetBlockNum()) {
            uint32_t row = (task % tiles) * 64;
            uint32_t h = (task / tiles) % vHeads;
            uint32_t b = task / (tiles * vHeads);
            int32_t start = boundsGm.GetValue(b), end = boundsGm.GetValue(b + 1);
            assert(start >= 0 && end >= start && (uint32_t)end <= tokens);
            if (start < 0 || end < start || (uint32_t)end > tokens || start == end) {
                continue;
            }
            int32_t page = indicesView.GetValue(b);
            if (page <= 0 || (uint32_t)page >= numPages) {
                assert(page <= 0 || (uint32_t)page < numPages);
                Duplicate(outF, 0.0f, (int32_t)64);
                PipeBarrier<PIPE_V>();
                for (int32_t t = start; t < end; ++t) {
                    StoreVector(outGm[((uint64_t)t * vHeads + h) * vDim + row], outF, 64);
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
                // Whole-tile zero: legacy repeat=kDim x 64 lanes envelope.
                Duplicate(stateF, 0.0f, (int32_t)(kDim * 64));
                PipeBarrier<PIPE_V>();
            }
            uint32_t kh = h / (vHeads / kHeads);
            uint32_t rowStride = kDim / 8;
            uint32_t gateChunk = MIN(256u, GATE_CAP / vHeads);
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
                    LocalTensor<float> &q = cur == 0 ? qF : qF2;
                    LocalTensor<float> &k = cur == 0 ? kF : kF2;
                    LocalTensor<float> &v = cur == 0 ? vF : vF2;
                    uint64_t vo = ((uint64_t)t * vHeads + h) * vDim + row;
                    Muls(q, q, scale, (int32_t)(DIV_ROUND_UP(kDim, 64) * 64));
                    PipeBarrier<PIPE_V>();
                    float decay = decayRow.GetValue(i * vHeads + h);
                    float beta = betaRow.GetValue(i * vHeads + h);
                    Muls(stateF, stateF, decay, (int32_t)(kDim * 64));
                    PipeBarrier<PIPE_V>();
                    MatVec(stateF, k, delta);
                    Sub(delta, v, delta, (int32_t)64);
                    PipeBarrier<PIPE_V>();
                    Muls(delta, delta, beta, (int32_t)64);
                    PipeBarrier<PIPE_V>();
                    Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8));
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < kDim; col += 64) {
                        uint64_t mask[2];
                        VecMask(mask, MIN(64u, kDim - col));
                        Mul(product[col], deltaBlocks, k[col], mask, (uint8_t)64,
                            BinaryRepeatParams(1, 0, 1, rowStride, 1, 0));
                        PipeBarrier<PIPE_V>();
                        Add(stateF[col], stateF[col], product[col], mask, (uint8_t)64,
                            BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride));
                        PipeBarrier<PIPE_V>();
                    }
                    MatVec(stateF, q, outF);
                    StoreVector(outGm[vo], outF, 64);
                    if (i + 1 < n) {
                        PrefetchFinish(1 - cur);
                    }
                    cur = 1 - cur;
                }
            }
            StoreState(offset);
        }
    }

    __aicore__ inline void Process()
    {
        for (uint32_t idx = GetBlockIdx(); idx < batch * vHeads; idx += GetBlockNum()) {
            ProcessHead(idx / vHeads, idx % vHeads);
        }
    }

private:
    static constexpr uint32_t GATE_CAP = XLITE_GDN_GATE_CAP;  // fp32 gate-row elements per chunk
    GlobalTensor<Dtype> qGm, kGm, vGm, betaGm, gGm, outGm;
    GlobalTensor<float> gGmF32;        // same-address fp32 view of g for gateFp32
    GlobalTensor<float> stateFloatGm;  // state pages as fp32 (stateFp32 / float)
    GlobalTensor<Dtype> stateDtypeGm;  // state pages as activation dtype
    // indicesGm/cachedLens keep raw __gm__ pointers for the shared
    // gdn_metadata.h GdnStatePage helper (CCE signature); indicesView mirrors
    // the indices address for scalar reads (same-address dual binding).
    __gm__ int32_t *indicesGm, *cachedLens;
    GlobalTensor<int32_t> indicesView;
    uint64_t tableRowStride;
    uint32_t tableColumns, stateBlockSize, aligned;
    LocalTensor<Dtype> ioTmp, stateTmp, stateTmp2, qStage, kStage, vStage;
    LocalTensor<float> qF, kF, vF, qF2, kF2, vF2, stateF, stateF2, product, delta, outF;
    LocalTensor<float> reduceTail, deltaBlocks, decayRow, betaRow;
    // Same-address u32 views of delta/deltaBlocks for the legacy vbrcb casts.
    LocalTensor<uint32_t> deltaU32, deltaBlocksU32;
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

#ifdef __DAV_C220_VEC__
#define RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_BODY(dtype)                                    \
    RecurrentGatedDeltaRulePaged<dtype> op;                                                     \
    op.Init(query, key, value, beta, g, state, out, indices, batch, kHeads, vHeads, kDim, vDim, \
            pageStride, numPages, stateFp32, scale, nullptr, 0, 0, 0, 0, gateFp32);             \
    op.ProcessPrefill(starts, initial, tokens);
#else
#define RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_BODY(dtype)
#endif
#define RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_FUNC_DEFINE(dtype)                               \
    extern "C" __global__ __aicore__ void recurrent_gated_delta_rule_prefill_paged_##dtype(       \
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR g, GM_ADDR state,        \
        GM_ADDR out, GM_ADDR indices, uint32_t batch, uint32_t kHeads, uint32_t vHeads,           \
        uint32_t kDim, uint32_t vDim, uint64_t pageStride, uint32_t numPages, uint32_t stateFp32, \
        float scale, uint32_t gateFp32, GM_ADDR starts, GM_ADDR initial, uint32_t tokens)         \
    {                                                                                             \
        RECURRENT_GATED_DELTA_RULE_PREFILL_PAGED_BODY(dtype)                                      \
    }
