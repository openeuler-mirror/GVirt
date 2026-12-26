/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// out = attn * sigmoid(gate_raw) [+ add].
// attn/out: [num_tokens, dim].
// gate:     [num_tokens, dim] elementwise, or [num_tokens, 1] broadcast (gateDim == 1).
// add:      optional [num_tokens, dim] addend fused into the same pass (nullptr disables):
//           saves one launch and one GM round trip of the intermediate result.
//           The addend is loaded in Dtype and summed in FP32, so it requires
//           !attnFp32 (that path reads attn as float, needing a float addend).
template <typename Dtype>
__aicore__ void sigmoid_gate_mul(__gm__ Dtype *attn, __gm__ Dtype *gate, __gm__ Dtype *out,
                                 __gm__ Dtype *add, uint32_t numTokens, uint32_t dim,
                                 uint32_t gateDim, bool attnFp32 = false, bool siluGate = false)
{
    assert(!(add != nullptr && attnFp32));
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_NUM_OF_FP32;
    // UB layout per pingpong slot: attn_dtype | gate_dtype | attn_f32 | gate_f32 | out_dtype
    // Tile cap lives in kernel_param.h so the host grid setup derives the same chunking.
    const uint64_t flatTotal =
        siluGate ? static_cast<uint64_t>(numTokens) * dim : static_cast<uint64_t>(dim);
    int tile = SILU_GATE_MUL_MAX_TILE;

    int actualTileBytes = tile * sizeof(Dtype);
    uint64_t dtypeLen = ROUND_UP(actualTileBytes, UB_BUF_ALIGN_SIZE);
    uint64_t f32Len = ROUND_UP(tile * sizeof(float), UB_BUF_ALIGN_SIZE);

    // The attnFp32 path re-views the attnIn slots (and the attn GM base) as
    // float, so each address carries one pointer/view per concrete dtype
    // actually used on it.
    uint64_t off = 0;
    __ubuf__ Dtype *attnIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    __ubuf__ float *attnInF0 = reinterpret_cast<__ubuf__ float *>(off);
    off += attnFp32 ? f32Len : dtypeLen;
    __ubuf__ Dtype *gateIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ float *attnF0 = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ float *gateF0 = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ Dtype *out0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;

    __ubuf__ Dtype *attnIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    __ubuf__ float *attnInF1 = reinterpret_cast<__ubuf__ float *>(off);
    off += attnFp32 ? f32Len : dtypeLen;
    __ubuf__ Dtype *gateIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ float *attnF1 = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ float *gateF1 = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ Dtype *out1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;

    // Fused addend: input tile + FP32 sum buffer, one pair per pingpong slot.
    __ubuf__ Dtype *addBuf0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ float *addF0 = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ Dtype *addBuf1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ float *addF1 = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;

    __ubuf__ float *rawGate = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ float *ones = reinterpret_cast<__ubuf__ float *>(off);
    // Doc mask for the Level-0 full-window calls below: every vector op runs
    // under the entry-pinned full window (nothing re-programs the register), so
    // isSetMask=false reads it instead of the count-form mask dance.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    Duplicate(UbView(ones, (uint32_t)(f32Len / sizeof(float))), float(1), tile);
    PipeBarrier<PIPE_V>();

    __ubuf__ Dtype *attnIn[2] = {attnIn0, attnIn1};
    __ubuf__ float *attnInF[2] = {attnInF0, attnInF1};
    __ubuf__ Dtype *gateIn[2] = {gateIn0, gateIn1};
    __ubuf__ float *attnF[2] = {attnF0, attnF1};
    __ubuf__ float *gateF[2] = {gateF0, gateF1};
    __ubuf__ Dtype *outBuf[2] = {out0, out1};
    __ubuf__ Dtype *addBuf[2] = {addBuf0, addBuf1};
    __ubuf__ float *addF[2] = {addF0, addF1};

    // Element envelopes for the UbView bindings (debug-side tensor checks).
    const uint32_t attnInElems = (uint32_t)((attnFp32 ? f32Len : dtypeLen) / sizeof(Dtype));
    const uint32_t attnInFElems = (uint32_t)((attnFp32 ? f32Len : dtypeLen) / sizeof(float));
    const uint32_t dtypeElems = (uint32_t)(dtypeLen / sizeof(Dtype));
    const uint32_t f32Elems = (uint32_t)(f32Len / sizeof(float));

    // GM row addressing goes straight through the raw __gm__ parameter bases
    // (attn re-viewed as float on the attnFp32 path); add may be null (fused
    // add disabled) and is only indexed under add != nullptr.

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int curr = 0;
    const bool broadcast = (gateDim == 1 && !siluGate);

    if (siluGate && dim >= 1u && dim <= static_cast<uint32_t>(tile)) {
        // siluGate is a flat [numTokens, dim] elementwise stream: pack rows into
        // tile-sized chunks — per-row tiles pay per-tile scalar setup that dominates on small dim.
        const uint64_t chunkTokens = static_cast<uint64_t>(tile) / dim;
        const uint64_t chunkElems = chunkTokens * dim;
        const uint64_t chunks = DIV_ROUND_UP(static_cast<uint64_t>(numTokens), chunkTokens);
        for (uint64_t chunk = block_idx; chunk < chunks; chunk += uint32_t(block_num)) {
            const uint64_t tokenOff = chunk * chunkElems;
            const uint64_t remain = flatTotal - tokenOff;
            const uint32_t calcNum = remain < chunkElems ? static_cast<uint32_t>(remain)
                                                         : static_cast<uint32_t>(chunkElems);
            const int actualLen = calcNum * sizeof(Dtype);
            const int repeat = DIV_ROUND_UP(static_cast<int>(calcNum), calcPad);

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            if (attnFp32) {
                CopyGmToUbufAligned(UbView(attnInF[curr], attnInFElems),
                                    GmView((__gm__ float *)attn + tokenOff),
                                    (uint32_t)(calcNum * sizeof(float)));
            } else {
                CopyGmToUbufAligned(UbView(attnIn[curr], attnInElems), GmView(attn + tokenOff),
                                    (uint32_t)actualLen);
            }
            CopyGmToUbufAligned(UbView(gateIn[curr], dtypeElems), GmView(gate + tokenOff),
                                (uint32_t)actualLen);
            if (add != nullptr) {
                CopyGmToUbufAligned(UbView(addBuf[curr], dtypeElems), GmView(add + tokenOff),
                                    (uint32_t)actualLen);
            }

            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (!attnFp32) {
                Cast<float, Dtype, false>(UbView(attnF[curr], f32Elems),
                                          UbView(attnIn[curr], attnInElems), RoundMode::CAST_NONE,
                                          fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 4));
            }
            Cast<float, Dtype, false>(UbView(gateF[curr], f32Elems),
                                      UbView(gateIn[curr], dtypeElems), RoundMode::CAST_NONE,
                                      fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 4));
            if (add != nullptr) {
                Cast<float, Dtype, false>(UbView(addF[curr], f32Elems),
                                          UbView(addBuf[curr], dtypeElems), RoundMode::CAST_NONE,
                                          fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 4));
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            if (attnFp32) {
                Adds<float, false>(UbView(attnF[curr], f32Elems),
                                   UbView(attnInF[curr], attnInFElems), 0.0f, fullMask,
                                   (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            }
            // silu(gate) = gate / (1 + exp(-gate)); the denominator lands in rawGate.
            Muls<float, false>(UbView(rawGate, f32Elems), UbView(gateF[curr], f32Elems),
                               (float)-1.0, fullMask, (uint8_t)repeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Exp<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems), fullMask,
                              (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Adds<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems), (float)1.0,
                               fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Div<float, false>(UbView(gateF[curr], f32Elems), UbView(gateF[curr], f32Elems),
                              UbView(rawGate, f32Elems), fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            // Keep the gate activation and attention multiply in FP32.
            Mul<float, false>(UbView(attnF[curr], f32Elems), UbView(attnF[curr], f32Elems),
                              UbView(gateF[curr], f32Elems), fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            if (add != nullptr) {
                Add<float, false>(UbView(attnF[curr], f32Elems), UbView(attnF[curr], f32Elems),
                                  UbView(addF[curr], f32Elems), fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
            }

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
            Cast<Dtype, float, false>(UbView(outBuf[curr], dtypeElems),
                                      UbView(attnF[curr], f32Elems), RoundMode::CAST_RINT, fullMask,
                                      (uint8_t)repeat, UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CopyUbufToGmAligned(GmView(out + tokenOff), UbView(outBuf[curr], dtypeElems),
                                (uint32_t)actualLen);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
            curr = 1 - curr;
        }
    } else {
        for (uint32_t token = block_idx; token < numTokens; token += uint32_t(block_num)) {
            float sig = 0.0f;
            if (broadcast) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                // Single-element broadcast gate: sizeof(Dtype) bytes (2 or 4) is never a
                // 32B multiple, so the helper always takes its byte-granular branch.
                CopyGmToUbufAligned(UbView(gateIn[curr], dtypeElems), GmView(gate + token),
                                    sizeof(Dtype));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                // count=64 single repeat per call; Level-0 under the ambient full
                // window.
                Cast<float, Dtype, false>(UbView(gateF[curr], f32Elems),
                                          UbView(gateIn[curr], dtypeElems), RoundMode::CAST_NONE,
                                          fullMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 4));
                PipeBarrier<PIPE_V>();
                // sigmoid denominator 1 + exp(-gate) into rawGate, then gateF <- sigmoid.
                Muls<float, false>(UbView(rawGate, f32Elems), UbView(gateF[curr], f32Elems),
                                   (float)-1.0, fullMask, (uint8_t)1,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Exp<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems), fullMask,
                                  (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Adds<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems), (float)1.0,
                                   fullMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Div<float, false>(UbView(gateF[curr], f32Elems), UbView(ones, f32Elems),
                                  UbView(rawGate, f32Elems), fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID2);
                WaitFlag<HardEvent::V_S>(EVENT_ID2);
                // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
                // pipe handling; the V_S pair above orders the Div result.
                sig = *gateF[curr];
                SetFlag<HardEvent::S_V>(EVENT_ID2);
                WaitFlag<HardEvent::S_V>(EVENT_ID2);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            }

            for (uint32_t col = 0; col < dim; col += static_cast<uint32_t>(tile)) {
                uint32_t calcNum = dim - col;
                if (calcNum > static_cast<uint32_t>(tile)) {
                    calcNum = static_cast<uint32_t>(tile);
                }
                int actualLen = calcNum * sizeof(Dtype);
                int repeat = DIV_ROUND_UP(static_cast<int>(calcNum), calcPad);
                // vecCount carries the repeat envelope so the count APIs cover the whole
                // tile's lanes, matching the block-rounded GM writeback.
                int vecCount = repeat * calcPad;

                uint32_t tokenOff = token * dim + col;

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                if (attnFp32) {
                    CopyGmToUbufAligned(UbView(attnInF[curr], attnInFElems),
                                        GmView((__gm__ float *)attn + tokenOff),
                                        (uint32_t)(calcNum * sizeof(float)));
                } else {
                    CopyGmToUbufAligned(UbView(attnIn[curr], attnInElems), GmView(attn + tokenOff),
                                        (uint32_t)actualLen);
                }
                if (!broadcast) {
                    CopyGmToUbufAligned(UbView(gateIn[curr], dtypeElems), GmView(gate + tokenOff),
                                        (uint32_t)actualLen);
                }
                if (add != nullptr) {
                    CopyGmToUbufAligned(UbView(addBuf[curr], dtypeElems), GmView(add + tokenOff),
                                        (uint32_t)actualLen);
                }

                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                if (!attnFp32) {
                    Cast<float, Dtype, false>(UbView(attnF[curr], f32Elems),
                                              UbView(attnIn[curr], attnInElems),
                                              RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                              UnaryRepeatParams(1, 1, 8, 4));
                }
                if (!broadcast) {
                    Cast<float, Dtype, false>(UbView(gateF[curr], f32Elems),
                                              UbView(gateIn[curr], dtypeElems),
                                              RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                              UnaryRepeatParams(1, 1, 8, 4));
                }
                if (add != nullptr) {
                    Cast<float, Dtype, false>(UbView(addF[curr], f32Elems),
                                              UbView(addBuf[curr], dtypeElems),
                                              RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                              UnaryRepeatParams(1, 1, 8, 4));
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

                if (broadcast) {
                    Muls<float, false>(UbView(attnF[curr], f32Elems), UbView(attnF[curr], f32Elems),
                                       sig, fullMask, (uint8_t)repeat,
                                       UnaryRepeatParams(1, 1, 8, 8));
                } else if (siluGate) {
                    if (attnFp32) {
                        Adds<float, false>(UbView(attnF[curr], f32Elems),
                                           UbView(attnInF[curr], attnInFElems), 0.0f, fullMask,
                                           (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                        PipeBarrier<PIPE_V>();
                    }
                    // silu(gate) = gate / (1 + exp(-gate)); the denominator lands in rawGate.
                    Muls<float, false>(UbView(rawGate, f32Elems), UbView(gateF[curr], f32Elems),
                                       (float)-1.0, fullMask, (uint8_t)repeat,
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Exp<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems),
                                      fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Adds<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems),
                                       (float)1.0, fullMask, (uint8_t)repeat,
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Div<float, false>(UbView(gateF[curr], f32Elems), UbView(gateF[curr], f32Elems),
                                      UbView(rawGate, f32Elems), fullMask, (uint8_t)repeat,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                    // Keep the gate activation and attention multiply in FP32.
                    Mul<float, false>(UbView(attnF[curr], f32Elems), UbView(attnF[curr], f32Elems),
                                      UbView(gateF[curr], f32Elems), fullMask, (uint8_t)repeat,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                } else {
                    // sigmoid(gate) = 1 / (1 + exp(-gate)); the 1+exp(-gate) lands in rawGate.
                    Muls<float, false>(UbView(rawGate, f32Elems), UbView(gateF[curr], f32Elems),
                                       (float)-1.0, fullMask, (uint8_t)repeat,
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Exp<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems),
                                      fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Adds<float, false>(UbView(rawGate, f32Elems), UbView(rawGate, f32Elems),
                                       (float)1.0, fullMask, (uint8_t)repeat,
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Div<float, false>(UbView(gateF[curr], f32Elems), UbView(ones, f32Elems),
                                      UbView(rawGate, f32Elems), fullMask, (uint8_t)repeat,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                    // Keep the gate activation and attention multiply in FP32.
                    Mul<float, false>(UbView(attnF[curr], f32Elems), UbView(attnF[curr], f32Elems),
                                      UbView(gateF[curr], f32Elems), fullMask, (uint8_t)repeat,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                }
                PipeBarrier<PIPE_V>();

                if (add != nullptr) {
                    Add<float, false>(UbView(attnF[curr], f32Elems), UbView(attnF[curr], f32Elems),
                                      UbView(addF[curr], f32Elems), fullMask, (uint8_t)repeat,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                }

                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
                Cast<Dtype, float, false>(UbView(outBuf[curr], dtypeElems),
                                          UbView(attnF[curr], f32Elems), RoundMode::CAST_RINT,
                                          fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyUbufToGmAligned(GmView(out + tokenOff), UbView(outBuf[curr], dtypeElems),
                                    (uint32_t)actualLen);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
                curr = 1 - curr;
            }
        }
    }

    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

#define SIGMOID_GATE_MUL_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void sigmoid_gate_mul_##dtype(                             \
        GM_ADDR attn, GM_ADDR gate, GM_ADDR out, GM_ADDR add, uint32_t numTokens, uint32_t dim, \
        uint32_t gateDim)                                                                       \
    {                                                                                           \
        sigmoid_gate_mul((__gm__ dtype *)attn, (__gm__ dtype *)gate, (__gm__ dtype *)out,       \
                         (__gm__ dtype *)add, numTokens, dim, gateDim);                         \
    }
#define SILU_GATE_MUL_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void silu_gate_mul_##dtype(                          \
        GM_ADDR attn, GM_ADDR gate, GM_ADDR out, uint32_t tokens, uint32_t dim)           \
    {                                                                                     \
        sigmoid_gate_mul((__gm__ dtype *)attn, (__gm__ dtype *)gate, (__gm__ dtype *)out, \
                         (__gm__ dtype *)nullptr, tokens, dim, dim, true, true);          \
    }
#else
#define SIGMOID_GATE_MUL_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void sigmoid_gate_mul_##dtype(                             \
        GM_ADDR attn, GM_ADDR gate, GM_ADDR out, GM_ADDR add, uint32_t numTokens, uint32_t dim, \
        uint32_t gateDim)                                                                       \
    {                                                                                           \
    }
#endif

#if !defined(__DAV_C220_VEC__) && !defined(__DAV_C310_VEC__)
#define SILU_GATE_MUL_FUNC_DEFINE(dtype)                                        \
    extern "C" __global__ __aicore__ void silu_gate_mul_##dtype(                \
        GM_ADDR attn, GM_ADDR gate, GM_ADDR out, uint32_t tokens, uint32_t dim) \
    {                                                                           \
    }
#endif
