/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// out = attn * sigmoid(gate_raw) [+ add].
// attn/out: [num_tokens, dim].
// gate:     [num_tokens, dim] elementwise, or [num_tokens, 1] broadcast (gateDim == 1).
// add:      optional [num_tokens, dim] addend fused into the same pass (nullptr disables).
//           Fusing the trailing elementwise add (e.g. the MoE shared-expert residual)
//           saves one kernel launch and one GM round trip of the intermediate result.
//           The addend is loaded in Dtype and summed in FP32, so it requires !attnFp32
//           (the attnFp32 path reads attn as float and would need a float addend layout).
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
    // Keep tile small enough for pingpong.
    constexpr int maxTile = 2048;
    int tile = dim < static_cast<uint32_t>(maxTile) ? static_cast<int>(dim) : maxTile;
    tile = ROUND_DOWN(tile, calcPad);
    if (tile == 0) {
        tile = calcPad;
    }

    int actualTileBytes = tile * sizeof(Dtype);
    uint64_t dtypeLen = ROUND_UP(actualTileBytes, UB_BUF_ALIGN_SIZE);
    uint64_t f32Len = ROUND_UP(tile * sizeof(float), UB_BUF_ALIGN_SIZE);

    // The attnFp32 path re-views the attnIn slots (and the attn GM base) as
    // float, so each address carries one LocalTensor/GlobalTensor per concrete
    // dtype actually used on it.
    uint64_t off = 0;
    LocalTensor<Dtype> attnIn0(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)((attnFp32 ? f32Len : dtypeLen) / sizeof(Dtype)));
    LocalTensor<float> attnInF0(TPosition::VECCALC, (uint32_t)off,
                                (uint32_t)((attnFp32 ? f32Len : dtypeLen) / sizeof(float)));
    off += attnFp32 ? f32Len : dtypeLen;
    LocalTensor<Dtype> gateIn0(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<float> attnF0(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<float> gateF0(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<Dtype> out0(TPosition::VECCALC, (uint32_t)off,
                            (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;

    LocalTensor<Dtype> attnIn1(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)((attnFp32 ? f32Len : dtypeLen) / sizeof(Dtype)));
    LocalTensor<float> attnInF1(TPosition::VECCALC, (uint32_t)off,
                                (uint32_t)((attnFp32 ? f32Len : dtypeLen) / sizeof(float)));
    off += attnFp32 ? f32Len : dtypeLen;
    LocalTensor<Dtype> gateIn1(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<float> attnF1(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<float> gateF1(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<Dtype> out1(TPosition::VECCALC, (uint32_t)off,
                            (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;

    // Fused addend: input tile + FP32 sum buffer, one pair per pingpong slot.
    LocalTensor<Dtype> addBuf0(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<float> addF0(TPosition::VECCALC, (uint32_t)off, (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<Dtype> addBuf1(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<float> addF1(TPosition::VECCALC, (uint32_t)off, (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;

    LocalTensor<float> rawGate(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<float> ones(TPosition::VECCALC, (uint32_t)off, (uint32_t)(f32Len / sizeof(float)));
    Duplicate(ones, float(1), tile);
    PipeBarrier<PIPE_V>();

    LocalTensor<Dtype> attnIn[2] = {attnIn0, attnIn1};
    LocalTensor<float> attnInF[2] = {attnInF0, attnInF1};
    LocalTensor<Dtype> gateIn[2] = {gateIn0, gateIn1};
    LocalTensor<float> attnF[2] = {attnF0, attnF1};
    LocalTensor<float> gateF[2] = {gateF0, gateF1};
    LocalTensor<Dtype> outBuf[2] = {out0, out1};
    LocalTensor<Dtype> addBuf[2] = {addBuf0, addBuf1};
    LocalTensor<float> addF[2] = {addF0, addF1};

    GlobalTensor<Dtype> attnGm;
    GlobalTensor<float> attnF32Gm;
    GlobalTensor<Dtype> gateGm;
    GlobalTensor<Dtype> outGm;
    GlobalTensor<Dtype> addGm;
    attnGm.SetGlobalBuffer(attn);
    attnF32Gm.SetGlobalBuffer((__gm__ float *)attn);
    gateGm.SetGlobalBuffer(gate);
    outGm.SetGlobalBuffer(out);
    // add may be null (fused add disabled); the tensor is only indexed under
    // add != nullptr, so binding the null base is safe.
    addGm.SetGlobalBuffer(add);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int curr = 0;
    const bool broadcast = (gateDim == 1 && !siluGate);

    for (uint32_t token = GetBlockIdx(); token < numTokens; token += uint32_t(GetBlockNum())) {
        float sig = 0.0f;
        if (broadcast) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            // Single-element broadcast gate: sizeof(Dtype) bytes (2 or 4) is never a
            // 32B multiple, so the helper always takes its byte-granular branch.
            CopyGmToUbufAligned(gateIn[curr], gateGm[token], sizeof(Dtype));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(gateF[curr], gateIn[curr], RoundMode::CAST_NONE, (uint32_t)calcPad);
            PipeBarrier<PIPE_V>();
            Muls(gateF[curr], gateF[curr], (float)-1.0, calcPad);
            PipeBarrier<PIPE_V>();
            Exp(gateF[curr], gateF[curr], calcPad);
            PipeBarrier<PIPE_V>();
            Adds(gateF[curr], gateF[curr], (float)1.0, calcPad);
            PipeBarrier<PIPE_V>();
            Div(gateF[curr], ones, gateF[curr], calcPad);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            sig = gateF[curr].GetValue(0);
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
                CopyGmToUbufAligned(attnInF[curr], attnF32Gm[tokenOff],
                                    (uint32_t)(calcNum * sizeof(float)));
            } else {
                CopyGmToUbufAligned(attnIn[curr], attnGm[tokenOff], (uint32_t)actualLen);
            }
            if (!broadcast) {
                CopyGmToUbufAligned(gateIn[curr], gateGm[tokenOff], (uint32_t)actualLen);
            }
            if (add != nullptr) {
                CopyGmToUbufAligned(addBuf[curr], addGm[tokenOff], (uint32_t)actualLen);
            }

            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (!attnFp32) {
                Cast(attnF[curr], attnIn[curr], RoundMode::CAST_NONE, (uint32_t)vecCount);
            }
            if (!broadcast) {
                Cast(gateF[curr], gateIn[curr], RoundMode::CAST_NONE, (uint32_t)vecCount);
            }
            if (add != nullptr) {
                Cast(addF[curr], addBuf[curr], RoundMode::CAST_NONE, (uint32_t)vecCount);
            }
            if (attnFp32) {
                Adds(attnF[curr], attnInF[curr], 0.0f, vecCount);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

            if (broadcast) {
                Muls(attnF[curr], attnF[curr], sig, vecCount);
            } else {
                if (siluGate) {
                    Adds(rawGate, gateF[curr], 0.0f, vecCount);
                    PipeBarrier<PIPE_V>();
                }
                // sigmoid(gate) = 1 / (1 + exp(-gate))
                Muls(gateF[curr], gateF[curr], (float)-1.0, vecCount);
                PipeBarrier<PIPE_V>();
                Exp(gateF[curr], gateF[curr], vecCount);
                PipeBarrier<PIPE_V>();
                Adds(gateF[curr], gateF[curr], (float)1.0, vecCount);
                PipeBarrier<PIPE_V>();
                Div(gateF[curr], ones, gateF[curr], vecCount);
                PipeBarrier<PIPE_V>();
                if (siluGate) {
                    Mul(gateF[curr], gateF[curr], rawGate, vecCount);
                    PipeBarrier<PIPE_V>();
                }
                // Keep the gate activation and attention multiply in FP32.
                Mul(attnF[curr], attnF[curr], gateF[curr], vecCount);
            }
            PipeBarrier<PIPE_V>();

            if (add != nullptr) {
                Add(attnF[curr], attnF[curr], addF[curr], vecCount);
                PipeBarrier<PIPE_V>();
            }

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
            Cast(outBuf[curr], attnF[curr], RoundMode::CAST_RINT, (uint32_t)vecCount);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CopyUbufToGmAligned(outGm[tokenOff], outBuf[curr], (uint32_t)actualLen);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
            curr = 1 - curr;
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
