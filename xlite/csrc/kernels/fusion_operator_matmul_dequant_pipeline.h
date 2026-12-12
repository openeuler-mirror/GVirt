/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once

#include "kernel_macro.h"
#include "kernel_operator.h"
#include "matmul.h"
#include "dequant.h"

using namespace AscendC;

#define C2V_CROSS_CORE_FLAG 8
#define V2C_CROSS_CORE_FLAG 9
#define V2C_SYNC_INTERVAL 4
#define FUSION_PIPELINE_DEPTH 1
#define FUSION_MATMUL_DQ_LINEAR_SWIZZLE 0ULL

template <typename Dtype, typename MatDtype, typename OutDtype>
class FusionMatmulDequantPipeline
{
public:
    __aicore__ inline void Init(uint64_t m0, uint64_t n0, uint64_t k0, bool hasBias,
                                bool hasDeqScale, uint64_t transpose, uint64_t nz, bool hasOutScale)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        this->subOp.Init(m0, n0, k0, hasBias, hasDeqScale, transpose, nz,
                         FUSION_MATMUL_DQ_LINEAR_SWIZZLE);
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // AIC:AIV = 1:2, so m0 shrinks to m0 / GetTaskRatio(); m0 must be even
        this->subOp.Init(m0 / GetTaskRatio() == 0 ? 1 : m0 / GetTaskRatio(), n0);
#endif
    }

    __aicore__ inline void SetFlags()
    {
        this->subOp.SetFlags();
    }

    __aicore__ inline void WaitFlags()
    {
        this->subOp.WaitFlags();
    }

    // Drain the remaining V2C acks after the main loop.  AIC was still DEPTH
    // sync periods ahead when the loop ended; consume those acks here.
    __aicore__ inline void DrainBatchedV2CSync(int64_t tilesProcessed)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        if (tilesProcessed <= 0) {
            return;
        }

        for (int64_t i = 0; i < FUSION_PIPELINE_DEPTH; i++) {
            CrossCoreWaitFlag<0x2>(V2C_CROSS_CORE_FLAG);
        }
#endif
    }

    // The return value of AIV is double compared to AIC
    __aicore__ inline int64_t TaskTilesInit(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR bias,
                                            GM_ADDR deqScale, GM_ADDR outScale, GM_ADDR num,
                                            uint64_t m, uint64_t n, uint64_t k, int xSrcDValue = -1,
                                            int zDstDValue = -1)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        this->tileCount =
            this->subOp.TaskTilesInit(x, y, z, bias, deqScale, m, n, k, xSrcDValue, zDstDValue);
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // when tileCount is odd, pad one AIV core
        this->tileCount = this->subOp.TaskTilesInit(z, outScale, z, num, m, n, true);
#endif
        return this->tileCount;
    }

    __aicore__ inline void RunTileByIdx(int64_t tileIdx, int64_t tilesProcessed)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        // Cross-core synchronization is performed every V2C_SYNC_INTERVAL times,
        // and synchronization is delayed for FUSION_PIPELINE_DEPTH times.
        if (tilesProcessed % V2C_SYNC_INTERVAL == 0 &&
            tilesProcessed >= FUSION_PIPELINE_DEPTH * V2C_SYNC_INTERVAL) {
            CrossCoreWaitFlag<0x2>(V2C_CROSS_CORE_FLAG);
        }
        this->subOp.RunTileByIdx(tileIdx);
        CrossCoreSetFlag<0x2, PIPE_FIX>(C2V_CROSS_CORE_FLAG);
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // Mode 0x2 (MIX sub-block sync) pairs with the AIC's set above; an
        // un-templated call would fall back to the default mode 0.
        CrossCoreWaitFlag<0x2>(C2V_CROSS_CORE_FLAG);
        this->subOp.RunTileByIdx(tileIdx);
        if (tilesProcessed % V2C_SYNC_INTERVAL == 0) {
            CrossCoreSetFlag<0x2, PIPE_MTE2>(V2C_CROSS_CORE_FLAG);
        }
#endif
    }

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR bias, GM_ADDR deqScale,
                               GM_ADDR outScale, GM_ADDR num, uint64_t m, uint64_t n, uint64_t k,
                               int xSrcDValue = -1, int zDstDValue = -1)
    {
        SetFlags();
        int64_t tileCount =
            TaskTilesInit(x, y, z, bias, deqScale, outScale, num, m, n, k, xSrcDValue, zDstDValue);
        int64_t tilesProcessed = 0;
        // Flattened worker id: raw block_idx on the AIC (GetTaskRatio() is 1,
        // GetSubBlockIdx() is 0), 2*block_idx + sub on the AIV.
        for (int64_t tileIdx = block_idx * GetTaskRatio() + GetSubBlockIdx(); tileIdx < tileCount;
             tileIdx += block_num * GetTaskRatio()) {
            RunTileByIdx(tileIdx, tilesProcessed);
            tilesProcessed++;
        }
        DrainBatchedV2CSync(tilesProcessed);
        WaitFlags();
    }

private:
    int64_t tileCount = 0;

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
    Matmul<Dtype, MatDtype, OutDtype> subOp;
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    Dequant<half> subOp;
#endif
};

#define FUSION_OPERATOR_MATMUL_DEQUANT_PIPELINE_FUNC_DEFINE(dtype)                              \
    extern "C" __global__ __aicore__ void fusion_operator_matmul_dequant_pipeline_##dtype(      \
        GM_ADDR x, GM_ADDR weight, GM_ADDR out, GM_ADDR bias, GM_ADDR weightScale,              \
        GM_ADDR outScale, GM_ADDR num, uint64_t m, uint64_t n, uint64_t k, uint64_t weightNz,   \
        uint64_t transposeWeight, uint64_t m0, uint64_t n0, uint64_t k0)                        \
    {                                                                                           \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                      \
        FusionMatmulDequantPipeline<dtype, int32_t, half> op;                                   \
        op.Init(m0, n0, k0, bias != nullptr, weightScale != nullptr, transposeWeight, weightNz, \
                outScale != nullptr);                                                           \
        op.Run(x, weight, out, bias, weightScale, outScale, num, m, n, k);                      \
    }
