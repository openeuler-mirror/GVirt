/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

extern "C" __global__ __aicore__ void dsa_cp_write_kv_cache_by_slot(
    GM_ADDR input, GM_ADDR cache, GM_ADDR slotMapping, uint32_t numTokens, uint32_t tokenBytes,
    uint64_t inputStrideBytes, uint32_t blockSize, uint64_t blockStrideBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    SetAtomicNone();
    GlobalTensor<int32_t> slotMappingGm;
    slotMappingGm.SetGlobalBuffer((__gm__ int32_t *)slotMapping);
    GlobalTensor<uint8_t> inputGm;
    inputGm.SetGlobalBuffer((__gm__ uint8_t *)input);
    GlobalTensor<uint8_t> cacheGm;
    cacheGm.SetGlobalBuffer((__gm__ uint8_t *)cache);
    // Full-UB staging buffer: token rows are staged one at a time, so one
    // buffer serves all tokens and all row segments.
    LocalTensor<uint8_t> buffer(TPosition::VECCALC, 0, UB_SIZE);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    for (uint32_t t = GetBlockIdx(); t < numTokens; t += GetBlockNum()) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(slotMappingGm[t]);
        int32_t slot = slotMappingGm.GetValue(t);
        if (slot < 0) {
            continue;
        }
        uint64_t cacheOffset =
            (slot / blockSize) * blockStrideBytes + (slot % blockSize) * tokenBytes;
        for (uint32_t offset = 0; offset < tokenBytes; offset += UB_SIZE) {
            uint32_t copyBytes = MIN(UB_SIZE, tokenBytes - offset);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            CopyGmToUbufAligned(buffer, inputGm[uint64_t(t) * inputStrideBytes + offset],
                                copyBytes);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CopyUbufToGmAligned(cacheGm[cacheOffset + offset], buffer, copyBytes);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}
#endif
