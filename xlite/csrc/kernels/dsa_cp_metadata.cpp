/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
extern "C" __global__ __aicore__ void dsa_cp_metadata(
    GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR localQueryStartLoc,
    GM_ADDR localQueryLens, GM_ADDR localCachedLens, GM_ADDR localSlotMapping, uint32_t batch,
    uint32_t shardBegin, uint32_t shardEnd, uint32_t localTokenCapacity)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    // GM views of the metadata arrays, bound once at entry; scalar accesses go
    // through GetValue/SetValue, which lower to the same __gm__ dereferences
    // as the legacy raw pointer arithmetic.
    GlobalTensor<int32_t> queryStartLocGm;
    queryStartLocGm.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
    GlobalTensor<int32_t> queryLensGm;
    queryLensGm.SetGlobalBuffer((__gm__ int32_t *)queryLens);
    GlobalTensor<int32_t> cachedLensGm;
    cachedLensGm.SetGlobalBuffer((__gm__ int32_t *)cachedLens);
    GlobalTensor<int32_t> localQueryStartLocGm;
    localQueryStartLocGm.SetGlobalBuffer((__gm__ int32_t *)localQueryStartLoc);
    GlobalTensor<int32_t> localQueryLensGm;
    localQueryLensGm.SetGlobalBuffer((__gm__ int32_t *)localQueryLens);
    GlobalTensor<int32_t> localCachedLensGm;
    localCachedLensGm.SetGlobalBuffer((__gm__ int32_t *)localCachedLens);
    GlobalTensor<int32_t> localSlotMappingGm;
    localSlotMappingGm.SetGlobalBuffer((__gm__ int32_t *)localSlotMapping);
    // Scalar GM accesses use the data cache. Metadata may have been updated by
    // DMA since the previous layer/step; publish scalar writes for vector DMA.
    // The view passed to DataCacheCleanAndInvalid keeps the exact legacy dcci
    // address and SINGLE_CACHE_LINE mode (the 2-arg intrinsic the old
    // kernel_macro.h wrapper emitted).
    for (uint32_t i = 0; i < batch; i += 16) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(queryStartLocGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(queryLensGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(cachedLensGm[i]);
    }
    // Keep the global request/block-table order, including zero-length intersections.
    for (uint32_t i = GetBlockIdx(); i < batch; i += GetBlockNum()) {
        uint32_t requestBegin = queryStartLocGm.GetValue(i);
        uint32_t requestLen = queryLensGm.GetValue(i);
        uint32_t intersectionBegin = MAX(requestBegin, shardBegin);
        uint32_t intersectionEnd = MIN(requestBegin + requestLen, shardEnd);
        uint32_t localQueryLen =
            intersectionEnd > intersectionBegin ? intersectionEnd - intersectionBegin : 0;
        localQueryStartLocGm.SetValue(i, localQueryLen ? intersectionBegin - shardBegin : 0);
        localQueryLensGm.SetValue(i, localQueryLen);
        localCachedLensGm.SetValue(
            i, cachedLensGm.GetValue(i) + (localQueryLen ? intersectionBegin - requestBegin : 0));
    }
    for (uint32_t i = GetBlockIdx(); i < localTokenCapacity; i += GetBlockNum()) {
        localSlotMappingGm.SetValue(i, i);
    }
    for (uint32_t i = 0; i < batch; i += 16) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(localQueryStartLocGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(localQueryLensGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(localCachedLensGm[i]);
    }
    for (uint32_t i = 0; i < localTokenCapacity; i += 16) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(localSlotMappingGm[i]);
    }
}
#endif
