/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
extern "C" __global__ __aicore__ void dsa_cp_gather_metadata(
    GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR groupQueryStartLoc,
    GM_ADDR groupQueryLens, GM_ADDR groupCachedLens, GM_ADDR groupRequestIds, uint32_t batch,
    uint32_t groupBegin, uint32_t groupEnd)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    SetAtomicNone();
    const uint32_t groupLen = groupEnd - groupBegin;
    // GM views of the metadata arrays, bound once at entry; scalar accesses go
    // through GetValue/SetValue, which lower to the same __gm__ dereferences
    // as the legacy raw pointer arithmetic.
    GlobalTensor<int32_t> queryStartLocGm;
    queryStartLocGm.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
    GlobalTensor<int32_t> queryLensGm;
    queryLensGm.SetGlobalBuffer((__gm__ int32_t *)queryLens);
    GlobalTensor<int32_t> cachedLensGm;
    cachedLensGm.SetGlobalBuffer((__gm__ int32_t *)cachedLens);
    GlobalTensor<int32_t> groupQueryStartLocGm;
    groupQueryStartLocGm.SetGlobalBuffer((__gm__ int32_t *)groupQueryStartLoc);
    GlobalTensor<int32_t> groupQueryLensGm;
    groupQueryLensGm.SetGlobalBuffer((__gm__ int32_t *)groupQueryLens);
    GlobalTensor<int32_t> groupCachedLensGm;
    groupCachedLensGm.SetGlobalBuffer((__gm__ int32_t *)groupCachedLens);
    GlobalTensor<int32_t> groupRequestIdsGm;
    groupRequestIdsGm.SetGlobalBuffer((__gm__ int32_t *)groupRequestIds);
    // One vector core owns the small metadata arrays, including their cache
    // lines. The view passed to DataCacheCleanAndInvalid keeps the exact
    // legacy dcci address and SINGLE_CACHE_LINE mode (the 2-arg intrinsic the
    // old kernel_macro.h wrapper emitted).
    for (uint32_t i = 0; i < batch; i += 8) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(queryStartLocGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(queryLensGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(cachedLensGm[i]);
    }
    for (uint32_t request = 0; request < batch; ++request) {
        uint32_t requestBegin = queryStartLocGm.GetValue(request);
        uint32_t requestLen = queryLensGm.GetValue(request);
        uint32_t intersectionBegin = MAX(requestBegin, groupBegin);
        uint32_t intersectionEnd = MIN(requestBegin + requestLen, groupEnd);
        for (uint32_t query = intersectionBegin; query < intersectionEnd; ++query) {
            uint32_t row = query - groupBegin;
            groupQueryStartLocGm.SetValue(row, row);
            groupQueryLensGm.SetValue(row, 1);
            // A query's prefix includes earlier tokens in this prefill chunk.
            groupCachedLensGm.SetValue(row, cachedLensGm.GetValue(request) + query - requestBegin);
            groupRequestIdsGm.SetValue(row, request);
        }
    }
    for (uint32_t i = 0; i < groupLen; i += 8) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(groupQueryStartLocGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(groupQueryLensGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(groupCachedLensGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(groupRequestIdsGm[i]);
    }
    PipeBarrier<PIPE_ALL>();
}
#endif
