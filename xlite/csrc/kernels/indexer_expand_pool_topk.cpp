/* Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved. */
#include "indexer_expand_pool_topk.h"

extern "C" __global__ __aicore__ void indexer_expand_pool_topk(
    GM_ADDR input, GM_ADDR positions, GM_ADDR output, GM_ADDR identity, uint32_t rows,
    uint32_t capacity, uint32_t end0, uint32_t end1, uint32_t end2, uint32_t end3, uint32_t end4,
    uint32_t end5, uint32_t end6)
{
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer((__gm__ uint32_t *)input);
    ExpandPoolTopk<false>(&source, positions, output, identity, rows, capacity, end0, end1, end2,
                          end3, end4, end5, end6);
#endif
}
