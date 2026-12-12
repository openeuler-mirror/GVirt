/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY of even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once
#include "kernel_macro.h"

// Cross-core ring-sync helper: producer signals "next", consumer spins on
// "prev" so online-softmax updates chain correctly when consecutive KV tiles
// land on different cores. Instantiate as a member, Init(sync) in the kernel's
// Init(), then SetNextCore()/WaitPrevCore()/ResetPrevCore() as needed.
template <typename Dtype>
class RingSync
{
public:
    // Raw __gm__ pointer members, re-viewed via GmView at the DataCopyPad call
    // sites (the GM position is type-level either way).
    __gm__ int32_t *setNextSync;
    __gm__ int32_t *waitPrevSync;
    int blockIdx;
    int subBlockIdx;
    int nextBlockIdx;
    int prevBlockIdx;
    uint32_t setNextGeneration;
    uint32_t waitPrevGeneration;

    __aicore__ inline void Init(GM_ADDR sync)
    {
        // Consumers are MIX kernels (flash_attention/flash_mla_v2/flash_cxa,
        // MIX_AIC_1_2): block_idx/block_num stay raw CCE builtins. The AscendC
        // block-id API flattens subblocks on the AIV while the AIC sees the raw
        // value, so swapping them desynchronizes the cross-core chain;
        // GetSubBlockIdx is 1:1 with get_subblockid (both return the raw id).
        blockIdx = block_idx;
        subBlockIdx = GetSubBlockIdx();
        nextBlockIdx = (blockIdx + 1) % block_num;
        prevBlockIdx = blockIdx == 0 ? (block_num - 1) : (blockIdx - 1);
        setNextGeneration = 1;
        waitPrevGeneration = 1;
        setNextSync = (__gm__ int32_t *)sync + blockIdx * 2 + subBlockIdx;
        waitPrevSync = (__gm__ int32_t *)sync + prevBlockIdx * 2 + subBlockIdx;
    }

    __aicore__ inline void SetNextCore()
    {
        // The 4B scalar borrows the host kernel's UB offset 0 window; SetValue is
        // an S-pipe store, hence the S->MTE3 sync before the copy. The 4B
        // DataCopyPad stays inline: both MIX sides parse this header.
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u set block%d subblock%u %u\n", blockIdx, subBlockIdx,
                   nextBlockIdx, subBlockIdx, setNextGeneration);
        val.SetValue(0, (int32_t)setNextGeneration);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        // GmView is unguarded in kernel_macro.h (visible to the cube pass too).
        DataCopyPad(GmView(setNextSync), val, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0));
        PipeBarrier<PIPE_ALL>();
        setNextGeneration++;
    }

    __aicore__ inline void WaitPrevCore()
    {
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u wait block%d subblock%u %u\n", blockIdx, subBlockIdx,
                   prevBlockIdx, subBlockIdx, waitPrevGeneration);
        // Spin/poll read: raw deref, ordered by the in-loop MTE2_S pair.
        // Measured -1~-3% vs GetValue on small collectives, neutral at large
        // shapes.
        do {
            DataCopyPad(val, GmView(waitPrevSync), DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0),
                        DataCopyPadExtParams<int32_t>());
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } while (*(reinterpret_cast<__ubuf__ int32_t *>(val.GetPhyAddr())) < waitPrevGeneration);
        waitPrevGeneration++;
    }

    __aicore__ inline void ResetPrevCore()
    {
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u reset block%d subblock%u\n", blockIdx, subBlockIdx,
                   prevBlockIdx, subBlockIdx);
        val.SetValue(0, 0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(GmView(waitPrevSync), val, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0));
    }
};
