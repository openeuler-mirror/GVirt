/* Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved. */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

template <bool FromPeers>
__aicore__ inline void ExpandPoolTopk(GlobalTensor<uint32_t> *inputs, GM_ADDR positions,
                                      GM_ADDR output, GM_ADDR identity, uint32_t rows,
                                      uint32_t capacity, uint32_t end0, uint32_t end1,
                                      uint32_t end2, uint32_t end3, uint32_t end4, uint32_t end5,
                                      uint32_t end6)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    GlobalTensor<uint32_t> dest, seq;
    GlobalTensor<int64_t> pos;
    dest.SetGlobalBuffer((__gm__ uint32_t *)output);
    seq.SetGlobalBuffer((__gm__ uint32_t *)identity);
    pos.SetGlobalBuffer((__gm__ int64_t *)positions);
    LocalTensor<uint32_t> pools(TPosition::VECCALC, 0, 512);
    LocalTensor<uint32_t> offsets(TPosition::VECCALC, 2048, 2048);
    LocalTensor<int32_t> rem(TPosition::VECCALC, 10240, 2048);
    LocalTensor<int32_t> expanded(TPosition::VECCALC, 18432, 2176);
    DataCopy(rem.ReinterpretCast<uint32_t>(), seq, 2048);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ShiftRight(offsets, rem.ReinterpretCast<uint32_t>(), uint32_t(2), uint64_t(64), uint8_t(32),
               UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();
    Muls(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), int32_t(4), 2048);
    PipeBarrier<PIPE_V>();
    Sub(rem, rem, offsets.ReinterpretCast<int32_t>(), 2048);
    const uint32_t ends[7] = {end0, end1, end2, end3, end4, end5, end6};
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    const uint32_t blocks = GetBlockNum();
    for (uint32_t row = GetBlockIdx(); row < rows; row += blocks) {
        uint32_t rank = 0, begin = 0;
        for (uint32_t r = 0; r < 7; ++r) {
            if (row >= ends[r]) {
                rank = r + 1;
                begin = ends[r];
            }
        }
        if constexpr (FromPeers) {
            DataCopy(pools, inputs[rank][uint64_t(row - begin) * 512], 512);
        } else {
            DataCopy(pools, inputs[0][(uint64_t(rank) * capacity + row - begin) * 512], 512);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate(expanded[2048], int32_t(-1), 128);
        PipeBarrier<PIPE_V>();
        Gather(expanded.ReinterpretCast<uint32_t>(), pools, offsets, 0, 2048);
        PipeBarrier<PIPE_V>();
        Muls(expanded, expanded, int32_t(4), 2048);
        PipeBarrier<PIPE_V>();
        Add(expanded, expanded, rem, 2048);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const int32_t length = pos.GetValue(row) + 1;
        int32_t tailStart = (length / 4) * 4;
        uint32_t col = MIN(tailStart, 2048);
        int32_t count = length - tailStart;
        for (uint32_t t = 0; t < 3; ++t) {
            expanded.SetValue(col + t, t < count ? tailStart + t : -1);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(dest[(uint64_t)row * 2176], expanded.ReinterpretCast<uint32_t>(), 2176);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}
