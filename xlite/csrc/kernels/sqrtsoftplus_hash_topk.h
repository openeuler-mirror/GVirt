/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

// #define XLITE_KERNEL_DEBUG
#include "debug.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
constexpr uint64_t SORT_RESULT_BLOCK_SIZE = SORT_BLOCK_SIZE * 2;
constexpr uint32_t BIT_SIZE_OF_U32 = 32;
// Max input_ids prefetched into UB per batch. The S-pipe reads inputIdsArr directly; a fresh
// batch is DMA'd when the window slides past baseInputIdsIdx + HASH_INPUT_IDS_BATCH. Caps UB.
constexpr uint32_t HASH_INPUT_IDS_BATCH = 256;

// V4 MoE gate, sqrtsoftplus only (the part below the matmul):
//   scores = sqrt(softplus(scores));  original = scores;  if bias: scores += bias
//   indices = hash ? tid2eid[input_ids] : scores.topk(K)[1]   # bias steers topk only
//   weights = original.gather(indices);  weights /= sum;  weights *= route_scale
// Outputs: w = sparse [M,N] (K nonzero slots, rest 0); r = [M,N] BIT1 bitmap (N bits -> N/32).
// indicesTopK is INTERNAL — drives the sparse write + bitmap, never DMA'd to GM.
template <typename Dtype>
class SqrtsoftplusHashTopK
{
public:
    __aicore__ inline SqrtsoftplusHashTopK() = default;

    __aicore__ inline void Init(GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, GM_ADDR inputIds,
                                GM_ADDR tid2eid, GM_ADDR outWeights, GM_ADDR routingMap,
                                GM_ADDR routingTable, float scale, uint32_t numTokens,
                                uint32_t numRoutedExperts, uint32_t numPhysicalExperts,
                                uint32_t numRows, uint32_t topK, uint8_t hash)
    {
        set_mask_norm();
        // Raw __gm__ members (baseline storage form): the tensor views are
        // pinned at each use site via GmView so the position stays type-level.
        this->scoresGm = reinterpret_cast<__gm__ Dtype *>(scores);
        this->indicesGm = reinterpret_cast<__gm__ uint32_t *>(indices);
        // Null-bias detection reads the raw member: a null GM_ADDR leaves the
        // __gm__ pointer null; the DMA uses the GmView(biasGm) view.
        this->biasGm = reinterpret_cast<__gm__ float *>(bias);
        this->inputIdsGm = reinterpret_cast<__gm__ uint32_t *>(inputIds);
        this->tid2eidGm = reinterpret_cast<__gm__ uint32_t *>(tid2eid);
        this->outWeightsGm = reinterpret_cast<__gm__ Dtype *>(outWeights);
        this->routingMapBytesGm = reinterpret_cast<__gm__ uint8_t *>(routingMap);
        // EPLB: routingTable [numRows, nRoutedExperts] int32 logical->physical table; token
        // row t scatters through table[t % numRows] (replica rotation baked in). Null = no
        // remap. hash mode's tid2eid experts are logical ids too and remap the same way.
        this->eplb = routingTable != nullptr;
        if (this->eplb) {
            this->routingTableGm = reinterpret_cast<__gm__ uint32_t *>(routingTable);
        }
        this->numRows = numRows;
        this->nOut = this->eplb ? numPhysicalExperts : nRoutedExperts;

        this->nTokens = numTokens;
        this->nRoutedExperts = numRoutedExperts;
        this->topK = topK;
        this->hash = hash;
        this->scale = scale;
        this->calcRepeat = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);
        this->calcRepeatOut = DIV_ROUND_UP(nOut, VECTOR_MAX_NUM_OF_FP32);
        // SelectTopK() 4-way merges via vmrgsort4 and derives its tail length as `nBlocks - 4`.
        // With fewer than 4 * SORT_BLOCK_SIZE routed experts that uint64 subtraction underflows and
        // the tail loop walks `addrArray[1] = sortTmp + i * SORT_RESULT_BLOCK_SIZE` far out of
        // bounds. Pad the sort width up and size every sort-touched buffer for it. Mirrors the fix
        // already in sigmoid_topk.h.
        this->nSortScores = MAX(numRoutedExperts, (uint32_t)(4 * SORT_BLOCK_SIZE));

        uint32_t padN = ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t sortPadN = ROUND_UP(nSortScores, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        // indicesIn is DMA'd as nRoutedExperts entries but consumed as nSortScores sort keys, and
        // calc feeds vbitsort at the padded width. nSortScores >= nRoutedExperts, so padSortN >=
        // padN, and they are equal for every nRoutedExperts >= 4 * SORT_BLOCK_SIZE: existing shapes
        // (256/384 routed experts) keep their exact UB layout.
        uint32_t padSortN = MAX(padN, sortPadN);
        uint32_t padNDtype =
            ROUND_UP(nRoutedExperts, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        // EPLB: output-side buffers are physical-slot wide (nOut), not logical.
        uint32_t padOut = ROUND_UP(nOut, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t padNDtypeOut = ROUND_UP(nOut, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        // topK bufs padded to a full 256B block (ReduceSum/vbrcb/vreducev2 assume block-aligned).
        uint32_t padK = ROUND_UP(topK, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint64_t off = 0;
        // INPUT: MTE2 fills scoresInTmp[curr] (Dtype, ping-pong); V relays into the SINGLE fp32
        // scoresIn (V-private, no MTE touch). bias + identity indices copied ONCE at Run start.
        // Raw __ubuf__ members (baseline storage form): `off` byte addresses accumulate from 0;
        // the views are pinned at each use site via UbView so the tensor position stays
        // compile-time. The *Elems members carry the element counts for those bindings.
        this->dtypeBufElems = padNDtype / sizeof(Dtype);
        this->fp32BufElems = padN / sizeof(float);
        this->sortBufElems = padSortN / sizeof(float);
        this->sortTmpElems = 2 * padSortN / sizeof(float);
        this->tid2eidRowElems = padK / sizeof(uint32_t);
        // EPLB: output-side element counts (logical width when unbound).
        this->outBufElems = padOut / sizeof(float);
        this->dtypeOutElems = padNDtypeOut / sizeof(Dtype);
        scoresInTmpUb[0] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += padNDtype;
        scoresInTmpUb[1] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += padNDtype;
        scoresInUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += padN;
        biasInUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);  // shared across tokens
        off += padN;
        indicesInUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);  // identity 0..N-1
        off += padSortN;
        tid2eidRowUb[0] =
            reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);  // hash: [topK] row, ping-pong
        off += padK;
        tid2eidRowUb[1] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padK;
        inputIdsArrUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);  // hash: window
        off += ROUND_UP(HASH_INPUT_IDS_BATCH * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);
        calcUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += padSortN;
        calcUnbiasedUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += padN;
        reduceTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        sortTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 2 * padSortN;
        sortMrgTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 2 * padSortN;
        // COMPUTE (single, V/S-private; slot-reuse hazard handled at OUTPUT DMA stage).
        weightsTopKUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        indicesTopKUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        weightsSparseUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += padOut;
        routingMapUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padOut;
        // OUTPUT DMA staging (ping-pong): V relays compute -> [curr], MTE3 drains to GM.
        weightsOutUb[0] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += padNDtypeOut;
        weightsOutUb[1] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += padNDtypeOut;
        routingMapOutUb[0] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padOut;
        routingMapOutUb[1] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padOut;
        // EPLB table row (logical width), ping-pong; S<->MTE2 ID4+curr ring.
        tableRowUb[0] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padN;
        tableRowUb[1] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padN;
        // GatherMask pattern-form src0 (sortMrgTmp) invariant: keep the whole
        // layout below the guard line — see UB_GATHERMASK_GUARD in kernel_macro.h.
        assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);
    }

    __aicore__ inline void Run()
    {
        SetAtomicNone();
        // Mask state: the retained raw vreducev2-based GatherMask and the
        // kernel_macro.h ReduceSum/SetMask helpers do not self-manage the mask
        // register (the Level-0 Muls/Div below also depend on the pinned full
        // mask), so the global mask init stays.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        // Copy identity indices + bias ONCE (shared across tokens); fence into V before the loop.
        DataCopyPad(UbView(indicesInUb, sortBufElems), GmView(indicesGm),
                    DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        if (biasGm != nullptr) {
            DataCopyPad(UbView(biasInUb, fp32BufElems), GmView(biasGm),
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(float)), 0, 0, 0),
                        DataCopyPadExtParams<float>());
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        InitSortTail();

        // Pre-arm the ping-pong slot-free flags so the first token's wait doesn't hang.
        //   scores : V<->MTE2 ID0+curr.   output : V<->MTE3 ID0+curr.
        //   tid2eid (hash) : V<->MTE2 ID2+curr (distinct track from scores).
        //   routingTable row (EPLB) : S<->MTE2 ID4+curr (MTE2 fills, S reads in FillRoutingMap).
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        if (hash) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }
        if (eplb) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID5);
        }

        int curr = 0;
        for (int tokenIdx = block_idx; tokenIdx < (int)nTokens; tokenIdx += block_num) {
            FetchInputs(tokenIdx, curr);
            CalcScores();
            if (hash) {
                GatherWeights();
            } else {
                SelectTopK();
            }
            NormalizeAndScale();
            FillRoutingMap(curr);
            StageOut(curr);
            CopyOut(tokenIdx, curr);
            curr = 1 - curr;
        }

        // Drain the last token's slot-release sets (no next waiter) so counting flags don't leak
        // +1 into the next launch.
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (hash) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }
        if (eplb) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // MTE2 fills scoresInTmp[curr] (Dtype) + relays into fp32 scoresIn (V). hash: also reads
    // inputId (S) -> DMAs the tid2eid row into tid2eidRow[curr] (ping-pong) -> relays into
    // indicesTopK (V). Flag tracks (independent, one counting-semaphore each):
    //   scores:   V->MTE2 ID0+curr (slot free) / MTE2->V ID0+curr (filled).
    //   tid2eid:  V->MTE2 ID2+curr (slot free) / MTE2->V ID2+curr (landed).
    //   addr:     S->MTE2 ID1 — MTE2 must see the S-computed GM row base before the DMA.
    __aicore__ inline void CopyIn(int tokenIdx, int curr)
    {
        // --- scores ---
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        DataCopyPad(UbView(scoresInTmpUb[curr], dtypeBufElems),
                    GmView(scoresGm + (uint64_t)tokenIdx * nRoutedExperts),
                    DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                    DataCopyPadExtParams<Dtype>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        // --- routingTable row (EPLB) ---
        if (eplb) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID4 + curr);
            DataCopyPad(
                UbView(tableRowUb[curr], fp32BufElems),
                GmView(routingTableGm + (uint64_t)(tokenIdx % numRows) * nRoutedExperts),
                DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t)), 0, 0, 0),
                DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_S>(EVENT_ID4 + curr);
        }
        // --- tid2eid (hash) ---
        if (hash) {
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; PrefetchInputIds' MTE2_S pair orders the batch DMA.
            uint32_t inputId = *(inputIdsArrUb + (uint32_t)(tokenIdx - baseInputIdsIdx));
            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);  // addr ready
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);  // tid2eidRow[curr] free
            // topK*4 (e.g. 6 -> 24B) is not 32B-aligned: the uint32-bound
            // DataCopyPad falls to the b32 primitive — same bytes as the
            // original b16-even-byte fallback (device-verified bit-identical).
            DataCopyPad(UbView(tid2eidRowUb[curr], tid2eidRowElems),
                        GmView(tid2eidGm + (uint64_t)inputId * topK),
                        DataCopyExtParams(1, (uint32_t)(topK * sizeof(uint32_t)), 0, 0, 0),
                        DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
        }
        // --- scores relay (V) ---
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        if constexpr (std::is_same<Dtype, float>::value) {
            DataCopy(
                UbView(scoresInUb, fp32BufElems), UbView(scoresInTmpUb[curr], dtypeBufElems),
                DataCopyParams(
                    1, (uint16_t)DIV_ROUND_UP(nRoutedExperts * sizeof(float), BLOCK_SIZE), 0, 0));
        } else {
            // Up-convert the bf16 row to fp32 (shared helper; the envelope
            // covers calcRepeat*64 lanes).
            ConvertInput(UbView(scoresInUb, fp32BufElems),
                         UbView(scoresInTmpUb[curr], dtypeBufElems), (uint16_t)calcRepeat);
        }
        // --- tid2eid relay (V, hash) ---
        if (hash) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
            DataCopy(UbView(indicesTopKUb, VECTOR_MAX_NUM_OF_FP32),
                     UbView(tid2eidRowUb[curr], tid2eidRowElems),
                     DataCopyParams(1, (uint16_t)DIV_ROUND_UP(topK * sizeof(uint32_t), BLOCK_SIZE),
                                    0, 0));
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
    }

    // calc = sqrt(softplus(scoresIn));  calc_unbiased = sqrt(softplus) (pre-bias, for gather);
    // if bias: calc = calc_unbiased + bias. Numerically-stable softplus = max(x,0) +
    // log(1+exp(-|x|)).
    __aicore__ inline void CalcScores()
    {
        // Constant-position views over the raw UB members (the function body
        // below reads exactly like the raw-pointer baseline).
        LocalTensor<float> calc = UbView(calcUb, sortBufElems);
        LocalTensor<float> scoresIn = UbView(scoresInUb, fp32BufElems);
        LocalTensor<float> sortTmp = UbView(sortTmpUb, sortTmpElems);
        LocalTensor<float> calcUnbiased = UbView(calcUnbiasedUb, fp32BufElems);
        LocalTensor<float> biasIn = UbView(biasInUb, fp32BufElems);
        // Level-0 isSetMask=false: env was calcRepeat * 64 lanes, an exact full
        // repeat envelope, so the entry-pinned full mask + calcRepeat repeats
        // covers the identical lanes without the count form's per-call mask
        // dance.
        Abs<float, false>(calc, scoresIn, (uint64_t)-1, (uint8_t)calcRepeat,
                          UnaryRepeatParams(1, 1, 8, 8));  // |x|
        PipeBarrier<PIPE_V>();
        Muls<float, false>(calc, calc, float(-1), (uint64_t)-1, (uint8_t)calcRepeat,
                           UnaryRepeatParams(1, 1, 8, 8));  // -|x|
        PipeBarrier<PIPE_V>();
        Exp<float, false>(calc, calc, (uint64_t)-1, (uint8_t)calcRepeat,
                          UnaryRepeatParams(1, 1, 8, 8));  // exp(-|x|)
        PipeBarrier<PIPE_V>();
        Adds<float, false>(calc, calc, float(1), (uint64_t)-1, (uint8_t)calcRepeat,
                           UnaryRepeatParams(1, 1, 8, 8));  // 1 + exp(-|x|)
        PipeBarrier<PIPE_V>();
        Ln<float, false>(calc, calc, (uint64_t)-1, (uint8_t)calcRepeat,
                         UnaryRepeatParams(1, 1, 8, 8));  // log(1+exp(-|x|))
        PipeBarrier<PIPE_V>();
        Relu<float, false>(sortTmp, scoresIn, (uint64_t)-1, (uint8_t)calcRepeat,
                           UnaryRepeatParams(1, 1, 8, 8));  // max(x,0)
        PipeBarrier<PIPE_V>();
        Add<float, false>(calc, calc, sortTmp, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));  // softplus
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(calcUnbiased, calc, (uint64_t)-1, (uint8_t)calcRepeat,
                           UnaryRepeatParams(1, 1, 8, 8));  // original = sqrt(softplus)
        PipeBarrier<PIPE_V>();
        if (biasGm != nullptr) {
            Add<float, false>(calc, calcUnbiased, biasIn, (uint64_t)-1, (uint8_t)calcRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));  // biased
            PipeBarrier<PIPE_V>();
        }
    }

    // vmrgsort4 always merges 4 * SORT_BLOCK_SIZE lanes, so the sort width is padded up to
    // nSortScores. indicesIn is the sort key vector and is DMA'd once for nRoutedExperts entries,
    // so zero the padding lanes here (one-time). index 0 duplicates a real expert but can never be
    // selected, because PadCalcTail() pins its score to FLOAT_MIN, which always sorts last -- so it
    // also never reaches GatherWeights' vgather into calc_unbiased.
    __aicore__ inline void InitSortTail()
    {
        // Early-returns when no padding (nRoutedExperts >= 4 * SORT_BLOCK_SIZE): the loop body
        // and its PIPE_ALL fence are only needed when sort-width padding exists.
        if (nSortScores <= nRoutedExperts) {
            return;
        }
        for (uint32_t i = nRoutedExperts; i < nSortScores; i++) {
            indicesInUb[i] = 0;
        }
        // S-pipe scalar stores must be fenced before the V-pipe sort reads them; PIPE_V is V-only.
        PipeBarrier<PIPE_ALL>();
    }

    // CalcScores() rewrites calc every token over calcRepeat = DIV_ROUND_UP(nRoutedExperts,
    // VECTOR_MAX_NUM_OF_FP32) repeats, which can reach past nRoutedExperts yet never covers the
    // whole padded width, so the padding lanes are re-pinned per token. FLOAT_MIN (finite
    // -3.4e38) rather than -inf keeps vbitsort's bitwise ordering well defined, matching the
    // convention in topk.h / sigmoid_topk.h. sqrtsoftplus + bias is bounded well above it.
    // Early-returns for every nRoutedExperts >= 4 * SORT_BLOCK_SIZE: no cost on existing shapes.
    __aicore__ inline void PadCalcTail()
    {
        if (nSortScores <= nRoutedExperts) {
            return;
        }
        // Fence CalcScores()'s V-pipe writes first. When calcRepeat * VECTOR_MAX_NUM_OF_FP32
        // reaches past nRoutedExperts (e.g. 96 experts -> 2 repeats -> 128 lanes), those V writes
        // overlap the padding lanes: without this barrier the S-pipe stores below can retire
        // before them and be overwritten with in-flight garbage, silently polluting topK.
        PipeBarrier<PIPE_ALL>();
        // FLOAT_MIN is a double literal and aicore forbids double conversions:
        // materialize it as a float local before the tail-fill stores.
        const float tailFill = FLOAT_MIN;
        for (uint32_t i = nRoutedExperts; i < nSortScores; i++) {
            calcUb[i] = tailFill;
        }
        PipeBarrier<PIPE_ALL>();
    }

    // All copy/DMA for one token. PrefetchInputIds must run before CopyIn (CopyIn's hash half reads
    // inputIdsArr via S, gated by PrefetchInputIds's MTE2->S).
    __aicore__ inline void FetchInputs(int tokenIdx, int curr)
    {
        if (hash) {
            PrefetchInputIds(tokenIdx);
        }
        CopyIn(tokenIdx, curr);
    }

    // hash: batch-prefetch input_ids into UB (rope window pattern). No-op inside the loaded window;
    // slides past baseInputIdsIdx + BATCH -> next batch (tail-clamped) DMA'd in one shot.
    // MTE2 batch DMA <-> S scalar read, on S<->MTE2 ID0 (distinct from CopyIn's MTE2<->V).
    __aicore__ inline void PrefetchInputIds(int tokenIdx)
    {
        if (baseInputIdsIdx != -1 && tokenIdx < baseInputIdsIdx + (int)HASH_INPUT_IDS_BATCH) {
            return;
        }
        int remain = HASH_INPUT_IDS_BATCH;
        if (tokenIdx + remain > (int)nTokens) {
            remain = nTokens - tokenIdx;
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        DataCopyPad(UbView(inputIdsArrUb, HASH_INPUT_IDS_BATCH),
                    GmView(inputIdsGm + (uint64_t)tokenIdx),
                    DataCopyExtParams(1, (uint32_t)(remain * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        baseInputIdsIdx = tokenIdx;
    }

    // indicesTopK = biased.topk(K); gather original (calc_unbiased) weights. Multi-block merge
    // via vmrgsort4 (arbitrary N; N=256 -> tailLen=4).
    __aicore__ inline void SelectTopK()
    {
        // Constant-position views over the raw UB members.
        LocalTensor<float> sortTmp = UbView(sortTmpUb, sortTmpElems);
        LocalTensor<float> sortMrgTmp = UbView(sortMrgTmpUb, sortTmpElems);
        LocalTensor<uint32_t> indicesTopK = UbView(indicesTopKUb, VECTOR_MAX_NUM_OF_FP32);
        // Re-pin the padding lanes to FLOAT_MIN before sorting, else the merge
        // reads uninitialized lanes.
        PadCalcTail();
        Sort32(sortTmp, UbView(calcUb, sortBufElems), UbView(indicesInUb, sortBufElems),
               (int32_t)(nSortScores / SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();

        {
            MrgSortSrcList<float> srcList(sortTmp, sortTmp[(uint32_t)SORT_RESULT_BLOCK_SIZE],
                                          sortTmp[(uint32_t)(2 * SORT_RESULT_BLOCK_SIZE)],
                                          sortTmp[(uint32_t)(3 * SORT_RESULT_BLOCK_SIZE)]);
            const uint16_t elementLengths[4] = {
                static_cast<uint16_t>(SORT_BLOCK_SIZE), static_cast<uint16_t>(SORT_BLOCK_SIZE),
                static_cast<uint16_t>(SORT_BLOCK_SIZE), static_cast<uint16_t>(SORT_BLOCK_SIZE)};
            uint32_t sortedNum[4];
            MrgSort(sortMrgTmp, srcList, elementLengths, sortedNum, 0xF, 1);
        }
        PipeBarrier<PIPE_V>();

        // nSortScores >= 4 * SORT_BLOCK_SIZE by construction, so this can no longer underflow.
        // For every nRoutedExperts >= 4 * SORT_BLOCK_SIZE, nSortScores == nRoutedExperts and
        // tailLen is exactly what it used to be (256 -> 4, 384 -> 8); below that it clamps to 0 and
        // the loop is skipped, since the 4-way merge already covered the whole padded width.
        uint64_t nSortBlocks = nSortScores / SORT_BLOCK_SIZE;
        uint64_t tailLen = nSortBlocks > 4 ? nSortBlocks - 4 : 0;
        DataCopy(sortTmp, sortMrgTmp,
                 DataCopyParams(1,
                                (uint16_t)DIV_ROUND_UP(
                                    4 * SORT_RESULT_BLOCK_SIZE * sizeof(uint32_t), BLOCK_SIZE),
                                0, 0));
        PipeBarrier<PIPE_V>();
        for (int i = 4; i < 4 + tailLen; i++) {
            // Running result (i blocks) merged with the next block, two ways
            // valid: the unused ways bind same-address views (validBit masks
            // them off in hardware), their lengths are 0.
            MrgSortSrcList<float> srcList(sortTmp, sortTmp[(uint32_t)(i * SORT_RESULT_BLOCK_SIZE)],
                                          sortTmp, sortTmp);
            const uint16_t elementLengths[4] = {static_cast<uint16_t>(SORT_BLOCK_SIZE * i),
                                                static_cast<uint16_t>(SORT_BLOCK_SIZE), 0, 0};
            uint32_t sortedNum[4];
            MrgSort(sortMrgTmp, srcList, elementLengths, sortedNum, 0b11, 1);
            PipeBarrier<PIPE_V>();
            DataCopy(
                sortTmp, sortMrgTmp,
                DataCopyParams(1,
                               (uint16_t)DIV_ROUND_UP(
                                   (i + 1) * SORT_RESULT_BLOCK_SIZE * sizeof(uint32_t), BLOCK_SIZE),
                               0, 0));
            PipeBarrier<PIPE_V>();
        }

        // top-K indices (pattern 2 = index payload), then gather original weights.
        // Pattern 2 (odd lanes) extracts the topK index payload from the fully
        // merged (score, index) run under the pinned full mask; both fork paths
        // exit with the ambient at the full mask and keep the dense dst (see
        // kernel_macro.h: KmGatherMask / KmGatherMaskDintlv).
#if defined(__DAV_C220_VEC__)
        KmGatherMask(indicesTopK, sortMrgTmp.ReinterpretCast<uint32_t>(), (uint8_t)2,
                     GatherMaskParams(1, 1, 8, 0));
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<false, true>(nullptr, indicesTopKUb, (__ubuf__ uint32_t *)sortMrgTmpUb,
                                        1);
#endif
        PipeBarrier<PIPE_V>();
        GatherWeights();
    }

    // vmuls(idx * 4) -> byte offset; vgather original weights (calc_unbiased) into weightsTopK.
    // NB: this vmuls takes an INT scalar (byte-offset multiply), so pass bare `4` — NOT 4.0f
    // (vmuls rejects a float: "need type 'int'"), NOT (float)sizeof(uint32_t) (aicore forbids the
    // runtime unsigned->float cast).
    __aicore__ inline void GatherWeights()
    {
        // srcBlkStride=0 keeps the non-canonical stride: the 8 source blocks of
        // the repeat re-read the same 32B block (indices repeat every 8 lanes);
        // Level-2 would normalize the stride and change behavior, so pass
        // Level-0 with the original strides. isSetMask=false reads the pinned
        // full window (Run's entry pin; the KmGatherMask above is the
        // deprecated 1:1 form with zero register side effects).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls<int32_t, false>(
            UbView(sortMrgTmpUb, sortTmpElems).template ReinterpretCast<int32_t>(),
            UbView(indicesTopKUb, VECTOR_MAX_NUM_OF_FP32).template ReinterpretCast<int32_t>(),
            (int32_t)4, fullMask, 1, UnaryRepeatParams(1, 0, 0, 0));
        PipeBarrier<PIPE_V>();
        // Gather Level-0: src binds the u32 view of calc_unbiased at the same
        // address; the mask counts elements (64 = full-mask repeat=1);
        // dstRepStride=0 is inert at repeat=1.
        Gather(UbView(weightsTopKUb, VECTOR_MAX_NUM_OF_FP32).template ReinterpretCast<uint32_t>(),
               UbView(calcUnbiasedUb, fp32BufElems).template ReinterpretCast<uint32_t>(),
               UbView(sortMrgTmpUb, sortTmpElems).template ReinterpretCast<uint32_t>(), 0,
               (uint64_t)VECTOR_MAX_NUM_OF_FP32, 1, 0);
        PipeBarrier<PIPE_V>();
    }

    // weightsTopK /= sum; *= scale. The V->S release lives in FillRoutingMap, right after
    // its zeroing Duplicates — SetFlag fences only prior V issues, so it must follow them.
    __aicore__ inline void NormalizeAndScale()
    {
        // Constant-position views over the raw UB members.
        LocalTensor<float> weightsTopK = UbView(weightsTopKUb, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> reduceTmp = UbView(reduceTmpUb, VECTOR_MAX_NUM_OF_FP32);
        // kernel_macro.h ReduceSum tree-reduction helper.
        ReduceSum(reduceTmpUb, weightsTopKUb, topK);
        Brcb(reduceTmp.ReinterpretCast<uint32_t>(), reduceTmp.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        // src1 stride (0, 0) broadcasts reduceTmp[0..7] per 32B block; Level-0
        // keeps the non-canonical stride (same rationale as the vmuls above).
        // Both calls read the pinned full window instead of re-emitting it:
        // nothing between the entry pin (or GatherMask's explicit restore) and
        // here re-programs the mask register (ReduceSum's trailing ResetMask and
        // the Brcb above both leave it full).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Div<float, false>(weightsTopK, weightsTopK, reduceTmp, fullMask, 1,
                          BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        PipeBarrier<PIPE_V>();
        // Level-0 isSetMask=false: count 64 is one full repeat, so the pinned
        // full mask covers the identical lanes.
        Muls<float, false>(weightsTopK, weightsTopK, scale, (uint64_t)-1, 1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    // Per-token bitmap zeroing must precede the V->S release: SetFlag fences only prior V
    // issues, and bitmapSet is an S-pipe RMW that otherwise merges stale residue (issue #61).
    __aicore__ inline void FillRoutingMap(int curr)
    {
        // The count envelope (calcRepeatOut*64 lanes) covers the whole
        // weightsSparse buffer exactly (calcRepeatOut*64*4 == padOut).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<float, false>(UbView(weightsSparseUb, outBufElems), float(0), fullMask,
                                (uint8_t)calcRepeatOut, (uint16_t)1, (uint8_t)8);
        Duplicate<uint32_t, false>(UbView(routingMapUb, outBufElems), uint32_t(0), fullMask, 1,
                                   (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (eplb) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID4 + curr);
        }
        for (int i = 0; i < (int)topK; ++i) {
            // Raw UB derefs: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S wait above orders the topk results.
            uint32_t idx = *(indicesTopKUb + (uint32_t)i);
            if (eplb) {
                idx = tableRowUb[curr][idx];
                if (idx >= nOut) {
                    continue;
                }
            }
            // kernel_macro.h bitmapSet: retained raw-pointer helper (u64 bit set);
            // the raw __ubuf__ members feed it directly.
            bitmapSet((__ubuf__ uint64_t *)routingMapUb, idx);
            weightsSparseUb[idx] = *(weightsTopKUb + i);
        }
        if (eplb) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID4 + curr);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
    }

    // Relay compute -> [curr] ping-pong slot: bf16 via vconv, float/bitmap via copy_ubuf.
    // wait MTE3->V (slot drained), relay, set V->MTE3 (slot full).
    __aicore__ inline void StageOut(int curr)
    {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            // Down-convert the fp32 sparse weights to bf16 (round-to-nearest-even).
            ConvertOutput(UbView(weightsOutUb[curr], dtypeOutElems),
                          UbView(weightsSparseUb, outBufElems), (uint16_t)calcRepeatOut);
        } else {
            DataCopy(
                UbView(weightsOutUb[curr], dtypeOutElems), UbView(weightsSparseUb, outBufElems),
                DataCopyParams(1, (uint16_t)DIV_ROUND_UP(nOut * sizeof(float), BLOCK_SIZE), 0, 0));
        }
        DataCopy(
            UbView(routingMapOutUb[curr], outBufElems), UbView(routingMapUb, outBufElems),
            DataCopyParams(
                1, (uint16_t)DIV_ROUND_UP(nOut * sizeof(uint32_t) / BIT_SIZE_OF_U32, BLOCK_SIZE), 0,
                0));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
    }

    // DMA [curr] slot -> GM: w -> outWeightsGm + t*nOut (sparse [M,nOut]); r -> routingMapBytesGm
    // (BIT1, DIV_ROUND_UP(nOut,8)B rows). wait V->MTE3 (full), DMA, set MTE3->V (release).
    __aicore__ inline void CopyOut(int tokenIdx, int curr)
    {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
        DataCopyPad(GmView(outWeightsGm + (uint64_t)tokenIdx * nOut),
                    UbView(weightsOutUb[curr], dtypeOutElems),
                    DataCopyExtParams(1, (uint32_t)(nOut * sizeof(Dtype)), 0, 0, 0));
        // BIT1 rows are DIV_ROUND_UP(nOut, 8) bytes (272 experts -> 34B): the row stride is not
        // always a 4B multiple, so rows are addressed through the uint8 view (u32 element
        // indexing reaches every row only when nOut % 32 == 0).
        DataCopyPad(GmView(routingMapBytesGm + (uint64_t)tokenIdx * DIV_ROUND_UP(nOut, 8)),
                    UbView((__ubuf__ uint8_t *)routingMapOutUb[curr], DIV_ROUND_UP(nOut, 8)),
                    DataCopyExtParams(1, (uint32_t)DIV_ROUND_UP(nOut, 8), 0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
    }

private:
    uint32_t nTokens;
    uint32_t nRoutedExperts;
    uint32_t nOut;  // output slots: physical experts with EPLB, else nRoutedExperts
    uint32_t numRows;
    bool eplb;
    uint32_t nSortScores;  // nRoutedExperts padded up to >= 4 * SORT_BLOCK_SIZE for vmrgsort4
    uint32_t topK;
    uint8_t hash;
    float scale;
    int calcRepeat;
    int calcRepeatOut;         // repeat count over the physical output width
    int baseInputIdsIdx = -1;  // token idx where the loaded inputIds batch starts (-1=none)

    __gm__ Dtype *scoresGm;
    __gm__ uint32_t *indicesGm;
    __gm__ float *biasGm;
    __gm__ uint32_t *inputIdsGm;
    __gm__ uint32_t *tid2eidGm;
    __gm__ Dtype *outWeightsGm;
    __gm__ uint32_t *routingTableGm;    // EPLB
    __gm__ uint8_t *routingMapBytesGm;  // EPLB: uint8 view; bitmap rows are byte-strided

    // Raw UB slots (baseline storage form). The AscendC call surface goes
    // through constant-position UbView bindings at the use sites; the int32 /
    // uint32 semantics of Gather/Brcb/Muls are served by inline
    // ReinterpretCast views at the call sites, and the retained raw
    // kernel_macro.h helpers (bitmapSet) consume the raw pointers directly.
    __ubuf__ Dtype *scoresInTmpUb[2];  // MTE2 DMA-in, ping-pong (Dtype, matches GM)
    __ubuf__ float *scoresInUb;        // V's fp32 compute buf, single (CopyIn relays into it)
    __ubuf__ float *biasInUb;
    __ubuf__ uint32_t *indicesInUb;
    __ubuf__ uint32_t *tid2eidRowUb[2];  // hash: [topK] row, ping-pong
    __ubuf__ uint32_t *inputIdsArrUb;    // hash: prefetched input_ids window
    __ubuf__ float *calcUb;
    __ubuf__ float *calcUnbiasedUb;
    __ubuf__ float *reduceTmpUb;
    __ubuf__ float *sortTmpUb;
    __ubuf__ float *sortMrgTmpUb;
    __ubuf__ float *weightsTopKUb;  // compute, single ([topK] fp32, normalized+scaled)
    __ubuf__ uint32_t *indicesTopKUb;
    __ubuf__ float *weightsSparseUb;        // compute, single (sparse [nOut] -> w)
    __ubuf__ uint32_t *routingMapUb;        // compute, single ([nOut/32] bitmap -> r)
    __ubuf__ Dtype *weightsOutUb[2];        // MTE3 DMA-out, ping-pong ([nOut] Dtype)
    __ubuf__ uint32_t *routingMapOutUb[2];  // MTE3 DMA-out, ping-pong ([nOut/32] bitmap)
    __ubuf__ uint32_t *tableRowUb[2];       // EPLB: per-token table row, ping-pong
    // Element counts for the UbView bindings above (bytes laid out in Init).
    uint32_t dtypeBufElems = 0;    // scoresInTmpUb: padNDtype / sizeof(Dtype)
    uint32_t fp32BufElems = 0;     // scoresInUb / biasInUb / calcUnbiasedUb / tableRowUb:
                                   // padN / sizeof(float)
    uint32_t sortBufElems = 0;     // indicesInUb / calcUb: padSortN / sizeof(float)
    uint32_t sortTmpElems = 0;     // sortTmpUb / sortMrgTmpUb: 2 * padSortN / sizeof(float)
    uint32_t tid2eidRowElems = 0;  // tid2eidRowUb: padK / sizeof(uint32_t)
    uint32_t outBufElems = 0;      // EPLB: weightsSparseUb / routingMapUb / routingMapOutUb at
                                   // padOut / sizeof(float)
    uint32_t dtypeOutElems = 0;    // EPLB: weightsOutUb at padNDtypeOut / sizeof(Dtype)
};

#define SQRTSOFTPLUS_HASH_TOPK_FUNC_DEFINE(dtype)                                               \
    extern "C" __global__ __aicore__ void sqrtsoftplus_hash_topk_##dtype(                       \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, GM_ADDR inputIds, GM_ADDR tid2eid,       \
        GM_ADDR outWeights, GM_ADDR routingMap, GM_ADDR routingTable, float scale,              \
        uint32_t numTokens, uint32_t numRoutedExperts, uint32_t numPhysicalExperts,             \
        uint32_t numRows, uint32_t topK, uint8_t hash)                                          \
    {                                                                                           \
        SqrtsoftplusHashTopK<dtype> op;                                                         \
        op.Init(scores, indices, bias, inputIds, tid2eid, outWeights, routingMap, routingTable, \
                scale, numTokens, numRoutedExperts, numPhysicalExperts, numRows, topK, hash);   \
        op.Run();                                                                               \
    }
#else
#define SQRTSOFTPLUS_HASH_TOPK_FUNC_DEFINE(dtype)                                         \
    extern "C" __global__ __aicore__ void sqrtsoftplus_hash_topk_##dtype(                 \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, GM_ADDR inputIds, GM_ADDR tid2eid, \
        GM_ADDR outWeights, GM_ADDR routingMap, GM_ADDR routingTable, float scale,        \
        uint32_t numTokens, uint32_t numRoutedExperts, uint32_t numPhysicalExperts,       \
        uint32_t numRows, uint32_t topK, uint8_t hash)                                    \
    {                                                                                     \
    }
#endif
