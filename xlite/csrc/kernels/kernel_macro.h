/*
 * @file kernel_macro.h
 *
 * Copyright (C) 2025-2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#ifndef _XLITE_KERNEL_MACRO_H_
#define _XLITE_KERNEL_MACRO_H_

#include "kernel_operator.h"
#include "kernel_param.h"
using namespace AscendC;

#define ROUND_DOWN(x, y) (((x) / (y)) * (y))
#define ROUND_UP(x, y) ((((x) + ((y) - 1)) / (y)) * (y))
#define NEXT_MULTIPLE(x, y) ((x) / (y) + 1) * (y)
#define DIV_ROUND_UP(x, y) (((x) + ((y) - 1)) / (y))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define CLAMP(x, minVal, maxVal) ((x) < (minVal) ? (minVal) : ((x) > (maxVal) ? (maxVal) : (x)))

#define BLOCK_SIZE 32
#define VECTOR_MAX_REPEAT 255
#define VECTOR_REPEAT_BYTESIZE 256   // Size per Vector repeat, in bytes; i.e., VECTOR_MAX_BYTESIZE
#define VECTOR_MAX_NUM_OF_FP32 64    // The maximum num of float32 dtype in one vector repeat
#define VECTOR_MAX_NUM_OF_FP16 128   // The maximum num of float16 dtype in one vector repeat
#define VECTOR_MAX_NUM_OF_BF16 128   // The maximum num of bfloat16 dtype in one vector repeat
#define VECTOR_MAX_NUM_OF_INT16 128  // The maximum num of int16 dtype in one vector repeat
#define VECTOR_MAX_NUM_OF_INT8 256   // The maximum num of int8 dtype in one vector repeat
#define MATMUL_M0_N0_K0_DEFAULT_VALUE ((uint64_t)(-1))
#if __NPU_ARCH__ != 3510
// the following is architecture specific (NpuArch 2201)
#define UB_BANK_SIZE 4096     // 4KB, size per UB bank
#define UB_BANK_NUM 48        // The number of UB banks, = UB_BANKGROUP_UNUM * UB_BANKGROUP_BATCH
#define UB_BANKGROUP_UNUM 16  // The number of unique UB bank groups
#define UB_BANKGROUP_BATCH 3  // The number of UB bank group batches
#define UB_BANKGROUP_ROW_SIZE 512    // 512B, UB_BUF_ALIGN_SIZE * UB_BANK_GROUP_NUM
#define UB_BANKGROUP_SIZE 65536      // 64KB, UB_BANK_SIZE * UB_BANK_GROUP_NUM
#define UB_BANK_CONFLICT_OFFSET 256  // recommended offset trick in bytes to avoid UB bank conflict
#else                                // NpuArch 3510
#define UB_BANK_SIZE 16384           // 16 KB
#define UB_BANK_NUM 16
#define UB_BANKGROUP_UNUM 8
#define UB_BANKGROUP_BATCH 2
#define UB_BANKGROUP_ROW_SIZE 256
#define UB_BANKGROUP_SIZE 131072   // 128 KB
#define UB_BANK_CONFLICT_OFFSET 0  // UB_BANKGROUP_ROW_SIZE == VECTOR_REPEAT_BYTESIZE
#endif
// Top-of-UB headroom. GatherMask forms that reach above src0:
// dav_c220's derived dummy src1 (src0 + ONE_REPEAT_BYTE_SIZE * sizeof(T), +4KB
// for u32) tripped the 507035 address check once it left UB, and dav_3510's
// software squeeze borrows the top-32B temporary buffer; pattern-form src0
// windows must stay at or below UB_SIZE - UB_GATHERMASK_GUARD (top-down
// layouts grow from it). The call sites bind src1 explicitly on dav_c220
// (deprecated 1:1 form, no derived pointer), and dav_c310's
// KmGatherMaskDintlv went back to the pattern form (the DINTLV path has no
// dav-c310-vec lowering), whose count-mode squeeze borrows the
// top-32B temporary buffer - so the band is live headroom on dav_c310 again;
// on dav_c220 it only keeps buffer addresses unchanged.
#define UB_GATHERMASK_GUARD 4096
#define PINGPONG_BUF_NUM 2
// L1 -> C2 (BiasTable) DataCopy blockLen unit, in bytes. 3510 halves the unit
// and, unlike the fixpipe path, the dav_3510 compat layer does not rescale it.
#if __NPU_ARCH__ != 3510
#define C2_DATABLOCK 64  // The data block size of C2
#else
#define C2_DATABLOCK 32
#endif
#define FIXPIPE_DATABLOCK 128  // The data block size of fixpipe
#define FLOAT_MIN -3.4028235e+38
#define FLOAT_MAX 3.4028235e+38f
#define SORT_BLOCK_SIZE 32ull
#define MGR_SORT_VALID_BITS_OFFSET 8
#define MGR_SORT_IF_EXHAUSTED_SUSPENSION_OFFSET 12
#define BYTE_BITS 8

#define MBLOCKSIZE 16
#define NBLOCKSIZE 16
#define ASCEND_L0_BYTES (64 * 1024)

#define GetDTypeBits(Dtype) (std::is_same<Dtype, int4b_t>::value ? 4 : (sizeof(Dtype) * BYTE_BITS))

// PipeBarrier for pipes that only exist on the A5 (dav-c310) cube core: the
// M (Mmad), MTE1 (L1->L0 load) and FIX (fixpipe) pipes. A5 splits the AI core
// into a cube core (AIC: S/MTE1/MTE2/FIX/M) and a vector core (AIV: S/V/
// MTE2/MTE3), and every kernel TU is compiled for both channels; the vec
// channel's pipe_barrier builtin only accepts MTE2/MTE3/ALL (range [4, 6]) and
// rejects the cube-only pipes. Gate the barrier to the AIC: on the cube core —
// the only core where Mmad / fixpipe code runs — the barrier is emitted and
// executes exactly like the 910B one (BAR.M / BAR.F), while the vec-channel
// compilation drops the call at compile time (g_coreType is constexpr per
// channel). Same idiom as CANN's own dav_3510 PipeBarrierImpl specialization
// (if ASCEND_IS_AIC { pipe_barrier(pipe); }).
template <pipe_t pipe>
__aicore__ inline void AicPipeBarrier()
{
    static_assert(pipe == PIPE_M || pipe == PIPE_MTE1 || pipe == PIPE_FIX,
                  "AicPipeBarrier is only for cube-core pipes (M/MTE1/FIX)");
    if ASCEND_IS_AIC {
        PipeBarrier<pipe>();
    }
}

template <typename Dtype>
__aicore__ inline void CopyGmToL1Nd2Nz(const LocalTensor<Dtype> &dst,
                                       const GlobalTensor<Dtype> &src, int nValue, int dValue,
                                       int srcDValue, int dstNzC0Stride)
{
    int dtypeBits = std::is_same<Dtype, int4b_t>::value ? 4 : (sizeof(Dtype) * BYTE_BITS);
    srcDValue = std::is_same<Dtype, int4b_t>::value ? srcDValue / 2 : srcDValue;
    dValue = std::is_same<Dtype, int4b_t>::value ? dValue / 2 : dValue;
    if (srcDValue <= 65535) {
        Nd2NzParams nd2nzParams(1 /* NdNum */, nValue, dValue, 0 /* srcNdMatrixStride */, srcDValue,
                                dstNzC0Stride, 1 /* dstNzNStride */, 0 /* dstNzMatrixStride */);
        DataCopy(dst, src, nd2nzParams);
    } else {
        int kBlockSize = 32 * 8 / dtypeBits;
        Nd2NzParams nd2nzParams(1 /* NdNum */, 1, dValue, 0 /* srcNdMatrixStride */, srcDValue,
                                dstNzC0Stride, 1 /* dstNzNStride */, 0 /* dstNzMatrixStride */);
        for (int i = 0; i < nValue; i++) {
            DataCopy(dst[i * kBlockSize], src[(uint64_t)i * srcDValue], nd2nzParams);
        }
    }
}

// DataCopyParams fields for GM->L1 are counted in 32-byte blocks, not elements:
// a burst of `nValue` blocks is `nValue * 32B`, the per-burst GM pitch is
// `nStride` blocks (`srcGap = nStride - nValue`), and the L1 destination
// advances `nValue` blocks per burst (dstGap = 0, k-block rows contiguous).
// The block counts coincide numerically with the element counts the callers
// pass, for every dtype: one burst is one k-block row, i.e. kBlockSize k rows
// of nValue elements, and kBlockSize is exactly the element count of a 32B
// block (32*8/dtypeBits), so a burst is nValue blocks and the row pitch is
// nStride blocks. srcGap is uint16_t, so a row pitch above 65535 blocks
// (n > 65535 + nValue elements, e.g. a large-vocab lm_head with n = 151936,
// or n = 65552 on a 16-wide tail tile) wraps around and the copy silently
// reads the wrong rows. In that case issue one burst per row instead: each
// row's GM source address is computed at full width in elements (one 32B
// block is 32*8/dtypeBits elements, the quantity the callers name kBlockSize),
// and the L1 row pitch is the burst length, so the L0B load path is
// unaffected.
template <typename Dtype>
__aicore__ inline void CopyGmToL1(const LocalTensor<Dtype> &dst, const GlobalTensor<Dtype> &src,
                                  int nValue, int kBlockNum, int nStride)
{
    if (nStride - nValue > 0xFFFF) {
        int dtypeBits = std::is_same<Dtype, int4b_t>::value ? 4 : (sizeof(Dtype) * BYTE_BITS);
        int elemsPerBlock = 32 * BYTE_BITS / dtypeBits;
        DataCopyParams rowParams(1, nValue, 0, 0);
        for (int i = 0; i < kBlockNum; i++) {
            DataCopy(dst[i * nValue * elemsPerBlock], src[i * nStride * elemsPerBlock], rowParams);
        }
    } else {
        DataCopyParams repeatParams(kBlockNum, nValue, nStride - nValue, 0);
        DataCopy(dst, src, repeatParams);
    }
}

template <typename Dtype>
__aicore__ inline void CopyToL0ACol(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                    int mBlockNum, int kBlockStart, int kBlockNum,
                                    int srcNzC0Stride = 0)
{
#if __NPU_ARCH__ == 3510
    // A5 (dav-c310): L0A holds Nz natively (the 2201 L1->L0A Zz conversion is
    // gone), so one LoadData2DParamsV2 call moves the whole fractal rectangle.
    int srcPitch = srcNzC0Stride == 0 ? mBlockNum : srcNzC0Stride / 16;
    LoadData2DParamsV2 params;
    params.mStartPosition = 0;
    params.kStartPosition = static_cast<uint32_t>(kBlockStart);
    params.mStep = static_cast<uint16_t>(mBlockNum);
    params.kStep = static_cast<uint16_t>(kBlockNum);
    params.srcStride = srcPitch;
    params.dstStride = static_cast<uint16_t>(mBlockNum);
    params.ifTranspose = false;
    params.sid = 0;
    LoadData(dst, src, params);
#else
    int dtypeBits = std::is_same<Dtype, int4b_t>::value ? 4 : (sizeof(Dtype) * BYTE_BITS);
    int cubeSize = 512 * 8 / dtypeBits;
    int mSrcStride =
        srcNzC0Stride == 0 ? mBlockNum * cubeSize : (srcNzC0Stride * (32 / sizeof(Dtype)));
    LoadData2dParams params(0 /* startIndex */, mBlockNum /* repeatTimes */, 1 /* srcStride */,
                            0 /* sid */, kBlockNum - 1 /* dstGap */, 0, inc);
    for (int k = kBlockStart; k < kBlockStart + kBlockNum; k++) {
        LoadData(dst[(k - kBlockStart) * cubeSize], src[k * mSrcStride], params);
    }
#endif
}

template <typename Dtype>
__aicore__ inline void CopyToL0BCol(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                    int nBlockNum, int kBlockStart, int kBlockNum,
                                    int srcNzC0Stride = 0)
{
    int dtypeBits = std::is_same<Dtype, int4b_t>::value ? 4 : (sizeof(Dtype) * BYTE_BITS);
    int cubeSize = 512 * 8 / dtypeBits;
    if (srcNzC0Stride == 0) {
        LoadData2dParams params(0, kBlockNum * nBlockNum, 1, 0, 0, 0, inc);
        LoadData(dst, src[kBlockStart * nBlockNum * cubeSize], params);
    } else {
        LoadData2dParams params(0, nBlockNum, 1, 0, 0, 0, inc);
        for (int k = kBlockStart; k < kBlockStart + kBlockNum; k++) {
            LoadData(dst[(k - kBlockStart) * nBlockNum * cubeSize],
                     src[k * srcNzC0Stride * (32 / sizeof(Dtype))], params);
        }
    }
}

template <typename Dtype>
__aicore__ inline void CopyToL0BTCol(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                     int nBlockNum, int kBlockStart, int kBlockNum, int srcStride)
{
    int dtypeBits = std::is_same<Dtype, int4b_t>::value ? 4 : (sizeof(Dtype) * BYTE_BITS);
    if constexpr (std::is_same<Dtype, int8_t>::value || std::is_same<Dtype, int4b_t>::value) {
        int cubeSize = 32 * 8 / dtypeBits;
        cubeSize = cubeSize * cubeSize;
        int dstGap = std::is_same<Dtype, int4b_t>::value ? 3 : 1;
        LoadData2dTransposeParams params(0, nBlockNum, srcStride, dstGap, 0);
        for (int k = kBlockStart; k < kBlockStart + kBlockNum; k++) {
            LoadDataWithTranspose(dst[(k - kBlockStart) * nBlockNum * cubeSize], src[k * cubeSize],
                                  params);
        }
    } else {
        int cubeSize = 512 * 8 / dtypeBits;
        LoadData2dParams params(0, nBlockNum, srcStride, 0, 0, 1, inc);
        for (int k = kBlockStart; k < kBlockStart + kBlockNum; k++) {
            LoadData(dst[(k - kBlockStart) * nBlockNum * cubeSize], src[k * cubeSize], params);
        }
    }
}

template <typename Dtype, typename MatDtype>
__aicore__ inline void CalMmad(const LocalTensor<MatDtype> &c, const LocalTensor<Dtype> &a,
                               const LocalTensor<Dtype> &b, int m, int n, int k, bool init,
                               int unit = 0)
{
    MmadParams params;
    params.m = m;
    params.n = n;
    params.k = k;
    params.cmatrixInitVal = init;
    params.unitFlag = unit;
    Mmad(c, a, b, params);
}

template <typename Dtype, typename MatDtype>
__aicore__ inline void CalMmadWithBias(const LocalTensor<MatDtype> &c, const LocalTensor<Dtype> &a,
                                       const LocalTensor<Dtype> &b,
                                       const LocalTensor<MatDtype> &bias, int m, int n, int k)
{
    MmadParams params;
    params.m = m;
    params.n = n;
    params.k = k;
    params.cmatrixInitVal = false;
    Mmad(c, a, b, bias, params);
}

template <typename Dtype>
__aicore__ inline void CopyL0CToL1(const LocalTensor<Dtype> &dst, const LocalTensor<float> &src,
                                   int mSize, int nSize, int srcStride, int dstStride,
                                   uint8_t reluEn = 0)
{
    QuantMode_t mode;
    if constexpr (std::is_same<Dtype, float>::value) {
        mode = NoQuant;
    } else if constexpr (std::is_same<Dtype, float16_t>::value) {
        mode = F322F16;
    } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
        mode = F322BF16;
    }
    DataCopyCO12DstParams param(nSize, mSize, dstStride, srcStride, mode, reluEn, 0, 0);
    DataCopy(dst, src, param);
}

// INT32→FP16
__aicore__ inline void CopyL0CToL1(const LocalTensor<half> &dst, const LocalTensor<int32_t> &src,
                                   int mSize, int nSize, int srcStride, int dstStride,
                                   float deqScale, bool relu)
{
    uint64_t deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deqScale));
    SetFixpipePreQuantFlag(deqScalar);
    DataCopyCO12DstParams param(nSize, mSize, dstStride, srcStride, DEQF16, relu, 0, 0);
    DataCopy(dst, src, param);
}

template <typename Dtype>
__aicore__ inline void CopyToGm(const GlobalTensor<Dtype> &dst, const LocalTensor<float> &src,
                                int mSize, int nSize, int srcStride, int dstStride)
{
    QuantMode_t mode;
    if constexpr (std::is_same<Dtype, float>::value) {
        mode = NoQuant;
    } else if constexpr (std::is_same<Dtype, float16_t>::value) {
        mode = F322F16;
    } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
        mode = F322BF16;
    }
    DataCopyCO12DstParams param(nSize, mSize, dstStride, srcStride, mode, 0, 0, 1);
    SetFixpipeNz2ndFlag(1, 1, 1);
    DataCopy(dst, src, param);
}

template <typename OutDtype>
__aicore__ inline void CopyToGm(const GlobalTensor<OutDtype> &dst, const LocalTensor<int32_t> &src,
                                int mSize, int nSize, int srcStride, int dstStride)
{
    QuantMode_t mode = NoQuant;
    if constexpr (std::is_same<OutDtype, float16_t>::value) {
        mode = DEQF16;
        float quant = 1;
        uint64_t deqScalar = static_cast<uint64_t>(*reinterpret_cast<int32_t *>(&quant));
        SetFixpipePreQuantFlag(deqScalar);
        // The pre-quant SPR write must land before the DEQF16 fixpipe DataCopy
        // below consumes it; the FIX-pipe barrier orders the two (A5: cube core
        // only, see AicPipeBarrier).
        AicPipeBarrier<PIPE_FIX>();
    }
    DataCopyCO12DstParams param(nSize, mSize, dstStride, srcStride, mode, 0, 0, 1);
    SetFixpipeNz2ndFlag(1, 1, 1);
    DataCopy(dst, src, param);
}

template <typename MatDtype, typename OutDtype>
__aicore__ inline void CopyToGmWithDequant(const GlobalTensor<OutDtype> &dst,
                                           const LocalTensor<MatDtype> &src, int mSize, int nSize,
                                           int srcStride, int dstStride, bool use_dequant,
                                           const LocalTensor<uint64_t> &deqScale)
{
    if (!use_dequant) {
        CopyToGm(dst, src, mSize, nSize, srcStride, dstStride);
        return;
    }

    QuantMode_t mode = NoQuant;
    if constexpr (std::is_same<MatDtype, float>::value) {
        if constexpr (std::is_same<OutDtype, float16_t>::value) {
            mode = F322F16;
        } else if constexpr (std::is_same<OutDtype, bfloat16_t>::value) {
            mode = F322BF16;
        }
    } else if constexpr (std::is_same<MatDtype, int32_t>::value) {
        if constexpr (std::is_same<OutDtype, half>::value) {
            mode = VDEQF16;
        }
    }
    SetFixPipeConfig(deqScale);
    DataCopyCO12DstParams param(nSize, mSize, dstStride, srcStride, mode, 0, 0, 1);
    SetFixpipeNz2ndFlag(1, 1, 1);
    DataCopy(dst, src, param);
}

inline __aicore__ void DataCacheCleanAndInvalid(__gm__ void *__restrict__ gm)
{
    __asm__ __volatile__("");
    // The int32_t view only carries the address: dcci lowers to
    // dcci(addr, SINGLE_CACHE_LINE), invalidating exactly one cache line.
    GlobalTensor<int32_t> gmView;
    gmView.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(gm));
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(gmView);
    __asm__ __volatile__("");
}

// Views are defined unguarded so both the vector (VEC) and cube (CUBE/AIC)
// passes see them: MIX kernels' Init/RunAic also compile on the cube side and
// bind raw GM members through GmView.
// LocalTensor view over a member-held __ubuf__ pointer: constant position,
// runtime address. A tensor object stored as a class member would turn the
// position into a runtime load, which keeps the DataCopy/GetValue wrappers'
// position dispatch alive and arms --cce-auto-sync around every call.
template <typename T>
__aicore__ inline LocalTensor<T> UbView(__ubuf__ T *ubPtr, uint32_t elemCount)
{
    return LocalTensor<T>(TPosition::VECCALC, (uint32_t)(uintptr_t)ubPtr, elemCount);
}

// GlobalTensor view over a member-held __gm__ pointer, symmetric with UbView;
// the GM position is type-level, so there is nothing to fold.
template <typename T>
__aicore__ inline GlobalTensor<T> GmView(__gm__ T *gmPtr)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(gmPtr);
    return t;
}

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

#if defined(__DAV_C220_VEC__)
// dav_c220 GatherMask, deprecated 1:1 immediate form (the ONLY in-tree caller
// of it): the impl emits the bare vreducev2 with zero mask side effects and
// takes its window from the ambient mask register, so the caller pins the
// window (SetMask) first. src1 is never dereferenced at pattern 1/2 but its
// address is formed, so it binds the same-address view of src0 here - never
// the 4-arg overload, whose derived nullsrc1 = src0 + ONE_REPEAT_BYTE_SIZE *
// sizeof(T) (+4KB for u32) reads outside the src0 buffer (deterministic 507035
// vector-core crash, device-proven on an earlier migration attempt). The
// non-deprecated immediate form is deliberately avoided: it wraps vreducev2 in
// the count-mask
// dance (SetMaskCount + set_vector_mask(0, mask) + trailing SetMaskNorm) and
// leaves the (0, mask) residue for every call. The [[deprecated]] attribute is
// silenced once here; the form is retained on purpose and will be removed only
// with the deprecation itself.
template <typename T>
__aicore__ inline void KmGatherMask(const LocalTensor<T> &dst, const LocalTensor<T> &src0,
                                    const uint8_t pattern, const GatherMaskParams &params)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    GatherMask(dst, src0, src0, pattern, params);
#pragma clang diagnostic pop
}
#endif  // __DAV_C220_VEC__

#if defined(__DAV_C310_VEC__)
// dav_c310 (dav_3510) replacement for the GatherMask pattern 1/2 de-interleave.
// The vlds DIST_DINTLV_B32 / Reg::DeInterleave path this helper originally used
// has no lowering in the dav-c310-vec backend of current CANN (both are dav_3510
// backend intrinsics rejected at codegen), so de-interleave through the
// non-deprecated AscendC GatherMask pattern form instead: on this target its
// GatherMaskCal is a software squeeze implementing the same legacy
// patternMode 1/2. Geometry is the pre-fork call-site geometry:
// src0BlockStride=1, repeatTimes = repeatRegs, src0RepeatStride=8 (one 256B
// register window per repeat, 8 x 32B blocks), count = VECTOR_MAX_NUM_OF_FP32.
// Each output stream lands densely at
// dst[0 .. 32 * repeatRegs) exactly like the vreducev2 squeeze.
// The count form (reduceMode=true) is device-verified; do NOT switch to the
// bit form (reduceMode=false): its GatherMaskSqueezeNormalTmpBuffer sequence
// (in-place MaskAnd + POST_MODE_UPDATE LoadAlign) raises "The scalar
// instruction is abnormal" on A5 (Ascend950PR) hardware, while the Reduce
// TmpBuffer sequence (separate executeMask + explicit addresses) runs clean.
// Both branches compile into .text on the current toolchain (the reduceMode
// fork stays a runtime branch through the inline chain), so a .text census
// cannot distinguish them - only the device can. The count-mode squeeze
// leaves the (0, count) residue in the mask register and borrows the top-32B
// temporary buffer above self-managed UB layouts - the UB_GATHERMASK_GUARD
// band every caller asserts below already covers that buffer. The trailing
// full-mask restore keeps the helper's mask-register contract: every call
// site enters with the full mask pinned (the SetMask windows live in the
// c220 branches) and the DINTLV form this helper replaced never touched the
// register, so downstream Level-0 isSetMask=false consumers keep reading the
// full mask. kStoreEven/kStoreOdd pick which stream is stored (pass nullptr
// for the discarded side). u32 only: every call site gathers fp32 bit
// patterns through a u32 view, matching the B32 (4-byte) interleave unit.
template <bool kStoreEven, bool kStoreOdd>
__aicore__ inline void KmGatherMaskDintlv(__ubuf__ uint32_t *dstEven, __ubuf__ uint32_t *dstOdd,
                                          __ubuf__ uint32_t *src, uint16_t repeatRegs)
{
    uint64_t rsvdCnt = 0;
    if constexpr (kStoreOdd) {
        GatherMask(UbView<uint32_t>(dstOdd, 32 * (uint32_t)repeatRegs),
                   UbView<uint32_t>(src, 64 * (uint32_t)repeatRegs), (uint8_t)2, true,
                   VECTOR_MAX_NUM_OF_FP32, GatherMaskParams(1, repeatRegs, 8, 0), rsvdCnt);
    }
    if constexpr (kStoreEven) {
        GatherMask(UbView<uint32_t>(dstEven, 32 * (uint32_t)repeatRegs),
                   UbView<uint32_t>(src, 64 * (uint32_t)repeatRegs), (uint8_t)1, true,
                   VECTOR_MAX_NUM_OF_FP32, GatherMaskParams(1, repeatRegs, 8, 0), rsvdCnt);
    }
    // Restore the entry state: count residue out, full mask + norm mode in.
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    SetMaskNorm();
}
#endif  // __DAV_C310_VEC__

// Mask-register state helpers below program the same set_vector_mask register
// through the public AscendC state API (basic_api/kernel_common.h:
// SetVectorMask<T>(high, low) / ResetMask() / SetMaskNorm()); callers still
// consume the register through Level-0 isSetMask=false calls, and on dav_c220
// through the deprecated GatherMask 1:1 form, whose bare vreducev2 reads the
// ambient register as its window and leaves it untouched (zero side effects -
// the pinned window before the call doubles as the state for whatever
// follows). dav_c310's KmGatherMaskDintlv is the exception: its count-mode
// squeeze leaves the (0, count) residue, and the helper's trailing
// full-mask + norm restore returns the register to the caller's pinned
// state - that restore is load-bearing, not redundant.
// The 1-arg SetVectorMask<T>(len) public form is NOT used: it special-cases
// len==typeLen/len>=128 into a full mask (AscendCUtils::SetMask), which
// differs from this pure bit-mask computation.

// make sure that: len != 0
inline __aicore__ void SetMask(int32_t len)
{
    uint64_t temp = len % 64;
    uint64_t mask = ((uint64_t)1 << temp) - 1;

    if (len == 128) {
        SetVectorMask<uint8_t>((uint64_t)-1, (uint64_t)-1);
    } else if (len >= 64) {
        SetVectorMask<uint8_t>(mask, (uint64_t)-1);
    } else {
        SetVectorMask<uint8_t>(0x0, mask);
    }
}

// make sure that: len != 0
inline __aicore__ void SetMaskFromHighBit(int32_t high, int32_t len)
{
    uint64_t temp = len % 64;
    uint64_t mask = ~(((uint64_t)1 << (64 - temp)) - 1);

    if (high == 128) {
        // If dtype size is 2 bytes, all 128 bits of mask take effect.
        if (len > 64) {
            SetVectorMask<uint8_t>((uint64_t)-1, mask);
        } else {
            SetVectorMask<uint8_t>(mask, 0x0);
        }
    } else if (high == 64) {
        // If dtype size is 4 bytes, only lower 64 bits take effect.
        SetVectorMask<uint8_t>(0, mask);
    }
}

// make sure that: lo < hi <= 64. Masks the middle range [lo, hi) of one
// 64-element sub-block (bit-per-element; same register SetMask and
// SetMaskFromHighBit use for 4-byte dtypes).
inline __aicore__ void SetMaskRange(int32_t lo, int32_t hi)
{
    uint64_t hiMask = hi == 64 ? ~(uint64_t)0 : (((uint64_t)1 << hi) - 1);
    uint64_t mask = hiMask ^ (((uint64_t)1 << lo) - 1);
    SetVectorMask<uint8_t>(0, mask);
}

// The tree-reduction helpers below exist in two coexisting signatures per
// entry point: the raw __ubuf__ pointer overloads (a6d signature) build the
// entry views once per call (UbView: constant position, runtime address),
// and the LocalTensor overloads (39c5e674 signature) instead take the
// caller-held views -- the softmax hot loops call the latter (see the
// LocalTensor-family note above the V1 overloads for the frequency
// contract). Apart from the entry construction and the trailing-chunk
// origin comparison (orgSrc view vs raw pointer) the bodies are identical,
// and issue AscendC calls internally: single vcmax/vcadd ->
// WholeReduceMax/WholeReduceSum, per-level vmax/vadd -> Level-0 Max/Add, tail
// padding vector_dup -> Level-0 Duplicate, tail copy_ubuf_to_ubuf ->
// DataCopy. Every call passes isSetMask=false so the bare instruction runs
// under the mask register exactly like the CCE original; the explicit windows
// program the same register values through the exported SetMask helpers /
// public SetMaskNorm()/ResetMask(). The tree structure (levels, chunking,
// iteration order) and all stride/mask arguments are unchanged.
template <typename Dtype>
__inline__ __aicore__ void ReduceMaxV3(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                       uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    constexpr int instPad = VECTOR_MAX_REPEAT * pad;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceMax<Dtype, false>(dst, src, fullMask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    // cur ping-pongs between the caller's src and dst windows (tree levels
    // alternate the working buffer); last holds the odd trailing chunk.
    LocalTensor<Dtype> cur = src;
    LocalTensor<Dtype> orgSrc = src;
    LocalTensor<Dtype> tail = src[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                Max<Dtype, false>(dst[i * instPad], cur[i * instPad],
                                  cur[repeat * pad + i * instPad], fullMask, (uint8_t)currRepeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
        } else {
            Max<Dtype, false>(dst, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Max<Dtype, false>(dst[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dst;
    }
    remain = dim % pad;
    if (remain != 0) {
        if (cur.GetPhyAddr() == orgSrc.GetPhyAddr()) {
            DataCopy(dst, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dst;
        }
        SetMask(remain);
        Max<Dtype, false>(dst, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceMax<Dtype, false>(dst, cur, fullMask, 1, 8, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
}

template <typename Dtype>
__inline__ __aicore__ void ReduceMaxV3(__ubuf__ Dtype *dst, __ubuf__ Dtype *src, uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    constexpr int instPad = VECTOR_MAX_REPEAT * pad;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    const LocalTensor<Dtype> dstV = UbView<Dtype>(dst, dim);
    const LocalTensor<Dtype> srcV = UbView<Dtype>(src, dim);

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceMax<Dtype, false>(dstV, srcV, fullMask, 1, 1, 1, 8,
                                     ReduceOrder::ORDER_ONLY_VALUE);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    // cur ping-pongs between the caller's src and dst windows (tree levels
    // alternate the working buffer); last holds the odd trailing chunk.
    LocalTensor<Dtype> cur = srcV;
    LocalTensor<Dtype> tail = srcV[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                Max<Dtype, false>(dstV[i * instPad], cur[i * instPad],
                                  cur[repeat * pad + i * instPad], fullMask, (uint8_t)currRepeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
        } else {
            Max<Dtype, false>(dstV, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Max<Dtype, false>(dstV[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dstV;
    }
    remain = dim % pad;
    if (remain != 0) {
        if ((__ubuf__ Dtype *)cur.GetPhyAddr() == src) {
            DataCopy(dstV, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dstV;
        }
        SetMask(remain);
        Max<Dtype, false>(dstV, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceMax<Dtype, false>(dstV, cur, fullMask, 1, 8, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
}

template <typename Dtype>
__inline__ __aicore__ void ReduceSumV3(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                       uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    constexpr int instPad = VECTOR_MAX_REPEAT * pad;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceSum<Dtype, false>(dst, src, fullMask, 1, 1, 1, 8);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    LocalTensor<Dtype> cur = src;
    LocalTensor<Dtype> orgSrc = src;
    LocalTensor<Dtype> tail = src[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                Add<Dtype, false>(dst[i * instPad], cur[i * instPad],
                                  cur[repeat * pad + i * instPad], fullMask, (uint8_t)currRepeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
        } else {
            Add<Dtype, false>(dst, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Add<Dtype, false>(dst[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dst;
    }
    remain = dim % pad;
    if (remain != 0) {
        if (cur.GetPhyAddr() == orgSrc.GetPhyAddr()) {
            DataCopy(dst, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dst;
        }
        SetMask(remain);
        Add<Dtype, false>(dst, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceSum<Dtype, false>(dst, cur, fullMask, 1, 1, 1, 8);
}

template <typename Dtype>
__inline__ __aicore__ void ReduceSumV3(__ubuf__ Dtype *dst, __ubuf__ Dtype *src, uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    constexpr int instPad = VECTOR_MAX_REPEAT * pad;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    const LocalTensor<Dtype> dstV = UbView<Dtype>(dst, dim);
    const LocalTensor<Dtype> srcV = UbView<Dtype>(src, dim);

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceSum<Dtype, false>(dstV, srcV, fullMask, 1, 1, 1, 8);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    LocalTensor<Dtype> cur = srcV;
    LocalTensor<Dtype> tail = srcV[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                Add<Dtype, false>(dstV[i * instPad], cur[i * instPad],
                                  cur[repeat * pad + i * instPad], fullMask, (uint8_t)currRepeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
        } else {
            Add<Dtype, false>(dstV, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Add<Dtype, false>(dstV[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dstV;
    }
    remain = dim % pad;
    if (remain != 0) {
        if ((__ubuf__ Dtype *)cur.GetPhyAddr() == src) {
            DataCopy(dstV, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dstV;
        }
        SetMask(remain);
        Add<Dtype, false>(dstV, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceSum<Dtype, false>(dstV, cur, fullMask, 1, 1, 1, 8);
}

// float16_t: dim <= 32640 (255 * 128), float: dim <= 16320 (255 * 64)
template <typename Dtype>
__inline__ __aicore__ void ReduceMaxV2(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                       uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceMax<Dtype, false>(dst, src, fullMask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    LocalTensor<Dtype> cur = src;
    LocalTensor<Dtype> orgSrc = src;
    LocalTensor<Dtype> tail = src[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        Max<Dtype, false>(dst, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Max<Dtype, false>(dst[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dst;
    }
    remain = dim % pad;
    if (remain != 0) {
        if (cur.GetPhyAddr() == orgSrc.GetPhyAddr()) {
            DataCopy(dst, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dst;
        }
        SetMask(remain);
        Max<Dtype, false>(dst, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceMax<Dtype, false>(dst, cur, fullMask, 1, 8, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
}

template <typename Dtype>
__inline__ __aicore__ void ReduceMaxV2(__ubuf__ Dtype *dst, __ubuf__ Dtype *src, uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    const LocalTensor<Dtype> dstV = UbView<Dtype>(dst, dim);
    const LocalTensor<Dtype> srcV = UbView<Dtype>(src, dim);

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceMax<Dtype, false>(dstV, srcV, fullMask, 1, 1, 1, 8,
                                     ReduceOrder::ORDER_ONLY_VALUE);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    LocalTensor<Dtype> cur = srcV;
    LocalTensor<Dtype> tail = srcV[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        Max<Dtype, false>(dstV, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Max<Dtype, false>(dstV[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dstV;
    }
    remain = dim % pad;
    if (remain != 0) {
        if ((__ubuf__ Dtype *)cur.GetPhyAddr() == src) {
            DataCopy(dstV, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dstV;
        }
        SetMask(remain);
        Max<Dtype, false>(dstV, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceMax<Dtype, false>(dstV, cur, fullMask, 1, 8, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
}

// float16_t: dim <= 32640 (255 * 128), float: dim <= 16320 (255 * 64)
template <typename Dtype>
__inline__ __aicore__ void ReduceSumV2(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                       uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceSum<Dtype, false>(dst, src, fullMask, 1, 1, 1, 8);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    LocalTensor<Dtype> cur = src;
    LocalTensor<Dtype> orgSrc = src;
    LocalTensor<Dtype> tail = src[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        Add<Dtype, false>(dst, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Add<Dtype, false>(dst[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dst;
    }
    remain = dim % pad;
    if (remain != 0) {
        if (cur.GetPhyAddr() == orgSrc.GetPhyAddr()) {
            DataCopy(dst, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dst;
        }
        SetMask(remain);
        Add<Dtype, false>(dst, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceSum<Dtype, false>(dst, cur, fullMask, 1, 1, 1, 8);
}

template <typename Dtype>
__inline__ __aicore__ void ReduceSumV2(__ubuf__ Dtype *dst, __ubuf__ Dtype *src, uint32_t dim)
{
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    SetMaskNorm();

    const LocalTensor<Dtype> dstV = UbView<Dtype>(dst, dim);
    const LocalTensor<Dtype> srcV = UbView<Dtype>(src, dim);

    uint32_t repeat = DIV_ROUND_UP(dim, pad);
    if (repeat == 1) {
        SetMask(dim);
        WholeReduceSum<Dtype, false>(dstV, srcV, fullMask, 1, 1, 1, 8);
        ResetMask();
        return;
    }

    repeat = dim / pad;
    LocalTensor<Dtype> cur = srcV;
    LocalTensor<Dtype> tail = srcV[repeat * pad];
    LocalTensor<Dtype> last;
    int lastValid = 0;
    int remain;
    uint32_t total = repeat;
    while (total > 1) {
        remain = total % 2;
        repeat = total / 2;
        if (lastValid != 0 && remain == 0) {
            repeat = repeat - 1;
        }
        Add<Dtype, false>(dstV, cur, cur[repeat * pad], fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));

        if ((lastValid ^ remain) != 0) {
            if (lastValid != 0) {
                Add<Dtype, false>(dstV[repeat * pad], cur[repeat * 2 * pad], last, fullMask, 1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                repeat = repeat + 1;
                lastValid = 0;
            } else {
                last = cur[ROUND_DOWN(total, 2) * pad];
                lastValid = 1;
            }
        }
        PipeBarrier<PIPE_V>();
        total = repeat + remain;
        cur = dstV;
    }
    remain = dim % pad;
    if (remain != 0) {
        if ((__ubuf__ Dtype *)cur.GetPhyAddr() == src) {
            DataCopy(dstV, cur, DataCopyParams(1, 8, 1, 1));
            PipeBarrier<PIPE_V>();
            cur = dstV;
        }
        SetMask(remain);
        Add<Dtype, false>(dstV, cur, tail, fullMask, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    WholeReduceSum<Dtype, false>(dstV, cur, fullMask, 1, 1, 1, 8);
}

// LocalTensor-parameter overloads of the tree-reduction family. The softmax
// hot loops call these many times per chunk/row; passing the caller-held view
// (built once outside the loop) keeps the tensor object a single SSA value for
// the whole loop body. Routing those calls through the raw-pointer form makes
// every call rebuild the entry views, and under --cce-auto-sync each rebuild
// arms extra sync words on the scalar pipe (measured +6.4% aiv_scalar on
// mla_v2 prefill, +3.5% wall on the 8192-token prefill bench). Callers outside
// the softmax loops (norm/indexer_topk/topk/quant/...) stay on the raw-pointer
// form, which is neutral there.
template <typename Dtype>
__inline__ __aicore__ void ReduceMax(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                     uint32_t dim)
{
    Dtype min;
    uint32_t remain = dim;
    LocalTensor<Dtype> calc = src;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    int instPad = VECTOR_MAX_REPEAT * pad;
    if constexpr (std::is_same<Dtype, half>::value) {
        min = half(-65504);
    } else if constexpr (std::is_same<Dtype, float>::value) {
        min = -3.4028235e+38;
    }

    uint32_t repeat = DIV_ROUND_UP(remain, pad);
    SetMaskNorm();
    if (remain == 1) {
        SetMask(remain);
        WholeReduceMax<Dtype, false>(dst, calc, fullMask, (int32_t)repeat, 1, 1, 8,
                                     ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }

    while (remain != 1) {
        if (repeat == 1) {
            SetMask(remain);
        } else {
            if (remain % pad != 0) {
                SetMaskFromHighBit(pad, pad - remain % pad);
                Duplicate<Dtype, false>(calc[ROUND_DOWN(remain, pad)], min, fullMask, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            ResetMask();
        }

        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                WholeReduceMax<Dtype, false>(dst[i * VECTOR_MAX_REPEAT], calc[i * instPad],
                                             fullMask, currRepeat, 1, 1, 8,
                                             ReduceOrder::ORDER_ONLY_VALUE);
            }
        } else {
            WholeReduceMax<Dtype, false>(dst, calc, fullMask, (int32_t)repeat, 1, 1, 8,
                                         ReduceOrder::ORDER_ONLY_VALUE);
        }
        calc = dst;
        PipeBarrier<PIPE_V>();
        remain = repeat;
        repeat = DIV_ROUND_UP(remain, pad);
    }
    ResetMask();
}

template <typename Dtype>
__inline__ __aicore__ void ReduceMax(__ubuf__ Dtype *dst, __ubuf__ Dtype *src, uint32_t dim)
{
    Dtype min;
    uint32_t remain = dim;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    int instPad = VECTOR_MAX_REPEAT * pad;
    if constexpr (std::is_same<Dtype, half>::value) {
        min = half(-65504);
    } else if constexpr (std::is_same<Dtype, float>::value) {
        min = -3.4028235e+38;
    }

    const LocalTensor<Dtype> dstV = UbView<Dtype>(dst, dim);
    const LocalTensor<Dtype> srcV = UbView<Dtype>(src, dim);
    LocalTensor<Dtype> calc = srcV;

    uint32_t repeat = DIV_ROUND_UP(remain, pad);
    SetMaskNorm();
    if (remain == 1) {
        SetMask(remain);
        WholeReduceMax<Dtype, false>(dstV, calc, fullMask, (int32_t)repeat, 1, 1, 8,
                                     ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }

    while (remain != 1) {
        if (repeat == 1) {
            SetMask(remain);
        } else {
            if (remain % pad != 0) {
                SetMaskFromHighBit(pad, pad - remain % pad);
                Duplicate<Dtype, false>(calc[ROUND_DOWN(remain, pad)], min, fullMask, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            ResetMask();
        }

        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                WholeReduceMax<Dtype, false>(dstV[i * VECTOR_MAX_REPEAT], calc[i * instPad],
                                             fullMask, currRepeat, 1, 1, 8,
                                             ReduceOrder::ORDER_ONLY_VALUE);
            }
        } else {
            WholeReduceMax<Dtype, false>(dstV, calc, fullMask, (int32_t)repeat, 1, 1, 8,
                                         ReduceOrder::ORDER_ONLY_VALUE);
        }
        calc = dstV;
        PipeBarrier<PIPE_V>();
        remain = repeat;
        repeat = DIV_ROUND_UP(remain, pad);
    }
    ResetMask();
}

template <typename Dtype>
__inline__ __aicore__ void ReduceSum(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                     uint32_t dim)
{
    uint32_t remain = dim;
    LocalTensor<Dtype> calc = src;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    int instPad = VECTOR_MAX_REPEAT * pad;

    uint32_t repeat = DIV_ROUND_UP(remain, pad);
    SetMaskNorm();
    if (remain == 1) {
        SetMask(remain);
        WholeReduceSum<Dtype, false>(dst, calc, fullMask, (int32_t)repeat, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

    while (remain != 1) {
        if (repeat == 1) {
            SetMask(remain);
        } else {
            if (remain % pad != 0) {
                SetMaskFromHighBit(pad, pad - remain % pad);
                Duplicate<Dtype, false>(calc[ROUND_DOWN(remain, pad)], Dtype(0), fullMask, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            ResetMask();
        }

        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                WholeReduceSum<Dtype, false>(dst[i * VECTOR_MAX_REPEAT], calc[i * instPad],
                                             fullMask, currRepeat, 1, 1, 8);
            }
        } else {
            WholeReduceSum<Dtype, false>(dst, calc, fullMask, (int32_t)repeat, 1, 1, 8);
        }
        calc = dst;
        PipeBarrier<PIPE_V>();
        remain = repeat;
        repeat = DIV_ROUND_UP(remain, pad);
    }
    ResetMask();
}

template <typename Dtype>
__inline__ __aicore__ void ReduceSum(__ubuf__ Dtype *dst, __ubuf__ Dtype *src, uint32_t dim)
{
    uint32_t remain = dim;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    int instPad = VECTOR_MAX_REPEAT * pad;

    const LocalTensor<Dtype> dstV = UbView<Dtype>(dst, dim);
    const LocalTensor<Dtype> srcV = UbView<Dtype>(src, dim);
    LocalTensor<Dtype> calc = srcV;

    uint32_t repeat = DIV_ROUND_UP(remain, pad);
    SetMaskNorm();
    if (remain == 1) {
        SetMask(remain);
        WholeReduceSum<Dtype, false>(dstV, calc, fullMask, (int32_t)repeat, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

    while (remain != 1) {
        if (repeat == 1) {
            SetMask(remain);
        } else {
            if (remain % pad != 0) {
                SetMaskFromHighBit(pad, pad - remain % pad);
                Duplicate<Dtype, false>(calc[ROUND_DOWN(remain, pad)], Dtype(0), fullMask, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            ResetMask();
        }

        if (repeat > VECTOR_MAX_REPEAT) {
            int instNum = DIV_ROUND_UP(repeat, VECTOR_MAX_REPEAT);
            for (int i = 0; i < instNum; i++) {
                int currRepeat = VECTOR_MAX_REPEAT;
                if (currRepeat + i * VECTOR_MAX_REPEAT > repeat) {
                    currRepeat = repeat - i * VECTOR_MAX_REPEAT;
                }
                WholeReduceSum<Dtype, false>(dstV[i * VECTOR_MAX_REPEAT], calc[i * instPad],
                                             fullMask, currRepeat, 1, 1, 8);
            }
        } else {
            WholeReduceSum<Dtype, false>(dstV, calc, fullMask, (int32_t)repeat, 1, 1, 8);
        }
        calc = dstV;
        PipeBarrier<PIPE_V>();
        remain = repeat;
        repeat = DIV_ROUND_UP(remain, pad);
    }
    ResetMask();
}

/** Merge sort
 * @brief Merge sort the results from `vbitsort` to get the final `topK` results.
 *
 * @param sort0: immediate results from `vbitsort` - with `vbitsortRepeat` blocks of 32 elements
 * @param sort1: buffer for intermediate/final; same size as `sort0`
 * @param vbitsortRepeat: number of blocks of 32 elements from `vbitsort` (regional proposal)
 * @param dst: out-param receiving the buffer address holding the final results (topK elements);
 * assigned on every exit (a base sort buffer, an offset into it, or preferredDst)
 * @param topK: number of top K elements to sort out (0 means all elements)
 * @param preferredDst: preferred buffer address for the final results; if provided, should differ
 * from both `sort0` and `sort1` to avoid VEC instruction crash at runtime (**use with caution**)
 */
__inline__ __aicore__ void MrgSort(__ubuf__ float *sort0, __ubuf__ float *sort1,
                                   uint32_t vbitsortRepeat, __ubuf__ float **dst, uint32_t topK = 0,
                                   __ubuf__ float *preferredDst = nullptr)
{
    if (vbitsortRepeat <= 1) {
        *dst = sort0;
        return;
    }
    // sortLen0: element envelope of the two sort buffers; the constant-position
    // views handed to the AscendC MrgSort/DataCopy primitives below are
    // debug-side metadata only.
    const uint32_t sortLen0 = vbitsortRepeat * SORT_BLOCK_SIZE;
    // Ping-pong between the two sort buffers; the last level diverts to
    // preferredDst when provided.
    __ubuf__ float *mrgSortBuf[2] = {sort0, sort1};
    uint64_t sortRepeat = vbitsortRepeat;     // number of regional proposals to sort
    uint64_t lenPerRepeat = SORT_BLOCK_SIZE;  // number of elements per regional proposal (RP)
    uint64_t sortLen = vbitsortRepeat * SORT_BLOCK_SIZE;  // total number of elements to sort
    topK = (topK == 0 || topK > sortLen) ? sortLen : ROUND_UP(topK, BLOCK_SIZE);  /// top k to find
    uint32_t bufIdx = 0;
    uint64_t lenPerRepeatNext = 0;  // lenPerRepeat for the next iteration
    while (1) {
        uint64_t fullRepeat = sortLen / (lenPerRepeat * 4);  // full RPs for the next iteration
        uint64_t remainedLen = sortLen - fullRepeat * lenPerRepeat * 4;
        sortRepeat = fullRepeat + (remainedLen > 0 ? 1 : 0);  // sortRepeat for the next iteration
        __ubuf__ float *srcAddr = mrgSortBuf[bufIdx];
        __ubuf__ float *dstAddr =
            sortRepeat <= 1 && preferredDst ? preferredDst : mrgSortBuf[1 - bufIdx];

        uint64_t topLen = MIN(lenPerRepeat, topK);
        if (fullRepeat > 0) {
            uint64_t stride = fullRepeat * lenPerRepeat * 2;
            // vmrgsort4 -> 6-param AscendC MrgSort (topk.h precedent): the impl
            // packs the same config (repeat[7:0] | validBit[11:8]) and per-16-bit
            // element lengths and lowers to the same vmrgsort4 primitive.
            // vmrgsort4 reads four consecutive srcs from addrs[0]; keep all four
            // lens equal (trim to topLen only when fullRepeat==1).
            uint64_t firstLen = fullRepeat > 1 ? lenPerRepeat : topLen;
            MrgSortSrcList<float> srcList(UbView<float>(srcAddr, sortLen0),
                                          UbView<float>(srcAddr + stride, sortLen0),
                                          UbView<float>(srcAddr + 2 * stride, sortLen0),
                                          UbView<float>(srcAddr + 3 * stride, sortLen0));
            const uint16_t elementLengths[4] = {
                static_cast<uint16_t>(firstLen), static_cast<uint16_t>(firstLen),
                static_cast<uint16_t>(firstLen), static_cast<uint16_t>(firstLen)};
            uint32_t sortedNum[4];
            MrgSort(UbView<float>(dstAddr, sortLen0), srcList, elementLengths, sortedNum, 0xF,
                    (int32_t)fullRepeat);
            lenPerRepeatNext = firstLen * 4;  // lenPerRepeat for the next iter
        }

        sortLen = fullRepeat * lenPerRepeatNext;  // sortLen for the next iter in dstAddr
        if (remainedLen > 0) {
            uint64_t remainedRepeat = DIV_ROUND_UP(remainedLen, lenPerRepeat);
            uint64_t remainedFullRepeat = remainedLen / lenPerRepeat;
            uint64_t lastLen = MIN(remainedLen % lenPerRepeat, topLen);
            sortLen += remainedFullRepeat * topLen + lastLen;  // for the next iteration
            lastLen = (lastLen == 0) ? topLen : lastLen;       // for the last RP (partial or full)

            srcAddr +=
                fullRepeat * lenPerRepeat * 8;  // 8 = 4 * 2 (4 RPs to 1 RP, 2 floats per ele)
            dstAddr += fullRepeat * lenPerRepeatNext * 2;
            if (remainedRepeat == 1) {  // `fullRepeat > 0` is guaranteed here
                DataCopy(
                    UbView<float>(dstAddr, sortLen0), UbView<float>(srcAddr, sortLen0),
                    DataCopyParams(1, DIV_ROUND_UP(lastLen * 2 * sizeof(float), BLOCK_SIZE), 0, 0));
            } else if (remainedRepeat == 2) {
                // Unused source slots bind src0/src1 same-address views: the
                // validBit mask keeps the hardware from reading them (topk.h
                // Merge2 precedent), matching the old 2-entry addrArray.
                MrgSortSrcList<float> srcList(UbView<float>(srcAddr, sortLen0),
                                              UbView<float>(srcAddr + lenPerRepeat * 2, sortLen0),
                                              UbView<float>(srcAddr, sortLen0),
                                              UbView<float>(srcAddr + lenPerRepeat * 2, sortLen0));
                const uint16_t elementLengths[4] = {static_cast<uint16_t>(topLen),
                                                    static_cast<uint16_t>(lastLen), 0, 0};
                uint32_t sortedNum[4];
                MrgSort(UbView<float>(dstAddr, sortLen0), srcList, elementLengths, sortedNum, 0b11,
                        1);
            } else if (remainedRepeat == 3) {
                MrgSortSrcList<float> srcList(UbView<float>(srcAddr, sortLen0),
                                              UbView<float>(srcAddr + lenPerRepeat * 2, sortLen0),
                                              UbView<float>(srcAddr + lenPerRepeat * 4, sortLen0),
                                              UbView<float>(srcAddr, sortLen0));
                const uint16_t elementLengths[4] = {static_cast<uint16_t>(topLen),
                                                    static_cast<uint16_t>(topLen),
                                                    static_cast<uint16_t>(lastLen), 0};
                uint32_t sortedNum[4];
                MrgSort(UbView<float>(dstAddr, sortLen0), srcList, elementLengths, sortedNum, 0b111,
                        1);
            } else {
                MrgSortSrcList<float> srcList(UbView<float>(srcAddr, sortLen0),
                                              UbView<float>(srcAddr + lenPerRepeat * 2, sortLen0),
                                              UbView<float>(srcAddr + lenPerRepeat * 4, sortLen0),
                                              UbView<float>(srcAddr + lenPerRepeat * 6, sortLen0));
                const uint16_t elementLengths[4] = {
                    static_cast<uint16_t>(topLen), static_cast<uint16_t>(topLen),
                    static_cast<uint16_t>(topLen), static_cast<uint16_t>(lastLen)};
                uint32_t sortedNum[4];
                MrgSort(UbView<float>(dstAddr, sortLen0), srcList, elementLengths, sortedNum, 0xF,
                        1);
            }
        }
        lenPerRepeat = lenPerRepeatNext;  // lenPerRepeat for the next iteration
        bufIdx = 1 - bufIdx;
        PipeBarrier<PIPE_V>();

        if (sortRepeat <= 1) {
            *dst = dstAddr;
            return;
        }
    }
}

#define BITS_PER_DWORD 64
#define BIT_DWORD(nr) ((nr) / BITS_PER_DWORD)

inline __aicore__ void bitmapSet(__ubuf__ uint64_t *addr, uint32_t id)
{
    __ubuf__ uint64_t *p = addr + BIT_DWORD(id);
    *p |= (1ULL << (id % BITS_PER_DWORD));
}

inline __aicore__ int bitmapTest(__ubuf__ uint64_t *addr, uint32_t id)
{
    __ubuf__ uint64_t *p = addr + BIT_DWORD(id);
    return ((*p) & (1ULL << (id % BITS_PER_DWORD))) ? 1 : 0;
}

// Byte-granular GM<->UB staging with automatic alignment handling: 32B
// multiples go through the block-count DataCopy, everything else through
// DataCopyPad, which selects the byte-granular align primitive by
// sizeof(DstT) (1-byte -> b8, 2-byte -> b16, 4-byte -> b32). DstT and SrcT can
// differ (raw bytes unchanged, e.g. a float window over uint32_t sort
// buffers); the DataCopy forms below take same-dtype operands, so the
// mixed-dtype case rebinds the other side as DstT.
template <typename DstT, typename SrcT = DstT>
__aicore__ inline void CopyGmToUbufAligned(const LocalTensor<DstT> &dst,
                                           const GlobalTensor<SrcT> &src, uint32_t byteSize)
{
    if constexpr (std::is_same_v<DstT, SrcT>) {
        if (byteSize % BLOCK_SIZE == 0) {
            DataCopy(dst, src, DataCopyParams(1, byteSize / BLOCK_SIZE, 0, 0));
        } else {
            DataCopyPad(dst, src, DataCopyExtParams(1, byteSize, 0, 0, 0),
                        DataCopyPadExtParams<DstT>());
        }
    } else {
        GlobalTensor<DstT> srcView;
        srcView.SetGlobalBuffer(
            reinterpret_cast<__gm__ DstT *>(const_cast<__gm__ SrcT *>(src.GetPhyAddr())));
        if (byteSize % BLOCK_SIZE == 0) {
            DataCopy(dst, srcView, DataCopyParams(1, byteSize / BLOCK_SIZE, 0, 0));
        } else {
            DataCopyPad(dst, srcView, DataCopyExtParams(1, byteSize, 0, 0, 0),
                        DataCopyPadExtParams<DstT>());
        }
    }
}

template <typename DstT, typename SrcT = DstT>
__aicore__ inline void CopyUbufToGmAligned(const GlobalTensor<DstT> &dst,
                                           const LocalTensor<SrcT> &src, uint32_t byteSize)
{
    if constexpr (std::is_same_v<DstT, SrcT>) {
        if (byteSize % BLOCK_SIZE == 0) {
            DataCopy(dst, src, DataCopyParams(1, byteSize / BLOCK_SIZE, 0, 0));
        } else {
            DataCopyPad(dst, src, DataCopyExtParams(1, byteSize, 0, 0, 0));
        }
    } else {
        const LocalTensor<DstT> srcView = src.template ReinterpretCast<DstT>();
        if (byteSize % BLOCK_SIZE == 0) {
            DataCopy(dst, srcView, DataCopyParams(1, byteSize / BLOCK_SIZE, 0, 0));
        } else {
            DataCopyPad(dst, srcView, DataCopyExtParams(1, byteSize, 0, 0, 0));
        }
    }
}

// Up/down-cast helpers between fp32 and fp16/bf16 rows. Every Cast runs with
// isSetMask=false so the bare vconv keeps reading the caller's mask register
// (indexer_prepare_c8 calls ConvertInput inside a raw SetMask(count) window);
// the tail window programs the same register values through the exported
// SetMask plus the public ResetMask. One unconditional Cast covers fp16 and
// bf16: CAST_NONE and CAST_RINT are the same round-to-nearest-even for these
// conversions. Any other Dtype instantiates to a no-op.
template <typename Dtype>
__aicore__ inline void ConvertInput(const LocalTensor<float> &dst, const LocalTensor<Dtype> &src,
                                    uint16_t fullRepeat, uint16_t tailLen = 0)
{
    if constexpr (std::is_same_v<Dtype, float16_t> || std::is_same_v<Dtype, bfloat16_t>) {
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Cast<float, Dtype, false>(dst, src, RoundMode::CAST_NONE, fullMask, (uint8_t)fullRepeat,
                                  UnaryRepeatParams(1, 1, 8, 4));
        if (tailLen > 0) {
            SetMask(tailLen);
            Cast<float, Dtype, false>(dst[(uint32_t)fullRepeat * VECTOR_MAX_NUM_OF_FP32],
                                      src[(uint32_t)fullRepeat * VECTOR_MAX_NUM_OF_FP32],
                                      RoundMode::CAST_NONE, fullMask, 1,
                                      UnaryRepeatParams(1, 1, 8, 4));
            ResetMask();
        }
    }
}

template <typename Dtype>
__aicore__ inline void ConvertOutput(const LocalTensor<Dtype> &dst, const LocalTensor<float> &src,
                                     uint16_t fullRepeat, uint16_t tailLen = 0)
{
    if constexpr (std::is_same_v<Dtype, float16_t> || std::is_same_v<Dtype, bfloat16_t>) {
        // CAST_NONE and CAST_RINT denote the same round-to-nearest-even for lossy
        // conversions (CANN RoundMode doc), but dav_c220 implements the CAST_NONE
        // spelling only for the f32->f16 pair: the f32->bf16 pair has no CAST_NONE
        // case and the impl falls through an unsupported-mode debug assert without
        // emitting an instruction (device-verified: the bf16 destination keeps its
        // previous bytes). Pick the spelling the arch implements per dtype; both
        // lower to the same rounding on dav_c220.
        constexpr RoundMode kRound =
            std::is_same<Dtype, float16_t>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        constexpr uint32_t dstPad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
        constexpr uint32_t srcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
        Cast<Dtype, float, false>(dst, src, kRound, fullMask, (uint8_t)fullRepeat,
                                  UnaryRepeatParams(1, 1, 4, 8));
        if (tailLen > 0) {
            SetMask(tailLen);
            Cast<Dtype, float, false>(dst[(uint32_t)fullRepeat * dstPad],
                                      src[(uint32_t)fullRepeat * srcPad], kRound, fullMask, 1,
                                      UnaryRepeatParams(1, 1, 8, 4));
            ResetMask();
        }
    }
}

#endif

// Cube M0 by context length; long-context values leave 4 rows for
// RunAivSoftmaxLong's exp buffer. Shared across attention/mla_v2 (paged and dense modes).
#define SEQLEN_64 64
#define SEQLEN_12K 12288
#define SEQLEN_20K 20480
#define SEQLEN_24K 24576
#define SEQLEN_30K 30720
#define SEQLEN_48K 49152
#define SEQLEN_60K 61440
#define SEQLEN_96K 98304
inline __aicore__ uint32_t GetOptimalM0(int queryLen, int cachedLen)
{
    if (queryLen <= SEQLEN_64) {
        return 16;
    } else {
        int totalLen = queryLen + cachedLen;
        if (totalLen <= SEQLEN_12K) {
            return 128;
        } else if (totalLen <= SEQLEN_20K) {
            return 112;
        } else if (totalLen <= SEQLEN_24K) {
            return 96;
        } else if (totalLen <= SEQLEN_30K) {
            return 80;
        } else if (totalLen <= SEQLEN_48K) {
            return 64;
        } else if (totalLen <= SEQLEN_60K) {
            return 48;
        } else if (totalLen <= SEQLEN_96K) {
            return 32;
        } else {
            return 16;
        }
    }
}

/*
 * Fit the adaptive cube M0 returned by GetOptimalM0 to the head count.
 *
 * attention/mla_v2/cxa tile the query dimension as `queryTileSize = m0 / nHeads`, and
 * one tile then occupies `mSize = queryTaskLen * nHeads` cube M rows. Every L1/L0 A
 * buffer is sized for XLITE_MAX_M0 rows (MlaAicHelper::Init's static layout)
 * and so is the per-core qk GM workspace (ForwardAttnMLAV2's qk allocation),
 * while RunAivSoftmax parks its max/sum scratch at qk rows [m0, m0 + 4)
 * (RunAivSoftmax in softmax_attn_aiv.h, called by mla_v2.h's RunAiv). The
 * invariant all of that relies on is therefore
 *     queryTaskLen * nHeads <= m0 <= XLITE_MAX_M0.
 *
 * GetOptimalM0 picks m0 purely from the sequence length and knows nothing about nHeads,
 * so it returns 16 for any queryLen <= SEQLEN_64. For a model with more than 16 local
 * heads that makes `m0 / nHeads` zero, and the historic `queryTileSize = m0` fallback
 * then packs m0 * nHeads rows into a tile -- GLM-4.7-Flash (nHeads = 20) reaches 320
 * rows against a 128-row L1 buffer and a 256-row qk workspace. The resulting
 * out-of-bounds writes corrupt device memory and only surface later as a stream failure
 * (aclError:507057) on the next synchronize.
 *
 * Rounding m0 up to the smallest MBLOCKSIZE multiple that still holds every head in one
 * tile restores queryTileSize >= 1, hence mSize <= m0. The round-up keeps mSize a whole
 * number of cube M-blocks, and because GetOptimalM0's own values (128/112/96/80/64/48/
 * 32/16) are all MBLOCKSIZE multiples, this is a no-op for every head count that
 * already fits -- DeepSeek-V3 at TP16 (8 heads) keeps m0 = 16, queryTileSize = 2.
 * nHeads > XLITE_MAX_M0 cannot be served by a single tile and is rejected host side in
 * XliteOpMLAV2 / XliteOpFlashMLAV2; the XLITE_MAX_M0 clamp here only keeps the helper
 * total.
 */
inline __aicore__ uint32_t XliteFitM0ToHeads(uint32_t m0, uint32_t nHeads)
{
    const uint32_t minM0 = ROUND_UP(nHeads, MBLOCKSIZE);
    const uint32_t fitted = (minM0 > m0) ? minM0 : m0;
    return (fitted > static_cast<uint32_t>(XLITE_MAX_M0)) ? static_cast<uint32_t>(XLITE_MAX_M0)
                                                          : fitted;
}

// ---- Generic in-kernel SYS_CNT cycle sampling (micro-benchmarks) ----
// Usable for any instruction class (scalar / vector / cube / MTE): GetSystemCycle()
// (kernel_operator_sys_var_intf.h) reads the SYS_CNT counter, which ticks at a
// fixed 50 MHz - NOT at the core clock - so cycles / 50 = microseconds (20 ns
// resolution: plenty for aggregate regions, meaningless for a single op; per-op
// costs still come from an iters slope).
//
// Usage pattern inside a kernel:
//   BENCH_TICKS_DECL;          // uint64_t benchTicks[BENCH_TICK_MAX]
//   BENCH_TICK(0);             // region start
//   <measured code>            // may capture more slots mid-region (phases)
//   BENCH_TICK(1);             // issue-side end (in-order pipes only)
//   PipeBarrier<PIPE_ALL>();   // drain ALL pipes: true completion
//   BENCH_TICK(2);             // completion cycle
//   <store region results>     // e.g. the accumulator, anti-DCE
//   BENCH_TICKS_FLUSH(gm, 3);  // batch-write the slots to pre-allocated GM
//
// Two load-bearing details:
// - the PIPE_ALL barrier before the closing tick: the scalar / vector / cube /
//   MTE pipes run in parallel and instruction ISSUE is not COMPLETION. A tick
//   right after the last instruction timestamps "issued", not "retired"; the
//   tick after the barrier is the true completion time, and the tick1->tick2
//   gap is the in-flight drain.
// - register slots plus one batched flush: storing each sample to GM as it is
//   taken would put MTE3 stores inside the measured window. All slots live in
//   registers during the region and are written only after the closing tick;
//   the flush is a plain scalar store loop, which compiles on both the vec and
//   cube channels (unlike MTE copy intrinsics).
// See doc/kernels/microbench.md for the measured zero-point calibration.

#define BENCH_TICK_MAX 8        // slots per kernel, enough for phase timing
#define BENCH_CYCLES_PER_US 50  // SYS_CNT ticks at a fixed 50 MHz

#define BENCH_TICKS_DECL uint64_t benchTicks[BENCH_TICK_MAX]

#define BENCH_TICK(i) (void)(benchTicks[(i)] = (uint64_t)GetSystemCycle())
#define BENCH_TICK_PTR(tk, i) (void)((tk)[(i)] = (uint64_t)GetSystemCycle())

// Batch write n slots to the pre-allocated GM buffer (host passes int64[n]).
#define BENCH_TICKS_FLUSH(gm, n)                                               \
    do {                                                                       \
        for (uint32_t i_ = 0; i_ < (n); i_++) {                                \
            *(__gm__ uint64_t *)(gm + i_ * sizeof(uint64_t)) = benchTicks[i_]; \
        }                                                                      \
        PipeBarrier<PIPE_ALL>();                                               \
    } while (0)

// Pointer-parameterized variants for use in __aicore__ inline helper
// functions that receive benchTicks as a parameter.
#define BENCH_TICKS_FLUSH_PTR(tk, gm, n)                                   \
    do {                                                                   \
        for (uint32_t i_ = 0; i_ < (n); i_++) {                            \
            *(__gm__ uint64_t *)((gm) + i_ * sizeof(uint64_t)) = (tk)[i_]; \
        }                                                                  \
        PipeBarrier<PIPE_ALL>();                                           \
    } while (0)

#endif
