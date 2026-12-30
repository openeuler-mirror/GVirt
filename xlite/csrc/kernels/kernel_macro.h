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
// Top-of-UB library-reserved zones (verified against the CANN device-side impl sources):
// - dav_3510: usable UB ends at UB_SIZE (= TMP_UB_OFFSET = TOTAL_VEC_LOCAL_SIZE); the
//   256KB bank total reserves the top 8KB for the VF stack, and library scratch
//   (GatherMask squeeze, vconv, reduce, ...) lands at [UB_SIZE, UB_SIZE + 32B) inside
//   that reserved zone — never in user UB. Top-down layouts anchor at UB_SIZE.
// - dav_c220: the library owns the top 8KB of UB, [TMP_UB_OFFSET (184KB), TOTAL_UB_SIZE
//   (192KB)); Select/AddDeqRelu write scratch at TMP_UB_OFFSET and the TPipe hard bound
//   is delta < TMP_UB_OFFSET. xlite kernels call neither today — do not introduce
//   Select/AddDeqRelu in kernels whose self-managed layouts reach above 184KB. Top-down
//   layouts anchor at UB_SIZE: nothing in the xlite call graph writes the band.
#define PINGPONG_BUF_NUM 2
// L1 -> C2 (BiasTable) DataCopy blockLen unit, in bytes. 3510 halves the unit
// and, unlike the fixpipe path, the dav_3510 compat layer does not rescale it.
#if __NPU_ARCH__ != 3510
#define C2_DATABLOCK 64  // The data block size of C2
#else
#define C2_DATABLOCK 32
#endif
#define FIXPIPE_DATABLOCK 128  // The data block size of fixpipe

// Matmul n0 hard ceiling under hasBias/hasDeqScale: the smaller of the two
// CO1-external staging windows that each hold one n0-wide column vector —
// the C2 BiasTable (CANN's BIAS_TABLE_SIZE / ASC_BT_SIZE: 1KB, 4KB on 3510)
// and the fixpipe FB deqTensor (2201: "valid num is 256" = 2KB; 3510: no
// header constant, A5-measured 512 columns = 4KB green / 768 kernel 507015).
// Applied by Matmul::Init / GroupMatmul::Init as a plain min; production
// tilings resolve within it (the host derives from the same capacities), so
// it is a defensive bound for explicit callers.
#if __NPU_ARCH__ != 3510
#define MATMUL_N0_MAX 256  // A2/A3: C2 BT 1k / FB deqTensor 2k, both 256 columns
#else
#define MATMUL_N0_MAX 512  // A5/950: FB deqTensor 4k, A5-measured (512 green, 768 x507015)
#endif
#define FLOAT_MIN -3.4028235e+38
#define FLOAT_MAX 3.4028235e+38f
#define SORT_BLOCK_SIZE 32ull
#define MGR_SORT_VALID_BITS_OFFSET 8
#define MGR_SORT_IF_EXHAUSTED_SUSPENSION_OFFSET 12
#define BYTE_BITS 8

#define MBLOCKSIZE 16
#define NBLOCKSIZE 16
#define ASCEND_L0_BYTES (64 * 1024)

// Per-element bit width; the packed 4-bit types (one byte holds two elements) report
// 4 so tile-byte derivations divide the packed byte count correctly. The fp4x2 probe
// rides a trait (not a bare type name): fp4x2_e2m1_t is only visible in dav-c310
// compilation, and matmul.h instantiates this macro from every matmul TU.
template <typename T>
struct IsFp4x2Type : std::false_type {
};
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <>
struct IsFp4x2Type<fp4x2_e2m1_t> : std::true_type {
};
#endif

#define GetDTypeBits(Dtype)                                             \
    ((std::is_same<Dtype, int4b_t>::value || IsFp4x2Type<Dtype>::value) \
         ? 4                                                            \
         : (sizeof(Dtype) * BYTE_BITS))

// fp8 device dtypes (dav_3510-only cube operands, issue #47 T5); specializations 3510-gated — fp8
// type names are only visible in dav-c310 compilation.
template <typename T>
struct IsFp8Type : std::false_type {
};
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <>
struct IsFp8Type<fp8_e4m3fn_t> : std::true_type {
};
template <>
struct IsFp8Type<fp8_e5m2_t> : std::true_type {
};
#endif

// PipeBarrier for cube-core-only pipes (M/MTE1/FIX): A5's vec channel rejects them
// (pipe_barrier accepts only MTE2/MTE3/ALL), so gate to the AIC where Mmad/fixpipe
// code actually runs; the vec-channel compilation drops the call (g_coreType is
// constexpr). Same idiom as CANN's own dav_3510 PipeBarrierImpl.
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
    // Packed 4-bit types (two elements per byte): the byte-level DMA takes
    // byte-unit dValue/srcDValue, so halve the element-unit inputs here.
    constexpr bool packed4 = std::is_same<Dtype, int4b_t>::value || IsFp4x2Type<Dtype>::value;
    int dtypeBits = packed4 ? 4 : (sizeof(Dtype) * BYTE_BITS);
    srcDValue = packed4 ? srcDValue / 2 : srcDValue;
    dValue = packed4 ? dValue / 2 : dValue;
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

// DataCopyParams for GM->L1 counts in 32-byte blocks: a burst of nValue blocks is
// nValue*32B, the GM pitch is nStride blocks (srcGap = nStride - nValue), the L1 side
// advances nValue blocks (dstGap 0). The block counts coincide with the element counts
// callers pass (kBlockSize = 32*8/dtypeBits elements = one 32B block). srcGap is
// uint16_t: a row pitch above 65535 blocks (large-vocab lm_head n = 151936) wraps and
// silently reads wrong rows — then issue one burst per row instead (full-width element
// addresses; the L0B load path is unaffected).
template <typename Dtype>
__aicore__ inline void CopyGmToL1(const LocalTensor<Dtype> &dst, const GlobalTensor<Dtype> &src,
                                  int nValue, int kBlockNum, int nStride)
{
    if (nStride - nValue > 0xFFFF) {
        constexpr bool packed4 = std::is_same<Dtype, int4b_t>::value || IsFp4x2Type<Dtype>::value;
        int dtypeBits = packed4 ? 4 : (sizeof(Dtype) * BYTE_BITS);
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
    if constexpr (IsFp8Type<Dtype>::value) {
#if __NPU_ARCH__ == 3510
        // fp8: the legacy LoadData2dParams dtype list rejects fp8 — the V2 form feeds the same
        // load_cbuf_to_cb intrinsic with identical arguments (mStep=1, kStep=repeatTimes,
        // dstStride=dstGap+1).
        if (srcNzC0Stride == 0) {
            LoadData2DParamsV2 params(0, 0, 1, static_cast<uint16_t>(kBlockNum * nBlockNum), 1, 1,
                                      false, 0);
            LoadData(dst, src[kBlockStart * nBlockNum * cubeSize], params);
        } else {
            LoadData2DParamsV2 params(0, 0, 1, static_cast<uint16_t>(nBlockNum), 1, 1, false, 0);
            for (int k = kBlockStart; k < kBlockStart + kBlockNum; k++) {
                LoadData(dst[(k - kBlockStart) * nBlockNum * cubeSize],
                         src[k * srcNzC0Stride * (32 / sizeof(Dtype))], params);
            }
        }
#endif
    } else {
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
}

template <typename Dtype>
__aicore__ inline void CopyToL0BTCol(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                     int nBlockNum, int kBlockStart, int kBlockNum, int srcStride)
{
    constexpr int dtypeBits = std::is_same<Dtype, int4b_t>::value ? 4 : (sizeof(Dtype) * BYTE_BITS);
    if constexpr (std::is_same<Dtype, int8_t>::value || std::is_same<Dtype, int4b_t>::value) {
        int cubeSize = 32 * 8 / dtypeBits;
        cubeSize = cubeSize * cubeSize;
        int dstGap = std::is_same<Dtype, int4b_t>::value ? 3 : 1;
        LoadData2dTransposeParams params(0, nBlockNum, srcStride, dstGap, 0);
        for (int k = kBlockStart; k < kBlockStart + kBlockNum; k++) {
            LoadDataWithTranspose(dst[(k - kBlockStart) * nBlockNum * cubeSize], src[k * cubeSize],
                                  params);
        }
    } else if constexpr (IsFp8Type<Dtype>::value) {
        // Unreachable: dav_3510 has no fp8 transposed L1->L0B load and the host rejects fp8
        // transpose; the empty branch keeps legacy LoadData static_asserts out of the fp8
        // instantiation.
    } else if constexpr (IsFp4x2Type<Dtype>::value) {
        // Same as fp8: no transposed fp4 L1->L0B load, host rejects it; the empty
        // branch keeps the legacy 4-arg LoadData (no fp4x2 in its SupportType list)
        // out of the fp4 instantiation.
    } else {
        int cubeSize = 512 * 8 / dtypeBits;
        LoadData2dParams params(0, nBlockNum, srcStride, 0, 0, 1, inc);
        for (int k = kBlockStart; k < kBlockStart + kBlockNum; k++) {
            LoadData(dst[(k - kBlockStart) * nBlockNum * cubeSize], src[k * cubeSize], params);
        }
    }
}

// ---- Mx (MXFP8) E8M0-scale companions, dav_3510 only ----
// One LoadData moves fp8 data to L0A/L0B and its e8m0 scale to the L0A_MX/L0B_MX
// companions (4KB, address = L0A/L0B / 16, hardware-derived). Scale fractal = 16
// rows x 2 e8m0 = one 64-element k pair; Mx x units are 16-row fractals, y units
// 32B pair fractals, L1 start = (xStart*srcStride + yStart)*32B. Scales stage GM -> L1
// by the dn2nz DataCopy (dValue=rows, nValue=pairs) — inline at the matmul.h call sites.

// Mx LoadData A: data geometry = CopyToL0ACol; the e8m0 companion rides the same
// call into L0A_MX. kBlockStart/kBlockNum are 32-element blocks; pair units /2.
template <typename Dtype>
__aicore__ inline void CopyToL0AColMx(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                      const LocalTensor<fp8_e8m0_t> &srcScale, int mBlockNum,
                                      int kBlockStart, int kBlockNum, int stagedPairs,
                                      int srcNzC0Stride = 0)
{
#if __NPU_ARCH__ == 3510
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
    LoadData2DMxParams mxParams;
    mxParams.xStartPosition = 0;
    // One mx scale pair covers 64 elements; a 32B c0 block holds 32 fp8 elements
    // (half a pair) or 64 fp4 elements (a whole pair), so the pair units scale with
    // the operand width.
    constexpr int elemsPerBlock = 32 * BYTE_BITS / GetDTypeBits(Dtype);
    mxParams.yStartPosition = static_cast<uint16_t>(kBlockStart * elemsPerBlock / 64);
    mxParams.xStep = static_cast<uint8_t>(mBlockNum);
    mxParams.yStep = static_cast<uint8_t>(DIV_ROUND_UP(kBlockNum * elemsPerBlock, 64));
    mxParams.srcStride = static_cast<uint16_t>(stagedPairs);
    mxParams.dstStride = mxParams.yStep;
    // fp4x2 passes dst/src at their own dtype: the 5-arg LoadData whitelist
    // gates the src (fp4x2_e2m1_t/e1m2_t or the fp8 tuples) and its impl
    // dispatches to load_cbuf_to_ca_s4 for fp4 regardless of the dst type.
    LoadData(dst, src, srcScale, params, mxParams);
#endif
}

// Mx LoadData B: mirrors CopyToL0AColMx with N in place of M -- the staged B
// window is the same ND->NZ fractal grid, so grid strides and the hw
// kStartPosition follow the conventions that keep the A-side multi-fractal
// load correct; the e8m0 companion rides the same call into L0B_MX.
template <typename Dtype>
__aicore__ inline void CopyToL0BColMx(const LocalTensor<Dtype> &dst, const LocalTensor<Dtype> &src,
                                      const LocalTensor<fp8_e8m0_t> &srcScale, int nBlockNum,
                                      int kBlockStart, int kBlockNum, int stagedPairs,
                                      int srcNzC0Stride = 0)
{
#if __NPU_ARCH__ == 3510
    int srcPitch = srcNzC0Stride == 0 ? nBlockNum : srcNzC0Stride / 16;
    LoadData2DParamsV2 params;
    params.mStartPosition = 0;
    params.kStartPosition = static_cast<uint32_t>(kBlockStart);
    params.mStep = static_cast<uint16_t>(nBlockNum);
    params.kStep = static_cast<uint16_t>(kBlockNum);
    params.srcStride = srcPitch;
    params.dstStride = static_cast<uint16_t>(nBlockNum);
    params.ifTranspose = false;
    params.sid = 0;
    LoadData2DMxParams mxParams;
    mxParams.xStartPosition = 0;
    // Same dtype-scaled pair arithmetic as the A-side mx load (one 32B c0 block =
    // half a pair for fp8, a whole pair for packed fp4x2).
    constexpr int elemsPerBlock = 32 * BYTE_BITS / GetDTypeBits(Dtype);
    mxParams.yStartPosition = static_cast<uint16_t>(kBlockStart * elemsPerBlock / 64);
    mxParams.xStep = static_cast<uint8_t>(nBlockNum);
    mxParams.yStep = static_cast<uint8_t>(DIV_ROUND_UP(kBlockNum * elemsPerBlock, 64));
    mxParams.srcStride = static_cast<uint16_t>(stagedPairs);
    mxParams.dstStride = mxParams.yStep;
    // Same dtype-pass-through as the A-side mx load: the s4 intrinsic variant
    // is selected by the src dtype inside the 5-arg LoadData.
    LoadData(dst, src, srcScale, params, mxParams);
#endif
}

// Mx=true: microscaling Mmad — e8m0 scales ride the L0A_MX/L0B_MX companions
// (CopyToL0AColMx/CopyToL0BColMx); only Mx instantiations reference MmadMx.
template <bool Mx = false, typename Dtype, typename MatDtype>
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
    if constexpr (Mx) {
        MmadMx(c, a, b, params);
    } else {
        Mmad(c, a, b, params);
    }
}

template <bool Mx = false, typename Dtype, typename MatDtype>
__aicore__ inline void CalMmadWithBias(const LocalTensor<MatDtype> &c, const LocalTensor<Dtype> &a,
                                       const LocalTensor<Dtype> &b,
                                       const LocalTensor<MatDtype> &bias, int m, int n, int k)
{
    MmadParams params;
    params.m = m;
    params.n = n;
    params.k = k;
    params.cmatrixInitVal = false;
    if constexpr (Mx) {
        MmadMx(c, a, b, bias, params);
    } else {
        Mmad(c, a, b, bias, params);
    }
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

// Views are unguarded so the VEC and CUBE passes both see them (MIX kernels' RunAic
// binds raw GM members through GmView). LocalTensor view over a member __ubuf__
// pointer: constant position, runtime address — a member tensor object would turn the
// position into a runtime load, keeping the wrappers' position dispatch alive and
// arming --cce-auto-sync around every call.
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

// Unified pattern-form de-interleave over the fixed call-site geometry (src0BlockStride=1,
// repeatTimes=repeatRegs, src0RepeatStride=8); pattern 1 selects the even lanes, pattern 2
// the odd. One name, two arch branches:
// - dav_c220: the deprecated 1:1 immediate form — emits the bare vreducev2 with zero mask
//   side effects, taking its window from the ambient mask register (the caller pins it via
//   SetMask first). src1 is never dereferenced but its address is formed, so bind the
//   same-address view of src — never the 4-arg overload, whose derived nullsrc1 reads
//   outside src0 (deterministic 507035 crash). The non-deprecated immediate form is
//   avoided: it leaves the (0, mask) residue per call. Retained on purpose; removed only
//   with the deprecation itself.
// - dav_c310: the non-deprecated count-mode squeeze (reduceMode=true, device-verified; the
//   bit form raises "scalar instruction is abnormal" on A5) of the same legacy patternMode
//   1/2 — the vlds DIST_DINTLV_B32 path has no dav-c310-vec lowering. It sets its own mask
//   from `pattern`, leaves the (0, count) residue, and restores full mask + norm mode on
//   exit, so the entry mask state is irrelevant and every call exits with the pinned
//   full-mask contract (odd/even streams are two independent calls, odd first). The squeeze
//   borrows a 32-byte library scratch above UB_SIZE (dav_3510 VF-stack reserved zone; u32
//   squeezes never touch it — the pattern comes from the mask register via MoveMask).
//   Each output stream lands densely at dst[0..32*repeatRegs) with src read over
//   [0..64*repeatRegs) — callers window the tensors accordingly. u32 only on dav_c310
//   (B32 interleave unit).
template <typename T>
__aicore__ inline void GatherMask(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                                  const uint8_t pattern, uint16_t repeatRegs)
{
#if defined(__DAV_C310_VEC__)
    uint64_t rsvdCnt = 0;
    GatherMask(dst, src, pattern, true, VECTOR_MAX_NUM_OF_FP32,
               GatherMaskParams(1, repeatRegs, 8, 0), rsvdCnt);
    // Restore the entry state: count residue out, full mask + norm mode in.
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    SetMaskNorm();
#else  // __DAV_C220_VEC__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    GatherMask(dst, src, src, pattern, GatherMaskParams(1, repeatRegs, 8, 0));
#pragma clang diagnostic pop
#endif
}

// Mask-register state helpers program set_vector_mask through the public AscendC
// API (SetVectorMask<T>(high, low) / ResetMask / SetMaskNorm); callers consume the
// register via Level-0 isSetMask=false calls and the deprecated GatherMask 1:1 form
// (zero side effects). The dav_c310 GatherMask squeeze is the exception: its count-mode
// leaves the (0, count) residue, and its trailing full-mask+norm restore is
// load-bearing. The 1-arg SetVectorMask<T>(len) form is NOT used: it special-cases
// len==typeLen/len>=128 into a full mask (AscendCUtils::SetMask), unlike this
// pure bit-mask computation.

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

#if __NPU_ARCH__ == 3510
// Fast Exp trait for Reg::Exp: one hardware vexp, subnormal results (< FLT_MIN)
// flushed to zero; skips the INTRINSIC-mode 8-op subnormal fixup chain per repeat.
static constexpr AscendC::Reg::ExpSpecificMode EXP_FAST_MODE = {
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::ExpAlgo::PRECISION_1ULP_FTZ_TRUE};

// Rank-1 state update state[r][c] += delta[r] * k[c], register-resident:
// separate Mul/Add matches the Level-0 op order bit-for-bit.
template <typename T>
__simd_vf__ inline void OuterProductAccVF(__ubuf__ T *stateAddr, __ubuf__ T *deltaAddr,
                                          __ubuf__ T *kAddr, uint32_t count, uint32_t rowElems,
                                          uint16_t rows)
{
    AscendC::Reg::RegTensor<T> kReg;
    AscendC::Reg::RegTensor<T> dReg;
    AscendC::Reg::RegTensor<T> sReg;
    AscendC::Reg::RegTensor<T> prodReg;
    AscendC::Reg::MaskReg mask;
    __ubuf__ T *stateRow = stateAddr;
    __ubuf__ T *deltaRow = deltaAddr;
    for (uint16_t r = 0; r < rows; ++r) {
        uint32_t remain = count;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(dReg, deltaRow);
        AscendC::Reg::LoadAlign(kReg, kAddr);
        AscendC::Reg::LoadAlign(sReg, stateRow);
        AscendC::Reg::Mul(prodReg, dReg, kReg, mask);
        AscendC::Reg::Add(sReg, sReg, prodReg, mask);
        AscendC::Reg::StoreAlign(stateRow, sReg, mask);
        stateRow += rowElems;
        deltaRow += 1;
    }
}

// Row dot products dst[r] = sum_c state[r][c] * vec[c] over one 64-row x kDim
// tile (dav_c310 only): the Level-0 chain is the broadcast Mul (src1 repeat
// stride 0) + half-fold Add + WholeReduceSum, which round-trips the product
// tile through UB between every op. Per row the products stay
// register-resident and the row sum comes from the same vcadd tree the
// memory WholeReduceSum lowers to on 3510 (LoadAlign + Reg::Reduce +
// StoreUnAlign), so the reduction order is identical. Separate Mul/Add keeps
// the Level-0 op order, so active lanes match it bit-for-bit. FOLD mirrors
// the kDim == 128 fold-into-upper-half: the register Add folds the two
// 64-column chunks before the single tree, exactly the membase op order.
// !FOLD && TAIL mirrors the double WholeReduceSum + repeat=1 Add path for
// other kDim: each chunk reduces to a scalar and the scalars are added
// (vcadd leaves each row sum in lane 0; the one-lane Add window matches the
// per-row scalar add). !FOLD && !TAIL is the single-chunk kDim <= 64 path.
// The vec row is re-read per row, the register equivalent of the Level-0
// Rep0 broadcast re-read of the same UB window. Per-row fresh counts feed
// UpdateMask's POST_UPDATE state; plain pointers instead of CreateAddrReg
// because the vag drops the loop index on 3510.
template <typename T, bool FOLD, bool TAIL>
__simd_vf__ inline void MatVecRowReduceVF(__ubuf__ T *stateAddr, __ubuf__ T *vecAddr,
                                          __ubuf__ T *dstAddr, uint32_t headCount,
                                          uint32_t tailCount, uint32_t rowElems, uint16_t rows)
{
    AscendC::Reg::RegTensor<T> s0Reg;
    AscendC::Reg::RegTensor<T> s1Reg;
    AscendC::Reg::RegTensor<T> v0Reg;
    AscendC::Reg::RegTensor<T> v1Reg;
    AscendC::Reg::RegTensor<T> p0Reg;
    AscendC::Reg::RegTensor<T> p1Reg;
    AscendC::Reg::RegTensor<T> sum0Reg;
    AscendC::Reg::RegTensor<T> sum1Reg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg tailMask;
    AscendC::Reg::UnalignReg ureg;
    __ubuf__ T *stateRow = stateAddr;
    __ubuf__ T *dstRow = dstAddr;
    for (uint16_t r = 0; r < rows; ++r) {
        // Fresh per-row copies: UpdateMask's POST_UPDATE countdown consumes the
        // scalar it is handed, so the row-invariant counts must be re-armed.
        uint32_t head = headCount;
        uint32_t tail = tailCount;
        uint32_t oneLane = 1;
        mask = AscendC::Reg::UpdateMask<T>(head);
        AscendC::Reg::LoadAlign(s0Reg, stateRow);
        AscendC::Reg::LoadAlign(v0Reg, vecAddr);
        AscendC::Reg::Mul(p0Reg, s0Reg, v0Reg, mask);
        if constexpr (FOLD) {
            AscendC::Reg::LoadAlign(s1Reg, stateRow + 64);
            AscendC::Reg::LoadAlign(v1Reg, vecAddr + 64);
            AscendC::Reg::Mul(p1Reg, s1Reg, v1Reg, mask);
            AscendC::Reg::Add(p1Reg, p0Reg, p1Reg, mask);
            AscendC::Reg::Reduce<AscendC::ReduceType::SUM, T>(sum0Reg, p1Reg, mask);
        } else {
            AscendC::Reg::Reduce<AscendC::ReduceType::SUM, T>(sum0Reg, p0Reg, mask);
            if constexpr (TAIL) {
                tailMask = AscendC::Reg::UpdateMask<T>(tail);
                AscendC::Reg::LoadAlign(s1Reg, stateRow + 64);
                AscendC::Reg::LoadAlign(v1Reg, vecAddr + 64);
                AscendC::Reg::Mul(p1Reg, s1Reg, v1Reg, tailMask);
                AscendC::Reg::Reduce<AscendC::ReduceType::SUM, T>(sum1Reg, p1Reg, tailMask);
                mask = AscendC::Reg::UpdateMask<T>(oneLane);
                AscendC::Reg::Add(sum0Reg, sum0Reg, sum1Reg, mask);
            }
        }
        AscendC::Reg::StoreUnAlign<T>(dstRow, sum0Reg, ureg, 1);
        stateRow += rowElems;
    }
    AscendC::Reg::StoreUnAlignPost<T>(dstRow, ureg, 0);
}
#endif

// Tree-reduction helpers exist in two signatures per entry point: raw __ubuf__
// pointer overloads (build entry views per call) and LocalTensor overloads (take
// caller-held views; the softmax hot loops call these — see the LocalTensor-family
// note). Bodies are identical apart from entry construction; every call passes
// isSetMask=false so the bare instruction runs under the mask register like the CCE
// original. Tree structure and stride/mask arguments are unchanged.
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

// LocalTensor overloads of the tree-reduction family: passing the caller-held view
// keeps the tensor a single SSA value across the softmax hot loop; the raw-pointer
// form rebuilds entry views per call, and under --cce-auto-sync each rebuild arms
// extra scalar-pipe sync words (measured +6.4% aiv_scalar on mla_v2 prefill). Callers
// outside the softmax loops stay on the raw-pointer form (neutral there).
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
            // vmrgsort4 -> 6-param AscendC MrgSort (topk.h precedent): same config and
            // per-16-bit lengths, same primitive. vmrgsort4 reads four consecutive srcs;
            // keep all four lens equal (trim to topLen only when fullRepeat==1).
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

// Byte-granular GM<->UB staging: 32B multiples go through the block-count DataCopy,
// everything else through DataCopyPad (align primitive picked by sizeof(DstT)).
// DstT/SrcT can differ (raw bytes unchanged); the DataCopy forms take same-dtype
// operands, so the mixed-dtype case rebinds the other side.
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

// Up/down-cast helpers between fp32 and fp16/bf16 rows. Every Cast runs
// isSetMask=false so the bare vconv keeps the caller's mask register (the tail window
// programs the same values via SetMask/ResetMask). One Cast covers fp16 and bf16:
// CAST_NONE and CAST_RINT are the same round-to-nearest-even here.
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
        // CAST_NONE and CAST_RINT are the same round-to-nearest-even for lossy
        // conversions, but dav_c220 implements CAST_NONE only for f32->f16: f32->bf16
        // falls through an unsupported-mode assert without emitting an instruction
        // (device-verified). Pick the spelling the arch implements per dtype.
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
 * Fit GetOptimalM0's adaptive cube M0 to the head count. Tiles occupy mSize =
 * queryTaskLen * nHeads M rows while every L1/L0 A buffer, the qk workspace, and
 * RunAivSoftmax's parked scratch (qk rows [m0, m0+4)) are sized for m0 <= XLITE_MAX_M0,
 * so the invariant is queryTaskLen * nHeads <= m0 <= XLITE_MAX_M0.
 * GetOptimalM0 knows nothing about nHeads and returns 16 for queryLen <= SEQLEN_64:
 * with > 16 local heads the queryTileSize = m0 fallback packs m0*nHeads rows —
 * GLM-4.7-Flash (20 heads) reaches 320 rows against a 128-row buffer, corrupting
 * device memory (surfacing as aclError:507057 on the next synchronize).
 * Rounding m0 up to the smallest head-covering MBLOCKSIZE multiple restores
 * queryTileSize >= 1 (no-op for head counts that already fit; GetOptimalM0's values
 * are all MBLOCKSIZE multiples). nHeads > XLITE_MAX_M0 is rejected host-side.
 */
inline __aicore__ uint32_t XliteFitM0ToHeads(uint32_t m0, uint32_t nHeads)
{
    const uint32_t minM0 = ROUND_UP(nHeads, MBLOCKSIZE);
    const uint32_t fitted = (minM0 > m0) ? minM0 : m0;
    return (fitted > static_cast<uint32_t>(XLITE_MAX_M0)) ? static_cast<uint32_t>(XLITE_MAX_M0)
                                                          : fitted;
}

// ---- Generic in-kernel SYS_CNT cycle sampling (micro-benchmarks) ----
// GetSystemCycle() reads SYS_CNT, ticking at a fixed 50 MHz (NOT the core clock):
// cycles/50 = microseconds — 20ns resolution, plenty for aggregate regions but
// meaningless for a single op (per-op costs come from an iters slope).
// Usage: BENCH_TICKS_DECL; BENCH_TICK(0); <code>; BENCH_TICK(1) (issue-side end,
// in-order pipes only); PipeBarrier<PIPE_ALL>(); BENCH_TICK(2) (completion);
// <store region results>; BENCH_TICKS_FLUSH(gm, 3) batch-writes the slots to GM.
// Two load-bearing details: the PIPE_ALL barrier before the closing tick — pipes run
// in parallel and ISSUE is not COMPLETION, so the post-barrier tick is the true end
// and the tick1->tick2 gap is the drain; and register slots + one batched flush —
// per-sample GM stores would put MTE3 traffic inside the measured window, and the
// scalar flush loop compiles on both the vec and cube channels.
// See doc/kernels/microbench.md for the zero-point calibration.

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
