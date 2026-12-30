/*
 * @file matmul_mx_fp4x2_e2m1_t.cpp
 *
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. all rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "matmul.h"

// MXFP4 (W4A4, issue #47 T5 Phase A): packed fp4x2_e2m1 operands with per-32-group
// e8m0 scales applied in-cube by MmadMx. dav-c310-only (the fp4x2_e2m1_t device
// type and asc_mmad_mx's fp4xfp4 combination are 3510-gated); the TU compiles
// empty elsewhere, mirroring the fp8 mx TU and the host gate.
#ifdef __DAV_C310__
MATMUL_MX_FUNC_DEFINE(fp4x2_e2m1_t);
#endif
