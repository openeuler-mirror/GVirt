/*
 * @file matmul_mx_fp8_e4m3_t.cpp
 *
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. all rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "matmul.h"

// MXFP8 MmadMx is dav-c310-only (issue #47 T5 Phase B1); the TU compiles empty
// elsewhere, mirroring the host gate (XLITE_DISABLE_FP8_MATMUL).
#ifdef __DAV_C310__
MATMUL_MX_FUNC_DEFINE(fp8_e4m3fn_t);
#endif
