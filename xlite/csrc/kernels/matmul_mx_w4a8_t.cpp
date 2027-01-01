/*
 * @file matmul_mx_w4a8_t.cpp
 *
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "matmul_mx_w4a8.h"

// MXFP W4A8 (issue #47 T5), dav-c310-only: fp8 MmadMx and the UB->L1 producer
// path are 3510-gated; the TU compiles empty elsewhere, like the other mx TUs.
#ifdef __DAV_C310__
MATMUL_MX_W4A8_FUNC_DEFINE();
#endif
