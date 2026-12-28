/*
 * @file matmul_fp8_e4m3_t.cpp
 *
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "matmul.h"

// fp8 e4m3fn Mmad is dav-c310-only (issue #47 T5); the TU compiles empty elsewhere, mirroring the
// host gate (XLITE_DISABLE_FP8_MATMUL).
#ifdef __DAV_C310__
MATMUL_FUNC_DEFINE(fp8_e4m3fn_t);
#endif
