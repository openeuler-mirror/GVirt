/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "group_matmul.h"

// A5 (dav-c310, __NPU_ARCH__ 3510): CANN's LoadData 2dv2 does not support int4b_t
// (dav_3510/kernel_operator_mm_impl.h static_asserts the L1->L0A/L0B load type
// list to uint8/int8/uint16/int16/half/bf16/float/int32/uint32). The int4 group
// matmul kernel is excluded until an A5-native 4-bit load path lands; host
// dispatch (op.cpp, gated by XLITE_DISABLE_INT4_MATMUL from CMake) reports
// unsupported.
#ifndef __DAV_C310__
GROUPMATMUL_FUNC_DEFINE(int4b_t);
#endif
