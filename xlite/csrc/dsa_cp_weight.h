/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_DSA_CP_WEIGHT_H_
#define _XLITE_DSA_CP_WEIGHT_H_

#include "nz_layout.h"

// Compatibility aliases for the DSA-CP path; shared definitions live in nz_layout.h.
constexpr size_t DSA_CP_NZ_ROWS = NZ_WEIGHT_ROWS;
constexpr size_t DSA_CP_NZ_COLUMN_BYTES = NZ_WEIGHT_COLUMN_BYTES;

inline std::vector<size_t> DsaCpWeightStorageShape(const XTensor &weight, bool nz)
{
    return NzStorageShape(weight, nz);
}

#endif
