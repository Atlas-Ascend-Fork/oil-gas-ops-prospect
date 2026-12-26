/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#ifndef FULL_WEIGHTING_RESTRICT3D_TILING_DATA_DEF_H
#define FULL_WEIGHTING_RESTRICT3D_TILING_DATA_DEF_H
#include "register/tilingdata_base.h"
#include "../op_kernel/full_weighting_restrict3d_tiling.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(FullWeightingRestrict3dTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(FullWeightingRestrict3dTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FullWeightingRestrict3d, FullWeightingRestrict3dTilingDataDef)
} // namespace optiling
#endif
