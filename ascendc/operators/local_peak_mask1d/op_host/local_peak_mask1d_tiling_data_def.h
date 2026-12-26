/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#ifndef LOCAL_PEAK_MASK1D_TILING_DATA_DEF_H
#define LOCAL_PEAK_MASK1D_TILING_DATA_DEF_H
#include "register/tilingdata_base.h"
#include "../op_kernel/local_peak_mask1d_tiling.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(LocalPeakMask1dTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(LocalPeakMask1dTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(LocalPeakMask1d, LocalPeakMask1dTilingDataDef)
} // namespace optiling
#endif
