/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#ifndef SPECTRAL_WHITENING_SMOOTH_TILING_DATA_DEF_H
#define SPECTRAL_WHITENING_SMOOTH_TILING_DATA_DEF_H
#include "register/tilingdata_base.h"
#include "../op_kernel/spectral_whitening_smooth_tiling.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(SpectralWhiteningSmoothTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(SpectralWhiteningSmoothTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SpectralWhiteningSmooth, SpectralWhiteningSmoothTilingDataDef)
} // namespace optiling
#endif
