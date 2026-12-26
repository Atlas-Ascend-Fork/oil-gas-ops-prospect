/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#ifndef SEISMIC_TIME_POWER_GAIN_TILING_DATA_DEF_H
#define SEISMIC_TIME_POWER_GAIN_TILING_DATA_DEF_H
#include "register/tilingdata_base.h"
#include "../op_kernel/seismic_time_power_gain_tiling.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(SeismicTimePowerGainTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(SeismicTimePowerGainTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SeismicTimePowerGain, SeismicTimePowerGainTilingDataDef)
} // namespace optiling
#endif
