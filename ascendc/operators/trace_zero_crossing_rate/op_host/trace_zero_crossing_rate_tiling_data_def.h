/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#ifndef TRACE_ZERO_CROSSING_RATE_TILING_DATA_DEF_H
#define TRACE_ZERO_CROSSING_RATE_TILING_DATA_DEF_H
#include "register/tilingdata_base.h"
#include "../op_kernel/trace_zero_crossing_rate_tiling.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(TraceZeroCrossingRateTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(TraceZeroCrossingRateTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TraceZeroCrossingRate, TraceZeroCrossingRateTilingDataDef)
} // namespace optiling
#endif
