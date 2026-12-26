/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#ifndef TRACE_LINEAR_DETREND_TILING_DATA_DEF_H
#define TRACE_LINEAR_DETREND_TILING_DATA_DEF_H
#include "register/tilingdata_base.h"
#include "../op_kernel/trace_linear_detrend_tiling.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(TraceLinearDetrendTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(TraceLinearDetrendTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TraceLinearDetrend, TraceLinearDetrendTilingDataDef)
} // namespace optiling
#endif
