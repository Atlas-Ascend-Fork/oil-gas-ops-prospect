/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */

#ifndef TRACE_AGC_RMS_TILING_DATA_DEF_H
#define TRACE_AGC_RMS_TILING_DATA_DEF_H

#include "register/tilingdata_base.h"
#include "../op_kernel/trace_agc_rms_tiling.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TraceAgcRmsTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(TraceAgcRmsTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TraceAgcRms, TraceAgcRmsTilingDataDef)
} // namespace optiling
#endif
