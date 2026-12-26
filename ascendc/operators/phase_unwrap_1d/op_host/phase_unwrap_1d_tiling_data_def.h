/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */

#ifndef PHASE_UNWRAP_1D_TILING_DATA_DEF_H
#define PHASE_UNWRAP_1D_TILING_DATA_DEF_H

#include "register/tilingdata_base.h"
#include "../op_kernel/phase_unwrap_1d_tiling.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(PhaseUnwrap1dTilingDataDef)
TILING_DATA_FIELD_DEF_ARR(uint32_t, sizeof(PhaseUnwrap1dTilingData) / sizeof(uint32_t), words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PhaseUnwrap1d, PhaseUnwrap1dTilingDataDef)
} // namespace optiling
#endif
