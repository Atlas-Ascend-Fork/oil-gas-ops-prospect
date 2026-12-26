/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */

#pragma once

#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "og_tiling_context.h"
#include "phase_unwrap_1d_tiling.h"

namespace optiling {
inline ge::graphStatus PhaseUnwrap1dTiling(gert::TilingContext* c)
{
    if (!c || !c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetInputDesc(0) ||
        c->GetInputDesc(0)->GetDataType() != ge::DT_FLOAT)
        return ge::GRAPH_FAILED;
    const auto& s = c->GetInputShape(0)->GetStorageShape();
    if (s.GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    for (size_t i = 0; i < s.GetDimNum(); ++i)
        if (s.GetDim(i) <= 0)
            return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const auto cores = platform.GetCoreNumAiv();
    if (!cores)
        return ge::GRAPH_FAILED;
    auto* ws = c->GetWorkspaceSizes(1);
    if (!ws)
        return ge::GRAPH_FAILED;
    ws[0] = 0;
    try {
        PhaseUnwrap1dTilingData t{};
        if (!PhaseUnwrapHost::MakePlan(s.GetDim(0), s.GetDim(1), cores, ub, platform.GetLibApiWorkSpaceSize(), t,
                                       ws[0]))
            return ge::GRAPH_FAILED;
        c->SetBlockDim(t.blockDim);
        // All row segments must be resident together at the cross-core barrier.
        constexpr uint32_t batchSchedule = 1;
        if (t.blocksPerRow > 1 && c->SetScheduleMode(batchSchedule) != ge::GRAPH_SUCCESS)
            return ge::GRAPH_FAILED;
        return OgOpsCommon::StoreTilingData(c->GetRawTilingData(), t) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
    } catch (const std::exception&) {
        return ge::GRAPH_FAILED;
    }
}
} // namespace optiling
