/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#pragma once
#include <cstring>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "og_tiling_context.h"
#include "ricker_wavelet_tiling.h"

namespace optiling {
inline ge::graphStatus RickerWaveletTiling(gert::TilingContext* c)
{
    if (!c || !c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetAttrs() || !c->GetInputDesc(0) ||
        c->GetInputDesc(0)->GetDataType() != ge::DT_FLOAT)
        return ge::GRAPH_FAILED;
    const auto& s = c->GetInputShape(0)->GetStorageShape();
    if (s.GetDimNum() != 1)
        return ge::GRAPH_FAILED;
    double v[3];
    for (size_t i = 0; i < 3; ++i) {
        const auto* bits = c->GetAttrs()->GetAttrPointer<int64_t>(i);
        if (!bits)
            return ge::GRAPH_FAILED;
        std::memcpy(&v[i], bits, sizeof(double));
    }
    platform_ascendc::PlatformAscendC p(c->GetPlatformInfo());
    uint64_t ub = 0;
    p.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    auto* ws = c->GetWorkspaceSizes(1);
    if (!ws)
        return ge::GRAPH_FAILED;
    ws[0] = 0;
    try {
        auto plan = ricker::MakePlan(s.GetDim(0), v[0], v[1], v[2], p.GetCoreNumAiv(), ub);
        const auto& t = plan.tiling;
        c->SetBlockDim(plan.blocks);
        return OgOpsCommon::StoreTilingData(c->GetRawTilingData(), t) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
    } catch (const std::exception&) {
        return ge::GRAPH_FAILED;
    }
}
} // namespace optiling
