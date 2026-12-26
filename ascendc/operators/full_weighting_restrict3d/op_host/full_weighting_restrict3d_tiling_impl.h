/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#pragma once

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "og_tiling_context.h"
#include "full_weighting_restrict3d_tiling.h"

namespace optiling {
inline ge::graphStatus FullWeightingRestrict3dTiling(gert::TilingContext* c)
{
    if (!c || !c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetInputDesc(0) ||
        c->GetInputDesc(0)->GetDataType() != ge::DT_FLOAT)
        return ge::GRAPH_FAILED;
    const auto& s = c->GetInputShape(0)->GetStorageShape();
    if (s.GetDimNum() != 4)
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
        if ((s.GetDim(1) & 1) || (s.GetDim(2) & 1) || (s.GetDim(3) & 1))
            return ge::GRAPH_FAILED;
        uint64_t count = 1;
        for (int i = 0; i < 4; ++i) {
            if (uint64_t(s.GetDim(i)) > UINT32_MAX / count)
                return ge::GRAPH_FAILED;
            count *= s.GetDim(i);
        }
        const auto t = fwr::MakeShapePlan(s.GetDim(0), s.GetDim(1) / 2, s.GetDim(2) / 2, s.GetDim(3) / 2, ub, cores);
        c->SetBlockDim(t.blocks);
        return OgOpsCommon::StoreTilingData(c->GetRawTilingData(), t) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
    } catch (const std::exception&) {
        return ge::GRAPH_FAILED;
    }
}
} // namespace optiling
