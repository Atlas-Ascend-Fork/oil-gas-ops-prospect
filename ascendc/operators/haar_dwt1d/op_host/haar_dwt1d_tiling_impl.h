/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#pragma once

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "og_tiling_context.h"
#include "haar_dwt1d_tiling.h"

namespace optiling {
inline ge::graphStatus HaarDwt1dTiling(gert::TilingContext* c)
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
        const auto t = calc_haar_dwt1d_tiling_params(s.GetDim(0), s.GetDim(1), ub, cores);
        if (!t.blocks)
            return ge::GRAPH_FAILED;
        c->SetBlockDim(t.blocks);
        return OgOpsCommon::StoreTilingData(c->GetRawTilingData(), t) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
    } catch (const std::exception&) {
        return ge::GRAPH_FAILED;
    }
}
} // namespace optiling
