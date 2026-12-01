/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * SwapAlign2NatGrad host：OpDef / InferShape / InferDataType / Tiling。
 *
 *   grad_output [N,V'*U',H',W'] -> grad_input [N,C,H,W]
 */

#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "og_tiling_context.h"
#include "swap_align2nat_grad_tiling_data_def.h"
#include "swap_align2nat_grad_tiling_core.h"

namespace {

constexpr uint32_t kGradOutput = 0;
constexpr uint32_t kGradInput = 0;
constexpr int64_t kAttrLambda = 0;
constexpr int64_t kAttrBatchSize = 1;
constexpr int64_t kAttrChannels = 2;
constexpr int64_t kAttrHeight = 3;
constexpr int64_t kAttrWidth = 4;

int64_t ReadIntAttr(const gert::RuntimeAttrs* attrs, int64_t index, int64_t defaultValue)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const int64_t* value = attrs->GetInt(index);
    return value == nullptr ? defaultValue : *value;
}

struct SwapAlignGradShape {
    int64_t n = 0;
    int64_t c = 0;
    int64_t h = 0;
    int64_t w = 0;
    int64_t lambdaVal = 1;
};

bool CollectShape(gert::TilingContext* context, SwapAlignGradShape& shape)
{
    const gert::StorageShape* gradStorage = context->GetInputShape(kGradOutput);
    const auto gradDesc = context->GetInputDesc(kGradOutput);
    if (gradStorage == nullptr || gradDesc == nullptr || gradDesc->GetDataType() != ge::DT_FLOAT) {
        return false;
    }
    if (gradStorage->GetOriginShape().GetDimNum() != 4) {
        return false;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    shape.n = ReadIntAttr(attrs, kAttrBatchSize, 1);
    shape.c = ReadIntAttr(attrs, kAttrChannels, 1);
    shape.h = ReadIntAttr(attrs, kAttrHeight, 1);
    shape.w = ReadIntAttr(attrs, kAttrWidth, 1);
    shape.lambdaVal = ReadIntAttr(attrs, kAttrLambda, 1);
    return true;
}

} // namespace

namespace optiling {

static ge::graphStatus SwapAlign2NatGradTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    SwapAlignGradShape shape;
    if (!CollectShape(context, shape)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    SwapAlign2NatGradTilingData tiling{};
    SwapAlign2NatGradHost::SwapAlign2NatGradPlan plan;
    if (!SwapAlign2NatGradHost::ComputeSwapAlign2NatGradTilingCore(shape.n, shape.c, shape.h, shape.w, shape.lambdaVal,
                                                                   platform.GetCoreNumAiv(), tiling, plan)) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(plan.blockDim);
    context->SetTilingKey(plan.tilingKey);
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(plan.totalWorkspace);
    if (!OgOpsCommon::StoreTilingData(context->GetRawTilingData(), tiling)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus SwapAlign2NatGradInferShape(gert::InferShapeContext* context)
{
    gert::Shape* out = context->GetOutputShape(kGradInput);
    if (out == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t n = ReadIntAttr(attrs, kAttrBatchSize, 1);
    const int64_t c = ReadIntAttr(attrs, kAttrChannels, 1);
    const int64_t h = ReadIntAttr(attrs, kAttrHeight, 1);
    const int64_t w = ReadIntAttr(attrs, kAttrWidth, 1);
    if (n < 0 || c < 0 || h < 0 || w < 0) {
        return ge::GRAPH_FAILED;
    }
    out->SetDimNum(4);
    out->SetDim(0, n);
    out->SetDim(1, c);
    out->SetDim(2, h);
    out->SetDim(3, w);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SwapAlign2NatGradInferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kGradInput, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class SwapAlign2NatGrad : public OpDef {
public:
    explicit SwapAlign2NatGrad(const char* name) : OpDef(name)
    {
        this->Input("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("lambda_val").AttrType(OPTIONAL).Int(1);
        this->Attr("batch_size").AttrType(OPTIONAL).Int(1);
        this->Attr("channels").AttrType(OPTIONAL).Int(1);
        this->Attr("height").AttrType(OPTIONAL).Int(1);
        this->Attr("width").AttrType(OPTIONAL).Int(1);
        this->SetInferShape(ge::SwapAlign2NatGradInferShape).SetInferDataType(ge::SwapAlign2NatGradInferDataType);
        this->AICore().SetTiling(optiling::SwapAlign2NatGradTilingFunc);
        AddAscend910bElementwiseConfig(*this, "swap_align2nat_grad");
    }
};

OP_ADD(SwapAlign2NatGrad);
} // namespace ops
