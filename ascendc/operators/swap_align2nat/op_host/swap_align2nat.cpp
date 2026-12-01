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
 * SwapAlign2Nat host：OpDef / InferShape / InferDataType / Tiling。
 *
 *   X [N,C,H,W], C=V*U, V==U -> Y [N,V'*U',H',W']
 *   V'=lambda*V, U'=lambda*U, H'=ceil(H/lambda), W'=ceil(W/lambda)
 */

#include <cmath>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "og_tiling_context.h"
#include "swap_align2nat_tiling_data_def.h"
#include "swap_align2nat_tiling_core.h"

namespace {

constexpr uint32_t kInput = 0;
constexpr uint32_t kOutput = 0;
constexpr int64_t kAttrLambda = 0;
constexpr int64_t kAttrPad = 1;

int64_t ReadIntAttr(const gert::RuntimeAttrs* attrs, int64_t index, int64_t defaultValue)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const int64_t* value = attrs->GetInt(index);
    return value == nullptr ? defaultValue : *value;
}

float ReadFloatAttr(const gert::RuntimeAttrs* attrs, int64_t index, float defaultValue)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const float* value = attrs->GetFloat(index);
    return value == nullptr ? defaultValue : *value;
}

bool IsPerfectSquare(int64_t c, int64_t& root)
{
    if (c <= 0) {
        return false;
    }
    const int64_t guess = static_cast<int64_t>(std::sqrt(static_cast<long double>(c)));
    for (int64_t delta = -2; delta <= 2; ++delta) {
        const int64_t candidate = guess + delta;
        if (candidate > 0 && candidate <= c / candidate && candidate * candidate == c) {
            root = candidate;
            return true;
        }
    }
    return false;
}

struct SwapAlignShape {
    int64_t n = 0;
    int64_t c = 0;
    int64_t h = 0;
    int64_t w = 0;
    int64_t lambdaVal = 1;
    float padVal = -6.0F;
};

bool CollectShape(gert::TilingContext* context, SwapAlignShape& shape)
{
    const gert::StorageShape* xStorage = context->GetInputShape(kInput);
    const auto xDesc = context->GetInputDesc(kInput);
    if (xStorage == nullptr || xDesc == nullptr) {
        return false;
    }
    const gert::Shape& x = xStorage->GetOriginShape();
    if (x.GetDimNum() != 4 || xDesc->GetDataType() != ge::DT_FLOAT) {
        return false;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    shape.n = x.GetDim(0);
    shape.c = x.GetDim(1);
    shape.h = x.GetDim(2);
    shape.w = x.GetDim(3);
    shape.lambdaVal = ReadIntAttr(attrs, kAttrLambda, 1);
    shape.padVal = ReadFloatAttr(attrs, kAttrPad, -6.0F);
    return true;
}

} // namespace

namespace optiling {

static ge::graphStatus SwapAlign2NatTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    SwapAlignShape shape;
    if (!CollectShape(context, shape)) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    SwapAlign2NatTilingData tiling{};
    SwapAlign2NatHost::SwapAlign2NatPlan plan;
    if (!SwapAlign2NatHost::ComputeSwapAlign2NatTilingCore(shape.n, shape.c, shape.h, shape.w, shape.lambdaVal,
                                                           shape.padVal, platform.GetCoreNumAiv(), tiling, plan)) {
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

static ge::graphStatus SwapAlign2NatInferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x = context->GetInputShape(kInput);
    gert::Shape* y = context->GetOutputShape(kOutput);
    if (x == nullptr || y == nullptr || x->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    const int64_t c = x->GetDim(1);
    int64_t v = 0;
    if (!IsPerfectSquare(c, v)) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t lambda = ReadIntAttr(attrs, kAttrLambda, 1);
    if (lambda < 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t h = x->GetDim(2);
    const int64_t w = x->GetDim(3);
    const int64_t hout = h <= 0 ? 0 : h / lambda + ((h % lambda) != 0 ? 1 : 0);
    const int64_t wout = w <= 0 ? 0 : w / lambda + ((w % lambda) != 0 ? 1 : 0);

    y->SetDimNum(4);
    y->SetDim(0, x->GetDim(0));
    y->SetDim(1, lambda * v * lambda * v);
    y->SetDim(2, hout);
    y->SetDim(3, wout);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SwapAlign2NatInferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kOutput, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class SwapAlign2Nat : public OpDef {
public:
    explicit SwapAlign2Nat(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("lambda_val").AttrType(OPTIONAL).Int(1);
        this->Attr("pad_val").AttrType(OPTIONAL).Float(-6.0F);
        this->SetInferShape(ge::SwapAlign2NatInferShape).SetInferDataType(ge::SwapAlign2NatInferDataType);
        this->AICore().SetTiling(optiling::SwapAlign2NatTilingFunc);
        AddAscend910bElementwiseConfig(*this, "swap_align2nat");
    }
};

OP_ADD(SwapAlign2Nat);
} // namespace ops
