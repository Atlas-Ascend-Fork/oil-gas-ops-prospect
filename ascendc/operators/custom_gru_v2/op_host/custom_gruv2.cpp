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

#include "custom_gruv2_tiling.h"
#include "custom_gruv2_tiling_core.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
inline bool NegativeDims(const gert::Shape& shape, size_t rank)
{
    for (size_t i = 0; i < rank; ++i) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

} // namespace

namespace optiling {
namespace {

// Reads the optional "bidirectional" attribute (0 or 1). Absent attribute and
// null attribute storage both fall back to unidirectional (0).
inline uint32_t ReadBidirectionalFlag(const gert::RuntimeAttrs* attrStore)
{
    if (attrStore == nullptr || attrStore->GetAttrNum() == 0) {
        return 0U;
    }
    const bool* flagPtr = attrStore->GetAttrPointer<bool>(0);
    return (flagPtr != nullptr && *flagPtr) ? 1U : 0U;
}

inline bool FailEmptyTiling(gert::TilingContext* context)
{
    if (context == nullptr) {
        return false;
    }
    context->SetTilingKey(0);
    gert::TilingData* rawTiling = context->GetRawTilingData();
    if (rawTiling != nullptr) {
        rawTiling->SetDataSize(0);
    }
    return false;
}

} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetRawTilingData() == nullptr ||
        context->GetRawTilingData()->GetData() == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* xStorage = context->GetInputShape(0);
    const gert::StorageShape* wiStorage = context->GetInputShape(1);
    const gert::StorageShape* whStorage = context->GetInputShape(2);
    if (xStorage == nullptr || wiStorage == nullptr || whStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& xDims = xStorage->GetStorageShape();
    const gert::Shape& wiDims = wiStorage->GetStorageShape();
    const gert::Shape& whDims = whStorage->GetStorageShape();
    if (xDims.GetDimNum() < 3 || wiDims.GetDimNum() < 2 || whDims.GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }
    if (NegativeDims(xDims, 3) || NegativeDims(wiDims, 2) || NegativeDims(whDims, 2)) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t batch = static_cast<uint32_t>(xDims.GetDim(0));
    const uint32_t seq = static_cast<uint32_t>(xDims.GetDim(1));
    const uint32_t featDim = static_cast<uint32_t>(xDims.GetDim(2));

    const uint32_t bidirectional = ReadBidirectionalFlag(context->GetAttrs());
    const uint32_t dirCount = (bidirectional != 0U) ? 2U : 1U;

    const uint32_t hidden = static_cast<uint32_t>(wiDims.GetDim(0) / (3 * dirCount));
    if (hidden == 0U) {
        return ge::GRAPH_FAILED;
    }
    if (whDims.GetDim(0) != wiDims.GetDim(0) || whDims.GetDim(1) != hidden) {
        return ge::GRAPH_FAILED;
    }

    // Keep the CANN adapter thin; the batch split and UB budget calculation are
    // shared with the platform-independent host unit test.
    const uint32_t aivCoreNum = platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCoreNumAiv();
    CustomGRUV2Host::CustomGRUV2TilingPlan plan;
    if (!CustomGRUV2Host::ComputeCustomGRUV2TilingCore(batch, hidden, aivCoreNum, CustomGRUV2Host::kUbByteBudget,
                                                       plan)) {
        FailEmptyTiling(context);
        return ge::GRAPH_FAILED;
    }

    const bool hasBias = (context->GetInputShape(3) != nullptr) && (context->GetInputShape(4) != nullptr);

    CustomGRUV2TilingData tilingData;
    tilingData.set_batchSize(batch);
    tilingData.set_seqLen(seq);
    tilingData.set_inputSize(featDim);
    tilingData.set_hiddenSize(hidden);
    tilingData.set_bidirectional(bidirectional);
    tilingData.set_hasBias(hasBias ? 1 : 0);

    context->SetBlockDim(plan.blockDim);
    gert::TilingData* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->GetData() == nullptr ||
        rawTiling->GetCapacity() < tilingData.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
namespace {

inline uint32_t DirectionCountFromAttrs(const gert::RuntimeAttrs* attrStore)
{
    if (attrStore == nullptr || attrStore->GetAttrNum() == 0) {
        return 1U;
    }
    const bool* flagPtr = attrStore->GetAttrPointer<bool>(0);
    return (flagPtr != nullptr && *flagPtr) ? 2U : 1U;
}

} // namespace

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* wiShape = context->GetInputShape(1);
    if (xShape == nullptr || wiShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() < 3 || wiShape->GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }
    if (NegativeDims(*xShape, 3) || NegativeDims(*wiShape, 2)) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t batch = static_cast<uint32_t>(xShape->GetDim(0));
    const uint32_t seq = static_cast<uint32_t>(xShape->GetDim(1));
    const uint32_t dirCount = DirectionCountFromAttrs(context->GetAttrs());
    const uint32_t hidden = static_cast<uint32_t>(wiShape->GetDim(0) / (3 * dirCount));
    if (hidden == 0U) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(0);
    gert::Shape* hShape = context->GetOutputShape(1);
    if (yShape == nullptr || hShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(4);
    yShape->SetDim(0, dirCount);
    yShape->SetDim(1, batch);
    yShape->SetDim(2, seq);
    yShape->SetDim(3, hidden);

    hShape->SetDimNum(3);
    hShape->SetDim(0, dirCount);
    hShape->SetDim(1, batch);
    hShape->SetDim(2, hidden);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const ge::DataType inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    context->SetOutputDataType(1, inputDtype);
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {
namespace {

struct ParamSpec {
    const char* name;
    bool required;
};

const ParamSpec kInputSpecs[] = {
    {"x", true}, {"weight_ih", true}, {"weight_hh", true}, {"bias_ih", false}, {"bias_hh", false},
};

const ParamSpec kOutputSpecs[] = {
    {"y", true},
    {"output_h", true},
};

void DeclareFloatNdParam(OpDef* opDef, const ParamSpec& spec, bool isInput)
{
    if (isInput) {
        opDef->Input(spec.name)
            .ParamType(spec.required ? REQUIRED : OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
    } else {
        opDef->Output(spec.name)
            .ParamType(spec.required ? REQUIRED : OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
    }
}

} // namespace

class CustomGRUV2 : public OpDef {
public:
    explicit CustomGRUV2(const char* opType) : OpDef(opType)
    {
        for (const ParamSpec& spec : kInputSpecs) {
            DeclareFloatNdParam(this, spec, true);
        }
        for (const ParamSpec& spec : kOutputSpecs) {
            DeclareFloatNdParam(this, spec, false);
        }

        this->Attr("bidirectional").AttrType(OPTIONAL).Bool(false);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(CustomGRUV2);
} // namespace ops
