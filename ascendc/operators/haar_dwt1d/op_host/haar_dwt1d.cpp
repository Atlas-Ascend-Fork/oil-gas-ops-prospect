/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "haar_dwt1d_tiling_impl.h"

namespace ge {
static ge::graphStatus HaarDwt1dInferShape(gert::InferShapeContext* context)
{
    const gert::Shape* input = context->GetInputShape(0);
    if (input == nullptr || input->GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    for (uint32_t i = 0; i < 2; ++i) {
        gert::Shape* out = context->GetOutputShape(i);
        if (out == nullptr)
            return ge::GRAPH_FAILED;
        out->SetDimNum(2);
        out->SetDim(0, input->GetDim(0));
        out->SetDim(1, (input->GetDim(1) + 1) / 2);
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus HaarDwt1dInferDataType(gert::InferDataTypeContext* context)
{
    return OgOpsCommon::InferFloatOutputs(context, 2);
}
} // namespace ge
namespace ops {
class HaarDwt1d : public OpDef {
public:
    explicit HaarDwt1d(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"x"}, {"a", "d"});
        this->SetInferShape(ge::HaarDwt1dInferShape).SetInferDataType(ge::HaarDwt1dInferDataType);
        this->AICore().SetTiling(optiling::HaarDwt1dTiling);
        AddA2A3ElementwiseConfig(*this, "haar_dwt1d");
    }
};
OP_ADD(HaarDwt1d);
} // namespace ops
