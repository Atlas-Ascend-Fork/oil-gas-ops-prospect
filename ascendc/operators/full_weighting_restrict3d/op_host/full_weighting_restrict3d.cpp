/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "full_weighting_restrict3d_tiling_impl.h"

namespace ge {
static ge::graphStatus Shape(gert::InferShapeContext* c)
{
    const gert::Shape* in = c->GetInputShape(0);
    gert::Shape* out = c->GetOutputShape(0);
    if (in == nullptr || out == nullptr || in->GetDimNum() != 4)
        return ge::GRAPH_FAILED;
    out->SetDimNum(4);
    out->SetDim(0, in->GetDim(0));
    out->SetDim(1, in->GetDim(1) / 2);
    out->SetDim(2, in->GetDim(2) / 2);
    out->SetDim(3, in->GetDim(3) / 2);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Type(gert::InferDataTypeContext* c) { return OgOpsCommon::InferFloatOutputs(c, 1); }
} // namespace ge
namespace ops {
class FullWeightingRestrict3d : public OpDef {
public:
    explicit FullWeightingRestrict3d(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"fine"}, {"coarse"});
        this->SetInferShape(ge::Shape).SetInferDataType(ge::Type);
        this->AICore().SetTiling(optiling::FullWeightingRestrict3dTiling);
        AddA2A3ElementwiseConfig(*this, "full_weighting_restrict3d");
    }
};
OP_ADD(FullWeightingRestrict3d);
} // namespace ops
