/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "local_peak_mask1d_tiling_impl.h"

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* c) { return OgOpsCommon::InferSameShapeOutputs(c, 0, 1); }
static ge::graphStatus InferType(gert::InferDataTypeContext* c)
{
    c->SetOutputDataType(0, ge::DT_BOOL);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge
namespace ops {
class LocalPeakMask1d : public OpDef {
public:
    explicit LocalPeakMask1d(const char* name) : OpDef(name)
    {
        ConfigureRequiredFloatNdPort(this->Input("x"));
        this->Output("mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferType);
        this->AICore().SetTiling(optiling::LocalPeakMask1dTiling);
        AddA2A3ElementwiseConfig(*this, "local_peak_mask1d");
    }
};
OP_ADD(LocalPeakMask1d);
} // namespace ops
