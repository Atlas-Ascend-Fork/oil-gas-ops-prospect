/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "spectral_whitening_smooth_tiling_impl.h"

namespace ge {
static ge::graphStatus Shape(gert::InferShapeContext* c) { return OgOpsCommon::InferSameShapeOutputs(c, 0, 1); }
static ge::graphStatus Type(gert::InferDataTypeContext* c)
{
    c->SetOutputDataType(0, ge::DT_COMPLEX64);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge
namespace ops {
class SpectralWhiteningSmooth : public OpDef {
public:
    explicit SpectralWhiteningSmooth(const char* name) : OpDef(name)
    {
        this->Input("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("window").AttrType(REQUIRED).Int();
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6F);
        this->SetInferShape(ge::Shape).SetInferDataType(ge::Type);
        this->AICore().SetTiling(optiling::SpectralWhiteningSmoothTiling);
        AddA2A3ElementwiseConfig(*this, "spectral_whitening_smooth");
    }
};
OP_ADD(SpectralWhiteningSmooth);
} // namespace ops
