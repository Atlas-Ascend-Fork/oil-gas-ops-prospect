/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "ricker_wavelet_tiling_impl.h"

namespace ge {
static ge::graphStatus Shape(gert::InferShapeContext* c) { return OgOpsCommon::InferSameShapeOutputs(c, 0, 1); }
static ge::graphStatus Type(gert::InferDataTypeContext* c) { return OgOpsCommon::InferFloatOutputs(c, 1); }
} // namespace ge
namespace ops {
class RickerWavelet : public OpDef {
public:
    explicit RickerWavelet(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"t"}, {"wavelet"});
        this->Attr("f_bits").AttrType(REQUIRED).Int();
        this->Attr("tc_bits").AttrType(REQUIRED).Int();
        this->Attr("amplitude_bits").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::Shape).SetInferDataType(ge::Type);
        this->AICore().SetTiling(optiling::RickerWaveletTiling);
        AddA2A3ElementwiseConfig(*this, "ricker_wavelet");
    }
};
OP_ADD(RickerWavelet);
} // namespace ops
