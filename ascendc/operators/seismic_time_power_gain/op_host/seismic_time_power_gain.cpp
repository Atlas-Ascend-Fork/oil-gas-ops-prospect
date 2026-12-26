/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "seismic_time_power_gain_tiling_impl.h"

namespace ge {
static ge::graphStatus Shape(gert::InferShapeContext* c) { return OgOpsCommon::InferSameShapeOutputs(c, 0, 1); }
static ge::graphStatus Type(gert::InferDataTypeContext* c) { return OgOpsCommon::InferFloatOutputs(c, 1); }
} // namespace ge
namespace ops {
class SeismicTimePowerGain : public OpDef {
public:
    explicit SeismicTimePowerGain(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"x"}, {"y"});
        this->Attr("t0_bits").AttrType(REQUIRED).Int();
        this->Attr("dt_bits").AttrType(REQUIRED).Int();
        this->Attr("p_bits").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::Shape).SetInferDataType(ge::Type);
        this->AICore().SetTiling(optiling::SeismicTimePowerGainTiling);
        AddA2A3ElementwiseConfig(*this, "seismic_time_power_gain");
    }
};
OP_ADD(SeismicTimePowerGain);
} // namespace ops
