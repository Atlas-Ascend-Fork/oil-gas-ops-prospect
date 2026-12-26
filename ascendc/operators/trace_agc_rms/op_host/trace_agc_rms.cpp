/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */

#include "trace_agc_rms_tiling_impl.h"

namespace ge {
static ge::graphStatus TraceAgcRmsInferShape(gert::InferShapeContext* context)
{
    return OgOpsCommon::InferSameShapeOutputs(context, 0, 1);
}

static ge::graphStatus TraceAgcRmsInferDataType(gert::InferDataTypeContext* context)
{
    return OgOpsCommon::InferFloatOutputs(context, 1);
}
} // namespace ge

namespace ops {
class TraceAgcRms : public OpDef {
public:
    explicit TraceAgcRms(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"x"}, {"y"});
        this->Attr("window").AttrType(REQUIRED).Int();
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1.0e-6F);
        this->SetInferShape(ge::TraceAgcRmsInferShape).SetInferDataType(ge::TraceAgcRmsInferDataType);
        this->AICore().SetTiling(optiling::TraceAgcRmsTiling);
        AddA2A3ElementwiseConfig(*this, "trace_agc_rms");
    }
};
OP_ADD(TraceAgcRms);
} // namespace ops
