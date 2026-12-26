/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "trace_linear_detrend_tiling_impl.h"

namespace ge {
static ge::graphStatus Shape(gert::InferShapeContext* c) { return OgOpsCommon::InferSameShapeOutputs(c, 0, 1); }
static ge::graphStatus Type(gert::InferDataTypeContext* c) { return OgOpsCommon::InferFloatOutputs(c, 1); }
} // namespace ge
namespace ops {
class TraceLinearDetrend : public OpDef {
public:
    explicit TraceLinearDetrend(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"x"}, {"residual"});
        this->SetInferShape(ge::Shape).SetInferDataType(ge::Type);
        this->AICore().SetTiling(optiling::TraceLinearDetrendTiling);
        AddA2A3ElementwiseConfig(*this, "trace_linear_detrend");
    }
};
OP_ADD(TraceLinearDetrend);
} // namespace ops
