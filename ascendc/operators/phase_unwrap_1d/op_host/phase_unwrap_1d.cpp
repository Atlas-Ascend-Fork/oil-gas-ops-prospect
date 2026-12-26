/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */

#include "phase_unwrap_1d_tiling_impl.h"

namespace ge {

static ge::graphStatus PhaseUnwrap1dInferShape(gert::InferShapeContext* context)
{
    return OgOpsCommon::InferSameShapeOutputs(context, 0, 1);
}

static ge::graphStatus PhaseUnwrap1dInferDataType(gert::InferDataTypeContext* context)
{
    return OgOpsCommon::InferFloatOutputs(context, 1);
}

} // namespace ge

namespace ops {

class PhaseUnwrap1d : public OpDef {
public:
    explicit PhaseUnwrap1d(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"phase"}, {"unwrapped"});
        this->SetInferShape(ge::PhaseUnwrap1dInferShape).SetInferDataType(ge::PhaseUnwrap1dInferDataType);
        this->AICore().SetTiling(optiling::PhaseUnwrap1dTiling);
        AddA2A3ElementwiseConfig(*this, "phase_unwrap_1d");
    }
};

OP_ADD(PhaseUnwrap1d);

} // namespace ops
