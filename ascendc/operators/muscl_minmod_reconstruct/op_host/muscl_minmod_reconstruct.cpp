/** Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include "muscl_minmod_reconstruct_tiling_impl.h"

namespace ge {
static ge::graphStatus Shape(gert::InferShapeContext* c) { return OgOpsCommon::InferSameShapeOutputs(c, 0, 2); }
static ge::graphStatus Type(gert::InferDataTypeContext* c) { return OgOpsCommon::InferFloatOutputs(c, 2); }
} // namespace ge
namespace ops {
class MusclMinmodReconstruct : public OpDef {
public:
    explicit MusclMinmodReconstruct(const char* name) : OpDef(name)
    {
        DeclareRequiredFloatNdIo(*this, {"q"}, {"left", "right"});
        this->SetInferShape(ge::Shape).SetInferDataType(ge::Type);
        this->AICore().SetTiling(optiling::MusclMinmodReconstructTiling);
        AddA2A3ElementwiseConfig(*this, "muscl_minmod_reconstruct");
    }
};
OP_ADD(MusclMinmodReconstruct);
} // namespace ops
