/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Complex64MulGrad host：w = u*v 的 complex64 反向，输出 gu、gv。
 */

#include <cstdint>

#include "register/op_def_registry.h"

#include "og_tiling_context.h"

#include "complex64_mul_grad_tiling_data_def.h"
#include "complex64_mul_grad_tiling_impl.h"
#include "../op_kernel/complex64_mul_grad_tiling.h"

namespace {
constexpr uint32_t kShapeInput = 0;
constexpr uint32_t kOutputCount = 2;
} // namespace

namespace optiling {

static ge::graphStatus Complex64MulGradTilingFunc(gert::TilingContext* context)
{
    return OgOpsCommon::RunElementwiseTiling<Complex64MulGradTilingData, Complex64MulGradHost::Complex64MulGradPlan>(
        context, kShapeInput, Complex64MulGradHost::ComputeComplex64MulGradTiling);
}

} // namespace optiling

namespace ge {

static ge::graphStatus Complex64MulGradInferShape(gert::InferShapeContext* context)
{
    return OgOpsCommon::InferSameShapeOutputs(context, kShapeInput, kOutputCount);
}

static ge::graphStatus Complex64MulGradInferDataType(gert::InferDataTypeContext* context)
{
    return OgOpsCommon::InferSameDtypeOutputs(context, kShapeInput, kOutputCount);
}

} // namespace ge

namespace ops {

class Complex64MulGrad : public OpDef {
public:
    explicit Complex64MulGrad(const char* name) : OpDef(name)
    {
        DeclareRequiredComplex64NdIo(*this, {"gw", "u", "v"}, {"gu", "gv"});
        this->SetInferShape(ge::Complex64MulGradInferShape).SetInferDataType(ge::Complex64MulGradInferDataType);
        this->AICore().SetTiling(optiling::Complex64MulGradTilingFunc);
        AddAscend910bElementwiseConfig(*this, "complex64_mul_grad");
    }
};

OP_ADD(Complex64MulGrad);
} // namespace ops
