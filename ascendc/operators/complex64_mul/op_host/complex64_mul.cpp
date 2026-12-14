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
 * Complex64Mul host：两个 complex64 张量逐点乘。
 * GM 交错存放 [r0,i0,r1,i1,...]；kernel 整段连续搬入后再在 UB 里拆分量。
 */

#include <cstdint>

#include "register/op_def_registry.h"

#include "og_tiling_context.h"

#include "complex64_mul_tiling_data_def.h"
#include "complex64_mul_tiling_impl.h"
#include "../op_kernel/complex64_mul_tiling.h"

namespace {
constexpr uint32_t kShapeInput = 0;
constexpr uint32_t kOutputCount = 1;
} // namespace

namespace optiling {

static ge::graphStatus Complex64MulTilingFunc(gert::TilingContext* context)
{
    return OgOpsCommon::RunElementwiseTiling<Complex64MulTilingData, Complex64MulHost::Complex64MulPlan>(
        context, kShapeInput, Complex64MulHost::ComputeComplex64MulTiling);
}

} // namespace optiling

namespace ge {

static ge::graphStatus Complex64MulInferShape(gert::InferShapeContext* context)
{
    return OgOpsCommon::InferSameShapeOutputs(context, kShapeInput, kOutputCount);
}

static ge::graphStatus Complex64MulInferDataType(gert::InferDataTypeContext* context)
{
    return OgOpsCommon::InferSameDtypeOutputs(context, kShapeInput, kOutputCount);
}

} // namespace ge

namespace ops {

class Complex64Mul : public OpDef {
public:
    explicit Complex64Mul(const char* name) : OpDef(name)
    {
        DeclareRequiredComplex64NdIo(*this, {"u", "v"}, {"w"});
        this->SetInferShape(ge::Complex64MulInferShape).SetInferDataType(ge::Complex64MulInferDataType);
        this->AICore().SetTiling(optiling::Complex64MulTilingFunc);
        AddAscend910bElementwiseConfig(*this, "complex64_mul");
    }
};

OP_ADD(Complex64Mul);
} // namespace ops
