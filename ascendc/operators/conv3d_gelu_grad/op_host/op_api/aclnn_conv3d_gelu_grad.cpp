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
 * Conv3D+GELU 反向一次调用。
 * z、dz 留在 executor workspace。卷积反向走已验证的 conv L0，保证梯度数值。
 * 910B 的 Conv3dv2 只把 padding 前 3 个数当成 D,H,W，6 元 pad 要先收成 3 元。
 */

#include "aclnn_conv3d_gelu_grad.h"

#include "conv3d_gelu_grad_l0.h"

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

const aclTensor* Conv3dv26HdFp32(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                                 const aclIntArray* stride, const aclIntArray* padding, const aclIntArray* dilation,
                                 int groups, bool useHf32, aclOpExecutor* executor);
const aclTensor* Conv3d6HdFp32(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                               const aclIntArray* stride, const aclIntArray* padding, const aclIntArray* dilation,
                               int groups, bool useHf32, aclOpExecutor* executor);
const aclTensor* Conv3DBackpropInputFp322Fp32(const aclTensor* input, const aclTensor* weight,
                                              const aclTensor* outBackprop, const aclIntArray* stride,
                                              const aclIntArray* padding, const aclIntArray* dilation, int groups,
                                              aclOpExecutor* executor);
const aclTensor* Conv3DBackpropInputHf32(const aclTensor* input, const aclTensor* weight, const aclTensor* outBackprop,
                                         const aclIntArray* stride, const aclIntArray* padding,
                                         const aclIntArray* dilation, int groups, aclOpExecutor* executor);
const aclTensor* Conv3DBackpropFilterFp322Fp32(const aclTensor* input, const aclTensor* weight,
                                               const aclTensor* outBackprop, const aclIntArray* stride,
                                               const aclIntArray* padding, const aclIntArray* dilation, int groups,
                                               aclOpExecutor* executor);
const aclTensor* Conv3DBackpropFilterHf32(const aclTensor* input, const aclTensor* weight, const aclTensor* outBackprop,
                                          const aclIntArray* stride, const aclIntArray* padding,
                                          const aclIntArray* dilation, int groups, aclOpExecutor* executor);
const aclTensor* ReduceSumOp(const aclTensor* x, const aclIntArray* axes, bool keepDims, aclOpExecutor* executor);

} // namespace l0op

#ifdef __cplusplus
extern "C" {
#endif

namespace {

constexpr int64_t kSpatial3 = 3;
constexpr int64_t kPad6 = 6;

static const aclIntArray* NormalizePads(const aclIntArray* padding, aclOpExecutor* executor)
{
    if (padding == nullptr) {
        int64_t zeros[kPad6] = {0, 0, 0, 0, 0, 0};
        return executor->AllocIntArray(zeros, kPad6);
    }
    if (padding->Size() == kPad6) {
        return padding;
    }
    if (padding->Size() == kSpatial3) {
        int64_t p6[kPad6] = {(*padding)[0], (*padding)[0], (*padding)[1], (*padding)[1], (*padding)[2], (*padding)[2]};
        return executor->AllocIntArray(p6, kPad6);
    }
    return nullptr;
}

static const aclIntArray* AsPad3(const aclIntArray* padding, aclOpExecutor* executor)
{
    if (padding->Size() == kSpatial3) {
        return padding;
    }
    int64_t pad3[kSpatial3] = {(*padding)[0], (*padding)[2], (*padding)[4]};
    return executor->AllocIntArray(pad3, kSpatial3);
}

static const aclTensor* ToPrivate(const aclTensor* tensor, op::Format format, int64_t groups, aclOpExecutor* executor)
{
    auto contiguous = l0op::Contiguous(tensor, executor);
    if (contiguous == nullptr) {
        return nullptr;
    }
    return l0op::TransData(contiguous, format, groups, executor);
}

static aclnnStatus WriteNcdhw(const aclTensor* privateTensor, aclTensor* userOut, int64_t groups,
                              aclOpExecutor* executor)
{
    if (userOut == nullptr) {
        return ACLNN_SUCCESS;
    }
    auto ncdhw = l0op::TransData(privateTensor, userOut->GetStorageFormat(), groups, executor);
    if (ncdhw == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    auto copied = l0op::ViewCopy(ncdhw, userOut, executor);
    return copied == nullptr ? ACLNN_ERR_INNER_NULLPTR : ACLNN_SUCCESS;
}

static aclnnStatus BiasGrad(const aclTensor* dz, const aclTensor* full, int64_t left, aclTensor* gradBias,
                            int64_t groups, aclOpExecutor* executor)
{
    // Aligned NDC1HWC0 can be reduced as [N*D,C1,H*W,C0]. Take the view
    // from the original allocation so a nonzero depth offset is preserved.
    const auto& storage = dz->GetStorageShape();
    if (storage.GetDimNum() == 6 && gradBias->GetViewShape().GetDimNum() == 1 &&
        storage.GetDim(2) * storage.GetDim(5) == gradBias->GetViewShape().GetDim(0)) {
        op::Shape shape = {storage.GetDim(0) * storage.GetDim(1), storage.GetDim(2),
                           storage.GetDim(3) * storage.GetDim(4), storage.GetDim(5)};
        int64_t offset = left * storage.GetDim(2) * storage.GetDim(3) * storage.GetDim(4) * storage.GetDim(5);
        auto physical = executor->CreateView(full, shape, offset);
        CHECK_RET(physical != nullptr, ACLNN_ERR_INNER_NULLPTR);
        physical->SetStorageFormat(Format::FORMAT_ND);
        physical->SetOriginalFormat(Format::FORMAT_ND);
        physical->SetViewFormat(Format::FORMAT_ND);
        physical->SetOriginalShape(shape);
        physical->SetStorageShape(shape);
        int64_t dims[] = {0, 2};
        auto axesNd = executor->AllocIntArray(dims, 2);
        CHECK_RET(axesNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto sums = l0op::ReduceSumOp(physical, axesNd, false, executor);
        CHECK_RET(sums != nullptr, ACLNN_ERR_INNER_NULLPTR);
        int64_t channels = storage.GetDim(2) * storage.GetDim(5);
        auto size = executor->AllocIntArray(&channels, 1);
        CHECK_RET(size != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto vector = l0op::Reshape(sums, size, executor);
        CHECK_RET(vector != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return l0op::ViewCopy(vector, gradBias, executor) == nullptr ? ACLNN_ERR_INNER_NULLPTR : ACLNN_SUCCESS;
    }
    auto dzNcdhw = l0op::TransData(dz, Format::FORMAT_NCDHW, groups, executor);
    CHECK_RET(dzNcdhw != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const op::Shape& shape = dzNcdhw->GetViewShape();
    CHECK_COND(shape.GetDimNum() == 5, ACLNN_ERR_PARAM_INVALID, "dz must be NCDHW before bias reduction.");
    int64_t rest = shape.GetDim(2) * shape.GetDim(3) * shape.GetDim(4);
    int64_t reshapeVals[3] = {shape.GetDim(0), shape.GetDim(1), rest};
    auto reshape = executor->AllocIntArray(reshapeVals, 3);
    CHECK_RET(reshape != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto flat = l0op::Reshape(dzNcdhw, reshape, executor);
    CHECK_RET(flat != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto flatNd = l0op::ReFormat(flat, Format::FORMAT_ND, executor);
    CHECK_RET(flatNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
    int64_t axes[2] = {0, 2};
    auto axis = executor->AllocIntArray(axes, 2);
    CHECK_RET(axis != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto reduced = l0op::ReduceSumOp(flatNd, axis, false, executor);
    CHECK_RET(reduced != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copied = l0op::ViewCopy(reduced, gradBias, executor);
    return copied == nullptr ? ACLNN_ERR_INNER_NULLPTR : ACLNN_SUCCESS;
}

// For one NDC1HWC0 sample a depth interval is contiguous. Use the physical
// plane stride (including channel padding), not the logical NCDHW stride.
static const aclTensor* Interior(const aclTensor* t, int64_t left, int64_t right, aclOpExecutor* exec)
{
    auto storage = t->GetStorageShape();
    auto logical = t->GetViewShape();
    if (storage.GetDimNum() != 6 || storage.GetDim(0) != 1 || logical.GetDimNum() != 5 ||
        storage.GetDim(1) != logical.GetDim(2) || storage.GetDim(1) <= left + right) {
        return nullptr;
    }
    int64_t offset = left * storage.GetDim(2) * storage.GetDim(3) * storage.GetDim(4) * storage.GetDim(5);
    storage.SetDim(1, storage.GetDim(1) - left - right);
    logical.SetDim(2, logical.GetDim(2) - left - right);
    op::Strides strides;
    op::ToContiguousStrides(logical, strides);
    auto part = exec->CreateView(t, logical, storage, strides, offset);
    if (part != nullptr) {
        part->SetOriginalShape(logical);
        part->SetStorageShape(storage);
        part->SetViewShape(logical);
        part->SetViewStrides(strides);
    }
    return part;
}

} // namespace

static aclnnStatus PlanGradWindow(aclTensor* cache, int64_t skipLeft, int64_t skipRight, bool trimDx, int64_t left,
                                  int64_t right, const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
                                  const aclTensor* biasOptional, const aclIntArray* stride, const aclIntArray* padding,
                                  const aclIntArray* dilation, int64_t groups, bool enableHf32, aclTensor* gradX,
                                  aclTensor* gradWeight, aclTensor* gradBias, uint64_t* workspaceSize,
                                  aclOpExecutor** executor)
{
    CHECK_COND(gradY != nullptr, ACLNN_ERR_PARAM_NULLPTR, "gradY must not be nullptr.");
    CHECK_COND(x != nullptr, ACLNN_ERR_PARAM_NULLPTR, "x must not be nullptr.");
    CHECK_COND(weight != nullptr, ACLNN_ERR_PARAM_NULLPTR, "weight must not be nullptr.");
    CHECK_COND(stride != nullptr && stride->Size() == kSpatial3, ACLNN_ERR_PARAM_INVALID,
               "stride must have 3 elements.");
    CHECK_COND(dilation != nullptr && dilation->Size() == kSpatial3, ACLNN_ERR_PARAM_INVALID,
               "dilation must have 3 elements.");
    CHECK_COND(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR, "workspaceSize must not be nullptr.");
    CHECK_COND(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "executor must not be nullptr.");
    CHECK_COND(groups == 1, ACLNN_ERR_PARAM_INVALID, "Conv3DGeluGrad only supports groups=1.");
    CHECK_COND(gradX != nullptr || gradWeight != nullptr || gradBias != nullptr, ACLNN_ERR_PARAM_INVALID,
               "Conv3DGeluGrad needs at least one gradient output.");

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    aclOpExecutor* exec = uniqueExecutor.get();
    const aclIntArray* pads = NormalizePads(padding, exec);
    CHECK_RET(pads != nullptr, ACLNN_ERR_PARAM_INVALID);
    const aclIntArray* convPad = AsPad3(pads, exec);
    CHECK_RET(convPad != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (trimDx) {
        CHECK_COND((left == 0 || left == 1) && (right == 0 || right == 1) && gradX &&
                       x->GetViewShape().GetDimNum() == 5 && weight->GetViewShape().GetDimNum() == 5 &&
                       x->GetViewShape().GetDim(0) == 1 && weight->GetViewShape().GetDim(2) == 3 && (*stride)[0] == 1 &&
                       (*dilation)[0] == 1 && (*pads)[0] == 0 && (*pads)[1] == 0,
                   ACLNN_ERR_PARAM_INVALID, "Invalid interior gradient window");
        auto expected = x->GetViewShape();
        expected.SetDim(2, expected.GetDim(2) - 2 - left - right);
        CHECK_COND(expected.GetDim(2) > 0 && gradX->GetViewShape() == expected, ACLNN_ERR_PARAM_INVALID,
                   "Invalid interior gradient shape");
    }
    auto xPrivate = ToPrivate(x, Format::FORMAT_NDC1HWC0, groups, exec);
    CHECK_RET(xPrivate != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto weightPrivate = ToPrivate(weight, Format::FORMAT_FRACTAL_Z_3D, groups, exec);
    CHECK_RET(weightPrivate != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto dyPrivate = ToPrivate(gradY, Format::FORMAT_NDC1HWC0, groups, exec);
    CHECK_RET(dyPrivate != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* biasCont = nullptr;
    if (biasOptional != nullptr) {
        biasCont = l0op::Contiguous(biasOptional, exec);
        CHECK_RET(biasCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // dW still needs the original window. Only z and dZ omit cached planes.
    auto fresh = (skipLeft || skipRight) ? Interior(xPrivate, skipLeft, skipRight, exec) : xPrivate;
    CHECK_RET(fresh, ACLNN_ERR_PARAM_INVALID);
    auto z = l0op::Conv3dv26HdFp32(fresh, weightPrivate, biasCont, stride, convPad, dilation, static_cast<int>(groups),
                                   enableHf32, exec);
    if (z == nullptr) {
        z = l0op::Conv3d6HdFp32(fresh, weightPrivate, biasCont, stride, convPad, dilation, static_cast<int>(groups),
                                enableHf32, exec);
    }
    CHECK_RET(z != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* dz = nullptr;
    if (cache) {
        cache->SetOriginalShape(cache->GetViewShape());
        cache->SetOriginalFormat(Format::FORMAT_NCDHW);
        cache->SetViewFormat(Format::FORMAT_NCDHW);
        auto segment = Interior(cache, skipLeft, skipRight, exec);
        CHECK_RET(segment && segment->GetStorageShape() == z->GetStorageShape(), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(l0op::StoreDz(z, dyPrivate, segment, exec), ACLNN_ERR_INNER_NULLPTR);
        dz = cache;
    } else {
        dz = l0op::Conv3DGeluGrad(z, dyPrivate, exec);
    }
    CHECK_RET(dz != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (gradX != nullptr) {
        auto dxInput = xPrivate;
        auto dxPads = pads;
        if (trimDx) {
            // A valid depth-3 convolution drops one plane at each end.
            // For dX, increasing the leading/trailing padding by the
            // discarded widths shifts the origin without changing dz.
            // Keep the full xPrivate and pads for the dW path below.
            dxInput = Interior(xPrivate, 1 + left, 1 + right, exec);
            int64_t values[kPad6] = {1 + left, 1 + right, (*pads)[2], (*pads)[3], (*pads)[4], (*pads)[5]};
            dxPads = exec->AllocIntArray(values, kPad6);
            CHECK_RET(dxInput && dxPads, ACLNN_ERR_INNER_NULLPTR);
        }
        auto dxPrivate = enableHf32 ? l0op::Conv3DBackpropInputHf32(dxInput, weightPrivate, dz, stride, dxPads,
                                                                    dilation, groups, exec) :
                                      l0op::Conv3DBackpropInputFp322Fp32(dxInput, weightPrivate, dz, stride, dxPads,
                                                                         dilation, groups, exec);
        CHECK_RET(dxPrivate != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(WriteNcdhw(dxPrivate, gradX, groups, exec) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR);
    }
    auto full = dz;
    if (left || right) {
        CHECK_COND((left == 0 || left == 1) && (right == 0 || right == 1) && (*stride)[0] == 1, ACLNN_ERR_PARAM_INVALID,
                   "invalid depth halo");
        xPrivate = Interior(xPrivate, left, right, exec);
        dz = Interior(dz, left, right, exec);
        CHECK_RET(xPrivate && dz, ACLNN_ERR_PARAM_INVALID);
    }
    if (gradWeight != nullptr) {
        const aclTensor* dwPrivate = enableHf32 ?
                                         l0op::Conv3DBackpropFilterHf32(xPrivate, weightPrivate, dz, stride, pads,
                                                                        dilation, static_cast<int>(groups), exec) :
                                         l0op::Conv3DBackpropFilterFp322Fp32(xPrivate, weightPrivate, dz, stride, pads,
                                                                             dilation, static_cast<int>(groups), exec);
        CHECK_RET(dwPrivate != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(WriteNcdhw(dwPrivate, gradWeight, groups, exec) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR);
    }
    if (gradBias != nullptr) {
        CHECK_RET(BiasGrad(dz, full, left, gradBias, groups, exec) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnConv3dGeluGradReuseGetWorkspaceSize(
    aclTensor* cache, int64_t skipLeft, int64_t skipRight, int64_t left, int64_t right, const aclTensor* gradY,
    const aclTensor* x, const aclTensor* weight, const aclTensor* biasOptional, const aclIntArray* stride,
    const aclIntArray* padding, const aclIntArray* dilation, int64_t groups, bool enableHf32, aclTensor* gradX,
    aclTensor* gradWeight, aclTensor* gradBias, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnConv3dGeluGradReuse,
                   DFX_IN(skipLeft, skipRight, left, right, gradY, x, weight, biasOptional, stride, padding, dilation,
                          groups, enableHf32),
                   DFX_OUT(gradX, gradWeight, gradBias, cache));
    CHECK_COND(cache && x && gradY && cache->GetStorageFormat() == Format::FORMAT_NDC1HWC0 &&
                   cache->GetDataType() == op::DataType::DT_FLOAT && cache->GetViewShape().GetDimNum() == 5 &&
                   x->GetViewShape().GetDimNum() == 5 && gradY->GetViewShape().GetDimNum() == 5 &&
                   (skipLeft == 0 || skipLeft == 2) && (skipRight == 0 || skipRight == 2),
               ACLNN_ERR_PARAM_INVALID, "Invalid dZ cache or reuse widths");
    auto expected = gradY->GetViewShape();
    expected.SetDim(2, expected.GetDim(2) + skipLeft + skipRight);
    CHECK_COND(cache->GetViewShape() == expected && expected.GetDim(2) == x->GetViewShape().GetDim(2) - 2,
               ACLNN_ERR_PARAM_INVALID, "Invalid dZ depth");
    return PlanGradWindow(cache, skipLeft, skipRight, true, left, right, gradY, x, weight, biasOptional, stride,
                          padding, dilation, groups, enableHf32, gradX, gradWeight, gradBias, workspaceSize, executor);
}

aclnnStatus aclnnConv3dGeluGradInteriorGetWorkspaceSize(int64_t left, int64_t right, const aclTensor* gradY,
                                                        const aclTensor* x, const aclTensor* weight,
                                                        const aclTensor* biasOptional, const aclIntArray* stride,
                                                        const aclIntArray* padding, const aclIntArray* dilation,
                                                        int64_t groups, bool enableHf32, aclTensor* gradX,
                                                        aclTensor* gradWeight, aclTensor* gradBias,
                                                        uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnConv3dGeluGradInterior,
                   DFX_IN(left, right, gradY, x, weight, biasOptional, stride, padding, dilation, groups, enableHf32),
                   DFX_OUT(gradX, gradWeight, gradBias));
    return PlanGradWindow(nullptr, 0, 0, true, left, right, gradY, x, weight, biasOptional, stride, padding, dilation,
                          groups, enableHf32, gradX, gradWeight, gradBias, workspaceSize, executor);
}

aclnnStatus aclnnConv3dGeluGradWindowGetWorkspaceSize(int64_t left, int64_t right, const aclTensor* gradY,
                                                      const aclTensor* x, const aclTensor* weight,
                                                      const aclTensor* biasOptional, const aclIntArray* stride,
                                                      const aclIntArray* padding, const aclIntArray* dilation,
                                                      int64_t groups, bool enableHf32, aclTensor* gradX,
                                                      aclTensor* gradWeight, aclTensor* gradBias,
                                                      uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnConv3dGeluGradWindow,
                   DFX_IN(left, right, gradY, x, weight, biasOptional, stride, padding, dilation, groups, enableHf32),
                   DFX_OUT(gradX, gradWeight, gradBias));
    return PlanGradWindow(nullptr, 0, 0, false, left, right, gradY, x, weight, biasOptional, stride, padding, dilation,
                          groups, enableHf32, gradX, gradWeight, gradBias, workspaceSize, executor);
}

aclnnStatus aclnnConv3dGeluGradGetWorkspaceSize(const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
                                                const aclTensor* biasOptional, const aclIntArray* stride,
                                                const aclIntArray* padding, const aclIntArray* dilation, int64_t groups,
                                                bool enableHf32, aclTensor* gradX, aclTensor* gradWeight,
                                                aclTensor* gradBias, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnConv3dGeluGradWindowGetWorkspaceSize(0, 0, gradY, x, weight, biasOptional, stride, padding, dilation,
                                                     groups, enableHf32, gradX, gradWeight, gradBias, workspaceSize,
                                                     executor);
}

aclnnStatus aclnnConv3dGeluGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnConv3dGeluGrad);
    auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnConv3dGeluGrad launch failed.");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
