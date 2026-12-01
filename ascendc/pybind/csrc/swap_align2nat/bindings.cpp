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
 * SwapAlign2Nat / SwapAlign2NatGrad 的 pybind 直调绑定。
 *
 * 前向: aclnnSwapAlign2Nat(x, lambda_val, pad_val) -> y
 * 反向: aclnnSwapAlign2NatGrad(grad_output, lambda_val, N,C,H,W) -> grad_input
 */

#include <cmath>
#include <cstdint>
#include <vector>

#include <torch/extension.h>
#include <ATen/ATen.h>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "acl_tensor_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" {
aclnnStatus aclnnSwapAlign2NatGetWorkspaceSize(const aclTensor* x, int64_t lambdaVal, double padVal,
                                               const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnSwapAlign2Nat(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

aclnnStatus aclnnSwapAlign2NatGradGetWorkspaceSize(const aclTensor* gradOutput, int64_t lambdaVal, int64_t batchSize,
                                                   int64_t channels, int64_t height, int64_t width,
                                                   const aclTensor* out, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor);
aclnnStatus aclnnSwapAlign2NatGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   aclrtStream stream);
}

namespace {

using OgPybind::BindInputAddr;
using OgPybind::BindOutputAddr;
using OgPybind::Destroy;
using OgPybind::MakeExecutorRepeatable;
using OgPybind::ShapeOf;
using OgPybind::StableWorkspace;

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return strides;
}

aclTensor* CreateNdTensor(const std::vector<int64_t>& shape, void* deviceData)
{
    auto strides = ContiguousStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), deviceData);
}

void CheckFloatNd(const at::Tensor& t, const char* name)
{
    TORCH_CHECK(t.device().is_privateuseone(), name, " must be an NPU tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32");
}

bool PerfectSquare(int64_t c, int64_t& root)
{
    if (c <= 0) {
        return false;
    }
    const int64_t guess = static_cast<int64_t>(std::sqrt(static_cast<long double>(c)));
    for (int64_t d = -2; d <= 2; ++d) {
        const int64_t candidate = guess + d;
        if (candidate > 0 && candidate <= c / candidate && candidate * candidate == c) {
            root = candidate;
            return true;
        }
    }
    return false;
}

int64_t CeilDiv(int64_t v, int64_t d) { return v <= 0 ? 0 : v / d + ((v % d) != 0 ? 1 : 0); }

} // namespace

at::Tensor swap_align2nat_forward(const at::Tensor& x, int64_t lambdaVal, double padVal)
{
    CheckFloatNd(x, "x");
    TORCH_CHECK(x.dim() == 4, "x must be 4D");
    TORCH_CHECK(lambdaVal >= 1, "lambda_val must be >= 1");

    const int64_t n = x.size(0);
    const int64_t c = x.size(1);
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    int64_t v = 0;
    TORCH_CHECK(PerfectSquare(c, v), "channels must be a perfect square");
    const int64_t vout = lambdaVal * v;
    const int64_t uout = lambdaVal * v;
    const int64_t hout = CeilDiv(h, lambdaVal);
    const int64_t wout = CeilDiv(w, lambdaVal);

    auto y = at::empty({n, vout * uout, hout, wout}, x.options().requires_grad(false));
    if (y.numel() == 0) {
        return y;
    }

    const auto xShape = ShapeOf(x);
    const auto yShape = ShapeOf(y);
    aclTensor* xT = CreateNdTensor(xShape, x.data_ptr());
    aclTensor* yT = CreateNdTensor(yShape, y.data_ptr());

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSwapAlign2NatGetWorkspaceSize(xT, lambdaVal, padVal, yT, &workspaceSize, &executor);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnSwapAlign2NatGetWorkspaceSize failed, ret=", static_cast<int>(ret));
    MakeExecutorRepeatable(executor);
    BindInputAddr(executor, 0, xT, x.data_ptr());
    BindOutputAddr(executor, 0, yT, y.data_ptr());

    void* workspace = nullptr;
    at::Tensor& workspaceTensor = StableWorkspace(false, workspaceSize, x);
    if (workspaceSize > 0) {
        workspace = workspaceTensor.data_ptr();
    }
    ret = aclnnSwapAlign2Nat(workspace, workspaceSize, executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnSwapAlign2Nat failed, ret=", static_cast<int>(ret));

    Destroy(xT);
    Destroy(yT);
    return y;
}

at::Tensor swap_align2nat_backward(const at::Tensor& gradOutput, int64_t lambdaVal, int64_t batchSize, int64_t channels,
                                   int64_t height, int64_t width)
{
    CheckFloatNd(gradOutput, "grad_output");
    TORCH_CHECK(gradOutput.dim() == 4, "grad_output must be 4D");
    TORCH_CHECK(lambdaVal >= 1, "lambda_val must be >= 1");
    TORCH_CHECK(batchSize >= 0 && channels >= 0 && height >= 0 && width >= 0, "invalid input shape");

    auto gradInput = at::empty({batchSize, channels, height, width}, gradOutput.options().requires_grad(false));
    if (gradInput.numel() == 0) {
        return gradInput;
    }

    const auto gradShape = ShapeOf(gradOutput);
    const auto outShape = ShapeOf(gradInput);
    aclTensor* gradT = CreateNdTensor(gradShape, gradOutput.data_ptr());
    aclTensor* outT = CreateNdTensor(outShape, gradInput.data_ptr());

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSwapAlign2NatGradGetWorkspaceSize(gradT, lambdaVal, batchSize, channels, height, width, outT,
                                                      &workspaceSize, &executor);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnSwapAlign2NatGradGetWorkspaceSize failed, ret=", static_cast<int>(ret));
    MakeExecutorRepeatable(executor);
    BindInputAddr(executor, 0, gradT, gradOutput.data_ptr());
    BindOutputAddr(executor, 0, outT, gradInput.data_ptr());

    void* workspace = nullptr;
    at::Tensor& workspaceTensor = StableWorkspace(true, workspaceSize, gradOutput);
    if (workspaceSize > 0) {
        workspace = workspaceTensor.data_ptr();
    }
    ret = aclnnSwapAlign2NatGrad(workspace, workspaceSize, executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnSwapAlign2NatGrad failed, ret=", static_cast<int>(ret));

    Destroy(gradT);
    Destroy(outT);
    return gradInput;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swap_align2nat_forward", &swap_align2nat_forward, "SwapAlign2Nat forward");
    m.def("swap_align2nat_backward", &swap_align2nat_backward, "SwapAlign2Nat backward");
}
