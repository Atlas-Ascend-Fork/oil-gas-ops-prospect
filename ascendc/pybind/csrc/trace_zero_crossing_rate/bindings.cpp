// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "acl_single_input.h"
#include "aclnn_trace_zero_crossing_rate.h"
at::Tensor trace_zero_crossing_rate_forward(const at::Tensor& x)
{
    OgPybind::CheckNpuTensor(x, "x", at::kFloat);
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0 && x.size(1) <= INT32_MAX,
                "Expected a nonempty supported [B,T] shape");
    c10::OptionalDeviceGuard guard(x.device());
    auto out = at::empty({x.size(0)}, x.options());
    OgPybind::RunSingleInput("aclnnTraceZeroCrossingRate", x, out, nullptr, aclnnTraceZeroCrossingRateGetWorkspaceSize,
                             aclnnTraceZeroCrossingRate);
    return out;
}

class TraceZeroCrossingRate : public torch::autograd::Function<TraceZeroCrossingRate> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx, const at::Tensor& x)
    {
        auto out = trace_zero_crossing_rate_forward(x);
        // A sign comparison has no differentiable output.
        if (x.requires_grad()) {
            ctx->mark_non_differentiable({out});
        }
        return out;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext*, torch::autograd::variable_list)
    {
        return {at::Tensor()};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("trace_zero_crossing_rate_forward", &trace_zero_crossing_rate_forward);
    m.def("apply", [](const at::Tensor& x) { return TraceZeroCrossingRate::apply(x); });
}
