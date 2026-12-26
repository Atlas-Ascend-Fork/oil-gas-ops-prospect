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
#include "aclnn_trace_linear_detrend.h"
at::Tensor trace_linear_detrend_forward(const at::Tensor& x)
{
    OgPybind::CheckNpuTensor(x, "x", at::kFloat);
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0 && x.size(1) <= (1LL << 24),
                "Expected a nonempty supported [B,T] shape");
    c10::OptionalDeviceGuard guard(x.device());
    auto out = at::empty_like(x);
    OgPybind::RunSingleInput("aclnnTraceLinearDetrend", x, out, nullptr, aclnnTraceLinearDetrendGetWorkspaceSize,
                             aclnnTraceLinearDetrend);
    return out;
}

class TraceLinearDetrend : public torch::autograd::Function<TraceLinearDetrend> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext*, const at::Tensor& x)
    {
        auto out = trace_linear_detrend_forward(x);
        return out;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext*,
                                                   torch::autograd::variable_list gradients)
    {
        // Removing the least-squares fit is an orthogonal projection.
        // The Jacobian is symmetric, so the same operator maps gradients.
        return {TraceLinearDetrend::apply(gradients[0].contiguous())};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("trace_linear_detrend_forward", &trace_linear_detrend_forward);
    m.def("apply", [](const at::Tensor& x) { return TraceLinearDetrend::apply(x); });
}
