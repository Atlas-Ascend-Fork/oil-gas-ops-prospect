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
#include "aclnn_trace_agc_rms.h"
at::Tensor trace_agc_rms_forward(const at::Tensor& x, int64_t window, double epsilon)
{
    OgPybind::CheckNpuTensor(x, "x", at::kFloat);
    c10::OptionalDeviceGuard guard(x.device());
    auto out = at::empty_like(x);
    OgPybind::RunSingleInput("aclnnTraceAgcRms", x, out, nullptr, aclnnTraceAgcRmsGetWorkspaceSize, aclnnTraceAgcRms,
                             window, epsilon);
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("trace_agc_rms_forward", &trace_agc_rms_forward); }
