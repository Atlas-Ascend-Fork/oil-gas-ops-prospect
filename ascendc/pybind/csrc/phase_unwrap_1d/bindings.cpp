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
#include "aclnn_phase_unwrap1d.h"
at::Tensor phase_unwrap_1d_forward(const at::Tensor& phase)
{
    OgPybind::CheckNpuTensor(phase, "phase", at::kFloat);
    c10::OptionalDeviceGuard guard(phase.device());
    auto out = at::empty_like(phase);
    OgPybind::RunSingleInput("aclnnPhaseUnwrap1d", phase, out, nullptr, aclnnPhaseUnwrap1dGetWorkspaceSize,
                             aclnnPhaseUnwrap1d);
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("phase_unwrap_1d_forward", &phase_unwrap_1d_forward); }
