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
#include "aclnn_full_weighting_restrict3d.h"
at::Tensor full_weighting_restrict3d_forward(const at::Tensor& fine)
{
    OgPybind::CheckNpuTensor(fine, "fine", at::kFloat);
    c10::OptionalDeviceGuard guard(fine.device());
    auto out = at::empty({fine.size(0), fine.size(1) / 2, fine.size(2) / 2, fine.size(3) / 2}, fine.options());
    OgPybind::RunSingleInput("aclnnFullWeightingRestrict3d", fine, out, nullptr,
                             aclnnFullWeightingRestrict3dGetWorkspaceSize, aclnnFullWeightingRestrict3d);
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("full_weighting_restrict3d_forward", &full_weighting_restrict3d_forward);
}
