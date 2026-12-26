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
#include "aclnn_muscl_minmod_reconstruct.h"
std::vector<at::Tensor> muscl_minmod_reconstruct_forward(const at::Tensor& q)
{
    OgPybind::CheckNpuTensor(q, "q", at::kFloat);
    c10::OptionalDeviceGuard guard(q.device());
    auto out = at::empty_like(q);
    auto second = at::empty_like(out);
    OgPybind::RunSingleInput("aclnnMusclMinmodReconstruct", q, out, &second,
                             aclnnMusclMinmodReconstructGetWorkspaceSize, aclnnMusclMinmodReconstruct);
    return {out, second};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("muscl_minmod_reconstruct_forward", &muscl_minmod_reconstruct_forward);
}
