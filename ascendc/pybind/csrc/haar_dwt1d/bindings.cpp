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
#include "aclnn_haar_dwt1d.h"
std::vector<at::Tensor> haar_dwt1d_forward(const at::Tensor& x)
{
    OgPybind::CheckNpuTensor(x, "x", at::kFloat);
    c10::OptionalDeviceGuard guard(x.device());
    auto out = at::empty({x.size(0), (x.size(1) + 1) / 2}, x.options());
    auto second = at::empty_like(out);
    OgPybind::RunSingleInput("aclnnHaarDwt1d", x, out, &second, aclnnHaarDwt1dGetWorkspaceSize, aclnnHaarDwt1d);
    return {out, second};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("haar_dwt1d_forward", &haar_dwt1d_forward); }
