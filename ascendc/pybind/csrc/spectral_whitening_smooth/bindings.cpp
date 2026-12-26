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
#include "aclnn_spectral_whitening_smooth.h"
at::Tensor spectral_whitening_smooth_forward(const at::Tensor& z, int64_t window, double epsilon)
{
    OgPybind::CheckNpuTensor(z, "z", at::kComplexFloat);
    c10::OptionalDeviceGuard guard(z.device());
    auto out = at::empty_like(z);
    OgPybind::RunSingleInput("aclnnSpectralWhiteningSmooth", z, out, nullptr,
                             aclnnSpectralWhiteningSmoothGetWorkspaceSize, aclnnSpectralWhiteningSmooth, window,
                             epsilon);
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("spectral_whitening_smooth_forward", &spectral_whitening_smooth_forward);
}
