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

#include <cstring>
#include "acl_single_input.h"
#include "aclnn_ricker_wavelet.h"
// Preserve the Python binary64 attributes through OpDef's integer ABI.
static int64_t Bits(double x)
{
    int64_t y;
    std::memcpy(&y, &x, sizeof(y));
    return y;
}
at::Tensor ricker_wavelet_forward(const at::Tensor& t, double f, double tc, double amplitude)
{
    OgPybind::CheckNpuTensor(t, "t", at::kFloat);
    c10::OptionalDeviceGuard guard(t.device());
    auto out = at::empty_like(t);
    OgPybind::RunSingleInput("aclnnRickerWavelet", t, out, nullptr, aclnnRickerWaveletGetWorkspaceSize,
                             aclnnRickerWavelet, Bits(f), Bits(tc), Bits(amplitude));
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("ricker_wavelet_forward", &ricker_wavelet_forward); }
