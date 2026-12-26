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

#include "og_elementwise_kernel.h"
#include "full_weighting_restrict3d_impl.h"

extern "C" __global__ __aicore__ void full_weighting_restrict3d(GM_ADDR fine, GM_ADDR output, GM_ADDR workspace,
                                                                GM_ADDR tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    FullWeightingRestrict3dTilingData d{};
    static_assert(sizeof(d) % sizeof(uint32_t) == 0, "Tiling must contain whole words");
    OgOpsKernel::CopyTilingData(&d, tilingGm);
    fwr::FullWeightingRestrict3dKernel kernel;
    kernel.Init(fine, output, d);
    kernel.Run();
}
