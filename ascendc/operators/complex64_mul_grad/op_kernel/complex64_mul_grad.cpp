/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"
#include "og_elementwise_kernel.h"
#include "complex64_mul_grad_tiling.h"
#include "complex64_mul_grad_impl.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void complex64_mul_grad(GM_ADDR gw, GM_ADDR u, GM_ADDR v, GM_ADDR gu, GM_ADDR gv,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;

    Complex64MulGradTilingData tilingData;
    OgOpsKernel::CopyTilingData(&tilingData, tiling);

    if (TILING_KEY_IS(0)) {
        TPipe pipe;
        Complex64MulGrad::Complex64MulGradKernel op;
        op.Init(gw, u, v, gu, gv, tilingData, &pipe);
        op.Process();
    }
}
