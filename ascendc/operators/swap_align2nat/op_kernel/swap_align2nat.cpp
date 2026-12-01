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

/**
 * SwapAlign2Nat kernel 入口（AIV-only）。
 *
 * tiling key 0：整行分核 + 行内 channel 混合 / Gather 快路径；
 * tiling key 1：超大 W 的逐元素标量兜底。
 */

#include "kernel_operator.h"
#include "og_index_kernel.h"
#include "swap_align2nat_tiling.h"
#include "swap_align2nat_impl.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void swap_align2nat(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;

    SwapAlign2NatTilingData tilingData;
    OgIndex::CopyTilingData(&tilingData, tiling);

    TPipe pipe;
    SwapAlign2Nat::SwapAlign2NatKernel op;
    // TILING_KEY_IS 只接受数字字面量：0 = FAST，1 = SCALAR（见 *_tiling.h）。
    if (TILING_KEY_IS(0)) {
        op.Init(x, y, tilingData, &pipe, true);
        op.ProcessFast();
    } else if (TILING_KEY_IS(1)) {
        op.Init(x, y, tilingData, &pipe, false);
        op.ProcessScalar();
    }
}
