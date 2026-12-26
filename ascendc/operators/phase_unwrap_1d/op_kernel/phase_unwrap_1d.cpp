// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

#include "phase_unwrap_1d_impl.h"

constexpr size_t kPhaseUnwrap1dTilingBytes = sizeof(PhaseUnwrap1dTilingData);
static_assert(og::ascend_c::resource_ledger::ValidateDescriptorPrefetch(kPhaseUnwrap1dTilingBytes, 0U,
                                                                        kPhaseUnwrap1dTilingBytes),
              "direct tiling reads must cover the complete authored metadata structure");
static_assert(!og::ascend_c::resource_ledger::ValidateDescriptorPrefetch(kPhaseUnwrap1dTilingBytes, sizeof(int64_t),
                                                                         kPhaseUnwrap1dTilingBytes),
              "padding the tiling read past the allocation must fail closed");

extern "C" __global__ __aicore__ void phase_unwrap_1d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    const auto* plan = reinterpret_cast<const __gm__ PhaseUnwrap1dTilingData*>(tiling);
    PhaseUnwrap1dKernel::PhaseUnwrap1d<float> op;
    op.Init(x, y, workspace, plan);
    op.Process();
}
