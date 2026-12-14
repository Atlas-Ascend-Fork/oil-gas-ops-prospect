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

#ifndef COMPLEX64_MUL_GRAD_TILING_IMPL_H
#define COMPLEX64_MUL_GRAD_TILING_IMPL_H

#include <cstdint>

#include "tiling/platform/platform_ascendc.h"

#include "complex64_mul_grad_tiling_core.h"

namespace Complex64MulGradHost {

inline bool ComputeComplex64MulGradTiling(int64_t totalElems, platform_ascendc::PlatformAscendC& platform,
                                          Complex64MulGradTilingData& tiling, Complex64MulGradPlan& plan)
{
    return ComputeComplex64MulGradTilingCore(totalElems, platform.GetCoreNumAiv(),
                                             static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize()), tiling, plan);
}

} // namespace Complex64MulGradHost

#endif
