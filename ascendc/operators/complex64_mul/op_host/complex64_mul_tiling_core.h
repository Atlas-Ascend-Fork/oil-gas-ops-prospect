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
 * See the License for the specific language.
 */

/**
 * Complex64Mul 切分：按 complex64 个数切核/分拍。
 * SIMD：核间/tile 对齐 64 个复数（一拍 5HD / 一拍平面 Mul）。
 * 连续搬交错 complex64，每复数 2 个 float。
 * 队列 7 份 + u/v 平面 2 份。合回直接从实部/虚部平面做 16×8，不再铺一遍列布局。
 * 单核预算 160KB（每 AIV 192KB，预留 32KB 给系统）。
 */

#ifndef COMPLEX64_MUL_TILING_CORE_H
#define COMPLEX64_MUL_TILING_CORE_H

#include <cstdint>

#include "og_elementwise_tiling.h"

#include "../op_kernel/complex64_mul_tiling.h"

namespace Complex64MulHost {

constexpr int64_t QUEUE_SLOTS = 7; // 2*(2+1)+1
constexpr int64_t NCHW_SLOTS = 2;
constexpr int64_t FLOATS_PER_COMPLEX = 2;
constexpr int64_t UB_SLOT_FACTOR = (QUEUE_SLOTS + NCHW_SLOTS) * FLOATS_PER_COMPLEX;
constexpr int64_t TRANS_TMP_BYTES = 0;
/** 一拍 SIMD：64 个复数，不要用公共 32B=8 float。 */
constexpr int64_t ALIGN_FLOATS = 64;
constexpr int64_t UB_BUDGET_BYTES = OgOpsCommon::UB_KERNEL_BUDGET_BYTES;
constexpr int64_t TILE_FLOATS_CAP = ((UB_BUDGET_BYTES - TRANS_TMP_BYTES) /
                                     (UB_SLOT_FACTOR * static_cast<int64_t>(sizeof(float)))) /
                                    ALIGN_FLOATS * ALIGN_FLOATS;

struct Complex64MulPlan {
    uint64_t tilingKey = COMPLEX64_MUL_TILING_KEY;
    uint32_t blockDim = 0;
    uint64_t totalWorkspace = 0;
};

/** 每个核至少摊这么多个复数。再小就少开核，避免启动开销盖过计算。 */
constexpr int64_t kMinComplexPerCore = 65536;

inline void LimitBlocksForLaunch(int64_t totalElems, Complex64MulTilingData& tiling, Complex64MulPlan& plan)
{
    if (totalElems <= 0 || plan.blockDim <= 1) {
        return;
    }
    uint32_t need = static_cast<uint32_t>((totalElems + kMinComplexPerCore - 1) / kMinComplexPerCore);
    if (need < 1) {
        need = 1;
    }
    if (need < plan.blockDim) {
        plan.blockDim = need;
        tiling.coreNum = static_cast<int64_t>(need);
    }
}

inline bool ComputeComplex64MulTilingCore(int64_t totalElems, uint32_t aivNum, uint64_t libApiWorkspace,
                                          Complex64MulTilingData& tiling, Complex64MulPlan& plan)
{
    if (!OgOpsCommon::ComputeElementwiseTilingCore(totalElems, aivNum, libApiWorkspace, TILE_FLOATS_CAP,
                                                   COMPLEX64_MUL_TILING_KEY, tiling, plan, ALIGN_FLOATS)) {
        return false;
    }
    LimitBlocksForLaunch(totalElems, tiling, plan);
    return true;
}

} // namespace Complex64MulHost

#endif
