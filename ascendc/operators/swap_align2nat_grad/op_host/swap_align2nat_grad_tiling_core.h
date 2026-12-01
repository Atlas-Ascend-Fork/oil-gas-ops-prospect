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
 * SwapAlign2Nat 反向切分算法核心（不依赖 platform_ascendc / gert / CANN 头）。
 *
 * 前向是步长 λ、固定相位的上采样。转置时对每个输入下标 r：
 *   dy=0: rem = r - floor(a_v);      rem >= 0 且 rem % λ == 0 -> y = rem/λ，权重 1-frac
 *   dy=1: rem = r - floor(a_v) - 1;  frac>0 且 rem >= 0 且 rem % λ == 0 -> y = rem/λ，权重 frac
 * 列方向同理。λ>=2 时两个条件互斥，每个输入像素/参考 output channel 最多 1 个输出
 * 像素；λ=1 且 half phase 时最多 2×2 个。因此反向是确定性的抽取 + 累加。
 *
 * 快路径按输入行分核，核起始偏移 64B 对齐；每带把需要的 output 行整段搬到 UB，
 * 用 Gather 做列抽取。单次 UB 驻留不超过 SWAP_ALIGN2NAT_GRAD_UB_BUDGET_BYTES。
 * 若 W 过大导致最小缓冲放不下，则回退到标量 tiling key。
 */

#ifndef SWAP_ALIGN2NAT_GRAD_TILING_CORE_H
#define SWAP_ALIGN2NAT_GRAD_TILING_CORE_H

#include <cmath>
#include <cstdint>

#include "og_index_tiling.h"

#include "../op_kernel/swap_align2nat_grad_tiling.h"

namespace SwapAlign2NatGradHost {

/** 快路径单核 UB 缓冲预算：128KB。 */
constexpr int64_t SWAP_ALIGN2NAT_GRAD_UB_BUDGET_BYTES = 128 * 1024;
/** B=1 时保守的输出行带大小。 */
constexpr int64_t SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS = 3;

struct SwapAlign2NatGradPlan {
    uint64_t tilingKey = SWAP_ALIGN2NAT_GRAD_TILING_KEY_FAST;
    uint32_t blockDim = 0;
    uint64_t totalWorkspace = 0;
};

inline bool IsPerfectSquare(int64_t c, int64_t& root)
{
    if (c <= 0) {
        return false;
    }
    const int64_t guess = static_cast<int64_t>(std::sqrt(static_cast<long double>(c)));
    for (int64_t delta = -2; delta <= 2; ++delta) {
        const int64_t candidate = guess + delta;
        if (candidate <= 0) {
            continue;
        }
        if (candidate <= c / candidate && candidate * candidate == c) {
            root = candidate;
            return true;
        }
    }
    return false;
}

inline int64_t CeilDivInt(int64_t v, int64_t divisor)
{
    if (v <= 0) {
        return 0;
    }
    return v / divisor + ((v % divisor) != 0 ? 1 : 0);
}

/**
 * 平台无关切分核心。
 *
 * @param n/c/h/w   X 形状（grad_input 形状）
 * @param lambdaVal 单位长度比，必须 >= 1
 * @param aivNum    AIV 核数（0 时兜底为 1）
 */
inline bool ComputeSwapAlign2NatGradTilingCore(int64_t n, int64_t c, int64_t h, int64_t w, int64_t lambdaVal,
                                               uint32_t aivNum, SwapAlign2NatGradTilingData& tiling,
                                               SwapAlign2NatGradPlan& plan)
{
    if (n < 0 || c <= 0 || h < 0 || w < 0 || lambdaVal < 1) {
        return false;
    }

    int64_t vin = 0;
    if (!IsPerfectSquare(c, vin)) {
        return false;
    }
    const int64_t uin = vin;

    int64_t vout = 0;
    int64_t uout = 0;
    if (!OgOpsCommon::IndexMulChecked(lambdaVal, vin, vout) || !OgOpsCommon::IndexMulChecked(lambdaVal, uin, uout)) {
        return false;
    }
    const int64_t hout = CeilDivInt(h, lambdaVal);
    const int64_t wout = CeilDivInt(w, lambdaVal);

    int64_t totalIn = 0;
    if (!OgOpsCommon::IndexMulChecked(n, c, totalIn) || !OgOpsCommon::IndexMulInto(h, totalIn) ||
        !OgOpsCommon::IndexMulInto(w, totalIn)) {
        return false;
    }

    const int64_t totalRows = w > 0 ? totalIn / w : 0;
    OgOpsCommon::AlignedRowPlan rowPlan;
    if (!OgOpsCommon::ComputeAlignedRowPlan(totalRows, w > 0 ? w : 1, aivNum, rowPlan)) {
        return false;
    }

    int64_t rowsPerBand = 0;
    int64_t bandOutRows = 0;
    bool fast = totalIn == 0;
    if (totalIn > 0) {
        const int64_t wSafe = w > 0 ? w : 1;
        const int64_t woutSafe = wout > 0 ? wout : 1;
        const int64_t wPad = OgOpsCommon::IndexAlignUp(wSafe);
        const int64_t budgetFloats = SWAP_ALIGN2NAT_GRAD_UB_BUDGET_BYTES / static_cast<int64_t>(sizeof(float));
        // 先做上界检查，避免常量乘法在极端 shape 下溢出。
        fast = wSafe <= budgetFloats / 5 && woutSafe <= budgetFloats / SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS;
        if (fast) {
            // accBand(B*wPad) + planeBand(outRows*wout) + gRow(w) + 2*w(uint32 idx) + 2*w(float weights)
            const int64_t fixedFloats = 5 * wSafe;
            const int64_t minFloats = wPad + SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS * woutSafe + fixedFloats;
            if (minFloats > budgetFloats) {
                fast = false;
            } else {
                // outRows 保守取 B/λ + 3，先闭式估计再校验。
                const int64_t perB = wPad + (woutSafe / lambdaVal + 1);
                const int64_t fixedB = SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS * woutSafe + fixedFloats;
                const int64_t avail = budgetFloats - fixedB;
                int64_t band = avail > 0 ? avail / perB : 0;
                if (band > h) {
                    band = h;
                }
                if (band < 1) {
                    band = 1;
                }
                int64_t outRows = band / lambdaVal + SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS;
                while (band >= 1 && band * wPad + outRows * woutSafe + fixedFloats > budgetFloats) {
                    --band;
                    outRows = band / lambdaVal + SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS;
                }
                if (band < 1) {
                    fast = false;
                } else {
                    rowsPerBand = band;
                    bandOutRows = outRows;
                }
            }
        }
    }

    tiling.n = n;
    tiling.c = c;
    tiling.h = h;
    tiling.w = w;
    tiling.vin = vin;
    tiling.uin = uin;
    tiling.vout = vout;
    tiling.uout = uout;
    tiling.hout = hout;
    tiling.wout = wout;
    tiling.lambdaVal = lambdaVal;
    tiling.totalIn = totalIn;
    tiling.totalRows = totalRows;
    tiling.rowsPerCore = rowPlan.rowsPerCore;
    tiling.blockDim = static_cast<int64_t>(rowPlan.blockDim);
    tiling.rowsPerBand = rowsPerBand;
    tiling.bandOutRows = bandOutRows;

    plan.tilingKey = fast ? SWAP_ALIGN2NAT_GRAD_TILING_KEY_FAST : SWAP_ALIGN2NAT_GRAD_TILING_KEY_SCALAR;
    plan.blockDim = rowPlan.blockDim;
    plan.totalWorkspace = 0;
    return true;
}

} // namespace SwapAlign2NatGradHost

#endif // SWAP_ALIGN2NAT_GRAD_TILING_CORE_H
