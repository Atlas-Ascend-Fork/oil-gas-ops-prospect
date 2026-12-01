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
 * SwapAlign2Nat 前向切分算法核心（不依赖 platform_ascendc / gert / CANN 头）。
 *
 * 约束：输入 4D；C 必须是完全平方数且 V==U=sqrt(C)；lambda >= 1。
 * 输出元素总数 totalOut = N * (lambda*V) * (lambda*U) * ceil(H/lambda) * ceil(W/lambda)。
 *
 * 快路径按“整行”分核：totalRows = totalOut / W'，每核独占连续完整输出行，
 * 核起始行偏移强制 64B 对齐。行内利用固定相位（o_y/o_x 的小数部分与 y/x 无关）
 * 做 channel 混合 + Gather；单次 UB 驻留不超过 SWAP_ALIGN2NAT_UB_BUDGET_BYTES。
 * 若 W 过大导致最小向量缓冲都放不下，则回退到标量 tiling key。
 */

#ifndef SWAP_ALIGN2NAT_TILING_CORE_H
#define SWAP_ALIGN2NAT_TILING_CORE_H

#include <cmath>
#include <cstdint>
#include <limits>

#include "og_index_tiling.h"

#include "../op_kernel/swap_align2nat_tiling.h"

namespace SwapAlign2NatHost {

/** 快路径单核 UB 缓冲预算：128KB。 */
constexpr int64_t SWAP_ALIGN2NAT_UB_BUDGET_BYTES = 128 * 1024;
/** 每输出行的固定缓冲（float 等价数量）：gRow / outRow / 2 个 uint32 索引 / 3 个权重。 */
constexpr int64_t SWAP_ALIGN2NAT_FIXED_FLOATS_PER_ROW = 7;

struct SwapAlign2NatPlan {
    uint64_t tilingKey = SWAP_ALIGN2NAT_TILING_KEY_FAST;
    uint32_t blockDim = 0;
    uint64_t totalWorkspace = 0;
};

/** 整数平方根：C 必须是完全平方数。返回 false 表示 C 非法。 */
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
        // candidate <= c / candidate 保证 candidate*candidate 不会溢出。
        if (candidate <= c / candidate && candidate * candidate == c) {
            root = candidate;
            return true;
        }
    }
    return false;
}

/** ceil(v / divisor)，divisor > 0。 */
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
 * @param n/c/h/w   X 形状
 * @param lambdaVal 单位长度比，必须 >= 1
 * @param padVal    越界像素填充值（可为任意 float）
 * @param aivNum    AIV 核数（0 时兜底为 1）
 */
inline bool ComputeSwapAlign2NatTilingCore(int64_t n, int64_t c, int64_t h, int64_t w, int64_t lambdaVal, float padVal,
                                           uint32_t aivNum, SwapAlign2NatTilingData& tiling, SwapAlign2NatPlan& plan)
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

    int64_t totalOut = 0;
    if (!OgOpsCommon::IndexMulChecked(n, vout, totalOut) || !OgOpsCommon::IndexMulInto(uout, totalOut) ||
        !OgOpsCommon::IndexMulInto(hout, totalOut) || !OgOpsCommon::IndexMulInto(wout, totalOut)) {
        return false;
    }

    const int64_t totalRows = wout > 0 ? totalOut / wout : 0;
    OgOpsCommon::AlignedRowPlan rowPlan;
    if (!OgOpsCommon::ComputeAlignedRowPlan(totalRows, wout > 0 ? wout : 1, aivNum, rowPlan)) {
        return false;
    }

    int64_t rowsPerChunk = 0;
    int64_t chunkSrcRows = 0;
    bool fast = totalOut == 0;
    if (totalOut > 0) {
        const int64_t wSafe = w > 0 ? w : 1;
        const int64_t woutSafe = wout > 0 ? wout : 1;
        const int64_t budgetFloats = SWAP_ALIGN2NAT_UB_BUDGET_BYTES / static_cast<int64_t>(sizeof(float));
        // 先做上界检查，避免下面的常量乘法在极端 shape 下溢出。
        fast = wSafe <= budgetFloats / 5 && woutSafe <= budgetFloats / SWAP_ALIGN2NAT_FIXED_FLOATS_PER_ROW;
        if (fast) {
            // per-row 模式：2 个 band buffer（各 1 行）+ rowA/rowB + yIdx = 5*w；
            // band 模式：2*bandRows*w + rowA/rowB + yIdx = 2*bandRows*w + 3*w。
            const int64_t perRowBase = 5 * wSafe + SWAP_ALIGN2NAT_FIXED_FLOATS_PER_ROW * woutSafe;
            const int64_t bandBase = 3 * wSafe + SWAP_ALIGN2NAT_FIXED_FLOATS_PER_ROW * woutSafe;
            if (perRowBase > budgetFloats) {
                fast = false;
            } else {
                const int64_t maxBandRows = (budgetFloats - bandBase) / (2 * wSafe);
                const int64_t bandRows = maxBandRows < h ? maxBandRows : h;
                if (bandRows >= 2) {
                    chunkSrcRows = bandRows;
                    rowsPerChunk = (chunkSrcRows - 2) / lambdaVal + 1;
                    if (rowsPerChunk < 1) {
                        rowsPerChunk = 1;
                    }
                } else {
                    // 每输出行单独搬 1~2 个源行；chunkSrcRows=1 作为 kernel 的模式标记。
                    chunkSrcRows = 1;
                    rowsPerChunk = 1;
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
    tiling.totalOut = totalOut;
    tiling.totalRows = totalRows;
    tiling.rowsPerCore = rowPlan.rowsPerCore;
    tiling.blockDim = static_cast<int64_t>(rowPlan.blockDim);
    tiling.rowsPerChunk = rowsPerChunk;
    tiling.chunkSrcRows = chunkSrcRows;
    tiling.padVal = padVal;

    plan.tilingKey = fast ? SWAP_ALIGN2NAT_TILING_KEY_FAST : SWAP_ALIGN2NAT_TILING_KEY_SCALAR;
    plan.blockDim = rowPlan.blockDim;
    plan.totalWorkspace = 0;
    return true;
}

} // namespace SwapAlign2NatHost

#endif // SWAP_ALIGN2NAT_TILING_CORE_H
