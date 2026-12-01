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
 * SwapAlign2Nat 反向 tiling POD（与 host BEGIN_TILING_DATA_DEF 字段顺序一致）。
 *
 *   grad_output [N,V'*U',H',W'] -> grad_input [N,C,H,W]
 *
 * 快路径按输入行分核：每个核独占若干完整输入行，核边界 64B 对齐。
 * 前向是固定相位的 λ 倍上采样，其转置对每个输入像素、每个参考输出 channel
 * 最多只对应 1 个输出像素（λ=1 半相位最多 2×2 个），因此反向是确定性的
 * Gather 抽取 + 累加，不需要原子操作。极端大 W 走标量兜底。
 */

#ifndef SWAP_ALIGN2NAT_GRAD_TILING_H
#define SWAP_ALIGN2NAT_GRAD_TILING_H

#include <cstdint>

constexpr uint64_t SWAP_ALIGN2NAT_GRAD_TILING_KEY_FAST = 0;
constexpr uint64_t SWAP_ALIGN2NAT_GRAD_TILING_KEY_SCALAR = 1;

struct SwapAlign2NatGradTilingData {
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
    int64_t vin;
    int64_t uin;
    int64_t vout;
    int64_t uout;
    int64_t hout;
    int64_t wout;
    int64_t lambdaVal;
    int64_t totalIn;
    int64_t totalRows;
    int64_t rowsPerCore;
    int64_t blockDim;
    int64_t rowsPerBand;
    int64_t bandOutRows;
};

#endif // SWAP_ALIGN2NAT_GRAD_TILING_H
