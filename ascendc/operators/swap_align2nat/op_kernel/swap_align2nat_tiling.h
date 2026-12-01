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
 * SwapAlign2Nat 前向 tiling POD（与 host BEGIN_TILING_DATA_DEF 字段顺序一致）。
 *
 *   X [N,C,H,W], C=V*U, V==U -> Y [N,V'*U',H',W']
 *   V'=lambda*V, U'=lambda*U, H'=ceil(H/lambda), W'=ceil(W/lambda)
 *
 * 快路径按输出行分核：每个核独占若干完整输出行，核边界按 64B 对齐；
 * 每行利用固定相位做 channel 混合 + Gather，越界像素用 padVal 解析修正。
 * 极端大 W 走标量兜底（SCALAR tiling key），保证任意合法 shape 可用。
 */

#ifndef SWAP_ALIGN2NAT_TILING_H
#define SWAP_ALIGN2NAT_TILING_H

#include <cstdint>

/** 快路径：整行分核 + 行内向量化。 */
constexpr uint64_t SWAP_ALIGN2NAT_TILING_KEY_FAST = 0;
/** 兜底路径：逐元素标量，用于固定相位向量化缓冲放不下的超大 W。 */
constexpr uint64_t SWAP_ALIGN2NAT_TILING_KEY_SCALAR = 1;

struct SwapAlign2NatTilingData {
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
    int64_t totalOut;
    int64_t totalRows;
    int64_t rowsPerCore;
    int64_t blockDim;
    int64_t rowsPerChunk;
    int64_t chunkSrcRows;
    float padVal;
};

#endif // SWAP_ALIGN2NAT_TILING_H
