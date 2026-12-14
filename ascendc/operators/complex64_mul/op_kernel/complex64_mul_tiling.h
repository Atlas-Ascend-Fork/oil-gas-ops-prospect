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

#ifndef COMPLEX64_MUL_TILING_H
#define COMPLEX64_MUL_TILING_H

#include <cstdint>

constexpr uint64_t COMPLEX64_MUL_TILING_KEY = 0;

struct Complex64MulTilingData {
    int64_t totalElems; // complex64 元素个数（不是 float 个数）
    int64_t tileFloats; // 单路单拍分量个数（与 complexes/tile 相同，32B 对齐）
    int64_t coreNum;
};

#endif
