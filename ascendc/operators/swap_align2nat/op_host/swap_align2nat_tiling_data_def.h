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
 * SwapAlign2Nat host 侧 tiling 数据结构（与 op_kernel 侧 plain struct 一致）。
 */

#ifndef SWAP_ALIGN2NAT_TILING_DATA_DEF_H
#define SWAP_ALIGN2NAT_TILING_DATA_DEF_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SwapAlign2NatTilingDataDef)
TILING_DATA_FIELD_DEF(int64_t, n);
TILING_DATA_FIELD_DEF(int64_t, c);
TILING_DATA_FIELD_DEF(int64_t, h);
TILING_DATA_FIELD_DEF(int64_t, w);
TILING_DATA_FIELD_DEF(int64_t, vin);
TILING_DATA_FIELD_DEF(int64_t, uin);
TILING_DATA_FIELD_DEF(int64_t, vout);
TILING_DATA_FIELD_DEF(int64_t, uout);
TILING_DATA_FIELD_DEF(int64_t, hout);
TILING_DATA_FIELD_DEF(int64_t, wout);
TILING_DATA_FIELD_DEF(int64_t, lambdaVal);
TILING_DATA_FIELD_DEF(int64_t, totalOut);
TILING_DATA_FIELD_DEF(int64_t, totalRows);
TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);
TILING_DATA_FIELD_DEF(int64_t, blockDim);
TILING_DATA_FIELD_DEF(int64_t, rowsPerChunk);
TILING_DATA_FIELD_DEF(int64_t, chunkSrcRows);
TILING_DATA_FIELD_DEF(float, padVal);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwapAlign2Nat, SwapAlign2NatTilingDataDef)

} // namespace optiling

#endif // SWAP_ALIGN2NAT_TILING_DATA_DEF_H
