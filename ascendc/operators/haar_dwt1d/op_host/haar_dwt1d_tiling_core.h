// SPDX-License-Identifier: Apache-2.0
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

#pragma once
#include <algorithm>
#include "../op_kernel/haar_dwt1d_tiling.h"
inline HaarDwt1dTiling calc_haar_dwt1d_tiling_params(std::int64_t batch, std::int64_t rowLen, uint64_t ubBytes,
                                                     int64_t coreNum)
{
    HaarDwt1dTiling tiling{};
    if (batch < 1 || rowLen < 1 || coreNum < 1 || batch > INT64_MAX / rowLen) {
        return tiling;
    }
    tiling.batch = static_cast<std::uint64_t>(batch);
    tiling.rowLen = static_cast<std::uint64_t>(rowLen);
    tiling.outLen = (tiling.rowLen + 1U) / 2U;
    tiling.fullPairs = tiling.rowLen / 2U;
    tiling.totalOut = tiling.batch * tiling.outLen;

    if (ubBytes < static_cast<std::uint64_t>(haar::kUbEnvelopeBytes)) {
        return tiling;
    }
    constexpr std::int64_t kMinPairsPerCore = 512;
    std::int64_t blocks = std::min<std::int64_t>(
        coreNum, (static_cast<std::int64_t>(tiling.totalOut) + kMinPairsPerCore - 1) / kMinPairsPerCore);
    if (blocks < 1) {
        blocks = 1;
    }
    std::uint64_t blockFactor = (tiling.totalOut + static_cast<std::uint64_t>(blocks) - 1U) /
                                static_cast<std::uint64_t>(blocks);
    const std::uint64_t blockRemainder = blockFactor % haar::kElementsPerGmCacheLine;
    if (blockRemainder != 0U) {
        blockFactor += haar::kElementsPerGmCacheLine - blockRemainder;
    }
    blocks = static_cast<std::int64_t>((tiling.totalOut + blockFactor - 1U) / blockFactor);
    tiling.blockFactor = blockFactor;
    tiling.blocks = static_cast<std::uint32_t>(blocks);
    return tiling;
}
