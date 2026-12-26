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
#include "../op_kernel/spectral_whitening_smooth_contract.h"
namespace whitening {
inline SpectralWhiteningSmoothTiling CalcSpectralWhiteningSmoothTiling(std::int64_t batch, std::int64_t freq,
                                                                       std::int64_t window, float epsilon,
                                                                       uint64_t ubBytes, int64_t coreNum)
{
    SpectralWhiteningSmoothTiling result;
    if (batch < 1 || freq < 1 || window < 1 || window > kMaxWindow || (window % 2) == 0 ||
        !(epsilon >= kMinEpsilon && epsilon <= kMaxEpsilon)) {
        return result;
    }
    if (ubBytes < static_cast<std::uint64_t>(kUbReserveBytes + 4096U) || coreNum < 1) {
        return result;
    }
    const std::int64_t ubElements = static_cast<std::int64_t>(ubBytes / kFloatBytes);
    const std::int64_t reserveElements = kUbReserveBytes / kFloatBytes;
    const std::int64_t tileLen = kOutputTile;
    std::int64_t pairCapacity = 0;
    std::int64_t prefixCapacity = 0;
    std::int64_t streamChunk = 0;
    std::int32_t mode = static_cast<std::int32_t>(KernelMode::kInvalid);
    std::int64_t tasksPerRow = (freq + tileLen - 1) / tileLen;

    if (UniformCoversClippedRow(freq, window)) {
        pairCapacity = AlignUp(std::min(freq, tileLen), kComplexPerGatherRepeat);
        mode = static_cast<std::int32_t>(KernelMode::kUniformWindow);
        tasksPerRow = 1;
    } else if (window == 1) {
        pairCapacity = AlignUp(tileLen, kComplexPerGatherRepeat);
        mode = static_cast<std::int32_t>(KernelMode::kWindowOne);
    } else if (window <= kDirectWindowMax) {
        pairCapacity = AlignUp(ActiveHaloPairs(freq, window), kComplexPerGatherRepeat);
        mode = static_cast<std::int32_t>(KernelMode::kDirectWindow);
    } else {
        // Reserve both zero halos even when the row is shorter than a tile.
        pairCapacity = AlignUp(std::min(freq, tileLen) + window - 1, kComplexPerGatherRepeat);
        prefixCapacity = AlignUp(pairCapacity + kPrefixPad, kVectorAlign);
        if (prefixCapacity <= 2 * tileLen && pairCapacity * kComplexBytes <= kMaxCopyBytes &&
            UbBudgetFits(pairCapacity, prefixCapacity, tileLen, ubElements, reserveElements)) {
            mode = static_cast<std::int32_t>(KernelMode::kHaloPrefix);
        } else {
            streamChunk = std::min(window, kStreamChunk);
            pairCapacity = AlignUp(tileLen + streamChunk, kComplexPerGatherRepeat);
            // Keep the two padded work planes for pairwise window sums.
            prefixCapacity = AlignUp(pairCapacity + kPrefixPad, kVectorAlign);
            if (pairCapacity * kComplexBytes > kMaxCopyBytes ||
                !UbBudgetFits(pairCapacity, prefixCapacity, tileLen, ubElements, reserveElements)) {
                return result;
            }
            mode = static_cast<std::int32_t>(KernelMode::kStreaming);
        }
    }

    const std::int64_t scratchFloats = ScratchFloats(pairCapacity, prefixCapacity, tileLen);
    if (pairCapacity * kComplexBytes > kMaxCopyBytes ||
        !UbBudgetFits(pairCapacity, prefixCapacity, tileLen, ubElements, reserveElements)) {
        return result;
    }
    const std::int64_t totalTasks = batch * tasksPerRow;
    const std::int64_t blockDim = std::min<std::int64_t>(coreNum, totalTasks);
    if (totalTasks < 1 || blockDim < 1) {
        return result;
    }

    result.batch = batch;
    result.freq = freq;
    result.window = window;
    result.tileLen = tileLen;
    result.tasksPerRow = tasksPerRow;
    result.pairCapacity = pairCapacity;
    result.prefixCapacity = prefixCapacity;
    result.streamChunk = streamChunk;
    result.scratchFloats = scratchFloats;
    result.blockDim = static_cast<std::int32_t>(blockDim);
    result.mode = mode;
    result.epsilon = epsilon;
    return result;
}

} // namespace whitening
