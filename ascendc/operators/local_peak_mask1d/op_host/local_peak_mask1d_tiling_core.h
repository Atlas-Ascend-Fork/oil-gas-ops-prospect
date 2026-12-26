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
#include "../op_kernel/local_peak_mask1d_tiling.h"
#include "../op_kernel/og_resource_ledger.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace local_peak {

inline Tiling MakeTiling(std::uint64_t rows, std::uint64_t cols, uint32_t cores, uint64_t ub_bytes)
{
    if (rows == 0U || cols == 0U) {
        throw std::invalid_argument("local_peak_mask1d requires positive rows and cols");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / cols ||
        rows * cols > std::numeric_limits<std::size_t>::max() / kElementBytes) {
        throw std::invalid_argument("local_peak_mask1d element/byte extent overflows");
    }
    if (cores == 0U) {
        throw std::runtime_error("No vector core available");
    }
    if (ub_bytes < static_cast<std::uint64_t>(kUbBytes) + kReserveBytes) {
        throw std::runtime_error("local_peak_mask1d UB capacity/reserve check failed");
    }
    std::uint64_t total_tiles = 0U;
    if (cols >= 3U) {
        const std::uint64_t interior = cols - 2U;
        const std::uint64_t tiles_per_row = (interior + kTileElements - 1U) / kTileElements;
        total_tiles = rows * tiles_per_row;
    }
    const std::uint64_t logical = total_tiles == 0U ? 1U : total_tiles;
    const auto blocks = static_cast<std::uint32_t>(std::min<std::uint64_t>(logical, cores));
    return {rows, cols, blocks};
}

} // namespace local_peak
