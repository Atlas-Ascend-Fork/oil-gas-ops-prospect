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
#include "../op_kernel/full_weighting_restrict3d_tiling.h"

#include "../op_kernel/og_resource_ledger.h"

#include <stdexcept>

namespace fwr {
namespace ledger = og::ascend_c::resource_ledger;

inline ShapePlan MakeShapePlan(std::uint32_t batch, std::uint32_t depth, std::uint32_t height, std::uint32_t width,
                               std::uint64_t ub_bytes, std::uint32_t aiv_count)
{
    if (!IsShapeInContract(batch, depth, height, width) || aiv_count == 0U || ub_bytes < kMinimumUbBytes) {
        throw std::invalid_argument(
            "full_weighting_restrict3d shape or selected-platform UB capacity is outside the contract");
    }
    const std::uint32_t fine_depth = ledger::CheckedMultiply(depth, 2U);
    const std::uint32_t fine_height = ledger::CheckedMultiply(height, 2U);
    const std::uint32_t fine_width = ledger::CheckedMultiply(width, 2U);
    const std::uint32_t rows = ledger::CheckedMultiply(ledger::CheckedMultiply(batch, depth), height);
    if (fine_depth == ledger::kMaxSize || fine_height == ledger::kMaxSize || fine_width == ledger::kMaxSize ||
        rows == ledger::kMaxSize) {
        throw std::overflow_error("full_weighting_restrict3d shape arithmetic overflow");
    }
    const std::uint32_t tile_width = Min(width, kMaxTileWidth);
    const std::uint32_t initial_blocks = Min(rows, aiv_count);
    const std::uint32_t block_rows = (rows + initial_blocks - 1U) / initial_blocks;
    const std::uint32_t blocks = (rows + block_rows - 1U) / block_rows;
    const ShapePlan plan{batch,      depth, height,     width,  fine_depth, fine_height,
                         fine_width, rows,  tile_width, blocks, block_rows};
    if (!ValidateShapePlan(plan)) {
        throw std::runtime_error("full_weighting_restrict3d derived shape plan failed its static contract");
    }
    return plan;
}

} // namespace fwr
