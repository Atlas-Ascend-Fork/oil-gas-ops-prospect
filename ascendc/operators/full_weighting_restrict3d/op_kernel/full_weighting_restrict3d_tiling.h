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

#include <cstdint>
#include <limits>

namespace fwr {

constexpr std::uint32_t kMaxTileWidth = 512U;
constexpr std::uint32_t kMaxDataCopyBlockBytes = (1U << 21U) - 1U;
constexpr std::uint32_t kComputePlanes = 5U;
constexpr std::uint32_t kOffsetPlanes = 3U;
constexpr std::uint32_t kVectorBytes = kMaxTileWidth * sizeof(float);
constexpr std::uint32_t kComputeBytes = kComputePlanes * kVectorBytes;
constexpr std::uint32_t kOffsetBytes = kOffsetPlanes * kMaxTileWidth * sizeof(std::uint32_t);
constexpr std::uint32_t kRowPayloadBytes = (2U * kMaxTileWidth + 1U) * sizeof(float);
constexpr std::uint32_t kRowBytes = ((kRowPayloadBytes + 31U) / 32U) * 32U;
constexpr std::uint32_t kDeclaredUbBytes = kComputeBytes + kOffsetBytes + kRowBytes;
constexpr std::uint32_t kCompilerReserveBytes = 32768U;
constexpr std::uint32_t kMinimumUbBytes = kDeclaredUbBytes + kCompilerReserveBytes;

struct ShapePlan {
    std::uint32_t batch;
    std::uint32_t depth;
    std::uint32_t height;
    std::uint32_t width;
    std::uint32_t fine_depth;
    std::uint32_t fine_height;
    std::uint32_t fine_width;
    std::uint32_t rows;
    std::uint32_t tile_width;
    std::uint32_t blocks;
    std::uint32_t block_rows;
};

struct Tiling {
    ShapePlan plan;
};

constexpr std::uint32_t Min(std::uint32_t lhs, std::uint32_t rhs) { return lhs < rhs ? lhs : rhs; }

#if __cplusplus >= 201402L
constexpr
#else
inline
#endif
    bool
    IsShapeInContract(std::uint32_t batch, std::uint32_t depth, std::uint32_t height, std::uint32_t width)
{
    if (batch == 0U || depth == 0U || height == 0U || width == 0U) {
        return false;
    }
    const std::uint64_t fineDepth = static_cast<std::uint64_t>(depth) * 2U;
    const std::uint64_t fineHeight = static_cast<std::uint64_t>(height) * 2U;
    const std::uint64_t fineWidth = static_cast<std::uint64_t>(width) * 2U;
    const std::uint64_t rows = static_cast<std::uint64_t>(batch) * depth * height;
    const std::uint64_t outputElements = rows * width;
    const std::uint64_t inputElements = outputElements * 8U;
    return fineDepth <= std::numeric_limits<std::uint32_t>::max() &&
           fineHeight <= std::numeric_limits<std::uint32_t>::max() &&
           fineWidth <= std::numeric_limits<std::uint32_t>::max() &&
           rows <= std::numeric_limits<std::uint32_t>::max() &&
           outputElements <= std::numeric_limits<std::uint32_t>::max() &&
           inputElements <= std::numeric_limits<std::uint32_t>::max();
}

#if __cplusplus >= 201402L
constexpr
#else
inline
#endif
    bool
    ValidateShapePlan(const ShapePlan& plan)
{
    if (!IsShapeInContract(plan.batch, plan.depth, plan.height, plan.width)) {
        return false;
    }
    if (plan.fine_depth != plan.depth * 2U || plan.fine_height != plan.height * 2U ||
        plan.fine_width != plan.width * 2U) {
        return false;
    }
    const std::uint32_t expectedRows = plan.batch * plan.depth * plan.height;
    const std::uint32_t expectedTile = Min(plan.width, kMaxTileWidth);
    if (plan.rows != expectedRows || plan.tile_width != expectedTile || plan.blocks == 0U || plan.blocks > plan.rows) {
        return false;
    }
    const std::uint32_t expectedBlockRows = (plan.rows + plan.blocks - 1U) / plan.blocks;
    return plan.block_rows == expectedBlockRows && (plan.blocks - 1U) * plan.block_rows < plan.rows;
}

#if __cplusplus >= 201703L
static_assert(kDeclaredUbBytes == 20512U);
static_assert(kMinimumUbBytes == 53280U);
static_assert(kMinimumUbBytes < 192U * 1024U);
static_assert(kRowPayloadBytes <= kMaxDataCopyBlockBytes);
static_assert(kVectorBytes <= kMaxDataCopyBlockBytes);
static_assert(ValidateShapePlan(ShapePlan{1U, 1U, 1U, 1U, 2U, 2U, 2U, 1U, 1U, 1U, 1U}));
static_assert(ValidateShapePlan(ShapePlan{2U, 3U, 5U, 7U, 6U, 10U, 14U, 30U, 7U, 8U, 4U}));
static_assert(ValidateShapePlan(ShapePlan{1U, 50U, 50U, 50U, 100U, 100U, 100U, 2500U, 50U, 63U, 40U}));
static_assert(!ValidateShapePlan(ShapePlan{0U, 1U, 1U, 1U, 2U, 2U, 2U, 1U, 1U, 1U, 1U}));
static_assert(!ValidateShapePlan(ShapePlan{1U, 1U, 1U, 1U, 2U, 2U, 2U, 1U, 1U, 1U, 2U}));
static_assert(Min(7U, kMaxTileWidth) == 7U);
static_assert(Min(4097U, kMaxTileWidth) == kMaxTileWidth);

#endif
} // namespace fwr
using FullWeightingRestrict3dTilingData = fwr::ShapePlan;
