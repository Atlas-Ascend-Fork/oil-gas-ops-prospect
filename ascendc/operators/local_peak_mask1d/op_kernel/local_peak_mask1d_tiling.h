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

namespace local_peak {

// One UB arena. Per-tile element capacity is intentionally small so the three
// neighbour planes plus predicate/select planes fit under the 910-class UB size
// with a large compiler reserve.
constexpr std::uint32_t kTileElements = 2048U;
constexpr std::uint32_t kElementBytes = sizeof(float);
constexpr std::uint32_t kAlignmentBytes = 32U;
constexpr std::uint32_t kAlignmentElements = kAlignmentBytes / kElementBytes;
// Compare produces a bit-packed predicate. The 256-byte repeat unit is 64 fp32
// elements on this target; every compare/and count must be a multiple of it.
constexpr std::uint32_t kCompareRepeatBytes = 256U;
constexpr std::uint32_t kCompareElements = kCompareRepeatBytes / kElementBytes;

constexpr std::uint32_t kTileBytes = kTileElements * kElementBytes; // left/center/right float plane
constexpr std::uint32_t kMaskBytes = kTileElements / 8U;            // packed predicate plane
constexpr std::uint32_t kHalfTileBytes = kTileElements * 2U;        // ones/selected fp16 plane

constexpr std::uint32_t kLeftOffset = 0U;
constexpr std::uint32_t kCenterOffset = kLeftOffset + kTileBytes;
constexpr std::uint32_t kRightOffset = kCenterOffset + kTileBytes;
constexpr std::uint32_t kMaskLOffset = kRightOffset + kTileBytes;
constexpr std::uint32_t kMaskROffset = kMaskLOffset + kMaskBytes;
constexpr std::uint32_t kOnesOffset = kMaskROffset + kMaskBytes;
constexpr std::uint32_t kSelectedOffset = kOnesOffset + kHalfTileBytes;
constexpr std::uint32_t kOutputOffset = kSelectedOffset + kHalfTileBytes;
constexpr std::uint32_t kUbBytes = kOutputOffset + kTileElements;
constexpr std::uint32_t kReserveBytes = 32768U;

constexpr std::uint32_t kEventMte2ToVec = 0U;
constexpr std::uint32_t kEventVecToMte3 = 1U;
constexpr std::uint32_t kEventVecToMte2 = 2U;
constexpr std::uint32_t kEventMte3ToVec = 3U;
constexpr std::uint32_t kEventSlots = 8U;

struct Tiling {
    std::uint64_t rows;
    std::uint64_t cols;
    std::uint32_t blocks;
};

// Host-side tiling: shape-only, no case identity. Fails on malformed shapes or
// insufficient UB/AIV capacity.

constexpr std::uint32_t CompareExtent(std::uint32_t valid_count)
{
    return (valid_count + kCompareElements - 1U) / kCompareElements * kCompareElements;
}

} // namespace local_peak

using LocalPeakMask1dTilingData = local_peak::Tiling;
