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

namespace muscl_minmod_owned {
// 4096 fp32 elements per UB tile. Nine full planes hold the aligned input,
// neighbours, candidates, and two compensated-arithmetic scratches. One
// 4080-element packed scratch completes the exact sequence without consuming a
// tenth full plane. The reserve remains compiler/event headroom.
constexpr std::uint32_t kTileElements = 4096U;
constexpr std::uint32_t kElementBytes = sizeof(float);
constexpr std::uint32_t kTileBytes = kTileElements * kElementBytes;
constexpr std::uint32_t kAlignment = 32U;
constexpr std::uint32_t kStoreAlignElements = kAlignment / kElementBytes;
// Each block owns an aligned flat run. The input plane carries the eight-element
// left halo and one right-halo element while remaining inside the tile-sized UB
// allocation.
constexpr std::uint32_t kInputLeftHalo = kStoreAlignElements;
constexpr std::uint32_t kInputRightHalo = 1U;
constexpr std::uint32_t kRunElements = kTileElements - kInputLeftHalo - kStoreAlignElements;
constexpr std::uint32_t kMaxBoundaryElements = 2U * ((kRunElements + 2U) / 3U) + 2U * kStoreAlignElements;
constexpr std::uint32_t kScratchElements = kRunElements;
constexpr std::uint32_t kScratchBytes = kScratchElements * kElementBytes;
constexpr std::uint32_t kUbPlanes = 9U;
constexpr std::uint32_t kUbLiveBytes = kTileBytes * kUbPlanes;
constexpr std::uint32_t kUbReserveBytes = kTileBytes * 3U / 2U;
static_assert(kAlignment % kElementBytes == 0U);
static_assert(kTileElements % kStoreAlignElements == 0U);
static_assert(kRunElements % kStoreAlignElements == 0U);
static_assert(kRunElements + kInputLeftHalo + kInputRightHalo <= kTileElements);
static_assert(kMaxBoundaryElements <= kTileElements);
// Taskbook caller precondition: finite |q| <= 1e6. Content is never read on the
// host, so this documents the domain without validating values.
constexpr float kDomainLimit = 1000000.0F;

struct Tiling {
    std::uint64_t rows;
    std::uint64_t cols;
    std::uint32_t blocks;
    std::uint32_t flat_runs;
};

// Derives the launch geometry from legal runtime metadata (rows, cols) and the
// selected platform core/UB facts. No public case identity is used.

} // namespace muscl_minmod_owned

using MusclMinmodReconstructTilingData = muscl_minmod_owned::Tiling;
