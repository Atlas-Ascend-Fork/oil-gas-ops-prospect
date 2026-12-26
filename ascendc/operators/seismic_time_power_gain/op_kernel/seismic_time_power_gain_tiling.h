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

namespace seismic_gain {
constexpr std::uint32_t kTileElements = 256;
constexpr std::uint32_t kElementBytes = sizeof(float);
constexpr std::uint32_t kTileBytes = kTileElements * kElementBytes;
constexpr std::uint32_t kBufferCount = 3;
constexpr std::uint32_t kUbLiveBytes = kBufferCount * kTileBytes;
constexpr std::uint32_t kUbReserveBytes = 32 * 1024;
constexpr std::uint32_t kTransferAlignment = 32;
constexpr std::uint32_t kEventSlotCount = 8;
constexpr double kLogGainLimit = 40.0;
constexpr std::uint64_t kExactFloatIndexLimit = std::uint64_t{1} << 24;
constexpr std::uint32_t kGeneralPower = 0;
constexpr std::uint32_t kLinearPower = 1;
constexpr std::uint32_t kSquarePower = 2;
constexpr std::uint32_t kFp32SignBit = std::uint32_t{1} << 31;

struct Tiling {
    std::uint64_t batch;
    std::uint64_t time;
    std::uint64_t tiles_per_row;
    std::uint64_t total_tiles;
    std::uint64_t t0_bits;
    std::uint64_t dt_bits;
    float power;
    std::uint32_t identity;
    std::uint32_t blocks;
    std::uint32_t integer_power_mode;
    float time_start;
    float time_step;
    std::uint32_t negative_view;
};

} // namespace seismic_gain
using SeismicTimePowerGainTilingData = seismic_gain::Tiling;
