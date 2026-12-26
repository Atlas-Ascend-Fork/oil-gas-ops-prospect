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

namespace ricker {
constexpr std::uint32_t kTileElements = 2048;
constexpr std::uint32_t kElementBytes = sizeof(float);
constexpr std::uint32_t kTileBytes = kTileElements * kElementBytes;
constexpr std::uint32_t kOwnerCount = 4;
constexpr std::uint32_t kLiveUbBytes = kOwnerCount * kTileBytes;
constexpr std::uint32_t kCompilerReserveBytes = 32768;
constexpr std::uint32_t kTransferAlignment = 32;
constexpr std::uint32_t kEventSlots = 8;
constexpr std::uint32_t kEventId = 0;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kMaxAmplitude = 1000000.0;
constexpr double kFastFrequencyMin = 1.0 / (uint64_t{1} << 60);
constexpr double kFastFrequencyMax = double(uint64_t{1} << 60);
constexpr double kFastCenterMax = double(uint64_t{1} << 60);
constexpr std::uint32_t kMantissaBits = 23;
constexpr std::uint32_t kExponentBias = 127;
constexpr std::uint32_t kFloatFractionMask = 0x007fffffU;
constexpr std::uint32_t kFloatExponentMask = 0xffU;
constexpr std::uint32_t kFloatSignShift = 31;
constexpr std::uint32_t kAlignedTopBit = 60;
constexpr std::uint64_t kAlignedOne = std::uint64_t{1} << kAlignedTopBit;
constexpr std::uint32_t kRoundShift = kAlignedTopBit - kMantissaBits;
constexpr std::uint64_t kRoundMask = (std::uint64_t{1} << kRoundShift) - 1;
constexpr std::uint64_t kRoundHalf = std::uint64_t{1} << (kRoundShift - 1);
constexpr std::uint32_t kFloatHiddenBit = 1U << kMantissaBits;

struct Tiling {
    std::uint64_t elements;
    std::uint64_t tiles;
    std::uint64_t center_significand;
    std::int32_t center_exponent;
    std::int32_t frequency_exponent;
    std::uint32_t center_negative;
    std::uint32_t vector_phase;
    float center_high;
    float center_low;
    float frequency_scale;
    float frequency_mantissa;
    float amplitude;
};

struct LaunchPlan {
    Tiling tiling;
    std::uint32_t blocks;
};

} // namespace ricker
using RickerWaveletTilingData = ricker::Tiling;
