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
#include <cstring>
#include "../op_kernel/ricker_wavelet_tiling.h"
#include "../op_kernel/og_resource_ledger.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ricker {
inline LaunchPlan MakePlan(std::uint64_t elements, double frequency, double center, double amplitude,
                           std::uint32_t cores, std::uint64_t ub_bytes)
{
    if (elements == 0 || elements > std::numeric_limits<std::int64_t>::max() / kElementBytes) {
        throw std::invalid_argument("ricker_wavelet requires a nonempty addressable vector");
    }
    if (!std::isfinite(frequency) || frequency <= 0.0 || !std::isfinite(center) || !std::isfinite(amplitude) ||
        std::abs(amplitude) > kMaxAmplitude) {
        throw std::invalid_argument("ricker_wavelet scalar attributes violate the frozen contract");
    }
    if (cores == 0 || ub_bytes < kLiveUbBytes + kCompilerReserveBytes) {
        throw std::runtime_error("ricker_wavelet cannot establish the selected target resource envelope");
    }
    namespace ledger = og::ascend_c::resource_ledger;
    if (ledger::MultiplyWouldOverflow(elements, kElementBytes)) {
        throw std::overflow_error("ricker_wavelet tensor byte extent overflow");
    }
    Tiling tiling{};
    tiling.elements = elements;
    tiling.tiles = (elements - 1) / kTileElements + 1;
    tiling.amplitude = static_cast<float>(amplitude);
    tiling.vector_phase = frequency >= kFastFrequencyMin && frequency <= kFastFrequencyMax &&
                          std::abs(center) <= kFastCenterMax;
    if (tiling.vector_phase) {
        tiling.center_high = static_cast<float>(center);
        tiling.center_low = static_cast<float>(center - static_cast<double>(tiling.center_high));
        tiling.frequency_scale = static_cast<float>(kPi * frequency);
    }
    int frequency_exponent = 0;
    tiling.frequency_mantissa = static_cast<float>(kPi * std::frexp(frequency, &frequency_exponent));
    tiling.frequency_exponent = frequency_exponent;
    int center_exponent = 0;
    const double center_mantissa = std::frexp(std::abs(center), &center_exponent);
    tiling.center_significand = static_cast<std::uint64_t>(std::ldexp(center_mantissa, kAlignedTopBit + 1));
    tiling.center_exponent = center_exponent - static_cast<int>(kAlignedTopBit + 1);
    tiling.center_negative = std::signbit(center);
    return {tiling, static_cast<std::uint32_t>(std::min<std::uint64_t>(cores, tiling.tiles))};
}
} // namespace ricker
