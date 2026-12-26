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
#include "../op_kernel/seismic_time_power_gain_tiling.h"
#include "../op_kernel/og_resource_ledger.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace seismic_gain {
inline Tiling MakeTiling(std::int64_t batch, std::int64_t time, double t0, double dt, double power, uint32_t core_count,
                         uint64_t ub_bytes)
{
    if (batch <= 0 || time <= 0) {
        throw std::invalid_argument("B and T must be positive");
    }
    if (!std::isfinite(t0) || !std::isfinite(dt) || !std::isfinite(power) || t0 <= 0.0 || dt < 0.0) {
        throw std::invalid_argument("finite t0 > 0, dt >= 0 and finite p required");
    }
    const double extent = static_cast<double>(time - 1) * dt;
    const double endpoint = t0 + extent;
    if (!std::isfinite(endpoint) || endpoint <= 0.0) {
        throw std::invalid_argument("time endpoints must be finite and positive");
    }
    const double first_log_gain = power * std::log(t0);
    const double last_log_gain = power * std::log(endpoint);
    if (!std::isfinite(first_log_gain) || !std::isfinite(last_log_gain) || std::abs(first_log_gain) > kLogGainLimit ||
        std::abs(last_log_gain) > kLogGainLimit) {
        throw std::invalid_argument("endpoint log gains must lie in [-40, 40]");
    }
    namespace ledger = og::ascend_c::resource_ledger;
    const auto elements = ledger::CheckedMultiply(batch, time);
    const auto bytes = ledger::CheckedMultiply(elements, kElementBytes);
    if (bytes == ledger::kMaxSize || elements > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("tensor byte extent overflows");
    }
    if (core_count <= 0 || ub_bytes < kUbLiveBytes + kUbReserveBytes) {
        throw std::runtime_error("insufficient AIV or UB resources");
    }
    Tiling tiling{};
    tiling.batch = batch;
    tiling.time = time;
    tiling.tiles_per_row = (tiling.time - 1) / kTileElements + 1;
    tiling.total_tiles = ledger::CheckedMultiply(tiling.batch, tiling.tiles_per_row);
    if (tiling.total_tiles == ledger::kMaxSize) {
        throw std::invalid_argument("tile count overflows");
    }
    std::memcpy(&tiling.t0_bits, &t0, sizeof(t0));
    std::memcpy(&tiling.dt_bits, &dt, sizeof(dt));
    tiling.identity = power == 0.0 || (t0 == 1.0 && endpoint == 1.0);
    const bool integer_power = (power == 1.0 || power == 2.0) && tiling.time <= kExactFloatIndexLimit &&
                               (dt == 0.0 ||
                                (dt >= std::numeric_limits<float>::min() && dt <= std::numeric_limits<float>::max()));
    tiling.integer_power_mode = integer_power ? (power == 1.0 ? kLinearPower : kSquarePower) : kGeneralPower;
    if (integer_power) {
        tiling.time_start = static_cast<float>(t0);
        tiling.time_step = static_cast<float>(dt);
    }
    tiling.power = tiling.identity ? 0.0F : static_cast<float>(power);
    if (!std::isfinite(tiling.power)) {
        throw std::runtime_error("numeric bridge admission failed");
    }
    tiling.blocks = static_cast<std::uint32_t>(std::min<std::uint64_t>(tiling.total_tiles, core_count));
    return tiling;
}
} // namespace seismic_gain
