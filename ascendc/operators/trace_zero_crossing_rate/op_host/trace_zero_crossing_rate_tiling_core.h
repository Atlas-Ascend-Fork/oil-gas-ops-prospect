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
#include "../op_kernel/trace_zero_crossing_rate_tiling.h"
#include "../op_kernel/og_resource_ledger.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace trace_zero_crossing_rate_impl {

inline Tiling MakeTiling(std::uint64_t rows, std::uint64_t cols, uint32_t cores, uint64_t ub_bytes)
{
    if (rows == 0U || cols == 0U) {
        throw std::invalid_argument("trace_zero_crossing_rate_impl requires nonempty rows and columns");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::overflow_error("trace_zero_crossing_rate_impl element count overflow");
    }
    if (cols - 1U > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error(
            "trace_zero_crossing_rate_impl row count exceeds the AICore scalar conversion contract");
    }

    if (cores == 0U) {
        throw std::runtime_error("No vector core available");
    }
    if (ub_bytes < static_cast<std::uint64_t>(kUbBytes) + kReserveBytes) {
        throw std::runtime_error("trace_zero_crossing_rate_impl UB capacity/reserve check failed");
    }

    const auto core_count = static_cast<std::uint64_t>(cores);
    const auto blocks = static_cast<std::uint32_t>(std::min(rows, core_count));
    return {rows, cols, blocks};
}

} // namespace trace_zero_crossing_rate_impl
