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
#include "../op_kernel/trace_linear_detrend_tiling.h"
#include "trace_linear_detrend_math.h"
#include "../op_kernel/og_resource_ledger.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace trace_linear_detrend_impl {

inline Tiling MakeTiling(std::uint64_t rows, std::uint64_t cols, uint32_t cores, uint64_t ub_bytes)
{
    if (rows == 0U || cols == 0U) {
        throw std::invalid_argument("trace_linear_detrend_impl requires nonempty rows and columns");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::overflow_error("trace_linear_detrend_impl element count overflow");
    }

    if (ub_bytes < static_cast<std::uint64_t>(kUbBytes) + kReserveBytes) {
        throw std::runtime_error("trace_linear_detrend_impl UB capacity/reserve check failed");
    }

    const auto blocks = SelectRowBlockCount(rows, cores);
    if (blocks == 0U) {
        throw std::runtime_error("trace_linear_detrend_impl row/block partition is empty");
    }

    float center = 0.0F;
    float inverse_centered_square_sum = 0.0F;
    if (!ComputeCenteredTerms(cols, center, inverse_centered_square_sum)) {
        throw std::invalid_argument("trace_linear_detrend_impl supports 1 <= T <= 2^24 for exact FP32 indices");
    }
    return {rows, cols, blocks, center, inverse_centered_square_sum};
}

} // namespace trace_linear_detrend_impl
