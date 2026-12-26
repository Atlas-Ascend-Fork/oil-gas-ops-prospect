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

namespace trace_linear_detrend_impl {

// The centered index is generated in FP32, so every valid T must keep
// t - (T-1)/2 exactly representable.
constexpr std::uint64_t kMaxExactFloatIndex = 16777216ULL;

inline std::uint32_t SelectRowBlockCount(std::uint64_t rows, std::uint32_t core_count)
{
    if (rows == 0U || core_count == 0U) {
        return 0U;
    }
    return rows < static_cast<std::uint64_t>(core_count) ? static_cast<std::uint32_t>(rows) : core_count;
}

// Host-only single source for the two scalar coefficients consumed by the
// kernel. cols <= 2 is the exact-zero branch and intentionally returns
// inverse_centered_square_sum = 0 (the kernel never uses it there).
inline bool ComputeCenteredTerms(std::uint64_t cols, float& center, float& inverse_centered_square_sum)
{
    if (cols == 0U || cols > kMaxExactFloatIndex) {
        return false;
    }
    const double column_count = static_cast<double>(cols);
    center = static_cast<float>((column_count - 1.0) * 0.5);
    if (cols <= 2U) {
        inverse_centered_square_sum = 0.0F;
        return true;
    }
    const double sum_centered_squares = column_count * (column_count * column_count - 1.0) / 12.0;
    if (!(sum_centered_squares > 0.0)) {
        return false;
    }
    inverse_centered_square_sum = static_cast<float>(1.0 / sum_centered_squares);
    return true;
}

} // namespace trace_linear_detrend_impl
