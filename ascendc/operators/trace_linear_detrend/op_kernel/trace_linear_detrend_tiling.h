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

// One AIV block owns whole rows. Each row is scanned twice: pass 1 reduces each
// tile before carrying scalar compensated totals, pass 2 writes the residual.
// Tile and work-plane sizes are compile-time so the UB ledger can prove the
// complete live set.
constexpr std::uint32_t kTileElements = 2048U;
constexpr std::uint32_t kElementBytes = sizeof(float);
constexpr std::uint32_t kAlignmentBytes = 32U;
constexpr std::uint32_t kAlignmentElements = kAlignmentBytes / kElementBytes;
constexpr std::uint32_t kFloatPlanes = 5U; // x, u, product, reduce-dst, residual
constexpr std::uint32_t kReduceWorkPlanes = 1U;
constexpr std::uint32_t kTileBytes = kTileElements * kElementBytes;
constexpr std::uint32_t kWorkBytes = kReduceWorkPlanes * kTileBytes;
constexpr std::uint32_t kUbBytes = kFloatPlanes * kTileBytes + kWorkBytes;
constexpr std::uint32_t kReserveBytes = 32768U;
constexpr float kInputAbsLimit = 1.0e4F;
constexpr float kFiniteScalarLimit = 3.4028234663852886e38F;
constexpr std::uint32_t kFp32AbsMask = 0x7FFFFFFFU;
constexpr std::uint32_t kFp32AbsLimitBits = 0x461C4000U;

struct Tiling {
    std::uint64_t rows;
    std::uint64_t cols;
    std::uint32_t blocks;
    float center;
    float inverse_centered_square_sum;
};

constexpr std::uint32_t RoundUpToAlignment(std::uint32_t valid_count)
{
    return (valid_count + kAlignmentElements - 1U) / kAlignmentElements * kAlignmentElements;
}

constexpr bool ValidateTailCopyShape(std::uint32_t valid_count, std::uint32_t physical_count)
{
    return valid_count > 0U && valid_count <= physical_count && physical_count <= kTileElements &&
           physical_count % kAlignmentElements == 0U && physical_count - valid_count < kAlignmentElements;
}

constexpr std::uint32_t TailPaddingElements(std::uint32_t valid_count, std::uint32_t physical_count)
{
    return physical_count - valid_count;
}

constexpr bool ValidateInputAbsBits(std::uint32_t input_bits)
{
    return (input_bits & kFp32AbsMask) <= kFp32AbsLimitBits;
}

constexpr bool ValidateInputTileStats(float max_abs, float sum_x, float sum_ux)
{
    return max_abs >= 0.0F && max_abs <= kInputAbsLimit && sum_x >= -kFiniteScalarLimit &&
           sum_x <= kFiniteScalarLimit && sum_ux >= -kFiniteScalarLimit && sum_ux <= kFiniteScalarLimit;
}

static_assert(kTileElements % kAlignmentElements == 0U,
              "trace_linear_detrend_impl tile must be a whole number of 32-byte blocks");
static_assert(kTileElements <= 65535U, "vector repeat count must stay addressable");
static_assert(RoundUpToAlignment(1U) == kAlignmentElements, "a one-element tail must round up to one 32-byte block");
static_assert(RoundUpToAlignment(kTileElements - 1U) <= kTileElements,
              "the largest non-full tile must stay inside one tile plane");
static_assert(RoundUpToAlignment(kTileElements) == kTileElements, "a full tile must not round past the tile plane");
static_assert(ValidateTailCopyShape(1U, kAlignmentElements),
              "the one-element tail must occupy one aligned physical block");
static_assert(TailPaddingElements(1U, kAlignmentElements) == 7U,
              "T=131073 must explicitly zero the seven lanes after its last value");
static_assert(ValidateTailCopyShape(kTileElements, kTileElements), "a full tile must have no padding lanes");
static_assert(TailPaddingElements(kTileElements, kTileElements) == 0U, "a full tile must request no right padding");
static_assert(!ValidateTailCopyShape(9U, kAlignmentElements), "valid lanes must never exceed the physical tail block");
static_assert(ValidateInputAbsBits(0x461C4000U), "the inclusive abs(x)<=1e4 boundary must be accepted");
static_assert(!ValidateInputAbsBits(0x461C4200U), "abs(x)>1e4 must be rejected");
static_assert(!ValidateInputAbsBits(0x7F800000U), "positive infinity must be rejected");
static_assert(!ValidateInputAbsBits(0xFF800000U), "negative infinity must be rejected");
static_assert(!ValidateInputAbsBits(0x7FC00000U), "NaN must be rejected");

} // namespace trace_linear_detrend_impl

using TraceLinearDetrendTilingData = trace_linear_detrend_impl::Tiling;
