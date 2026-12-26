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
#include <limits>

namespace trace_zero_crossing_rate_impl {

constexpr std::uint32_t kTileElements = 2048U;
constexpr std::uint32_t kCompareAlignment = 64U;
constexpr std::uint32_t kElementBytes = sizeof(float);
constexpr std::uint32_t kAlignmentBytes = 32U;
constexpr std::uint32_t kAlignmentElements = kAlignmentBytes / kElementBytes;
constexpr std::uint64_t kExactAccumulationLimit = 16777216ULL;
constexpr std::uint32_t kFloatPlanes = 6U;
constexpr std::uint32_t kTileBytes = kTileElements * kElementBytes;
constexpr std::uint32_t kMaskPlaneBytes = kTileElements;
constexpr std::uint32_t kMaskOffset = kFloatPlanes * kTileBytes;
constexpr std::uint32_t kUbBytes = kMaskOffset + 2U * kMaskPlaneBytes;
constexpr std::uint32_t kReserveBytes = 32768U;

struct Tiling {
    std::uint64_t rows;
    std::uint64_t cols;
    std::uint32_t blocks;
};

constexpr std::uint32_t RoundUpCompareCount(std::uint32_t valid_count)
{
    return (valid_count + kCompareAlignment - 1U) / kCompareAlignment * kCompareAlignment;
}

constexpr std::uint32_t TailCopyPadElements(std::uint32_t valid_count)
{
    return (kAlignmentElements - valid_count % kAlignmentElements) % kAlignmentElements;
}

static_assert(kTileElements % kCompareAlignment == 0U,
              "trace_zero_crossing_rate_impl tile must be a whole number of comparison repeats");
static_assert(kTileElements % kAlignmentElements == 0U,
              "trace_zero_crossing_rate_impl tile must be a whole number of 32-byte blocks");
static_assert(kMaskOffset % kAlignmentBytes == 0U,
              "trace_zero_crossing_rate_impl mask planes must stay 32-byte aligned");
static_assert(RoundUpCompareCount(1U) == kCompareAlignment,
              "a one-pair tail must occupy exactly one comparison repeat");
static_assert(RoundUpCompareCount(kTileElements) == kTileElements, "a full tile must not round past its mask plane");
static_assert(kExactAccumulationLimit % kTileElements == 0U,
              "the exact FP32 count boundary must align with the kernel tile");
static_assert(kExactAccumulationLimit <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()),
              "the exact FP32 chunk must remain representable by the AICore scalar cast");
static_assert(TailCopyPadElements(1U) == 7U, "a one-element tail must zero the seven 32-byte alignment participants");
static_assert(TailCopyPadElements(2U) == 6U, "a two-element tail must zero the six 32-byte alignment participants");
static_assert(TailCopyPadElements(30U) == 2U, "a thirty-element tail must zero the two alignment participants");
static_assert(TailCopyPadElements(62U) == 2U, "a sixty-two-element tail must zero the two alignment participants");
static_assert(TailCopyPadElements(254U) == 2U, "a 254-element tail must zero the two alignment participants");
static_assert(TailCopyPadElements(kTileElements) == 0U, "a full aligned tile must not request padding");

} // namespace trace_zero_crossing_rate_impl

using TraceZeroCrossingRateTilingData = trace_zero_crossing_rate_impl::Tiling;
