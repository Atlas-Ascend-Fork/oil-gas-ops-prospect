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
constexpr std::uint64_t kFractionMask = (std::uint64_t{1} << 52) - 1;
constexpr std::uint64_t kHiddenBit = std::uint64_t{1} << 52;
constexpr std::uint64_t kOneBits = std::uint64_t{1023} << 52;
constexpr std::uint64_t kSqrtTwoSignificand = 6369051672525773ULL;
constexpr float kLogTwo = 0.6931471805599453094F;
constexpr unsigned kFloatIntegerBits = 24;
constexpr std::uint64_t kFloatIntegerLimit = std::uint64_t{1} << kFloatIntegerBits;
constexpr unsigned kRatioIntegerBits = 54;
static_assert(kRatioIntegerBits - kFloatIntegerBits < 31);
static_assert(3 * kHiddenBit < (std::uint64_t{1} << kRatioIntegerBits));

struct BinaryParts {
    std::uint64_t significand;
    int exponent;
};

__aicore__ inline std::uint64_t ShiftJam(std::uint64_t value, unsigned shift)
{
    if (shift == 0)
        return value;
    if (shift >= 64)
        return value != 0;
    return (value >> shift) | ((value << (64 - shift)) != 0);
}

__aicore__ inline BinaryParts Decode(std::uint64_t bits)
{
    const unsigned encoded_exponent = static_cast<unsigned>((bits >> 52) & 2047);
    std::uint64_t significand = bits & kFractionMask;
    int exponent = -1022;
    if (encoded_exponent != 0) {
        significand |= kHiddenBit;
        exponent = static_cast<int>(encoded_exponent) - 1023;
    } else if (significand != 0) {
        while (significand < kHiddenBit) {
            significand <<= 1;
            --exponent;
        }
    }
    return {significand, exponent};
}

__aicore__ inline std::uint64_t RoundPack(std::uint64_t extended, int exponent)
{
    if (exponent < -1022) {
        extended = ShiftJam(extended, static_cast<unsigned>(-1022 - exponent));
        exponent = -1022;
    }
    const auto rounding = extended & 7;
    auto significand = extended >> 3;
    significand += rounding > 4 || (rounding == 4 && (significand & 1));
    if (significand >= (kHiddenBit << 1)) {
        significand >>= 1;
        ++exponent;
    }
    if (significand == 0)
        return 0;
    if (significand < kHiddenBit)
        return significand;
    return (static_cast<std::uint64_t>(exponent + 1023) << 52) | (significand & kFractionMask);
}

__aicore__ inline std::uint64_t IntegerBits(std::uint64_t value)
{
    if (value == 0)
        return 0;
    unsigned leading = 0;
    auto remaining = value;
    while (remaining >>= 1)
        ++leading;
    const auto extended = leading > 55 ? ShiftJam(value, leading - 55) : value << (55 - leading);
    return RoundPack(extended, static_cast<int>(leading));
}

__aicore__ inline std::uint64_t MultiplyBits(std::uint64_t left, std::uint64_t right)
{
    const auto first = Decode(left);
    const auto second = Decode(right);
    if (first.significand == 0 || second.significand == 0)
        return 0;
    constexpr std::uint64_t word_mask = 0xffffffffULL;
    const auto first_low = first.significand & word_mask;
    const auto first_high = first.significand >> 32;
    const auto second_low = second.significand & word_mask;
    const auto second_high = second.significand >> 32;
    const auto low_product = first_low * second_low;
    const auto middle = first_high * second_low + (low_product >> 32);
    const auto cross = first_low * second_high + (middle & word_mask);
    const auto high = first_high * second_high + (middle >> 32) + (cross >> 32);
    const auto low = (cross << 32) | (low_product & word_mask);
    const bool carry = (high & (std::uint64_t{1} << 41)) != 0;
    const unsigned shift = carry ? 50 : 49;
    const auto extended = (high << (64 - shift)) | (low >> shift) | ((low << (64 - shift)) != 0);
    return RoundPack(extended, first.exponent + second.exponent + carry);
}

__aicore__ inline std::uint64_t AddBits(std::uint64_t left, std::uint64_t right)
{
    if (left == 0)
        return right;
    if (right == 0)
        return left;
    auto first = Decode(left);
    auto second = Decode(right);
    if (first.exponent < second.exponent) {
        const auto temporary = first;
        first = second;
        second = temporary;
    }
    auto extended = (first.significand << 3) + ShiftJam(second.significand << 3, first.exponent - second.exponent);
    if (extended >= (std::uint64_t{1} << 56)) {
        extended = ShiftJam(extended, 1);
        ++first.exponent;
    }
    return RoundPack(extended, first.exponent);
}

__aicore__ inline float RatioIntegerToFloat(std::int64_t value)
{
    const bool negative = value < 0;
    const auto magnitude = static_cast<std::uint64_t>(negative ? -value : value);
    auto reduced = magnitude;
    unsigned shift = 0;
    while (reduced >= kFloatIntegerLimit) {
        reduced >>= 1;
        ++shift;
    }
    if (shift != 0) {
        const auto discarded = magnitude & ((std::uint64_t{1} << shift) - 1);
        const auto halfway = std::uint64_t{1} << (shift - 1);
        reduced += discarded > halfway || (discarded == halfway && (reduced & 1));
    }
    const auto significand = static_cast<std::int32_t>(reduced);
    const auto scale = std::int32_t{1} << shift;
    const float converted = static_cast<float>(significand) * static_cast<float>(scale);
    return negative ? -converted : converted;
}

__aicore__ inline float LogBits(std::uint64_t bits)
{
    if (bits == kOneBits)
        return 0.0F;
    const auto parts = Decode(bits);
    const bool upper = parts.significand > kSqrtTwoSignificand;
    const auto center = upper ? kHiddenBit << 1 : kHiddenBit;
    const auto difference = static_cast<std::int64_t>(parts.significand) - static_cast<std::int64_t>(center);
    const auto denominator = static_cast<std::int64_t>(parts.significand + center);
    const float ratio = RatioIntegerToFloat(difference) / RatioIntegerToFloat(denominator);
    const float square = ratio * ratio;
    float series = 1.0F / 13.0F;
    series = 1.0F / 11.0F + square * series;
    series = 1.0F / 9.0F + square * series;
    series = 1.0F / 7.0F + square * series;
    series = 1.0F / 5.0F + square * series;
    series = 1.0F / 3.0F + square * series;
    series = 1.0F + square * series;
    return static_cast<float>(parts.exponent + upper) * kLogTwo + (2.0F * ratio) * series;
}
} // namespace seismic_gain
