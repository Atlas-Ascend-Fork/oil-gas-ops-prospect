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

#ifndef SPECTRAL_WHITENING_SMOOTH_CONTRACT_H
#define SPECTRAL_WHITENING_SMOOTH_CONTRACT_H

#include <cstdint>

#include "spectral_whitening_smooth_tiling.h"

namespace whitening {

using KernelMode = SpectralWhiteningSmoothMode;

constexpr std::int64_t kFloatBytes = 4;
constexpr std::int64_t kComplexBytes = 8;
constexpr std::int64_t kOutputTile = 1024;
constexpr std::int64_t kStreamChunk = 1024;
constexpr std::int64_t kComplexPerGatherRepeat = 32;
constexpr std::int64_t kGatherSourceRepeatBlocks = 8;
constexpr std::uint32_t kGatherMask = 64U;
constexpr std::int64_t kVectorAlign = 8;
constexpr std::int64_t kPrefixPad = 8;
constexpr std::int64_t kUbReserveBytes = 32768;
constexpr std::int64_t kMaxCopyBytes = 65528;
constexpr std::int64_t kMaxWindow = 65535;
constexpr std::int64_t kDirectWindowMax = 9;
static_assert(kPrefixPad >= kDirectWindowMax / 2);
static_assert(kPrefixPad + kDirectWindowMax / 2 <= kComplexPerGatherRepeat);
constexpr float kMinEpsilon = 1.0e-6F;
constexpr float kMaxEpsilon = 1.0e4F;

constexpr std::uint32_t kEventVToMte2 = 0U;
constexpr std::uint32_t kEventMte2ToV = 0U;
constexpr std::uint32_t kEventVToMte3 = 0U;
constexpr std::uint32_t kEventMte3ToV = 0U;

constexpr std::int64_t AlignUp(std::int64_t value, std::int64_t alignment)
{
    return alignment <= 0 ? -1 : (value + alignment - 1) / alignment * alignment;
}

// OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: device mirror of the host constexpr
// AlignUp authority; keep both formulas identical and validate call extents
// through the host ledger before launch.
#ifdef __CCE_AICORE__
__aicore__ inline std::int64_t DeviceAlignUp(std::int64_t value, std::int64_t alignment)
{
    return alignment <= 0 ? -1 : (value + alignment - 1) / alignment * alignment;
}
#endif

constexpr std::int64_t ActiveHaloPairs(std::int64_t freq, std::int64_t window)
{
    return freq < kOutputTile + window - 1 ? freq : kOutputTile + window - 1;
}

// The clipped window L=max(0,f-r), R=min(F-1,f+r) covers the whole row for
// every f only when r >= F-1, i.e. window >= 2*F-1. A window that merely
// satisfies window >= F still clips at both ends, so the uniform family must
// exclude that band and let the exact clipped-window families own it.
constexpr std::int64_t UniformMinWindow(std::int64_t freq) { return freq <= 0 ? -1 : 2 * freq - 1; }

constexpr bool UniformCoversClippedRow(std::int64_t freq, std::int64_t window)
{
    return freq > 0 && window > 0 && window >= UniformMinWindow(freq);
}

static_assert(!UniformCoversClippedRow(17, 31));
static_assert(UniformCoversClippedRow(17, 33));
static_assert(UniformCoversClippedRow(17, 35));
static_assert(UniformCoversClippedRow(1, 1));
static_assert(UniformCoversClippedRow(2, 3));
static_assert(!UniformCoversClippedRow(2, 1));

// Halo and streaming reuse the two padded work planes for pairwise sums.
// The index buffer must cover both shifted windows and doubled output pairs.
// OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: the kernel mirrors this exact formula
// inline because resource-ledger constexpr helpers are host-only.
#if __cplusplus >= 201402L
#define OG_SPECTRAL_CONSTEXPR constexpr
#else
#define OG_SPECTRAL_CONSTEXPR inline
#endif
OG_SPECTRAL_CONSTEXPR std::int64_t IndexFloats(std::int64_t pairCapacity, std::int64_t tileLength)
{
    const std::int64_t gatherWidth = pairCapacity > tileLength ? pairCapacity : tileLength;
    return 2 * AlignUp(gatherWidth, kVectorAlign);
}

OG_SPECTRAL_CONSTEXPR std::int64_t ScratchFloats(std::int64_t pairCapacity, std::int64_t prefixCapacity,
                                                 std::int64_t tileLength)
{
    return 5 * pairCapacity + 2 * prefixCapacity + 8 * tileLength + IndexFloats(pairCapacity, tileLength) + 8;
}

OG_SPECTRAL_CONSTEXPR bool ValidateScratchLayout(std::int64_t pairCapacity, std::int64_t prefixCapacity,
                                                 std::int64_t tileLength, std::int64_t capacityFloats)
{
    if (pairCapacity <= 0 || prefixCapacity < 0 || tileLength <= 0 || capacityFloats <= 0) {
        return false;
    }
    const std::int64_t cursor = 5 * pairCapacity + 2 * prefixCapacity;
    const std::int64_t out = cursor + tileLength;
    const std::int64_t denomPairs = cursor + 3 * tileLength;
    const std::int64_t tmp = cursor + 5 * tileLength;
    const std::int64_t ramp = cursor + 6 * tileLength;
    const std::int64_t index = cursor + 7 * tileLength;
    const std::int64_t sum = index + IndexFloats(pairCapacity, tileLength);
    return cursor % kVectorAlign == 0 && out + 2 * tileLength <= capacityFloats &&
           denomPairs + 2 * tileLength <= capacityFloats && tmp + tileLength <= capacityFloats &&
           ramp + tileLength <= capacityFloats && sum + tileLength <= capacityFloats;
}

OG_SPECTRAL_CONSTEXPR bool UbBudgetFits(std::int64_t pairCapacity, std::int64_t prefixCapacity, std::int64_t tileLength,
                                        std::int64_t ubElements, std::int64_t reserveElements)
{
    return pairCapacity > 0 && tileLength > 0 && ubElements > reserveElements &&
           ScratchFloats(pairCapacity, prefixCapacity, tileLength) <= ubElements - reserveElements;
}

#undef OG_SPECTRAL_CONSTEXPR
#if __cplusplus >= 201402L
static_assert(AlignUp(1081, kVectorAlign) == 1088);
static_assert(AlignUp(1088, kVectorAlign) == 1088);
static_assert(ActiveHaloPairs(7, 31) == 7);
static_assert(ActiveHaloPairs(262145, 63) == 1086);
static_assert(ValidateScratchLayout(1088, 1096, 1024, ScratchFloats(1088, 1096, 1024)));
static_assert(!ValidateScratchLayout(1088, 1096, 1024, ScratchFloats(1088, 1096, 1024) - 1024));
static_assert(UbBudgetFits(1088, 1096, 1024, 49152, 8192));
static_assert(!UbBudgetFits(1088, 1096, 1024, 12287, 8192));

// Streaming family: pairCapacity = tileLen + streamChunk, prefixCapacity =
// pairCapacity + kPrefixPad. At most seven leading floats align the data.
// All unaligned shifts use a Gather from the aligned plane base.
constexpr std::int64_t kStreamPairCapacity = 2048;
constexpr std::int64_t kStreamPrefixCapacity = kStreamPairCapacity + kPrefixPad;
static_assert(kStreamPairCapacity % kComplexPerGatherRepeat == 0);
static_assert(kStreamPrefixCapacity % kVectorAlign == 0);
static_assert(IndexFloats(kStreamPairCapacity, kOutputTile) >= kStreamPrefixCapacity);
static_assert(ValidateScratchLayout(kStreamPairCapacity, kStreamPrefixCapacity, kOutputTile,
                                    ScratchFloats(kStreamPairCapacity, kStreamPrefixCapacity, kOutputTile)));
static_assert(!ValidateScratchLayout(kStreamPairCapacity, kStreamPrefixCapacity, kOutputTile,
                                     ScratchFloats(kStreamPairCapacity, kStreamPrefixCapacity, kOutputTile) -
                                         kOutputTile));
static_assert(UbBudgetFits(kStreamPairCapacity, kStreamPrefixCapacity, kOutputTile, 49152, 8192));

#endif
} // namespace whitening

#endif
