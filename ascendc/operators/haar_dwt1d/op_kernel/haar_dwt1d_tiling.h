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
namespace haar {
constexpr std::uint32_t kElementBytes = sizeof(float);
constexpr std::uint32_t kAlignmentBytes = 32U;
constexpr std::uint32_t kElementsPerAlignment = kAlignmentBytes / kElementBytes;
// CANN 9.1/dav-2201 SINGLE_CACHE_LINE DCCI evidence on the assigned device
// shows a 64-byte ownership granularity. A 32-byte scalar/vector boundary is
// insufficient: the cache operation can rewrite the preceding 32-byte half.
constexpr std::uint32_t kGmCacheLineBytes = 64U;
constexpr std::uint32_t kElementsPerGmCacheLine = kGmCacheLineBytes / kElementBytes;
// 32 pairs = 64 source floats = one 256-byte GatherMask repeat.
constexpr std::uint32_t kPairsPerRepeat = 32U;
constexpr std::uint32_t kSourceFloatsPerRepeat = 2U * kPairsPerRepeat;
// GatherMask src0RepeatStride is counted in 32-byte blocks: 64 floats = 8 blocks.
constexpr std::uint32_t kSrcRepeatBlocks = 8U;
constexpr std::uint32_t kGatherMask = 64U; // FP32 elements per GatherMask repeat

// UB plane tile. pairTile must stay a multiple of kPairsPerRepeat.
constexpr std::uint32_t kPairTile = 2048U;
constexpr std::uint32_t kPlaneBytes = kPairTile * kElementBytes; // one float plane
// Planes (float offset in units of kPairTile): x[0..2), even[2..3), odd[3..4),
// a[4..5), d[5..6). x needs two planes for the 2*T source window.
constexpr std::uint32_t kXOffsetBytes = 0U;
constexpr std::uint32_t kEvenOffsetBytes = 2U * kPlaneBytes;
constexpr std::uint32_t kOddOffsetBytes = 3U * kPlaneBytes;
constexpr std::uint32_t kAOffsetBytes = 4U * kPlaneBytes;
constexpr std::uint32_t kDOffsetBytes = 5U * kPlaneBytes;
constexpr std::uint32_t kLiveUbBytes = 6U * kPlaneBytes;
constexpr std::uint32_t kCompilerReserveBytes = 32768U;
constexpr std::uint32_t kUbEnvelopeBytes = kLiveUbBytes + kCompilerReserveBytes;
} // namespace haar
struct HaarDwt1dTiling {
    std::uint64_t batch = 0;       // B
    std::uint64_t rowLen = 0;      // T
    std::uint64_t outLen = 0;      // ceil(T/2)
    std::uint64_t fullPairs = 0;   // floor(T/2)
    std::uint64_t totalOut = 0;    // B * outLen
    std::uint64_t blockFactor = 0; // output pairs per AI vector core
    std::uint32_t blocks = 0;      // launched AI vector cores (0 = resource failure)
};

using HaarDwt1dTilingData = HaarDwt1dTiling;
