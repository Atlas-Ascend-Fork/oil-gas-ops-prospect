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

#ifndef PHASE_UNWRAP_1D_CONSTANTS_H_
#define PHASE_UNWRAP_1D_CONSTANTS_H_

#include <cstdint>

namespace phase_constants {

constexpr std::uint32_t kTileElements = 512U;
constexpr std::uint32_t kFloatBufferCount = 23U;
constexpr std::uint32_t kElementBytes = 4U;
constexpr std::uint32_t kVectorAlignment = 32U;
constexpr std::uint32_t kMaskBytes = 2U * kTileElements;
constexpr std::uint32_t kReservedUbBytes = 60U * 1024U;
constexpr std::uint32_t kMaximumUbBytes = 192U * 1024U;
constexpr std::uint32_t kContractMaxLength = 1048576U;
constexpr std::uint32_t kMinimumSplitElements = 8U * kTileElements;
constexpr std::uint32_t kSegmentSyncWordsPerOwner = 8U;
constexpr std::uint32_t kSegmentSyncBytesPerBlock = kSegmentSyncWordsPerOwner * sizeof(std::int32_t);
constexpr std::uint32_t kMaximumAivOwners = 48U;

} // namespace phase_constants

#endif // PHASE_UNWRAP_1D_CONSTANTS_H_
