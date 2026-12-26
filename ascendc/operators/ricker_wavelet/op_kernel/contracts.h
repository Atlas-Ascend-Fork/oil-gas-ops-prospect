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

#include "ricker_wavelet_tiling.h"
#include "og_resource_ledger.h"

namespace ricker {
namespace ledger = og::ascend_c::resource_ledger;
constexpr ledger::Region kUbOwners[] = {
    {0, 0, kTileBytes, kTransferAlignment, 0, 6, kLiveUbBytes},
    {0, kTileBytes, kTileBytes, kTransferAlignment, 0, 6, kLiveUbBytes},
    {0, 2 * kTileBytes, kTileBytes, kTransferAlignment, 0, 6, kLiveUbBytes},
    {0, 3 * kTileBytes, kTileBytes, kTransferAlignment, 0, 6, kLiveUbBytes},
};
static_assert(ledger::Validate(kUbOwners), "UB owners must be disjoint and bounded");
static_assert(kTileElements % (kTransferAlignment / kElementBytes) == 0);
static_assert(ledger::ValidateAccess(kUbOwners[0], {0, 0, kTileBytes, kTileBytes, kLiveUbBytes, kTransferAlignment}));
static_assert(ledger::ValidateAccess(kUbOwners[3],
                                     {0, 3 * kTileBytes, kTileBytes, kTileBytes, kLiveUbBytes, kTransferAlignment}));
static_assert(!ledger::ValidateAccess(kUbOwners[0], {0, 0, kTileBytes + kElementBytes, kTileBytes + kElementBytes,
                                                     kLiveUbBytes, kTransferAlignment}));
constexpr ledger::HardEventOwnerLifetime kInputMte2Vector[] = {{kEventId, 0, 6}};
constexpr ledger::HardEventOwnerLifetime kInputVectorMte2[] = {{kEventId, 0, 6}};
constexpr ledger::HardEventOwnerLifetime kInputMte2Scalar[] = {{kEventId, 0, 6}};
constexpr ledger::HardEventOwnerLifetime kInputScalarMte2[] = {{kEventId, 0, 6}};
constexpr ledger::HardEventOwnerLifetime kPhaseScalarVector[] = {{kEventId, 0, 6}};
constexpr ledger::HardEventOwnerLifetime kPhaseVectorScalar[] = {{kEventId, 0, 6}};
constexpr ledger::HardEventOwnerLifetime kOutputVectorMte3[] = {{kEventId, 0, 6}};
constexpr ledger::HardEventOwnerLifetime kOutputMte3Vector[] = {{kEventId, 0, 6}};
static_assert(ledger::ValidateHardEventDomainOwners(kInputMte2Vector, 0, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kInputVectorMte2, 0, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kInputMte2Scalar, 0, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kInputScalarMte2, 0, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kPhaseScalarVector, 0, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kPhaseVectorScalar, 0, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kOutputVectorMte3, 0, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kOutputMte3Vector, 0, kEventSlots));
constexpr ledger::HardEventOwnerLifetime kInvalidOwners[] = {{0, 0, 3}, {0, 1, 4}};
static_assert(!ledger::ValidateHardEventDomainOwners(kInvalidOwners, 0, kEventSlots));
static_assert(kLiveUbBytes == 32768);
static_assert(kAlignedTopBit + 2 < 64);
} // namespace ricker
