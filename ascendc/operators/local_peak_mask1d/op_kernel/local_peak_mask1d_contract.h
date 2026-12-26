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

#include "og_resource_ledger.h"
#include "local_peak_mask1d_tiling.h"

namespace local_peak {
namespace ledger = og::ascend_c::resource_ledger;

// One UB arena, disjoint planes. first/last are the tile-loop lifetime phases.
constexpr ledger::Region kPlanes[] = {
    {0U, kLeftOffset, kTileBytes, kAlignmentBytes, 0U, 5U, kUbBytes},
    {0U, kCenterOffset, kTileBytes, kAlignmentBytes, 0U, 5U, kUbBytes},
    {0U, kRightOffset, kTileBytes, kAlignmentBytes, 0U, 5U, kUbBytes},
    {0U, kMaskLOffset, kMaskBytes, kAlignmentBytes, 0U, 5U, kUbBytes},
    {0U, kMaskROffset, kMaskBytes, kAlignmentBytes, 0U, 5U, kUbBytes},
    {0U, kOnesOffset, kHalfTileBytes, kAlignmentBytes, 0U, 5U, kUbBytes},
    {0U, kSelectedOffset, kHalfTileBytes, kAlignmentBytes, 0U, 5U, kUbBytes},
    {0U, kOutputOffset, kTileElements, kAlignmentBytes, 0U, 5U, kUbBytes},
};
static_assert(ledger::Validate(kPlanes), "local_peak UB planes must be disjoint");
static_assert(ledger::ValidateAccess(kPlanes[7],
                                     {0U, kOutputOffset, kTileElements, kTileElements, kUbBytes, kAlignmentBytes}),
              "complete output tile must fit its plane");
static_assert(!ledger::ValidateAccess(kPlanes[7], {0U, kOutputOffset, kTileElements + 1U, kTileElements + 1U, kUbBytes,
                                                   kAlignmentBytes}),
              "one-past-tile output access must fail closed");

constexpr ledger::HardEventOwnerLifetime kMte2ToVec[]{{kEventMte2ToVec, 0U, 5U}};
constexpr ledger::HardEventOwnerLifetime kVecToMte3[]{{kEventVecToMte3, 0U, 5U}};
constexpr ledger::HardEventOwnerLifetime kVecToMte2[]{{kEventVecToMte2, 0U, 5U}};
constexpr ledger::HardEventOwnerLifetime kMte3ToVec[]{{kEventMte3ToVec, 0U, 5U}};
static_assert(ledger::ValidateHardEventDomainOwners(kMte2ToVec, 0U, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kVecToMte3, 0U, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kVecToMte2, 0U, kEventSlots));
static_assert(ledger::ValidateHardEventDomainOwners(kMte3ToVec, 0U, kEventSlots));

// Reused UB owners: vector reads the three neighbour planes before MTE2
// overwrites them (V_MTE2); MTE3 reads the output plane before the vector
// overwrites it (MTE3_V). Both are same-physical-owner reuse.
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer,
                                                   ledger::UbReuseEvent::V_MTE2, ledger::UbReuseEvent::V_MTE2, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
                                                   ledger::UbReuseEvent::MTE3_V, ledger::UbReuseEvent::MTE3_V, true}));
static_assert(ledger::ValidateUbPublishContract({ledger::UbCopyRole::VectorWriter, ledger::UbCopyRole::Mte3Reader,
                                                 ledger::UbCopyEvent::V_MTE3, ledger::UbCopyEvent::V_MTE3, true}));
static_assert(ledger::ValidateGmPublicationContract({ledger::GmWritePath::Mte3, true, false, true}));

static_assert(kTileElements % kAlignmentElements == 0U);
static_assert(kTileElements % kCompareElements == 0U);
static_assert(CompareExtent(1U) == kCompareElements);
static_assert(CompareExtent(kCompareElements) == kCompareElements);
static_assert(CompareExtent(kCompareElements + 1U) == 2U * kCompareElements);
static_assert(CompareExtent(kTileElements - 1U) == kTileElements);
static_assert(CompareExtent(kTileElements) == kTileElements);
static_assert(CompareExtent(kTileElements + 1U) > kTileElements);
// The largest rounded compare span still fits each fp32 plane.
static_assert(ledger::ValidateAccess(kPlanes[0], {0U, kLeftOffset, CompareExtent(kTileElements) * kElementBytes,
                                                  kTileBytes, kUbBytes, kAlignmentBytes}));

} // namespace local_peak
