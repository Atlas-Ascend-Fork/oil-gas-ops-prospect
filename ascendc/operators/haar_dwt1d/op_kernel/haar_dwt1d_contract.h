// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

/**
 * Solution-local resource / event contract for the single FP32 AIV kernel.
 * Host-only compile-time evidence: it fixes the UB plane layout, event ids,
 * and reuse directions that the device schedule must honor. It is not runtime
 * visibility or numeric proof.
 */

#ifndef HAAR_DWT1D_CONTRACT_H_
#define HAAR_DWT1D_CONTRACT_H_

#include <cstdint>

#include "og_resource_ledger.h"

#include "haar_dwt1d_tiling.h"
namespace haar {
namespace ledger = og::ascend_c::resource_ledger;

// Event ids are distinct per HardEvent direction domain and used as adjacent,
// self-discharging pairs inside one tile iteration (no cross-iteration latch).
constexpr std::uint32_t kEventIn = 0U; // MTE2_V / V_MTE2
constexpr std::uint32_t kEventA = 1U;  // V_MTE3 / MTE3_V (a plane)
constexpr std::uint32_t kEventD = 2U;  // V_MTE3 / MTE3_V (d plane)

constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr float kSqrt2 = 1.41421356237309504880F;

// CANN 9.1/dav_c220 can silently drop sub-32-byte UB->GM DataCopyPad stores.
// Only a full aligned interior may use vector/MTE3 publication. Boundary and
// odd-tail coordinates are scalar-owned as complete 64-byte lines; each such
// line is cleaned once with SINGLE_CACHE_LINE before the core can exit.
constexpr ledger::VectorGmPublicationContract kExampleAlignedPublication = {kPairTile, 0U, 0U,
                                                                            kPairTile, 0U, kElementsPerAlignment};
constexpr ledger::VectorGmPublicationContract kExampleScalarOnlyPublication = {1U, 17U, 0U,
                                                                               0U, 1U,  kElementsPerAlignment};
constexpr ledger::GmPublicationContract kScalarLinePublication = {ledger::GmWritePath::ScalarStore, true, true, true};
constexpr ledger::GmCacheLineExclusiveContract kPublicationLineOwnership = {kGmCacheLineBytes,
                                                                            kElementBytes,
                                                                            kElementsPerGmCacheLine,
                                                                            kElementsPerGmCacheLine,
                                                                            kElementsPerGmCacheLine,
                                                                            kAlignmentBytes,
                                                                            true,
                                                                            true,
                                                                            true};
static_assert(ledger::ValidateVectorGmPublicationContract(kExampleAlignedPublication));
static_assert(ledger::ValidateVectorGmPublicationContract(kExampleScalarOnlyPublication));
static_assert(ledger::ValidateGmPublicationContract(kScalarLinePublication));
static_assert(ledger::ValidateGmCacheLineExclusiveContract(kPublicationLineOwnership));

constexpr ledger::Region kRegions[] = {
    {0U, kXOffsetBytes, 2U * kPlaneBytes, kAlignmentBytes, 0U, 5U, kLiveUbBytes},
    {0U, kEvenOffsetBytes, kPlaneBytes, kAlignmentBytes, 0U, 5U, kLiveUbBytes},
    {0U, kOddOffsetBytes, kPlaneBytes, kAlignmentBytes, 0U, 5U, kLiveUbBytes},
    {0U, kAOffsetBytes, kPlaneBytes, kAlignmentBytes, 0U, 5U, kLiveUbBytes},
    {0U, kDOffsetBytes, kPlaneBytes, kAlignmentBytes, 0U, 5U, kLiveUbBytes},
};
static_assert(ledger::Validate(kRegions), "haar_dwt1d UB planes must be disjoint");
// Full-tile access to the a-plane must stay inside its declared region.
static_assert(ledger::ValidateAccess(kRegions[3],
                                     {0U, kAOffsetBytes, kPlaneBytes, kPlaneBytes, kLiveUbBytes, kAlignmentBytes}),
              "haar_dwt1d a-plane full tile must fit");

constexpr ledger::HardEventOwnerLifetime kInPublication[] = {{kEventIn, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kInRelease[] = {{kEventIn, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kAPublication[] = {{kEventA, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kARelease[] = {{kEventA, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kDPublication[] = {{kEventD, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kDRelease[] = {{kEventD, 0U, 1U}};
static_assert(ledger::ValidateHardEventDomainOwners(kInPublication, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kInRelease, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kAPublication, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kARelease, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kDPublication, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kDRelease, 0U, 8U));

// x tile: MTE2 writer -> Vector reader -> next MTE2 writer.
constexpr ledger::UbPipeCycleContract kXTileCycle = {
    ledger::UbAccessRole::Mte2Writer, ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer,
    ledger::UbReuseEvent::MTE2_V,     ledger::UbReuseEvent::V_MTE2,       true};
constexpr ledger::UbOverwriteContract kXReuse = {ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer,
                                                 ledger::UbReuseEvent::V_MTE2, ledger::UbReuseEvent::V_MTE2, true};
// a/d tile: Vector writer -> MTE3 reader -> next Vector writer.
constexpr ledger::UbPipeCycleContract kATileCycle = {
    ledger::UbAccessRole::VectorWriter, ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
    ledger::UbReuseEvent::V_MTE3,       ledger::UbReuseEvent::MTE3_V,     true};
constexpr ledger::UbPipeCycleContract kDTileCycle = {
    ledger::UbAccessRole::VectorWriter, ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
    ledger::UbReuseEvent::V_MTE3,       ledger::UbReuseEvent::MTE3_V,     true};
constexpr ledger::UbOverwriteContract kAReuse = {ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
                                                 ledger::UbReuseEvent::MTE3_V, ledger::UbReuseEvent::MTE3_V, true};
constexpr ledger::UbOverwriteContract kDReuse = {ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
                                                 ledger::UbReuseEvent::MTE3_V, ledger::UbReuseEvent::MTE3_V, true};
static_assert(kPairTile % kPairsPerRepeat == 0U);
static_assert(kPairTile % kElementsPerAlignment == 0U);
static_assert(kPairTile % kElementsPerGmCacheLine == 0U);
static_assert(kPlaneBytes % kAlignmentBytes == 0U);

} // namespace haar

#endif // HAAR_DWT1D_CONTRACT_H_
