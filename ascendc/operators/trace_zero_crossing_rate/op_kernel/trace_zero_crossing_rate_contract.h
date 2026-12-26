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
#include "trace_zero_crossing_rate_tiling.h"

namespace trace_zero_crossing_rate_impl {
namespace ledger = og::ascend_c::resource_ledger;

// One VECCALC TBuf owns every plane below. Offsets are the real InitBuffer/Get
// sites in trace_zero_crossing_rate_kernel.cpp.
constexpr ledger::Region kUbRegions[] = {
    {0U, 0U * kTileBytes, kTileBytes, kAlignmentBytes, 0U, 8U, kUbBytes},
    {0U, 1U * kTileBytes, kTileBytes, kAlignmentBytes, 0U, 8U, kUbBytes},
    {0U, 2U * kTileBytes, kTileBytes, kAlignmentBytes, 0U, 8U, kUbBytes},
    {0U, 3U * kTileBytes, kTileBytes, kAlignmentBytes, 0U, 8U, kUbBytes},
    {0U, 4U * kTileBytes, kTileBytes, kAlignmentBytes, 0U, 8U, kUbBytes},
    {0U, 5U * kTileBytes, kTileBytes, kAlignmentBytes, 1U, 8U, kUbBytes},
    {0U, kMaskOffset, kMaskPlaneBytes, kAlignmentBytes, 1U, 8U, kUbBytes},
    {0U, kMaskOffset + kMaskPlaneBytes, kMaskPlaneBytes, kAlignmentBytes, 1U, 8U, kUbBytes},
};

constexpr ledger::Access kUbAccesses[] = {
    {0U, 0U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 0U},
    {0U, 1U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 1U},
    {0U, 2U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 2U},
    {0U, 3U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 3U},
    {0U, 4U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 4U},
    {0U, 5U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 5U},
    {0U, kMaskOffset, kMaskPlaneBytes, kMaskPlaneBytes, kUbBytes, kAlignmentBytes, 6U},
    {0U, kMaskOffset + kMaskPlaneBytes, kMaskPlaneBytes, kMaskPlaneBytes, kUbBytes, kAlignmentBytes, 7U},
};

static_assert(ledger::Validate(kUbRegions), "trace_zero_crossing_rate_impl UB regions must be disjoint");
static_assert(ledger::ValidateAccesses(kUbRegions, kUbAccesses),
              "trace_zero_crossing_rate_impl UB accesses must stay inside their owned regions");
static_assert(!ledger::ValidateAccess(kUbRegions[0],
                                      {0U, 0U, kTileBytes + 1U, kTileBytes + 1U, kUbBytes, kAlignmentBytes}),
              "trace_zero_crossing_rate_impl rejects a one-past-tile input access");

// One sequential AIV owner per row iteration. Directions are separate event
// domains, so logical id 0 is reused only after each adjacent pair discharges.
constexpr ledger::HardEventOwnerLifetime kMte2ToVectorOwners[] = {{0U, 1U, 8U}};
constexpr ledger::HardEventOwnerLifetime kVectorToMte2Owners[] = {{0U, 0U, 8U}};
constexpr ledger::HardEventOwnerLifetime kScalarToVectorOwners[] = {{0U, 4U, 7U}};
constexpr ledger::HardEventOwnerLifetime kVectorToScalarOwners[] = {{0U, 5U, 7U}};
constexpr ledger::HardEventOwnerLifetime kScalarToMte3Owners[] = {{0U, 7U, 8U}};
constexpr ledger::HardEventOwnerLifetime kMte3ToScalarOwners[] = {{0U, 7U, 8U}};

static_assert(ledger::ValidateHardEventDomainOwners(kMte2ToVectorOwners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorToMte2Owners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kScalarToVectorOwners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorToScalarOwners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kScalarToMte3Owners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kMte3ToScalarOwners, 0U, 8U));

} // namespace trace_zero_crossing_rate_impl
