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

#include <cstddef>
#include <cstdint>

#include "og_resource_ledger.h"
#include "full_weighting_restrict3d_tiling.h"

namespace fwr {
namespace ledger = og::ascend_c::resource_ledger;

constexpr ledger::Region kUbRegions[] = {
    {1U, 0U, kRowBytes, 32U, 0U, 1U, kRowBytes},       {2U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes},
    {3U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes}, {4U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes},
    {5U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes}, {6U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes},
    {7U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes}, {8U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes},
    {9U, 0U, kVectorBytes, 32U, 0U, 1U, kVectorBytes},
};
static_assert(ledger::Validate(kUbRegions), "FWR UB owners must be disjoint");

constexpr ledger::Access kRowFullAccess{1U, 0U, kRowPayloadBytes, kRowBytes, kRowBytes, 32U, 0U};
constexpr ledger::Access kVectorFullAccess{2U, 0U, kVectorBytes, kVectorBytes, kVectorBytes, 32U, 1U};
constexpr ledger::Access kOffsetFullAccess{7U, 0U, kVectorBytes, kVectorBytes, kVectorBytes, 32U, 6U};
static_assert(ledger::ValidateAccess(kUbRegions[0], kRowFullAccess));
static_assert(ledger::ValidateAccess(kUbRegions[1], kVectorFullAccess));
static_assert(ledger::ValidateAccess(kUbRegions[6], kOffsetFullAccess));
static_assert(!ledger::ValidateAccess(kUbRegions[1], {2U, 4U, kVectorBytes, kVectorBytes, kVectorBytes, 32U, 1U}));
static_assert(!ledger::ValidateAccess(kUbRegions[6],
                                      {7U, 0U, kVectorBytes, kVectorBytes + 32U, kVectorBytes, 32U, 6U}));

constexpr ledger::HardEventOwnerLifetime kMte2VectorOwner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kVectorMte2Owner[] = {{0U, 1U, 2U}};
constexpr ledger::HardEventOwnerLifetime kScalarVectorOwner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kVectorScalarOwner[] = {{0U, 1U, 2U}};
constexpr ledger::HardEventOwnerLifetime kVectorMte3Owner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kMte3VectorOwner[] = {{0U, 1U, 2U}};
static_assert(ledger::ValidateHardEventDomainOwners(kMte2VectorOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorMte2Owner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kScalarVectorOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorScalarOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorMte3Owner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kMte3VectorOwner, 0U, 8U));

constexpr ledger::UbOverwriteContract kRowVectorBeforeMte2 = {
    ledger::UbAccessRole::VectorReader,
    ledger::UbAccessRole::Mte2Writer,
    ledger::UbReuseEvent::V_MTE2,
    ledger::UbReuseEvent::V_MTE2,
    true,
};
constexpr ledger::UbOverwriteContract kOffsetScalarBeforeVector = {
    ledger::UbAccessRole::ScalarWriter,
    ledger::UbAccessRole::VectorReader,
    ledger::UbReuseEvent::S_V,
    ledger::UbReuseEvent::S_V,
    true,
};
constexpr ledger::UbOverwriteContract kOffsetVectorBeforeScalar = {
    ledger::UbAccessRole::VectorReader,
    ledger::UbAccessRole::ScalarWriter,
    ledger::UbReuseEvent::V_S,
    ledger::UbReuseEvent::V_S,
    true,
};
constexpr ledger::UbOverwriteContract kAccumulatorMte3BeforeVector = {
    ledger::UbAccessRole::Mte3Reader,
    ledger::UbAccessRole::VectorWriter,
    ledger::UbReuseEvent::MTE3_V,
    ledger::UbReuseEvent::MTE3_V,
    true,
};
constexpr ledger::UbPipeCycleContract kRowCycle = {
    ledger::UbAccessRole::Mte2Writer, ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer,
    ledger::UbReuseEvent::MTE2_V,     ledger::UbReuseEvent::V_MTE2,       true,
};
constexpr ledger::UbPipeCycleContract kOffsetCycle = {
    ledger::UbAccessRole::ScalarWriter, ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::ScalarWriter,
    ledger::UbReuseEvent::S_V,          ledger::UbReuseEvent::V_S,          true,
};
constexpr ledger::UbPipeCycleContract kAccumulatorCycle = {
    ledger::UbAccessRole::VectorWriter, ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
    ledger::UbReuseEvent::V_MTE3,       ledger::UbReuseEvent::MTE3_V,     true,
};
static_assert(ledger::ValidateUbPipeCycleContract(kRowCycle));
static_assert(ledger::ValidateUbPipeCycleContract(kOffsetCycle));
static_assert(ledger::ValidateUbPipeCycleContract(kAccumulatorCycle));
constexpr ledger::GmPublicationContract kOutputGmPublication = {ledger::GmWritePath::Mte3, true, false, true};
static_assert(ledger::ValidateGmPublicationContract(kOutputGmPublication));

constexpr bool ValidateOutputStore(std::uint32_t bytes) { return bytes != 0U && bytes <= kVectorBytes; }

static_assert(ValidateOutputStore(4U));
static_assert(ValidateOutputStore(kVectorBytes));
static_assert(!ValidateOutputStore(0U));
static_assert(!ValidateOutputStore(kVectorBytes + 32U));

} // namespace fwr
