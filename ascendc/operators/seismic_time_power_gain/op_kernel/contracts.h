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

#include "seismic_time_power_gain_tiling.h"
#include "og_resource_ledger.h"

namespace seismic_gain {
namespace ledger = og::ascend_c::resource_ledger;
constexpr ledger::Region kUbRegions[] = {
    {0, 0, kTileBytes, kTransferAlignment, 0, 6, kUbLiveBytes},
    {0, kTileBytes, kTileBytes, kTransferAlignment, 0, 6, kUbLiveBytes},
    {0, 2 * kTileBytes, kTileBytes, kTransferAlignment, 0, 6, kUbLiveBytes},
};
static_assert(ledger::Validate(kUbRegions));
static_assert(ledger::ValidateAccess({0, 0, kTileBytes, kTileBytes, kUbLiveBytes, kTransferAlignment}));
static_assert(!ledger::ValidateAccess({0, kUbLiveBytes, 4, 4, kUbLiveBytes, kTransferAlignment}));
constexpr std::uint64_t kWorkspaceBytes = 0;
static_assert(kWorkspaceBytes == 0);
constexpr bool ValidFetchedOwner(std::uint32_t slot)
{
    const ledger::HardEventOwnerLifetime owner[] = {{slot, 0, 1}};
    return ledger::ValidateHardEventDomainOwners(owner, 0, kEventSlotCount);
}
constexpr bool ValidFetchedDomain()
{
    for (std::uint32_t slot = 0; slot < kEventSlotCount; ++slot) {
        if (!ValidFetchedOwner(slot))
            return false;
    }
    return true;
}
static_assert(ValidFetchedDomain());
static_assert(!ValidFetchedOwner(kEventSlotCount));
static_assert(ledger::ValidateUbPipeCycleContract(ledger::kMte2WriteMte3ReadThenMte2Reuse));
static_assert(kTileElements % (kTransferAlignment / kElementBytes) == 0);
static_assert(kExactFloatIndexLimit <= (std::uint64_t{1} << 24));
static_assert(kExactFloatIndexLimit < (std::uint64_t{1} << 31));
static_assert(kGeneralPower != kLinearPower && kLinearPower != kSquarePower);
static_assert(sizeof(std::uint32_t) == kElementBytes);
static_assert((kFp32SignBit ^ kFp32SignBit) == 0U);
static_assert((kFp32SignBit & (kFp32SignBit - 1U)) == 0U);
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarReader, ledger::UbAccessRole::Mte2Writer,
                                                   ledger::UbReuseEvent::S_MTE2, ledger::UbReuseEvent::S_MTE2, true}));
static_assert(!ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarReader,
                                                    ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::S_V,
                                                    ledger::UbReuseEvent::S_V, true}));
static_assert(ledger::ValidateUbPipeCycleContract(ledger::kScalarWriteMte3ReadThenScalarReuse));
} // namespace seismic_gain
