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
#include "trace_linear_detrend_tiling.h"

namespace trace_linear_detrend_impl {
namespace ledger = og::ascend_c::resource_ledger;

// One VECCALC TBuf owns the whole live set. Offsets below are the real
// InitBuffer/Get sites in trace_linear_detrend_kernel.cpp.
constexpr ledger::Region kUbPlanes[] = {
    {0U, 0U * kTileBytes, kTileBytes, kAlignmentBytes, 1U, 6U, kUbBytes}, // x
    {0U, 1U * kTileBytes, kTileBytes, kAlignmentBytes, 2U, 5U, kUbBytes}, // u
    {0U, 2U * kTileBytes, kTileBytes, kAlignmentBytes, 2U, 3U, kUbBytes}, // product
    {0U, 3U * kTileBytes, kTileBytes, kAlignmentBytes, 2U, 4U, kUbBytes}, // tile-local reduce dst
    {0U, 4U * kTileBytes, kTileBytes, kAlignmentBytes, 0U, 6U, kUbBytes}, // residual (zero + normal)
    {0U, 5U * kTileBytes, kWorkBytes, kAlignmentBytes, 2U, 4U, kUbBytes}, // ReduceSum work
};

constexpr ledger::Access kUbAccesses[] = {
    {0U, 0U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 0U},
    {0U, 1U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 1U},
    {0U, 2U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 2U},
    {0U, 3U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 3U},
    {0U, 4U * kTileBytes, kTileBytes, kTileBytes, kUbBytes, kAlignmentBytes, 4U},
    {0U, 5U * kTileBytes, kWorkBytes, kWorkBytes, kUbBytes, kAlignmentBytes, 5U},
};

static_assert(ledger::Validate(kUbPlanes), "trace_linear_detrend_impl UB planes must be disjoint");
static_assert(kTileBytes % kAlignmentBytes == 0U, "every UB plane start must stay 32B aligned");
static_assert(ledger::ValidateAccesses(kUbPlanes, kUbAccesses),
              "trace_linear_detrend_impl UB accesses must stay inside their owned regions");
static_assert(!ledger::ValidateAccess(kUbPlanes[4], {0U, 4U * kTileBytes, kTileBytes + 1U, kTileBytes + 1U, kUbBytes,
                                                     kAlignmentBytes}),
              "trace_linear_detrend_impl rejects a one-past-tile residual access");

// Every HardEvent direction below uses logical id 0 because the directions are
// separate domains and all users are strictly sequential inside one AIV block.
constexpr ledger::HardEventOwnerLifetime kMte2ToVectorOwners[] = {{0U, 1U, 6U}};
constexpr ledger::HardEventOwnerLifetime kVectorToMte2Owners[] = {{0U, 1U, 6U}};
constexpr ledger::HardEventOwnerLifetime kScalarToVectorOwners[] = {{0U, 2U, 5U}};
constexpr ledger::HardEventOwnerLifetime kVectorToScalarOwners[] = {{0U, 2U, 4U}};
constexpr ledger::HardEventOwnerLifetime kVectorToMte3Owners[] = {{0U, 0U, 6U}};
constexpr ledger::HardEventOwnerLifetime kMte3ToVectorOwners[] = {{0U, 0U, 6U}};

static_assert(ledger::ValidateHardEventDomainOwners(kMte2ToVectorOwners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorToMte2Owners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kScalarToVectorOwners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorToScalarOwners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorToMte3Owners, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kMte3ToVectorOwners, 0U, 8U));

// Compile-time validator self-tests for the exact direction pairs the kernel
// emits. The real Set/Wait sites are in trace_linear_detrend_kernel.cpp.
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer,
                                                   ledger::UbReuseEvent::V_MTE2, ledger::UbReuseEvent::V_MTE2, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorReader,
                                                   ledger::UbAccessRole::ScalarWriter, ledger::UbReuseEvent::V_S,
                                                   ledger::UbReuseEvent::V_S, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarReader,
                                                   ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::S_V,
                                                   ledger::UbReuseEvent::S_V, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
                                                   ledger::UbReuseEvent::MTE3_V, ledger::UbReuseEvent::MTE3_V, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarReader,
                                                   ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::S_V,
                                                   ledger::UbReuseEvent::S_V, true}));
static_assert(ledger::ValidateUbPublishContract({ledger::UbCopyRole::VectorWriter, ledger::UbCopyRole::Mte3Reader,
                                                 ledger::UbCopyEvent::V_MTE3, ledger::UbCopyEvent::V_MTE3, true}));
static_assert(ledger::ValidateGmPublicationContract({ledger::GmWritePath::Mte3, true, false, true}));
static_assert(ledger::ValidateAlignedTailCopyContract({1U, kAlignmentElements, kAlignmentElements, true}),
              "the one-element public tail must zero all seven physical padding lanes");
static_assert(ledger::ValidateAlignedTailCopyContract({kTileElements, kTileElements, kAlignmentElements, true}),
              "a full tile must keep the same aligned copy contract without padding");

} // namespace trace_linear_detrend_impl
