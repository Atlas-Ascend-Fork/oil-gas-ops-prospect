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
#include <algorithm>
#include "../op_kernel/phase_unwrap_1d_constants.h"
#include "../op_kernel/phase_unwrap_1d_tiling.h"
#include "../op_kernel/og_resource_ledger.h"
namespace PhaseUnwrapHost {
inline bool MakePlan(int64_t batch, int64_t length, int64_t cores, uint64_t ub, size_t system,
                     PhaseUnwrap1dTilingData& t, size_t& workspace)
{
    using namespace phase_constants;
    namespace ledger = og::ascend_c::resource_ledger;
    if (batch < 1 || length < 1 || length > kContractMaxLength || cores < 1 || batch > INT64_MAX / length)
        return false;
    const auto live = kTileElements * kElementBytes * (kFloatBufferCount + 1U) + kMaskBytes +
                      kMaximumAivOwners * kSegmentSyncBytesPerBlock;
    if (live + kReservedUbBytes > ub)
        return false;
    const int64_t limit = std::min<int64_t>(cores, kMaximumAivOwners);
    const auto proposed = std::max<int64_t>(1, limit / batch);
    const bool split = length >= kMinimumSplitElements && batch < limit &&
                       (proposed >= 4 || 1 + (length - 1) / proposed >= 2 * kMinimumSplitElements);
    t.batch = batch;
    t.length = length;
    t.tileLength = kTileElements;
    t.blocksPerRow = split ? proposed : 1;
    t.blockDim = split ? batch * proposed : std::min(batch, limit);
    t.rowsPerBlock = 1 + (batch - 1) / t.blockDim;
    t.segmentLength = 1 + (length - 1) / t.blocksPerRow;
    t.workspaceBlocks = t.blockDim;
    const size_t prefix = ledger::CheckedAlignUp(system, 512U);
    const size_t user = ledger::CheckedMultiply(t.workspaceBlocks, sizeof(int64_t) + kSegmentSyncBytesPerBlock);
    workspace = ledger::CheckedAdd(prefix, user);
    return ledger::ValidateWorkspaceEnvelope({prefix, user, workspace});
}
} // namespace PhaseUnwrapHost
