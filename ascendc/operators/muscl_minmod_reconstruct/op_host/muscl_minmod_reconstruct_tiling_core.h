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
#include "../op_kernel/muscl_minmod_reconstruct_tiling.h"
#include "../op_kernel/og_resource_ledger.h"

#include <limits>
#include <stdexcept>

namespace muscl_minmod_owned {
inline Tiling MakeTiling(std::uint64_t rows, std::uint64_t cols, uint32_t cores, uint64_t ub_bytes)
{
    namespace ledger = og::ascend_c::resource_ledger;
    if (rows == 0U || cols < 3U) {
        throw std::invalid_argument("muscl_minmod_reconstruct: requires rows>=1 and cols>=3");
    }
    if (cols != 0U && rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::invalid_argument("muscl_minmod_reconstruct: invalid or overflowing element count");
    }
    const std::uint64_t total_elements = rows * cols;
    if (total_elements > std::numeric_limits<std::size_t>::max() / kElementBytes) {
        throw std::invalid_argument("muscl_minmod_reconstruct: invalid or overflowing storage bytes");
    }
    if (cores <= 0 || ub_bytes < kUbLiveBytes + kScratchBytes + kUbReserveBytes) {
        throw std::runtime_error("muscl_minmod_reconstruct: target core/UB capacity is unproven");
    }
    const std::uint64_t flat_runs = (total_elements - 1U) / kRunElements + 1U;
    if (flat_runs == 0U || flat_runs > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("muscl_minmod_reconstruct: flat run count exceeds launch encoding");
    }
    // Flat runs are disjoint multiples of the 32-byte FP32 group, so a run
    // boundary can never split one GM data block between two blocks. Periodic
    // row boundaries inside a run are repaired by that run's sole owner.
    const std::uint64_t blocks = ledger::SelectByteBalancedBlockCount(
        static_cast<std::size_t>(flat_runs), static_cast<std::size_t>(total_elements * kElementBytes),
        static_cast<std::size_t>(kRunElements * kElementBytes), static_cast<std::size_t>(cores));
    if (!ledger::ValidateByteBalancedBlockCount(static_cast<std::size_t>(flat_runs),
                                                static_cast<std::size_t>(total_elements * kElementBytes),
                                                static_cast<std::size_t>(kRunElements * kElementBytes),
                                                static_cast<std::size_t>(cores), static_cast<std::size_t>(blocks))) {
        throw std::runtime_error("muscl_minmod_reconstruct: invalid flat run ownership");
    }
    return {rows, cols, static_cast<std::uint32_t>(blocks), static_cast<std::uint32_t>(flat_runs)};
}
} // namespace muscl_minmod_owned
