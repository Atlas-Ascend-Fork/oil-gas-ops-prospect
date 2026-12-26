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
#include "kernel_operator.h"
#include "muscl_minmod_reconstruct_tiling.h"
#include "og_resource_ledger.h"

namespace mm = muscl_minmod_owned;
namespace ledger = og::ascend_c::resource_ledger;

namespace {
// Nine full UB planes plus one packed compensated-arithmetic scratch.
constexpr ledger::Region kUbRegions[] = {
    {0U, 0U, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, 2U * mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, 3U * mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, 4U * mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, 5U * mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, 6U * mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, 7U * mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {0U, 8U * mm::kTileBytes, mm::kTileBytes, mm::kAlignment, 0U, 8U, mm::kUbLiveBytes},
    {1U, 0U, mm::kScratchBytes, mm::kAlignment, 0U, 8U, mm::kScratchBytes},
};
constexpr ledger::HardEventOwnerLifetime kOneOwner[] = {{0U, 0U, 4U}};
constexpr ledger::Access kVectorOperandAccesses[] = {
    {0U, 0U, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 0U},
    {0U, mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 1U},
    {0U, 2U * mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 2U},
    {0U, 3U * mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 3U},
    {0U, 4U * mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 4U},
    {0U, 5U * mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 5U},
    {0U, 6U * mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 6U},
    {0U, 7U * mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 7U},
    {0U, 8U * mm::kTileBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment, 8U},
    {1U, 0U, mm::kScratchBytes, mm::kScratchBytes, mm::kScratchBytes, mm::kAlignment, 9U},
};
constexpr ledger::Access kUnalignedNeighborView = {
    0U, (mm::kInputLeftHalo - 1U) * mm::kElementBytes, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment,
    0U};
constexpr ledger::UbOverwriteContract kInputReuse = {ledger::UbAccessRole::VectorReader,
                                                     ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
                                                     ledger::UbReuseEvent::V_MTE2, true};
constexpr ledger::UbOverwriteContract kOutputReuse = {ledger::UbAccessRole::Mte3Reader,
                                                      ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::MTE3_V,
                                                      ledger::UbReuseEvent::MTE3_V, true};
constexpr ledger::UbOverwriteContract kIndexPublish = {ledger::UbAccessRole::ScalarWriter,
                                                       ledger::UbAccessRole::VectorReader, ledger::UbReuseEvent::S_V,
                                                       ledger::UbReuseEvent::S_V, true};
constexpr ledger::UbOverwriteContract kIndexRelease = {ledger::UbAccessRole::VectorReader,
                                                       ledger::UbAccessRole::ScalarWriter, ledger::UbReuseEvent::V_S,
                                                       ledger::UbReuseEvent::V_S, true};
constexpr ledger::UbOverwriteContract kBoundaryReadRelease = {
    ledger::UbAccessRole::ScalarReader, ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::S_V,
    ledger::UbReuseEvent::S_V, true};
static_assert(ledger::ValidateUbOverwriteContract(kInputReuse));
static_assert(ledger::ValidateUbOverwriteContract(kOutputReuse));
static_assert(ledger::ValidateUbOverwriteContract(kIndexPublish));
static_assert(ledger::ValidateUbOverwriteContract(kIndexRelease));
static_assert(ledger::ValidateUbOverwriteContract(kBoundaryReadRelease));
static_assert(ledger::Validate(kUbRegions), "muscl_minmod_reconstruct UB owners must be disjoint");
static_assert(ledger::ValidateAccesses(kUbRegions, kVectorOperandAccesses),
              "every Vector operand plane base must be 32-byte aligned");
static_assert(!ledger::ValidateAccess(kUbRegions[0], kUnalignedNeighborView),
              "a one-element-shifted Vector source base must fail alignment");
static_assert(ledger::ValidateAccess(kUbRegions[0],
                                     {0U, 0U, mm::kTileBytes, mm::kTileBytes, mm::kUbLiveBytes, mm::kAlignment}));
static_assert(!ledger::ValidateAccess(kUbRegions[0],
                                      {0U, 0U, mm::kTileBytes + mm::kAlignment, mm::kTileBytes + mm::kAlignment,
                                       mm::kUbLiveBytes, mm::kAlignment}),
              "UB tail overflow must fail");
// Each direction is a separate HardEvent domain; the same owner rule is bound
// independently for every local direction used by the run.
static_assert(ledger::ValidateHardEventDomainOwners(kOneOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kOneOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kOneOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kOneOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kOneOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kOneOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kOneOwner, 0U, 8U));
// Every terminal output is a completed MTE3 publication. Scalar boundary results
// are staged in UB first, so no Scalar GM writer needs cache writeback ownership.
static_assert(ledger::ValidateGmPublicationContract({ledger::GmWritePath::Mte3, true, false, true}));
static_assert(mm::kTileBytes % mm::kAlignment == 0U);
static_assert(mm::kStoreAlignElements > 0U);
static_assert(mm::kTileElements % mm::kStoreAlignElements == 0U);
static_assert(mm::kRunElements % mm::kStoreAlignElements == 0U);
static_assert(mm::kRunElements + mm::kInputLeftHalo + mm::kInputRightHalo <= mm::kTileElements);
static_assert(mm::kMaxBoundaryElements <= mm::kTileElements);
static_assert(ledger::ValidateByteBalancedBlockCount(1U, mm::kRunElements* mm::kElementBytes,
                                                     mm::kRunElements* mm::kElementBytes, 1U, 1U));
static_assert(mm::kScratchElements == mm::kRunElements);
static_assert(mm::kUbLiveBytes + mm::kScratchBytes + mm::kUbReserveBytes <= 192U * 1024U);

// Scalar staging copies only original inputs. Every arithmetic operation,
// including periodic boundaries, then uses the same target-vector formulas.
__aicore__ inline void LoadBoundaryPoint(AscendC::GlobalTensor<float>& qg, AscendC::LocalTensor<float>& qv,
                                         AscendC::LocalTensor<float>& pv, AscendC::LocalTensor<float>& nv,
                                         std::uint32_t local_index, std::uint64_t index, std::uint64_t cols)
{
    const std::uint64_t row_base = index - index % cols;
    const std::uint64_t col = index - row_base;
    std::uint64_t prev_index = 0U;
    std::uint64_t next_index = 0U;
    if (col == 0U) {
        prev_index = row_base + cols - 1U;
        next_index = row_base + 1U;
    } else if (col == cols - 1U) {
        prev_index = row_base + cols - 2U;
        next_index = row_base;
    } else {
        prev_index = index - 1U;
        next_index = index + 1U;
    }
    qv.SetValue(local_index, qg.GetValue(index));
    pv.SetValue(local_index, qg.GetValue(prev_index));
    nv.SetValue(local_index, qg.GetValue(next_index));
}

__aicore__ inline void StoreBoundaryPoint(AscendC::LocalTensor<float>& left_image,
                                          AscendC::LocalTensor<float>& right_image,
                                          AscendC::LocalTensor<float>& left_values,
                                          AscendC::LocalTensor<float>& right_values, std::uint32_t output_index,
                                          std::uint32_t value_index)
{
    left_image.SetValue(output_index, left_values.GetValue(value_index));
    right_image.SetValue(output_index, right_values.GetValue(value_index));
}

__aicore__ inline void ComputeCompensatedExtrapolation(AscendC::LocalTensor<float>& dst, AscendC::LocalTensor<float>& q,
                                                       AscendC::LocalTensor<float>& neighbor,
                                                       AscendC::LocalTensor<float>& scratch_a,
                                                       AscendC::LocalTensor<float>& scratch_b,
                                                       AscendC::LocalTensor<float>& product, std::uint32_t count)
{
    // Host-proven ThreeSum/TwoSum sequence for
    // RN(1.5*q - 0.5*n). It uses only Add/Sub/Mul, so CANN 9.1's non-fused
    // vmadd lowering cannot introduce the rejected second rounding.
    AscendC::Muls(scratch_a, q, 0.5F, count);
    AscendC::Add(product, q, scratch_a, count);
    AscendC::Sub(scratch_b, product, q, count);
    AscendC::Sub(scratch_a, scratch_a, scratch_b, count);

    AscendC::Muls(scratch_b, neighbor, -0.5F, count);
    AscendC::Add(dst, product, scratch_b, count);
    AscendC::Sub(scratch_a, dst, product, count);
    AscendC::Sub(scratch_b, dst, scratch_a, count);
    AscendC::Sub(product, product, scratch_b, count);

    AscendC::Muls(scratch_b, neighbor, -0.5F, count);
    AscendC::Sub(scratch_b, scratch_b, scratch_a, count);
    AscendC::Add(scratch_a, product, scratch_b, count);

    AscendC::Muls(scratch_b, q, 0.5F, count);
    AscendC::Add(product, q, scratch_b, count);
    AscendC::Sub(product, product, q, count);
    AscendC::Sub(product, scratch_b, product, count);
    AscendC::Add(scratch_a, scratch_a, product, count);
    AscendC::Add(dst, dst, scratch_a, count);
}

__aicore__ inline void ComputeCandidatePairs(
    AscendC::LocalTensor<float>& left_prev, AscendC::LocalTensor<float>& right_prev,
    AscendC::LocalTensor<float>& left_next, AscendC::LocalTensor<float>& right_next, AscendC::LocalTensor<float>& q,
    AscendC::LocalTensor<float>& prev, AscendC::LocalTensor<float>& next, AscendC::LocalTensor<float>& scratch_a,
    AscendC::LocalTensor<float>& scratch_b, AscendC::LocalTensor<float>& product, std::uint32_t count)
{
    AscendC::Add(left_prev, q, prev, count);
    AscendC::Add(right_next, q, next, count);
    AscendC::Muls(left_prev, left_prev, 0.5F, count);
    AscendC::Muls(right_next, right_next, 0.5F, count);
    ComputeCompensatedExtrapolation(left_next, q, next, scratch_a, scratch_b, product, count);
    ComputeCompensatedExtrapolation(right_prev, q, prev, scratch_a, scratch_b, product, count);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void MedianOfThree(AscendC::LocalTensor<float>& dst, AscendC::LocalTensor<float>& first,
                                     AscendC::LocalTensor<float>& second, AscendC::LocalTensor<float>& center,
                                     AscendC::LocalTensor<float>& scratch, std::uint32_t count)
{
    AscendC::Min(scratch, first, second, count);
    AscendC::Max(second, first, second, count);
    AscendC::Min(first, second, center, count);
    AscendC::Max(dst, first, scratch, count);
}
} // namespace

__aicore__ inline void muscl_minmod_reconstruct_kernel(GM_ADDR q_ptr, GM_ADDR left_ptr, GM_ADDR right_ptr,
                                                       std::uint64_t rows, std::uint64_t cols, std::uint32_t flat_runs)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch_storage;
    pipe.InitBuffer(storage, mm::kUbLiveBytes);
    pipe.InitBuffer(scratch_storage, mm::kScratchBytes);
    auto a = storage.Get<float>();
    auto b = a[mm::kTileElements];
    auto c = a[2U * mm::kTileElements];
    auto t1 = a[3U * mm::kTileElements];
    auto t2 = a[4U * mm::kTileElements];
    auto t3 = a[5U * mm::kTileElements];
    auto t4 = a[6U * mm::kTileElements];
    auto t5 = a[7U * mm::kTileElements];
    auto factor = a[8U * mm::kTileElements];
    auto t6 = scratch_storage.Get<float>();

    AscendC::GlobalTensor<float> qg;
    AscendC::GlobalTensor<float> lg;
    AscendC::GlobalTensor<float> rg;
    const std::uint64_t total_elements = rows * cols;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_ptr), total_elements);
    lg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left_ptr), total_elements);
    rg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right_ptr), total_elements);

    const std::uint64_t block = AscendC::GetBlockIdx();
    const std::uint64_t nblocks = AscendC::GetBlockNum();

    const auto load_event = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
    const auto input_release = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
    const auto scalar_event = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();
    const auto output_release = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto index_publish = pipe.AllocEventID<AscendC::HardEvent::S_V>();
    const auto index_release = pipe.AllocEventID<AscendC::HardEvent::V_S>();
    const auto scalar_publish = pipe.AllocEventID<AscendC::HardEvent::S_MTE3>();

    // Each 4080-element run is a multiple of the 32-byte FP32 group. Block
    // boundaries therefore never split one GM data block, while the one aligned
    // input block supplies both neighbouring UB views.
    for (std::uint64_t run = block; run < flat_runs; run += nblocks) {
        const std::uint64_t run_start = run * static_cast<std::uint64_t>(mm::kRunElements);
        const std::uint64_t available = total_elements - run_start;
        const std::uint32_t count = static_cast<std::uint32_t>(available < mm::kRunElements ? available :
                                                                                              mm::kRunElements);

        // Run zero uses eight scalar head elements so every vector source starts
        // at least seven elements after the GM base.
        const std::uint32_t head_count = run_start == 0U ?
                                             (count < mm::kStoreAlignElements ? count : mm::kStoreAlignElements) :
                                             0U;
        const std::uint64_t vector_start = run_start + head_count;
        const std::uint32_t after_head = count - head_count;
        std::uint32_t vector_count = after_head - after_head % mm::kStoreAlignElements;

        if (vector_count > 0U && vector_start + vector_count >= total_elements) {
            // The final vector lane must retain its right neighbour. If the
            // aligned prefix would end at the global tail, leave one aligned
            // group to the scalar tail instead of reading an absent halo.
            vector_count -= mm::kStoreAlignElements;
        }

        if (vector_count > 0U) {
            const std::uint64_t source_base = vector_start - mm::kInputLeftHalo;
            const std::uint64_t source_available = total_elements - source_base;
            const std::uint32_t load_count = static_cast<std::uint32_t>(
                source_available < vector_count + mm::kInputLeftHalo + mm::kInputRightHalo ?
                    source_available :
                    vector_count + mm::kInputLeftHalo + mm::kInputRightHalo);
            const AscendC::DataCopyExtParams load_copy{1U, static_cast<std::uint32_t>(load_count * mm::kElementBytes),
                                                       0U, 0U, 0U};
            const AscendC::DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0F};
            // OPFORGE_UB_REUSE_OWNER: a prior=V next=MTE2
            AscendC::DataCopyPad(a, qg[source_base], load_copy, padding);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(load_event);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(load_event);

            // Create one 0,4,8,... byte-offset ramp in the factor plane. Gather
            // reads the single aligned input plane with element-valid byte bases,
            // so no element-shifted LocalTensor reaches a Vector instruction. The
            // same plane is safe to overwrite with the constant factor after
            // PIPE_V drains the Gather consumers.
            auto offsets = factor.ReinterpretCast<std::uint32_t>();
            auto signed_offsets = offsets.ReinterpretCast<std::int32_t>();
            AscendC::CreateVecIndex(signed_offsets, 0, vector_count);
            // This adjacent pair publishes the current Scalar index work and also
            // releases the previous run's Scalar reads of t1/t3 before their next
            // Vector overwrite. It is self-discharging and carries no loop token.
            AscendC::SetFlag<AscendC::HardEvent::S_V>(index_publish);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(index_publish);
            AscendC::Muls(signed_offsets, signed_offsets, static_cast<std::int32_t>(mm::kElementBytes), vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            auto prev_neighbor = b[head_count];
            auto next_neighbor = c[head_count];
            auto left_prev = t1[head_count];
            auto right_prev = t2[head_count];
            auto left_next = t3[head_count];
            auto right_next = t4[head_count];
            AscendC::Gather(prev_neighbor, a, offsets, (mm::kInputLeftHalo - 1U) * mm::kElementBytes, vector_count);
            AscendC::Gather(next_neighbor, a, offsets, (mm::kInputLeftHalo + mm::kInputRightHalo) * mm::kElementBytes,
                            vector_count);
            AscendC::PipeBarrier<PIPE_V>();

            // Each candidate is rounded exactly once from original FP32 inputs.
            // average(q,n) = exact x0.5 after RN(q+n).
            // extrap(q,n) = RN(1.5q - 0.5n) through the compensated
            // ThreeSum/TwoSum sequence; this target's vmadd lowering is not
            // equivalent to the required single round.
            auto cur = a[mm::kInputLeftHalo];
            ComputeCandidatePairs(left_prev, right_prev, left_next, right_next, cur, prev_neighbor, next_neighbor, t5,
                                  factor, t6, vector_count);

            // For exact candidates, the minmod result is the median of the two
            // same-output extrapolations and q. Min/Max realize this identity for
            // every sign combination and remove all Compare/mask/Select work.
            MedianOfThree(prev_neighbor, left_prev, left_next, cur, t5, vector_count);
            MedianOfThree(next_neighbor, right_prev, right_next, cur, t5, vector_count);
            AscendC::PipeBarrier<PIPE_V>();

            // The main Vector body is complete before Scalar stages boundary
            // inputs into the now-free q/previous/next planes.
            AscendC::SetFlag<AscendC::HardEvent::V_S>(index_release);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(index_release);
        }

        const std::uint32_t tail_start = head_count + vector_count;
        std::uint32_t boundary_count = 0U;
        for (std::uint32_t head = 0U; head < head_count; ++head) {
            LoadBoundaryPoint(qg, a, t1, t2, boundary_count++, run_start + head, cols);
        }
        for (std::uint32_t tail = tail_start; tail < count; ++tail) {
            LoadBoundaryPoint(qg, a, t1, t2, boundary_count++, run_start + tail, cols);
        }

        const std::uint64_t run_end = run_start + count;
        const std::uint64_t first_row = run_start / cols;
        const std::uint64_t last_row = (run_end - 1U) / cols;
        for (std::uint64_t row = first_row; row <= last_row; ++row) {
            const std::uint64_t row_base = row * cols;
            if (row_base >= run_start && row_base < run_end) {
                LoadBoundaryPoint(qg, a, t1, t2, boundary_count++, row_base, cols);
            }
            const std::uint64_t row_last = row_base + cols - 1U;
            if (row_last >= run_start && row_last < run_end) {
                LoadBoundaryPoint(qg, a, t1, t2, boundary_count++, row_last, cols);
            }
        }

        if (boundary_count > 0U) {
            AscendC::SetFlag<AscendC::HardEvent::S_V>(index_publish);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(index_publish);

            // Keep the original q/previous/next inputs live until both
            // extrapolations are complete.
            ComputeCompensatedExtrapolation(t3, a, t1, t5, factor, t6, boundary_count);
            ComputeCompensatedExtrapolation(t4, a, t2, t5, factor, t6, boundary_count);
            AscendC::PipeBarrier<PIPE_V>();

            // Recompute the two averages only after both extrapolations have
            // consumed the packed inputs. t1 publishes left and t3 publishes
            // right into the MTE3-owned b/c planes.
            AscendC::Add(t5, a, t1, boundary_count);
            AscendC::Muls(t5, t5, 0.5F, boundary_count);
            MedianOfThree(t1, t5, t4, a, t6, boundary_count);
            AscendC::Add(t2, a, t2, boundary_count);
            AscendC::Muls(t2, t2, 0.5F, boundary_count);
            MedianOfThree(t3, t3, t2, a, t4, boundary_count);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::V_S>(index_release);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(index_release);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(input_release);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(input_release);

        std::uint32_t boundary_index = 0U;
        for (std::uint32_t head = 0U; head < head_count; ++head) {
            StoreBoundaryPoint(b, c, t1, t3, head, boundary_index);
            ++boundary_index;
        }
        for (std::uint32_t tail = tail_start; tail < count; ++tail) {
            StoreBoundaryPoint(b, c, t1, t3, tail, boundary_index);
            ++boundary_index;
        }
        for (std::uint64_t row = first_row; row <= last_row; ++row) {
            const std::uint64_t row_base = row * cols;
            if (row_base >= run_start && row_base < run_end) {
                StoreBoundaryPoint(b, c, t1, t3, static_cast<std::uint32_t>(row_base - run_start), boundary_index);
                ++boundary_index;
            }
            const std::uint64_t row_last = row_base + cols - 1U;
            if (row_last >= run_start && row_last < run_end) {
                StoreBoundaryPoint(b, c, t1, t3, static_cast<std::uint32_t>(row_last - run_start), boundary_index);
                ++boundary_index;
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(scalar_publish);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(scalar_publish);
        const AscendC::DataCopyExtParams store_copy{1U, static_cast<std::uint32_t>(count * mm::kElementBytes), 0U, 0U,
                                                    0U};
        AscendC::DataCopyPad(lg[run_start], b, store_copy);
        AscendC::DataCopyPad(rg[run_start], c, store_copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(output_release);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(output_release);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(scalar_event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(scalar_event);
    }
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(load_event);
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(input_release);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(scalar_event);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(output_release);
    pipe.ReleaseEventID<AscendC::HardEvent::S_V>(index_publish);
    pipe.ReleaseEventID<AscendC::HardEvent::V_S>(index_release);
    pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(scalar_publish);
}
