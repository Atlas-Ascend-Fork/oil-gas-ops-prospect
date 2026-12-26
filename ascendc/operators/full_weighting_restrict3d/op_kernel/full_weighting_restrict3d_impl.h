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
#include "og_elementwise_kernel.h"

#include "contract.h"

namespace fwr {
namespace {

constexpr std::uint32_t kEventId = 0U;
static_assert(kMaxTileWidth % OgOpsKernel::VEC_TICK_FLOATS == 0U);

__aicore__ inline std::uint32_t MinDevice(std::uint32_t lhs, std::uint32_t rhs) { return lhs < rhs ? lhs : rhs; }

__aicore__ inline std::uint32_t PeriodicIndexDevice(std::uint32_t center, std::int32_t shift, std::uint32_t extent)
{
    const std::int64_t raw = static_cast<std::int64_t>(center) * 2 + shift;
    const std::int64_t wrapped = raw < 0 ? raw + static_cast<std::int64_t>(extent) : raw;
    return static_cast<std::uint32_t>(wrapped >= 0 && wrapped < static_cast<std::int64_t>(extent) ? wrapped : 0);
}

__aicore__ inline float AxisWeight(std::int32_t shift) { return shift == 0 ? 2.0F : 1.0F; }

class FullWeightingRestrict3dKernel {
public:
    __aicore__ inline void Init(GM_ADDR fine, GM_ADDR output, const ShapePlan& plan)
    {
        plan_ = plan;
        block_begin_ = static_cast<std::uint32_t>(AscendC::GetBlockIdx()) * plan_.block_rows;
        const std::uint32_t remaining = block_begin_ < plan_.rows ? plan_.rows - block_begin_ : 0U;
        block_count_ = MinDevice(remaining, plan_.block_rows);

        fine_.SetGlobalBuffer((__gm__ float*)fine);
        output_.SetGlobalBuffer((__gm__ float*)output);

        pipe_.InitBuffer(row_buf_, kRowBytes);
        pipe_.InitBuffer(left_buf_, kVectorBytes);
        pipe_.InitBuffer(center_buf_, kVectorBytes);
        pipe_.InitBuffer(right_buf_, kVectorBytes);
        pipe_.InitBuffer(temp_buf_, kVectorBytes);
        pipe_.InitBuffer(acc_buf_, kVectorBytes);
        pipe_.InitBuffer(left_offset_buf_, kVectorBytes);
        pipe_.InitBuffer(center_offset_buf_, kVectorBytes);
        pipe_.InitBuffer(right_offset_buf_, kVectorBytes);

        row_ = row_buf_.Get<float>();
        left_ = left_buf_.Get<float>();
        center_ = center_buf_.Get<float>();
        right_ = right_buf_.Get<float>();
        temp_ = temp_buf_.Get<float>();
        acc_ = acc_buf_.Get<float>();
        left_offsets_ = left_offset_buf_.Get<std::uint32_t>();
        center_offsets_ = center_offset_buf_.Get<std::uint32_t>();
        right_offsets_ = right_offset_buf_.Get<std::uint32_t>();
    }

    __aicore__ inline void Run()
    {
        const std::uint64_t rows_per_batch = static_cast<std::uint64_t>(plan_.depth) *
                                             static_cast<std::uint64_t>(plan_.height);
        for (std::uint32_t local_row = 0U; local_row < block_count_; ++local_row) {
            const std::uint32_t global_row = block_begin_ + local_row;
            const std::uint32_t batch_index = static_cast<std::uint32_t>(global_row / rows_per_batch);
            const std::uint32_t rem = static_cast<std::uint32_t>(global_row - static_cast<std::uint64_t>(batch_index) *
                                                                                  rows_per_batch);
            const std::uint32_t depth_index = rem / plan_.height;
            const std::uint32_t height_index = rem - depth_index * plan_.height;
            ProcessOutputRow(batch_index, depth_index, height_index, global_row);
        }
    }

private:
    __aicore__ inline void ProcessOutputRow(std::uint32_t batch_index, std::uint32_t depth_index,
                                            std::uint32_t height_index, std::uint32_t global_row)
    {
        for (std::uint32_t width_begin = 0U; width_begin < plan_.width; width_begin += plan_.tile_width) {
            const std::uint32_t remaining = plan_.width - width_begin;
            const std::uint32_t tile_width = MinDevice(remaining, plan_.tile_width);
            const bool first_tile = width_begin == 0U;
            ProcessTile(batch_index, depth_index, height_index, global_row, width_begin, tile_width, first_tile);
        }
    }

    __aicore__ inline void ProcessTile(std::uint32_t batch_index, std::uint32_t depth_index, std::uint32_t height_index,
                                       std::uint32_t global_row, std::uint32_t width_begin, std::uint32_t tile_width,
                                       bool first_tile)
    {
        const auto tile_span = static_cast<std::uint32_t>(
            OgOpsKernel::AlignUp<OgOpsKernel::VEC_TICK_FLOATS>(tile_width));
        PrepareOffsets(tile_width, tile_span, first_tile);
        static_assert(ledger::ValidateUbOverwriteContract(kOffsetScalarBeforeVector));
        static_assert(ledger::ValidateUbPipeCycleContract(kOffsetCycle));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(kEventId);

        AscendC::Duplicate(acc_, 0.0F, tile_span);
        AscendC::PipeBarrier<PIPE_V>();

        for (std::int32_t depth_shift = -1; depth_shift <= 1; ++depth_shift) {
            const std::uint32_t fine_depth = PeriodicIndexDevice(depth_index, depth_shift, plan_.fine_depth);
            const float depth_weight = AxisWeight(depth_shift);
            for (std::int32_t height_shift = -1; height_shift <= 1; ++height_shift) {
                const std::uint32_t fine_height = PeriodicIndexDevice(height_index, height_shift, plan_.fine_height);
                const float coefficient = depth_weight * AxisWeight(height_shift) / 64.0F;
                const std::uint32_t source_row = static_cast<std::uint32_t>(
                    ((static_cast<std::uint64_t>(batch_index) * plan_.fine_depth + fine_depth) * plan_.fine_height +
                     fine_height) *
                    plan_.fine_width);
                LoadAndGather(source_row, width_begin, tile_width, tile_span, first_tile);
                AccumulateWeightedRow(coefficient, tile_span);
            }
        }

        static_assert(ledger::ValidateUbOverwriteContract(kOffsetVectorBeforeScalar));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(kEventId);
        PublishTile(global_row, width_begin, tile_width);
    }

    __aicore__ inline void PrepareOffsets(std::uint32_t tile_width, std::uint32_t tile_span, bool first_tile)
    {
        const std::uint32_t wrap = 2U * tile_span;
        for (std::uint32_t lane = 0U; lane < tile_width; ++lane) {
            // Only the left neighbor of the first even center wraps. The
            // last even center's right neighbor is still in the fine row.
            const std::uint32_t center = 2U * lane + (first_tile ? 0U : 1U);
            const std::uint32_t left = center == 0U ? wrap : center - 1U;
            left_offsets_.SetValue(lane, left * sizeof(float));
            center_offsets_.SetValue(lane, center * sizeof(float));
            right_offsets_.SetValue(lane, (center + 1U) * sizeof(float));
        }
        // Inactive lanes gather an initialized value from the local row.
        for (std::uint32_t lane = tile_width; lane < tile_span; ++lane) {
            left_offsets_.SetValue(lane, 0U);
            center_offsets_.SetValue(lane, 0U);
            right_offsets_.SetValue(lane, 0U);
        }
    }

    __aicore__ inline void LoadAndGather(std::uint32_t source_row, std::uint32_t width_begin, std::uint32_t tile_width,
                                         std::uint32_t tile_span, bool first_tile)
    {
        static_assert(ledger::ValidateUbOverwriteContract(kRowVectorBeforeMte2));
        static_assert(ledger::ValidateUbPipeCycleContract(kRowCycle));

        const std::uint32_t source_begin = first_tile ? 0U : width_begin * 2U - 1U;
        const std::uint32_t source_elements = first_tile ? tile_width * 2U : tile_width * 2U + 1U;
        const AscendC::DataCopyExtParams row_copy{1U, source_elements * static_cast<std::uint32_t>(sizeof(float)), 0U,
                                                  0U, 0U};
        const AscendC::DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0F};
        AscendC::DataCopyPad(row_, fine_[source_row + source_begin], row_copy, padding);

        if (first_tile) {
            const std::uint32_t wrap_source = source_row + plan_.fine_width - 1U;
            const AscendC::DataCopyExtParams wrap_copy{1U, static_cast<std::uint32_t>(sizeof(float)), 0U, 0U, 0U};
            AscendC::DataCopyPad(row_[tile_span * 2U], fine_[wrap_source], wrap_copy, padding);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(kEventId);

        AscendC::Gather(left_, row_, left_offsets_, 0U, tile_span);
        AscendC::Gather(center_, row_, center_offsets_, 0U, tile_span);
        AscendC::Gather(right_, row_, right_offsets_, 0U, tile_span);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(kEventId);
    }

    __aicore__ inline void AccumulateWeightedRow(float coefficient, std::uint32_t tile_span)
    {
        AscendC::Muls(temp_, center_, 2.0F, tile_span);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(temp_, temp_, left_, tile_span);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(temp_, temp_, right_, tile_span);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(temp_, temp_, coefficient, tile_span);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(acc_, acc_, temp_, tile_span);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PublishTile(std::uint32_t global_row, std::uint32_t width_begin, std::uint32_t tile_width)
    {
        const std::uint32_t bytes = tile_width * static_cast<std::uint32_t>(sizeof(float));
        static_assert(ledger::ValidateGmPublicationContract(kOutputGmPublication));
        static_assert(ledger::ValidateUbOverwriteContract(kAccumulatorMte3BeforeVector));
        static_assert(ledger::ValidateUbPipeCycleContract(kAccumulatorCycle));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kEventId);
        const AscendC::DataCopyExtParams output_copy{1U, bytes, 0U, 0U, 0U};
        AscendC::DataCopyPad(
            output_[static_cast<std::uint32_t>(static_cast<std::uint64_t>(global_row) * plan_.width + width_begin)],
            acc_, output_copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kEventId);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> left_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> center_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> right_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> temp_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acc_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> left_offset_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> center_offset_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> right_offset_buf_;

    AscendC::GlobalTensor<float> fine_;
    AscendC::GlobalTensor<float> output_;

    AscendC::LocalTensor<float> row_;
    AscendC::LocalTensor<float> left_;
    AscendC::LocalTensor<float> center_;
    AscendC::LocalTensor<float> right_;
    AscendC::LocalTensor<float> temp_;
    AscendC::LocalTensor<float> acc_;
    AscendC::LocalTensor<std::uint32_t> left_offsets_;
    AscendC::LocalTensor<std::uint32_t> center_offsets_;
    AscendC::LocalTensor<std::uint32_t> right_offsets_;

    ShapePlan plan_{};
    std::uint32_t block_begin_ = 0U;
    std::uint32_t block_count_ = 0U;
};

} // namespace
} // namespace fwr
