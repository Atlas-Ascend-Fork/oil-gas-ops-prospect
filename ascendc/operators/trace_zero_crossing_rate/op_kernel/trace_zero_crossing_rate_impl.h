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

#include "trace_zero_crossing_rate_contract.h"

namespace trace_zero_crossing_rate_impl {
namespace {

class TraceZeroCrossingRateKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR out, std::uint64_t rows, std::uint64_t cols, std::uint32_t blocks)
    {
        rows_ = rows;
        cols_ = cols;
        blocks_ = blocks;
        pair_count_ = cols_ > 0U ? cols_ - 1U : 0U;
        input_base_ = reinterpret_cast<__gm__ float*>(x);
        output_base_ = reinterpret_cast<__gm__ float*>(out);
        pipe_.InitBuffer(storage_, kUbBytes);
    }

    __aicore__ inline void Run()
    {
        if (rows_ == 0U || cols_ == 0U || blocks_ == 0U || AscendC::GetBlockIdx() >= blocks_) {
            return;
        }
        for (std::uint64_t row = AscendC::GetBlockIdx(); row < rows_; row += blocks_) {
            ProcessRow(row);
        }
    }

private:
    __aicore__ inline void PublishRate(std::uint64_t row, float rate)
    {
        auto all = storage_.Get<float>();
        auto result = all[0U * kTileElements];
        output_.SetGlobalBuffer(output_base_ + row, 1U);
        result.SetValue(0, rate);
        static_assert(ledger::ValidateUbPipeCycleContract(
            {ledger::UbAccessRole::ScalarWriter, ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::ScalarWriter,
             ledger::UbReuseEvent::S_MTE3, ledger::UbReuseEvent::MTE3_S, true}));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0U);
        const AscendC::DataCopyExtParams copy{1U, kElementBytes, 0U, 0U, 0U};
        AscendC::DataCopyPad(output_[0], result, copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0U);
        static_assert(ledger::ValidateGmPublicationContract({ledger::GmWritePath::Mte3, true, false, true}));
    }

    __aicore__ inline std::uint64_t FlushAccumulator(std::uint64_t row_total)
    {
        auto all = storage_.Get<float>();
        auto lane_counts = all[2U * kTileElements];
        auto reduced = all[5U * kTileElements];
        auto work = all[4U * kTileElements];
        AscendC::ReduceSum<float>(reduced, lane_counts, work, static_cast<std::int32_t>(kTileElements));
        AscendC::PipeBarrier<PIPE_V>();
        static_assert(
            ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorWriter, ledger::UbAccessRole::ScalarReader,
                                                 ledger::UbReuseEvent::V_S, ledger::UbReuseEvent::V_S, true}));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
        const auto chunk_value = reduced.GetValue(0);
        const auto chunk_count = static_cast<std::uint64_t>(
            AscendC::Cast<float, std::int32_t, AscendC::RoundMode::CAST_RINT>(chunk_value));
        static_assert(
            ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarReader, ledger::UbAccessRole::VectorWriter,
                                                 ledger::UbReuseEvent::S_V, ledger::UbReuseEvent::S_V, true}));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);
        AscendC::Duplicate(lane_counts, 0.0F, kTileElements);
        AscendC::PipeBarrier<PIPE_V>();
        return row_total + chunk_count;
    }

    __aicore__ inline void ProcessRow(std::uint64_t row)
    {
        if (pair_count_ == 0U) {
            PublishRate(row, 0.0F);
            return;
        }

        auto all = storage_.Get<float>();
        auto x0 = all[0U * kTileElements];
        auto x1 = all[1U * kTileElements];
        auto lane_counts = all[2U * kTileElements];
        auto ones = all[3U * kTileElements];
        auto work = all[4U * kTileElements];
        auto reduced = all[5U * kTileElements];
        auto masks = storage_.Get<std::uint8_t>();
        auto negative0 = masks[kMaskOffset];
        auto negative1 = masks[kMaskOffset + kMaskPlaneBytes];

        input_.SetGlobalBuffer(input_base_ + row * cols_, cols_);
        AscendC::Duplicate(lane_counts, 0.0F, kTileElements);
        AscendC::Duplicate(ones, 1.0F, kTileElements);
        AscendC::PipeBarrier<PIPE_V>();

        std::uint64_t row_total = 0U;
        std::uint64_t unflushed = 0U;
        for (std::uint64_t offset = 0U; offset < pair_count_; offset += kTileElements) {
            const auto remaining = pair_count_ - offset;
            const auto valid_count = static_cast<std::uint32_t>(remaining < kTileElements ? remaining : kTileElements);
            const std::uint32_t compare_count = (valid_count + kCompareAlignment - 1U) / kCompareAlignment *
                                                kCompareAlignment;

            if (valid_count != compare_count) {
                AscendC::Duplicate(x0, 0.0F, compare_count);
                AscendC::Duplicate(x1, 0.0F, compare_count);
                AscendC::PipeBarrier<PIPE_V>();
                static_assert(ledger::ValidateUbOverwriteContract(
                    {ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
                     ledger::UbReuseEvent::V_MTE2, true}));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
            }

            const AscendC::DataCopyExtParams copy{1U, valid_count * kElementBytes, 0U, 0U, 0U};
            const auto copy_padding = (kAlignmentElements - valid_count % kAlignmentElements) % kAlignmentElements;
            const AscendC::DataCopyPadExtParams<float> padding{copy_padding != 0U, 0U,
                                                               static_cast<std::uint8_t>(copy_padding), 0.0F};
            AscendC::DataCopyPad(x0, input_[offset], copy, padding);
            AscendC::DataCopyPad(x1, input_[offset + 1U], copy, padding);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);

            AscendC::Compares(negative0, x0, 0.0F, AscendC::CMPMODE::LT, compare_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compares(negative1, x1, 0.0F, AscendC::CMPMODE::LT, compare_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(x1, 0.0F, compare_count);
            AscendC::PipeBarrier<PIPE_V>();

            // XOR of the sign predicates: s0 ? !s1 : s1.
            AscendC::Select(reduced, negative1, ones, 0.0F, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, compare_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(work, negative1, x1, 1.0F, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, compare_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(x0, negative0, work, reduced, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, compare_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(lane_counts, lane_counts, x0, compare_count);
            AscendC::PipeBarrier<PIPE_V>();
            static_assert(ledger::ValidateUbOverwriteContract(
                {ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
                 ledger::UbReuseEvent::V_MTE2, true}));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);

            if (unflushed > kExactAccumulationLimit - valid_count) {
                row_total = FlushAccumulator(row_total);
                unflushed = 0U;
            }
            unflushed += valid_count;
        }

        if (unflushed != 0U) {
            row_total = FlushAccumulator(row_total);
        }
        // AICore scalar Cast only implements float-to-int32/half on dav-2201.
        // Convert both exact integers through the public Level-2 Vector Cast.
        auto final_counts = work.ReinterpretCast<std::int32_t>();
        final_counts.SetValue(0, static_cast<std::int32_t>(row_total));
        final_counts.SetValue(1, static_cast<std::int32_t>(pair_count_));
        static_assert(
            ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarWriter, ledger::UbAccessRole::VectorReader,
                                                 ledger::UbReuseEvent::S_V, ledger::UbReuseEvent::S_V, true}));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);
        AscendC::Cast(reduced, final_counts, AscendC::RoundMode::CAST_RINT, 2U);
        static_assert(
            ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorWriter, ledger::UbAccessRole::ScalarReader,
                                                 ledger::UbReuseEvent::V_S, ledger::UbReuseEvent::V_S, true}));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
        const auto rate = reduced.GetValue(0) / reduced.GetValue(1);
        PublishRate(row, rate);
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage_;
    AscendC::GlobalTensor<float> input_;
    AscendC::GlobalTensor<float> output_;
    __gm__ float* input_base_ = nullptr;
    __gm__ float* output_base_ = nullptr;
    std::uint64_t rows_ = 0U;
    std::uint64_t cols_ = 0U;
    std::uint64_t pair_count_ = 0U;
    std::uint32_t blocks_ = 0U;
};

} // namespace
} // namespace trace_zero_crossing_rate_impl

__aicore__ inline void trace_zero_crossing_rate_kernel(GM_ADDR x, GM_ADDR out, std::uint64_t rows, std::uint64_t cols,
                                                       std::uint32_t blocks)
{
    trace_zero_crossing_rate_impl::TraceZeroCrossingRateKernel kernel;
    kernel.Init(x, out, rows, cols, blocks);
    kernel.Run();
}
