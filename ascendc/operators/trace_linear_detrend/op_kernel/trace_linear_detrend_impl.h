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

#include "trace_linear_detrend_contract.h"

namespace trace_linear_detrend_impl {
namespace {

class TraceLinearDetrendKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, std::uint64_t rows, std::uint64_t cols, std::uint32_t blocks,
                                float center, float inverse_centered_square_sum)
    {
        rows_ = rows;
        cols_ = cols;
        blocks_ = blocks;
        center_ = center;
        inverse_centered_square_sum_ = inverse_centered_square_sum;
        input_base_ = reinterpret_cast<__gm__ float*>(x);
        output_base_ = reinterpret_cast<__gm__ float*>(y);
        // The single VECCALC owner and every plane offset are declared in
        // trace_linear_detrend_contract.h.
        pipe_.InitBuffer(storage_, kUbBytes);
    }

    __aicore__ inline void Run()
    {
        if (rows_ == 0U || cols_ == 0U || blocks_ == 0U || AscendC::GetBlockIdx() >= blocks_) {
            return;
        }
        if (cols_ <= 2U) {
            ZeroResidualPath();
            return;
        }
        for (std::uint64_t row = AscendC::GetBlockIdx(); row < rows_; row += blocks_) {
            ProcessRow(row);
        }
    }

private:
    __aicore__ inline void ZeroResidualPath()
    {
        auto all = storage_.Get<float>();
        auto x = all[0U * kTileElements];
        auto product = all[2U * kTileElements];
        auto reduced = all[3U * kTileElements];
        auto residual = all[5U * kTileElements];
        auto work = all[5U * kTileElements];
        const std::uint32_t valid_count = static_cast<std::uint32_t>(cols_);
        // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: host-only constexpr helpers are
        // mirrored locally at the real device call sites.
        const std::uint32_t count = (valid_count + kAlignmentElements - 1U) / kAlignmentElements * kAlignmentElements;
        const std::uint32_t padding_count = count - valid_count;
        const std::uint32_t copy_bytes = static_cast<std::uint32_t>(cols_ * kElementBytes);
        const AscendC::DataCopyExtParams copy{1U, copy_bytes, 0U, 0U, 0U};
        const AscendC::DataCopyPadExtParams<float> padding{true, 0U, static_cast<std::uint8_t>(padding_count), 0.0F};
        for (std::uint64_t row = AscendC::GetBlockIdx(); row < rows_; row += blocks_) {
            input_.SetGlobalBuffer(input_base_ + row * cols_, cols_);
            output_.SetGlobalBuffer(output_base_ + row * cols_, cols_);
            AscendC::DataCopyPad(x, input_[0], copy, padding);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);

            AscendC::ReduceSum<float>(reduced, x, work, static_cast<std::int32_t>(count));
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
            const float tile_sum_x = reduced.GetValue(0);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);
            ValidateTile(x, count, tile_sum_x, 0.0F, product, reduced, work);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);

            AscendC::Duplicate(residual, 0.0F, kAlignmentElements);
            AscendC::PipeBarrier<PIPE_V>();
            static_assert(
                ledger::ValidateUbPublishContract({ledger::UbCopyRole::VectorWriter, ledger::UbCopyRole::Mte3Reader,
                                                   ledger::UbCopyEvent::V_MTE3, ledger::UbCopyEvent::V_MTE3, true}));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopyPad(output_[0], residual, copy);
            static_assert(ledger::ValidateUbOverwriteContract(
                {ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::MTE3_V,
                 ledger::UbReuseEvent::MTE3_V, true}));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0U);
        }
    }

    __aicore__ inline void ProcessRow(std::uint64_t row)
    {
        auto all = storage_.Get<float>();
        auto x = all[0U * kTileElements];
        auto u = all[1U * kTileElements];
        auto product = all[2U * kTileElements];
        auto reduced = all[3U * kTileElements];
        auto residual = all[4U * kTileElements];
        auto work = all[5U * kTileElements];
        // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: dav-2201 AICore accepts
        // signed int32_t to float; T <= 2^24 makes this narrowing exact.
        const std::int32_t column_count_i = static_cast<std::int32_t>(cols_);
        const float column_count = static_cast<float>(column_count_i);

        input_.SetGlobalBuffer(input_base_ + row * cols_, cols_);
        output_.SetGlobalBuffer(output_base_ + row * cols_, cols_);

        float total_x = 0.0F;
        float compensation_x = 0.0F;
        float total_ux = 0.0F;
        float compensation_ux = 0.0F;

        // Pass 1: close each tile before carrying only compensated scalar totals.
        for (std::int32_t offset = 0; offset < column_count_i; offset += static_cast<std::int32_t>(kTileElements)) {
            const std::uint32_t remaining = static_cast<std::uint32_t>(column_count_i - offset);
            const std::uint32_t valid_count = remaining < kTileElements ? remaining : kTileElements;
            // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: mirrors the host-only
            // RoundUpToAlignment contract for the 32-byte DataCopyPad endpoint.
            const std::uint32_t count = (valid_count + kAlignmentElements - 1U) / kAlignmentElements *
                                        kAlignmentElements;
            const AscendC::DataCopyExtParams copy{1U, valid_count * kElementBytes, 0U, 0U, 0U};
            // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: mirrors the checked host-only
            // TailPaddingElements formula at the real device call site.
            const std::uint32_t padding_count = count - valid_count;
            const AscendC::DataCopyPadExtParams<float> padding{true, 0U, static_cast<std::uint8_t>(padding_count),
                                                               0.0F};
            static_assert(ledger::ValidateUbOverwriteContract(
                {ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
                 ledger::UbReuseEvent::V_MTE2, true}));
            AscendC::DataCopyPad(x, input_[offset], copy, padding);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);

            const float first_index = static_cast<float>(offset) - center_;
            static_assert(ledger::ValidateUbOverwriteContract(
                {ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::ScalarWriter, ledger::UbReuseEvent::V_S,
                 ledger::UbReuseEvent::V_S, true}));
            AscendC::CreateVecIndex(u, first_index, count);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);

            AscendC::Mul(product, u, x, count);
            AscendC::ReduceSum<float>(reduced, x, work, static_cast<std::int32_t>(count));
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
            const float tile_sum_x = reduced.GetValue(0);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);
            CompensatedAdd(total_x, compensation_x, tile_sum_x);

            AscendC::ReduceSum<float>(reduced, product, work, static_cast<std::int32_t>(count));
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
            const float tile_sum_ux = reduced.GetValue(0);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);
            CompensatedAdd(total_ux, compensation_ux, tile_sum_ux);

            // Release x to the next MTE2 overwrite and u to the next
            // CreateVecIndex scalar write.
            ValidateTile(x, count, tile_sum_x, tile_sum_ux, product, reduced, work);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
        }

        const float mean = total_x / column_count;
        const float slope = total_ux * inverse_centered_square_sum_;

        // Pass 2: residual = x - mean - slope * (t - (T-1)/2).
        for (std::int32_t offset = 0; offset < column_count_i; offset += static_cast<std::int32_t>(kTileElements)) {
            const std::uint32_t remaining = static_cast<std::uint32_t>(column_count_i - offset);
            const std::uint32_t valid_count = remaining < kTileElements ? remaining : kTileElements;
            // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: mirrors the host-only
            // RoundUpToAlignment contract for the 32-byte DataCopyPad endpoint.
            const std::uint32_t count = (valid_count + kAlignmentElements - 1U) / kAlignmentElements *
                                        kAlignmentElements;
            const AscendC::DataCopyExtParams copy{1U, valid_count * kElementBytes, 0U, 0U, 0U};
            // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: mirrors the checked host-only
            // TailPaddingElements formula at the real device call site.
            const std::uint32_t padding_count = count - valid_count;
            const AscendC::DataCopyPadExtParams<float> padding{true, 0U, static_cast<std::uint8_t>(padding_count),
                                                               0.0F};
            static_assert(ledger::ValidateUbOverwriteContract(
                {ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
                 ledger::UbReuseEvent::V_MTE2, true}));
            AscendC::DataCopyPad(x, input_[offset], copy, padding);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0U);

            const float first_index = static_cast<float>(offset) - center_;
            static_assert(ledger::ValidateUbOverwriteContract(
                {ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::ScalarWriter, ledger::UbReuseEvent::V_S,
                 ledger::UbReuseEvent::V_S, true}));
            AscendC::CreateVecIndex(u, first_index, count);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);

            AscendC::Muls(u, u, slope, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(residual, x, u, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(residual, residual, -mean, count);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
            static_assert(
                ledger::ValidateUbPublishContract({ledger::UbCopyRole::VectorWriter, ledger::UbCopyRole::Mte3Reader,
                                                   ledger::UbCopyEvent::V_MTE3, ledger::UbCopyEvent::V_MTE3, true}));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0U);
            AscendC::DataCopyPad(output_[offset], residual, copy);
            static_assert(ledger::ValidateUbOverwriteContract(
                {ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::MTE3_V,
                 ledger::UbReuseEvent::MTE3_V, true}));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0U);
        }
    }

    __aicore__ inline static void CompensatedAdd(float& total, float& compensation, float value)
    {
        const float corrected = value - compensation;
        const float updated = total + corrected;
        compensation = (updated - total) - corrected;
        total = updated;
    }

    __aicore__ inline static void ValidateTile(const AscendC::LocalTensor<float>& x, std::uint32_t count, float sum_x,
                                               float sum_ux, const AscendC::LocalTensor<float>& product,
                                               const AscendC::LocalTensor<float>& reduced,
                                               const AscendC::LocalTensor<float>& work)
    {
        AscendC::Abs(product, x, static_cast<std::int32_t>(count));
        AscendC::ReduceMax(reduced, product, work, static_cast<std::int32_t>(count));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0U);
        const float max_abs = reduced.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0U);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0U);
        // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: mirrors the host-only checked
        // predicate at the real device consumer.
        if (!(max_abs >= 0.0F && max_abs <= kInputAbsLimit && sum_x >= -kFiniteScalarLimit &&
              sum_x <= kFiniteScalarLimit && sum_ux >= -kFiniteScalarLimit && sum_ux <= kFiniteScalarLimit)) {
            AscendC::Trap();
        }
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage_;
    AscendC::GlobalTensor<float> input_;
    AscendC::GlobalTensor<float> output_;
    __gm__ float* input_base_ = nullptr;
    __gm__ float* output_base_ = nullptr;
    std::uint64_t rows_ = 0U;
    std::uint64_t cols_ = 0U;
    std::uint32_t blocks_ = 0U;
    float center_ = 0.0F;
    float inverse_centered_square_sum_ = 0.0F;
};

} // namespace
} // namespace trace_linear_detrend_impl

__aicore__ inline void trace_linear_detrend_kernel(GM_ADDR x, GM_ADDR y, std::uint64_t rows, std::uint64_t cols,
                                                   std::uint32_t blocks, float center,
                                                   float inverse_centered_square_sum)
{
    trace_linear_detrend_impl::TraceLinearDetrendKernel kernel;
    kernel.Init(x, y, rows, cols, blocks, center, inverse_centered_square_sum);
    kernel.Run();
}
