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
#include "local_peak_mask1d_contract.h"

namespace local_peak {

namespace {
constexpr ledger::UbOverwriteContract kInputReuse = {ledger::UbAccessRole::VectorReader,
                                                     ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
                                                     ledger::UbReuseEvent::V_MTE2, true};
constexpr ledger::UbOverwriteContract kOutputReuse = {ledger::UbAccessRole::Mte3Reader,
                                                      ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::MTE3_V,
                                                      ledger::UbReuseEvent::MTE3_V, true};
constexpr ledger::UbPublishContract kOutputPublish = {ledger::UbCopyRole::VectorWriter, ledger::UbCopyRole::Mte3Reader,
                                                      ledger::UbCopyEvent::V_MTE3, ledger::UbCopyEvent::V_MTE3, true};
} // namespace

class LocalPeakMask1dKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR out, std::uint64_t rows, std::uint64_t cols)
    {
        rows_ = rows;
        cols_ = cols;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ std::uint8_t*>(out));
        pipe_.InitBuffer(storage_, kUbBytes);
    }

    __aicore__ inline void Run()
    {
        auto arena = storage_.Get<std::uint8_t>();
        auto left = arena[kLeftOffset].ReinterpretCast<float>();
        auto center = arena[kCenterOffset].ReinterpretCast<float>();
        auto right = arena[kRightOffset].ReinterpretCast<float>();
        auto mask_l = arena[kMaskLOffset];
        auto mask_r = arena[kMaskROffset];
        auto ones = arena[kOnesOffset].ReinterpretCast<half>();
        auto selected = arena[kSelectedOffset].ReinterpretCast<half>();
        auto out_local = arena[kOutputOffset];

        // Endpoints are always false. Publish them before reusing the UB
        // output plane for interior masks. No host-side memset is required.
        auto zeros = out_local.ReinterpretCast<std::uint16_t>();
        AscendC::Duplicate(zeros, static_cast<std::uint16_t>(0), kAlignmentBytes / sizeof(std::uint16_t));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kEventVecToMte3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kEventVecToMte3);
        const AscendC::DataCopyExtParams edge{1U, 1U, 0U, 0U, 0U};
        for (std::uint64_t row = AscendC::GetBlockIdx(); row < rows_; row += AscendC::GetBlockNum()) {
            AscendC::DataCopyPad(output_[row * cols_], out_local, edge);
            if (cols_ > 1U) {
                AscendC::DataCopyPad(output_[(row + 1U) * cols_ - 1U], out_local, edge);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kEventMte3ToVec);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kEventMte3ToVec);
        if (cols_ < 3U) {
            return;
        }
        AscendC::Duplicate(ones, static_cast<half>(1.0F), kTileElements);
        AscendC::PipeBarrier<PIPE_V>();
        const std::uint64_t interior = cols_ - 2U;
        const std::uint64_t tiles_per_row = (interior + kTileElements - 1U) / kTileElements;
        const std::uint64_t total_tiles = rows_ * tiles_per_row;
        const std::uint64_t blocks = AscendC::GetBlockNum();

        for (std::uint64_t tile = AscendC::GetBlockIdx(); tile < total_tiles; tile += blocks) {
            const std::uint64_t row = tile / tiles_per_row;
            const std::uint64_t local = tile - row * tiles_per_row;
            const std::uint64_t base_col = 1U + local * kTileElements; // first interior column of this tile
            const std::uint64_t remaining = interior - local * kTileElements;
            const std::uint32_t count = static_cast<std::uint32_t>(remaining < kTileElements ? remaining :
                                                                                               kTileElements);
            // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: mirror the host-only
            // CompareExtent helper inside AICore: round count up to one 64-lane compare repeat.
            const std::uint32_t compute = (count + kCompareElements - 1U) / kCompareElements * kCompareElements;
            const std::uint64_t row_base = row * cols_;

            const AscendC::DataCopyExtParams copy{1U, static_cast<std::uint32_t>(count) * kElementBytes, 0U, 0U, 0U};
            const AscendC::DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};

            static_assert(ledger::ValidateUbOverwriteContract(kInputReuse));
            // left/center/right are read by the vector unit below, then overwritten by MTE2 next tile.
            // OPFORGE_UB_REUSE_OWNER: left/center/right prior=V next=MTE2
            AscendC::DataCopyPad(left, input_[row_base + base_col - 1U], copy, pad);
            AscendC::DataCopyPad(center, input_[row_base + base_col], copy, pad);
            AscendC::DataCopyPad(right, input_[row_base + base_col + 1U], copy, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(kEventMte2ToVec);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(kEventMte2ToVec);

            AscendC::Compare(mask_l, center, left, AscendC::CMPMODE::GT, compute);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(mask_r, center, right, AscendC::CMPMODE::GT, compute);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(mask_l.ReinterpretCast<std::uint16_t>(), mask_l.ReinterpretCast<std::uint16_t>(),
                         mask_r.ReinterpretCast<std::uint16_t>(), compute / 16U);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(selected, mask_l, ones, static_cast<half>(0.0F), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                            compute);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out_local, selected, AscendC::RoundMode::CAST_NONE, compute);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(kEventVecToMte2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(kEventVecToMte2);
            static_assert(ledger::ValidateUbPublishContract(kOutputPublish));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kEventVecToMte3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kEventVecToMte3);
            const AscendC::DataCopyExtParams out_copy{1U, count, 0U, 0U, 0U};
            AscendC::DataCopyPad(output_[row_base + base_col], out_local, out_copy);
            static_assert(ledger::ValidateUbOverwriteContract(kOutputReuse));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kEventMte3ToVec);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kEventMte3ToVec);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage_;
    AscendC::GlobalTensor<float> input_;
    AscendC::GlobalTensor<std::uint8_t> output_;
    std::uint64_t rows_ = 0U;
    std::uint64_t cols_ = 0U;
};

} // namespace local_peak

__aicore__ inline void local_peak_mask1d_kernel(GM_ADDR x, GM_ADDR out, std::uint64_t rows, std::uint64_t cols)
{
    local_peak::LocalPeakMask1dKernel kernel;
    kernel.Init(x, out, rows, cols);
    kernel.Run();
}
