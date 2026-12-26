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
#include "contracts.h"
#include "positive_binary64.h"

namespace seismic_gain {
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer,
                                                   ledger::UbReuseEvent::V_MTE2, ledger::UbReuseEvent::V_MTE2, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarWriter,
                                                   ledger::UbAccessRole::VectorReader, ledger::UbReuseEvent::S_V,
                                                   ledger::UbReuseEvent::S_V, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorReader,
                                                   ledger::UbAccessRole::ScalarWriter, ledger::UbReuseEvent::V_S,
                                                   ledger::UbReuseEvent::V_S, true}));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter,
                                                   ledger::UbReuseEvent::MTE3_V, ledger::UbReuseEvent::MTE3_V, true}));
static_assert(ledger::ValidateUbPublishContract(ledger::kVectorWriteBeforeMte3Read));
static_assert(ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::ScalarReader, ledger::UbAccessRole::Mte2Writer,
                                                   ledger::UbReuseEvent::S_MTE2, ledger::UbReuseEvent::S_MTE2, true}));
static_assert(ledger::ValidateUbPipeCycleContract(ledger::kScalarWriteMte3ReadThenScalarReuse));
__aicore__ inline void seismic_time_power_gain_kernel(GM_ADDR input, GM_ADDR output, Tiling tiling)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kUbLiveBytes);
    auto input_local = storage.Get<float>();
    auto exponent_local = input_local[kTileElements];
    auto output_local = input_local[2 * kTileElements];
    AscendC::GlobalTensor<float> input_global;
    AscendC::GlobalTensor<float> output_global;
    input_global.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    output_global.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    for (std::uint64_t task = AscendC::GetBlockIdx(); task < tiling.total_tiles; task += tiling.blocks) {
        const auto row = task / tiling.tiles_per_row;
        const auto time_begin = (task % tiling.tiles_per_row) * kTileElements;
        const auto remaining = tiling.time - time_begin;
        const auto count = static_cast<std::uint32_t>(remaining < kTileElements ? remaining : kTileElements);
        const auto offset = row * tiling.time + time_begin;
        AscendC::DataCopyExtParams copy{1, count * kElementBytes, 0, 0, 0};
        // A vector tick spans 64 FP32 elements. Only the valid bytes move
        // between GM and UB. Zero the unused end of the final vector before DMA.
        constexpr std::uint32_t lanes = OgOpsKernel::VEC_TICK_FLOATS;
        static_assert(kTileElements % lanes == 0U);
        const auto vector_count = static_cast<std::uint32_t>(OgOpsKernel::AlignUp<lanes>(count));
        if (tiling.identity == 0U && count != vector_count) {
            AscendC::Duplicate(input_local[vector_count - lanes], 0.0F, lanes);
            const auto clear_event = pipe.FetchEventID(AscendC::HardEvent::V_MTE2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(clear_event);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(clear_event);
        }
        constexpr std::uint32_t block = kTransferAlignment / kElementBytes;
        const auto tail_pad = static_cast<std::uint8_t>((block - count % block) % block);
        AscendC::DataCopyPadExtParams<float> padding{true, 0, tail_pad, 0.0F};
        AscendC::DataCopyPad(input_local, input_global[offset], copy, padding);
        if (tiling.negative_view != 0) {
            const auto mte2_s_event = pipe.FetchEventID(AscendC::HardEvent::MTE2_S);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2_s_event);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2_s_event);
            auto input_bits = input_local.ReinterpretCast<std::uint32_t>();
            for (std::uint32_t lane = 0; lane < count; ++lane) {
                input_bits.SetValue(lane, input_bits.GetValue(lane) ^ kFp32SignBit);
            }
            const auto s_mte2_event = pipe.FetchEventID(AscendC::HardEvent::S_MTE2);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(s_mte2_event);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(s_mte2_event);
            const auto s_v_event = pipe.FetchEventID(AscendC::HardEvent::S_V);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(s_v_event);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(s_v_event);
        }
        if (tiling.identity != 0) {
            if (tiling.negative_view != 0) {
                const auto s_mte3_event = pipe.FetchEventID(AscendC::HardEvent::S_MTE3);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(s_mte3_event);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(s_mte3_event);
            }
            const auto mte2_mte3_event = pipe.FetchEventID(AscendC::HardEvent::MTE2_MTE3);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(mte2_mte3_event);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(mte2_mte3_event);
            AscendC::DataCopyPad(output_global[offset], input_local, copy);
            const auto mte3_mte2_event = pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_mte2_event);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_mte2_event);
            if (tiling.negative_view != 0) {
                const auto mte3_s_event = pipe.FetchEventID(AscendC::HardEvent::MTE3_S);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(mte3_s_event);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(mte3_s_event);
            }
            continue;
        }
        if (tiling.integer_power_mode != kGeneralPower) {
            const auto first_index = static_cast<float>(static_cast<std::int32_t>(time_begin));
            AscendC::CreateVecIndex(exponent_local, first_index, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(output_local, exponent_local, tiling.time_step, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(output_local, output_local, tiling.time_start, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            if (tiling.integer_power_mode == kSquarePower) {
                AscendC::Mul(output_local, output_local, output_local, vector_count);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            for (std::uint32_t lane = 0; lane < count; ++lane) {
                const auto time_bits = AddBits(tiling.t0_bits,
                                               MultiplyBits(IntegerBits(time_begin + lane), tiling.dt_bits));
                exponent_local.SetValue(lane, tiling.power * LogBits(time_bits));
            }
            for (std::uint32_t lane = count; lane < vector_count; ++lane) {
                exponent_local.SetValue(lane, 0.0F);
            }
            const auto s_v_event = pipe.FetchEventID(AscendC::HardEvent::S_V);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(s_v_event);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(s_v_event);
        }
        const auto mte2_v_event = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2_v_event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2_v_event);
        if (tiling.integer_power_mode == kGeneralPower) {
            AscendC::Exp(output_local, exponent_local, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Mul(output_local, input_local, output_local, vector_count);
        const auto v_mte2_event = pipe.FetchEventID(AscendC::HardEvent::V_MTE2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(v_mte2_event);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(v_mte2_event);
        const auto v_s_event = pipe.FetchEventID(AscendC::HardEvent::V_S);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(v_s_event);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(v_s_event);
        const auto v_mte3_event = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(v_mte3_event);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(v_mte3_event);
        AscendC::DataCopyPad(output_global[offset], output_local, copy);
        const auto mte3_v_event = pipe.FetchEventID(AscendC::HardEvent::MTE3_V);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3_v_event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3_v_event);
    }
}

} // namespace seismic_gain
