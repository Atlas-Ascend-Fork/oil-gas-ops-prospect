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

namespace ricker {
constexpr ledger::UbOverwriteContract kInputVectorReuse = {
    ledger::UbAccessRole::VectorReader, ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
    ledger::UbReuseEvent::V_MTE2, true};
constexpr ledger::UbOverwriteContract kInputScalarReuse = {
    ledger::UbAccessRole::ScalarReader, ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::S_MTE2,
    ledger::UbReuseEvent::S_MTE2, true};
constexpr ledger::UbOverwriteContract kPhaseScalarPublish = {
    ledger::UbAccessRole::ScalarWriter, ledger::UbAccessRole::VectorReader, ledger::UbReuseEvent::S_V,
    ledger::UbReuseEvent::S_V, true};
constexpr ledger::UbOverwriteContract kPhaseScalarReuse = {ledger::UbAccessRole::VectorReader,
                                                           ledger::UbAccessRole::ScalarWriter,
                                                           ledger::UbReuseEvent::V_S, ledger::UbReuseEvent::V_S, true};
constexpr ledger::UbOverwriteContract kOutputVectorReuse = {
    ledger::UbAccessRole::Mte3Reader, ledger::UbAccessRole::VectorWriter, ledger::UbReuseEvent::MTE3_V,
    ledger::UbReuseEvent::MTE3_V, true};
constexpr ledger::UbPublishContract kOutputPublish = {ledger::UbCopyRole::VectorWriter, ledger::UbCopyRole::Mte3Reader,
                                                      ledger::UbCopyEvent::V_MTE3, ledger::UbCopyEvent::V_MTE3, true};
static_assert(!ledger::ValidateUbOverwriteContract({ledger::UbAccessRole::VectorReader,
                                                    ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::MTE2_V,
                                                    ledger::UbReuseEvent::MTE2_V, true}));
static_assert(!ledger::ValidateUbPublishContract({ledger::UbCopyRole::VectorWriter, ledger::UbCopyRole::Mte3Reader,
                                                  ledger::UbCopyEvent::MTE3_V, ledger::UbCopyEvent::MTE3_V, true}));

union FloatBits {
    float value;
    std::uint32_t bits;
};

__aicore__ inline float ScaledPhase(std::uint32_t input_bits, const Tiling& tiling)
{
    const std::uint32_t exponent_field = (input_bits >> kMantissaBits) & kFloatExponentMask;
    std::uint64_t input_significand = input_bits & kFloatFractionMask;
    std::int32_t input_exponent = 1 - static_cast<int>(kExponentBias + kMantissaBits);
    if (exponent_field != 0) {
        input_significand |= kFloatHiddenBit;
        input_exponent = static_cast<int>(exponent_field) - static_cast<int>(kExponentBias + kMantissaBits);
    }
    if (input_significand != 0) {
        while (input_significand < kAlignedOne) {
            input_significand <<= 1;
            --input_exponent;
        }
    }
    std::int32_t common_exponent = input_exponent > tiling.center_exponent ? input_exponent : tiling.center_exponent;
    if (input_significand == 0)
        common_exponent = tiling.center_exponent;
    if (tiling.center_significand == 0)
        common_exponent = input_exponent;
    const std::int32_t input_shift = common_exponent - input_exponent;
    const std::int32_t center_shift = common_exponent - tiling.center_exponent;
    const std::uint64_t aligned_input = input_significand == 0 || input_shift >= 64 ? 0 :
                                                                                      input_significand >> input_shift;
    const std::uint64_t aligned_center = tiling.center_significand == 0 || center_shift >= 64 ?
                                             0 :
                                             tiling.center_significand >> center_shift;
    const std::int64_t signed_input = (input_bits >> kFloatSignShift) ? -static_cast<std::int64_t>(aligned_input) :
                                                                        static_cast<std::int64_t>(aligned_input);
    const std::int64_t signed_center = tiling.center_negative ? -static_cast<std::int64_t>(aligned_center) :
                                                                static_cast<std::int64_t>(aligned_center);
    const std::int64_t difference = signed_input - signed_center;
    if (difference == 0)
        return 0.0F;
    std::uint64_t magnitude = difference < 0 ? static_cast<std::uint64_t>(-difference) :
                                               static_cast<std::uint64_t>(difference);
    if (magnitude >= (kAlignedOne << 1)) {
        magnitude >>= 1;
        ++common_exponent;
    }
    while (magnitude < kAlignedOne) {
        magnitude <<= 1;
        --common_exponent;
    }
    std::uint32_t rounded = static_cast<std::uint32_t>(magnitude >> kRoundShift);
    const std::uint64_t residue = magnitude & kRoundMask;
    if (residue > kRoundHalf || (residue == kRoundHalf && (rounded & 1U)))
        ++rounded;
    if (rounded == (kFloatHiddenBit << 1)) {
        rounded >>= 1;
        ++common_exponent;
    }
    const int phase_exponent = common_exponent + kAlignedTopBit + tiling.frequency_exponent;
    if (phase_exponent < -126)
        return 0.0F;
    FloatBits mantissa;
    mantissa.bits = (kExponentBias << kMantissaBits) | (rounded & kFloatFractionMask);
    FloatBits scale;
    scale.bits = static_cast<std::uint32_t>(phase_exponent + kExponentBias) << kMantissaBits;
    return (mantissa.value * tiling.frequency_mantissa) * scale.value;
}

class Kernel {
public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, const Tiling& tiling)
    {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
        pipe.InitBuffer(storage, kLiveUbBytes);
        auto input_local = storage.Get<float>();
        // OPFORGE_UB_REUSE_OWNER: input_local prior=V next=MTE2
        static_assert(ledger::ValidateUbOverwriteContract(kInputVectorReuse));
        static_assert(ledger::ValidateUbOverwriteContract(kInputScalarReuse));
        auto phase = input_local[kTileElements];
        static_assert(ledger::ValidateUbOverwriteContract(kPhaseScalarPublish));
        static_assert(ledger::ValidateUbOverwriteContract(kPhaseScalarReuse));
        auto square = input_local[2 * kTileElements];
        auto result = input_local[3 * kTileElements];
        static_assert(ledger::ValidateUbOverwriteContract(kOutputVectorReuse));
        static_assert(ledger::ValidateUbPublishContract(kOutputPublish));
        AscendC::GlobalTensor<float> input_global;
        AscendC::GlobalTensor<float> output_global;
        input_global.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), tiling.elements);
        output_global.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), tiling.elements);
        for (std::uint64_t tile = AscendC::GetBlockIdx(); tile < tiling.tiles; tile += AscendC::GetBlockNum()) {
            const std::uint64_t offset = tile * kTileElements;
            const std::uint64_t remaining = tiling.elements - offset;
            const std::uint32_t count = remaining < kTileElements ? remaining : kTileElements;
            AscendC::DataCopyExtParams copy{1, count * kElementBytes, 0, 0, 0};
            // A vector tick spans 64 FP32 elements. Only the valid bytes move
            // between GM and UB. Zero the unused end of the final vector before DMA.
            constexpr std::uint32_t lanes = OgOpsKernel::VEC_TICK_FLOATS;
            static_assert(kTileElements % lanes == 0U);
            const auto vector_count = static_cast<std::uint32_t>(OgOpsKernel::AlignUp<lanes>(count));
            if (tiling.vector_phase && count != vector_count) {
                AscendC::Duplicate(input_local[vector_count - lanes], 0.0F, lanes);
                const auto clear_event = kEventId;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(clear_event);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(clear_event);
            }
            constexpr std::uint32_t block = kTransferAlignment / kElementBytes;
            const auto tail_pad = static_cast<std::uint8_t>((block - count % block) % block);
            AscendC::DataCopyPadExtParams<float> padding{true, 0, tail_pad, 0.0F};
            AscendC::DataCopyPad(input_local, input_global[offset], copy, padding);
            if (tiling.vector_phase) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(kEventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(kEventId);
                AscendC::Adds(phase, input_local, -tiling.center_high, vector_count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(phase, phase, -tiling.center_low, vector_count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(phase, phase, tiling.frequency_scale, vector_count);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(kEventId);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(kEventId);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(kEventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(kEventId);
                auto input_bits = input_local.ReinterpretCast<std::uint32_t>();
                for (std::uint32_t lane = 0; lane < count; ++lane) {
                    phase.SetValue(lane, ScaledPhase(input_bits.GetValue(lane), tiling));
                }
                for (std::uint32_t lane = count; lane < vector_count; ++lane) {
                    phase.SetValue(lane, 0.0F);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(kEventId);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(kEventId);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(kEventId);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(kEventId);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(square, phase, phase, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(result, square, -1.0F, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(result, result, vector_count);
            AscendC::Muls(square, square, -2.0F, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(square, square, 1.0F, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(result, square, result, vector_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(result, result, tiling.amplitude, vector_count);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kEventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kEventId);
            AscendC::DataCopyPad(output_global[offset], result, copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kEventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kEventId);
            if (!tiling.vector_phase) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(kEventId);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(kEventId);
            }
        }
    }
};
} // namespace ricker
