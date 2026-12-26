// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
/**
 * Single-level 1-D Haar wavelet decomposition:
 *   u_i = x[2i], v_i = x[min(2i+1, T-1)]
 *   a_i = (u_i + v_i) / sqrt(2),  d_i = (u_i - v_i) / sqrt(2)
 *
 * Dataflow (one AIV kernel launch):
 *   MTE2 contiguous pair window -> GatherMask even/odd deinterleave (V)
 *   -> Add/Sub -> scale by 1/sqrt(2) -> MTE3 store to a and d.
 * Odd-length rows append one duplicated-sample pair (a = sqrt2*x[T-1], d = 0).
 */

#include <algorithm>
#include <cstdint>

#include "kernel_operator.h"

#include "haar_dwt1d_contract.h"
#include "haar_dwt1d_tiling.h"

namespace haar {

class HaarDwt1dKernel {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR outA, GM_ADDR outD, const HaarDwt1dTiling& tiling)
    {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
        pipe.InitBuffer(storage, kLiveUbBytes);
        auto base = storage.Get<float>();
        auto xLocal = base; // 2 * kPairTile floats
        auto evenLocal = base[2U * kPairTile];
        auto oddLocal = base[3U * kPairTile];
        auto aLocal = base[4U * kPairTile];
        auto dLocal = base[5U * kPairTile];

        AscendC::GlobalTensor<float> xGm;
        AscendC::GlobalTensor<float> aGm;
        AscendC::GlobalTensor<float> dGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), tiling.batch * tiling.rowLen);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outA), tiling.totalOut);
        dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outD), tiling.totalOut);

        const std::uint64_t start = static_cast<std::uint64_t>(AscendC::GetBlockIdx()) * tiling.blockFactor;
        if (start >= tiling.totalOut) {
            return;
        }
        const std::uint64_t remaining = tiling.totalOut - start;
        const std::uint64_t count = remaining < tiling.blockFactor ? remaining : tiling.blockFactor;
        std::uint64_t processed = 0U;
        while (processed < count) {
            const std::uint64_t pair = start + processed;
            const std::uint64_t left = count - processed;
            const std::uint64_t row = pair / tiling.outLen;
            const std::uint64_t col = pair - row * tiling.outLen;
            if (col < tiling.fullPairs) {
                const std::uint64_t avail = tiling.fullPairs - col;
                if (avail >= kElementsPerGmCacheLine && left >= kElementsPerGmCacheLine) {
                    std::uint64_t take = avail < left ? avail : left;
                    const std::uint64_t pairTile = static_cast<std::uint64_t>(kPairTile);
                    take = take < pairTile ? take : pairTile;
                    take -= take % kElementsPerGmCacheLine;
                    if (take >= kElementsPerGmCacheLine) {
                        ProcessPairs(row, col, static_cast<std::uint32_t>(take), tiling, xLocal, evenLocal, oddLocal,
                                     aLocal, dLocal, xGm, aGm, dGm);
                        processed += take;
                        continue;
                    }
                }
            }
            // Host tiling makes every core start cache-line aligned. A scalar
            // segment therefore owns all valid elements remaining in this line,
            // including a row boundary or odd tail, and never shares that line
            // with a vector publication.
            const std::uint64_t scalarCount = left < kElementsPerGmCacheLine ? left : kElementsPerGmCacheLine;
            ProcessScalarLine(pair, static_cast<std::uint32_t>(scalarCount), tiling, xGm, aGm, dGm);
            processed += scalarCount;
        }
    }

private:
    __aicore__ inline void ProcessPairs(
        std::uint64_t row, std::uint64_t col, std::uint32_t pairs, const HaarDwt1dTiling& tiling,
        const AscendC::LocalTensor<float>& xLocal, const AscendC::LocalTensor<float>& evenLocal,
        const AscendC::LocalTensor<float>& oddLocal, const AscendC::LocalTensor<float>& aLocal,
        const AscendC::LocalTensor<float>& dLocal, const AscendC::GlobalTensor<float>& xGm,
        const AscendC::GlobalTensor<float>& aGm, const AscendC::GlobalTensor<float>& dGm)
    {
        const std::uint32_t paddedPairs = (pairs + kPairsPerRepeat - 1U) / kPairsPerRepeat * kPairsPerRepeat;
        const std::uint32_t validFloats = 2U * pairs;
        const std::uint32_t totalFloats = 2U * paddedPairs; // <= 2 * kPairTile
        const std::uint64_t srcOffset = row * tiling.rowLen + 2U * col;
        const std::uint64_t dstOffset = row * tiling.outLen + col;

        static_assert(haar::ledger::ValidateUbPipeCycleContract(haar::kXTileCycle));
        static_assert(haar::ledger::ValidateUbOverwriteContract(haar::kXReuse));
        const AscendC::DataCopyExtParams inCopy{1U, validFloats * kElementBytes, 0U, 0U, 0U};
        const AscendC::DataCopyPadExtParams<float> inPad{false, 0U, 0U, 0.0F};
        if (validFloats < totalFloats) {
            // Zero the complete aligned padded window first; DataCopyPad then
            // overwrites the valid prefix. This keeps every Vector write at a
            // 32-byte-aligned plane base and makes padded lanes defined.
            AscendC::Duplicate(xLocal, 0.0F, totalFloats);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(kEventIn);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(kEventIn);
        }
        AscendC::DataCopyPad(xLocal, xGm[srcOffset], inCopy, inPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(kEventIn);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(kEventIn);

        AscendC::GatherMaskParams params;
        params.src0BlockStride = 1U;
        params.repeatTimes = static_cast<std::uint16_t>(paddedPairs / kPairsPerRepeat);
        params.src0RepeatStride = static_cast<std::uint16_t>(kSrcRepeatBlocks);
        params.src1RepeatStride = 0U;
        std::uint64_t rsvdCnt = 0U;
        // OPFORGE_UB_REUSE_OWNER: xLocal prior=V next=MTE2
        AscendC::GatherMask(evenLocal, xLocal, static_cast<std::uint8_t>(1U), true, kGatherMask, params, rsvdCnt);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::GatherMask(oddLocal, xLocal, static_cast<std::uint8_t>(2U), true, kGatherMask, params, rsvdCnt);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(kEventIn);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(kEventIn);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Add(aLocal, evenLocal, oddLocal, paddedPairs);
        AscendC::Sub(dLocal, evenLocal, oddLocal, paddedPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(aLocal, aLocal, kInvSqrt2, paddedPairs);
        AscendC::Muls(dLocal, dLocal, kInvSqrt2, paddedPairs);
        AscendC::PipeBarrier<PIPE_V>();

        // ProcessPairs is admitted only for a 32B-aligned destination and a
        // transfer length that is a positive multiple of 32B.
        static_assert(haar::ledger::ValidateUbPipeCycleContract(haar::kATileCycle));
        static_assert(haar::ledger::ValidateUbOverwriteContract(haar::kAReuse));
        static_assert(haar::ledger::ValidateUbPipeCycleContract(haar::kDTileCycle));
        static_assert(haar::ledger::ValidateUbOverwriteContract(haar::kDReuse));
        const AscendC::DataCopyExtParams outCopy{1U, pairs * kElementBytes, 0U, 0U, 0U};
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kEventA);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kEventA);
        AscendC::DataCopyPad(aGm[dstOffset], aLocal, outCopy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kEventA);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kEventA);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kEventD);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kEventD);
        AscendC::DataCopyPad(dGm[dstOffset], dLocal, outCopy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kEventD);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kEventD);
    }

    __aicore__ inline void ProcessScalarLine(std::uint64_t first, std::uint32_t count, const HaarDwt1dTiling& tiling,
                                             const AscendC::GlobalTensor<float>& xGm, AscendC::GlobalTensor<float>& aGm,
                                             AscendC::GlobalTensor<float>& dGm)
    {
        for (std::uint32_t index = 0U; index < count; ++index) {
            const std::uint64_t output = first + index;
            const std::uint64_t row = output / tiling.outLen;
            const std::uint64_t col = output - row * tiling.outLen;
            if (col < tiling.fullPairs) {
                const std::uint64_t srcOffset = row * tiling.rowLen + 2U * col;
                const float even = xGm.GetValue(srcOffset);
                const float odd = xGm.GetValue(srcOffset + 1U);
                aGm.SetValue(output, (even + odd) * kInvSqrt2);
                dGm.SetValue(output, (even - odd) * kInvSqrt2);
            } else {
                const float last = xGm.GetValue(row * tiling.rowLen + (tiling.rowLen - 1U));
                aGm.SetValue(output, last * kSqrt2);
                dGm.SetValue(output, 0.0F);
            }
        }
        static_assert(haar::ledger::ValidateGmPublicationContract(haar::kScalarLinePublication));
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(aGm[first]);
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(dGm[first]);
    }
};

} // namespace haar
