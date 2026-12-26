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
#include <cstdint>

#include "kernel_operator.h"

#include "og_resource_ledger.h"
#include "spectral_whitening_smooth_contract.h"

namespace whitening {

using namespace AscendC;
using og::ascend_c::resource_ledger::HardEventOwnerLifetime;

constexpr HardEventOwnerLifetime kMte2ToVectorOwners[] = {{kEventMte2ToV, 0U, 1U}};
constexpr HardEventOwnerLifetime kMte2ToScalarOwners[] = {{0U, 0U, 1U}};
constexpr HardEventOwnerLifetime kVectorToMte2Owners[] = {{kEventVToMte2, 0U, 1U}};
constexpr HardEventOwnerLifetime kVectorToMte3Owners[] = {{kEventVToMte3, 0U, 1U}};
constexpr HardEventOwnerLifetime kMte3ToVectorOwners[] = {{kEventMte3ToV, 0U, 1U}};
constexpr HardEventOwnerLifetime kVectorToScalarOwners[] = {{0U, 0U, 1U}};
constexpr HardEventOwnerLifetime kScalarToVectorOwners[] = {{0U, 0U, 1U}};

static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kMte2ToVectorOwners, 0U, 8U));
static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kMte2ToScalarOwners, 0U, 8U));
static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kVectorToMte2Owners, 0U, 8U));
static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kVectorToMte3Owners, 0U, 8U));
static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kMte3ToVectorOwners, 0U, 8U));
static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kVectorToScalarOwners, 0U, 8U));
static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kScalarToVectorOwners, 0U, 8U));
static_assert(og::ascend_c::resource_ledger::ValidateUbPipeCycleContract(
    og::ascend_c::resource_ledger::kMte2WriteVectorReadThenMte2Reuse));
static_assert(og::ascend_c::resource_ledger::ValidateUbPipeCycleContract(
    og::ascend_c::resource_ledger::kVectorWriteMte3ReadThenVectorReuse));
static_assert(og::ascend_c::resource_ledger::ValidateFp32NormalizationBridge(
    {og::ascend_c::resource_ledger::NumericStorage::Float32, og::ascend_c::resource_ledger::NumericStorage::Float32,
     og::ascend_c::resource_ledger::NumericStorage::Float32, true, true, true}));

class SpectralWhiteningSmoothKernel {
public:
    __aicore__ inline void Run(GM_ADDR z, GM_ADDR y, std::int64_t batch, std::int64_t freq, std::int64_t window,
                               float epsilon, std::int32_t mode, std::int32_t blockDim, std::int64_t tileLen,
                               std::int64_t tasksPerRow, std::int64_t pairCapacity, std::int64_t prefixCapacity,
                               std::int64_t streamChunk, std::int64_t scratchFloats)
    {
        Init(z, y, batch, freq, window, epsilon, mode, blockDim, tileLen, tasksPerRow, pairCapacity, prefixCapacity,
             streamChunk, scratchFloats);
        if (mode_ == static_cast<std::int32_t>(KernelMode::kUniformWindow)) {
            for (std::int64_t row = GetBlockIdx(); row < batch_; row += blockDim_) {
                ProcessUniformRow(row);
            }
            return;
        }

        const std::int64_t totalTasks = batch_ * tasksPerRow_;
        for (std::int64_t task = GetBlockIdx(); task < totalTasks; task += blockDim_) {
            const std::int64_t row = task / tasksPerRow_;
            const std::int64_t start = (task - row * tasksPerRow_) * tileLen_;
            const std::int64_t remaining = freq_ - start;
            const std::int64_t len = remaining < tileLen_ ? remaining : tileLen_;
            if (mode_ == static_cast<std::int32_t>(KernelMode::kWindowOne)) {
                ProcessWindowOne(row, start, len);
            } else if (mode_ == static_cast<std::int32_t>(KernelMode::kDirectWindow)) {
                ProcessDirectWindow(row, start, len);
            } else {
                ProcessWindow(row, start, len);
            }
        }
    }

private:
    __aicore__ inline void Init(GM_ADDR z, GM_ADDR y, std::int64_t batch, std::int64_t freq, std::int64_t window,
                                float epsilon, std::int32_t mode, std::int32_t blockDim, std::int64_t tileLen,
                                std::int64_t tasksPerRow, std::int64_t pairCapacity, std::int64_t prefixCapacity,
                                std::int64_t streamChunk, std::int64_t scratchFloats)
    {
        batch_ = batch;
        freq_ = freq;
        window_ = window;
        radius_ = (window - 1) / 2;
        epsilon_ = epsilon;
        mode_ = mode;
        blockDim_ = blockDim;
        tileLen_ = tileLen;
        tasksPerRow_ = tasksPerRow;
        pairCapacity_ = pairCapacity;
        prefixCapacity_ = prefixCapacity;
        streamChunk_ = streamChunk;

        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z), batch_ * freq_ * 2);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), batch_ * freq_ * 2);
        pipe_.InitBuffer(scratch_, static_cast<std::uint32_t>(scratchFloats * sizeof(float)));

        LocalTensor<float> base = scratch_.Get<float>();
        raw_ = base;
        even_ = base[2 * pairCapacity_];
        odd_ = base[3 * pairCapacity_];
        mag_ = base[4 * pairCapacity_];
        sumsA_ = base[5 * pairCapacity_];
        sumsB_ = base[5 * pairCapacity_ + prefixCapacity_];
        std::int64_t cursor = 5 * pairCapacity_ + 2 * prefixCapacity_;
        acc_ = base[cursor];
        out_ = base[cursor + tileLen_];
        denomPairs_ = base[cursor + 3 * tileLen_];
        tmp_ = base[cursor + 5 * tileLen_];
        ramp_ = base[cursor + 6 * tileLen_];
        index_ = base[cursor + 7 * tileLen_].template ReinterpretCast<std::uint32_t>();
        // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: device mirror of the host
        // constexpr IndexFloats(pairCapacity, tileLength) authority.
        const std::int64_t gatherWidth = pairCapacity_ > tileLen_ ? pairCapacity_ : tileLen_;
        const std::int64_t indexFloats = 2 * DeviceAlignUp(gatherWidth, kVectorAlign);
        sum_ = base[cursor + 7 * tileLen_ + indexFloats];
    }

    __aicore__ inline void LoadRawSegment(std::int64_t row, std::int64_t start, std::int64_t validPairs,
                                          std::int64_t capacity, bool clearCapacity)
    {
        if (clearCapacity) {
            Duplicate(raw_, 0.0F, static_cast<std::int32_t>(2 * capacity));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(kEventVToMte2);
            WaitFlag<HardEvent::V_MTE2>(kEventVToMte2);
        }
        const std::int64_t validFloats = 2 * validPairs;
        const std::uint32_t bytes = static_cast<std::uint32_t>(validFloats * kFloatBytes);
        const std::int64_t padFloats = (8 - (validFloats % 8)) % 8;
        DataCopyExtParams copyIn{1U, bytes, 0U, 0U, 0U};
        DataCopyPadExtParams<float> padParams{true, 0U, static_cast<std::uint8_t>(padFloats), 0.0F};
        DataCopyPad(raw_, zGm_[2 * (row * freq_ + start)], copyIn, padParams);
        SetFlag<HardEvent::MTE2_V>(kEventMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(kEventMte2ToV);
    }

    __aicore__ inline void BuildMagnitude(std::int64_t validPairs, std::int64_t capacity)
    {
        const std::int64_t padded = DeviceAlignUp(validPairs, kComplexPerGatherRepeat);
        GatherMaskParams params;
        params.src0BlockStride = 1U;
        params.repeatTimes = static_cast<std::uint16_t>(padded / kComplexPerGatherRepeat);
        params.src0RepeatStride = static_cast<std::uint16_t>(kGatherSourceRepeatBlocks);
        params.src1RepeatStride = 0U;
        std::uint64_t reserved = 0U;
        GatherMask(even_, raw_, static_cast<std::uint8_t>(1U), true, kGatherMask, params, reserved);
        PipeBarrier<PIPE_V>();
        GatherMask(odd_, raw_, static_cast<std::uint8_t>(2U), true, kGatherMask, params, reserved);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(kEventVToMte2);
        WaitFlag<HardEvent::V_MTE2>(kEventVToMte2);

        Mul(even_, even_, even_, static_cast<std::int32_t>(padded));
        Mul(odd_, odd_, odd_, static_cast<std::int32_t>(padded));
        Add(mag_, even_, odd_, static_cast<std::int32_t>(padded));
        Sqrt(mag_, mag_, static_cast<std::int32_t>(padded));
        PipeBarrier<PIPE_V>();
        (void)capacity;
    }

    __aicore__ inline void LoadMagnitude(std::int64_t row, std::int64_t start, std::int64_t validPairs,
                                         std::int64_t capacity)
    {
        LoadRawSegment(row, start, validPairs, capacity, true);
        BuildMagnitude(validPairs, capacity);
    }

    __aicore__ inline void CopyOutputInput(std::int64_t len, std::uint32_t offset = 0U)
    {
        Adds(out_, raw_[offset], 0.0F, static_cast<std::int32_t>(2 * len));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(kEventVToMte2);
        WaitFlag<HardEvent::V_MTE2>(kEventVToMte2);
    }

    __aicore__ inline void ReloadOutputInput(std::int64_t row, std::int64_t start, std::int64_t len)
    {
        LoadRawSegment(row, start, len, tileLen_, false);
        CopyOutputInput(len);
    }

    __aicore__ inline void BuildScalePairs(const LocalTensor<float>& denom, LocalTensor<float>& denomPairs,
                                           std::int64_t len)
    {
        auto signedIndex = index_.template ReinterpretCast<std::int32_t>();
        CreateVecIndex(signedIndex, 0, static_cast<std::uint32_t>(2 * len));
        ShiftRight(signedIndex, signedIndex, static_cast<std::int32_t>(1), static_cast<std::int32_t>(2 * len));
        Muls(signedIndex, signedIndex, static_cast<std::int32_t>(sizeof(float)), static_cast<std::int32_t>(2 * len));
        Gather(denomPairs, denom, index_, 0U, static_cast<std::uint32_t>(2 * len));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplyCountAndFloor(const LocalTensor<float>& windowSum, std::int64_t start, std::int64_t len)
    {
        if (start >= radius_ && start + len + radius_ <= freq_) {
            Duplicate(tmp_, static_cast<float>(window_), static_cast<std::int32_t>(len));
        } else {
            // Keep unit increments even beyond the consecutive FP32 integer range.
            const std::int64_t left = start < radius_ ? start : radius_;
            CreateVecIndex(ramp_, 0.0F, static_cast<std::uint32_t>(len));
            Adds(tmp_, ramp_, static_cast<float>(radius_ + 1), static_cast<std::int32_t>(len));
            Mins(tmp_, tmp_, static_cast<float>(freq_ - start), static_cast<std::int32_t>(len));
            Adds(ramp_, ramp_, static_cast<float>(-radius_), static_cast<std::int32_t>(len));
            Maxs(ramp_, ramp_, -static_cast<float>(left), static_cast<std::int32_t>(len));
            Sub(tmp_, tmp_, ramp_, static_cast<std::int32_t>(len));
        }
        Div(tmp_, windowSum, tmp_, static_cast<std::int32_t>(len));
        Maxs(tmp_, tmp_, epsilon_, static_cast<std::int32_t>(len));
    }

    __aicore__ inline void DivideAndStore(std::int64_t row, std::int64_t start, std::int64_t len,
                                          const LocalTensor<float>& denomPairs)
    {
        Div(out_, out_, denomPairs, static_cast<std::int32_t>(2 * len));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(kEventVToMte3);
        WaitFlag<HardEvent::V_MTE3>(kEventVToMte3);
        DataCopyExtParams copyOut{1U, static_cast<std::uint32_t>(len * kComplexBytes), 0U, 0U, 0U};
        DataCopyPad(yGm_[2 * (row * freq_ + start)], out_, copyOut);
        SetFlag<HardEvent::MTE3_V>(kEventMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(kEventMte3ToV);
    }

    __aicore__ inline void ProcessWindowOne(std::int64_t row, std::int64_t start, std::int64_t len)
    {
        LoadMagnitude(row, start, len, pairCapacity_);
        Maxs(mag_, mag_, epsilon_, static_cast<std::int32_t>(len));
        BuildScalePairs(mag_, denomPairs_, len);
        CopyOutputInput(len);
        DivideAndStore(row, start, len, denomPairs_);
    }

    // The source plane contains len + width - 1 samples, with zeros
    // outside the row. A shifted read never crosses this logical extent.
    __aicore__ inline LocalTensor<float> Shift(const LocalTensor<float>& src, const LocalTensor<float>& buffer,
                                               std::int32_t offset, std::int32_t count)
    {
        if ((offset & 7) == 0) {
            return src[static_cast<std::uint32_t>(offset)];
        }
        auto offsets = index_.template ReinterpretCast<std::int32_t>();
        CreateVecIndex(offsets, offset, static_cast<std::uint32_t>(count));
        Muls(offsets, offsets, static_cast<std::int32_t>(sizeof(float)), count);
        Gather(buffer, src, index_, 0U, static_cast<std::uint32_t>(count));
        return buffer;
    }

    // Each pass doubles the span of adjacent, nonnegative sums. The set
    // bits of width partition every window into disjoint spans from right
    // to left. A peak outside the window never enters its denominator.
    __aicore__ inline void AccumulateWindows(std::int32_t len, std::int32_t width, std::int32_t bias)
    {
        auto src = sumsA_;
        auto dst = sumsB_;
        const std::int32_t extent = len + width - 1;
        if (bias != 0) {
            src = Shift(sumsA_, sumsB_, bias, extent);
            dst = sumsA_;
        }
        std::int32_t end = width;
        for (std::int32_t span = 1; span <= width; span *= 2) {
            if ((width & span) != 0) {
                end -= span;
                auto part = Shift(src, tmp_, end, len);
                Add(acc_, acc_, part, len);
            }
            if (span * 2 > width) {
                break;
            }
            const std::int32_t count = extent - 2 * span + 1;
            auto next = Shift(src, dst, span, count);
            Add(dst, src, next, count);
            auto swap = src;
            src = dst;
            dst = swap;
        }
    }

    __aicore__ inline void ProcessDirectWindow(std::int64_t row, std::int64_t start, std::int64_t len)
    {
        const std::int64_t extStart = start > radius_ ? start - radius_ : 0;
        std::int64_t extEnd = start + len - 1 + radius_;
        if (extEnd >= freq_) {
            extEnd = freq_ - 1;
        }
        const std::int64_t extLen = extEnd - extStart + 1;
        LoadMagnitude(row, extStart, extLen, pairCapacity_);
        // The real/imaginary scratch planes are adjacent and no longer live.
        // Pad the magnitudes on both sides so a clipped tap contributes zero.
        // pairCapacity_ is a multiple of 32 floats, radius_ is at most four.
        const auto count = static_cast<std::int32_t>(len);
        Duplicate(even_, 0.0F, static_cast<std::int32_t>(2 * pairCapacity_));
        Adds(even_[static_cast<std::uint32_t>(kPrefixPad)], mag_, 0.0F, static_cast<std::int32_t>(extLen));
        Duplicate(acc_, 0.0F, count);
        auto index = index_.template ReinterpretCast<std::int32_t>();
        const auto first = static_cast<std::int32_t>(kPrefixPad + start - extStart - radius_);
        CreateVecIndex(index, first, static_cast<std::uint32_t>(len));
        Muls(index, index, static_cast<std::int32_t>(kFloatBytes), count);
        PipeBarrier<PIPE_V>();
        for (std::int64_t tap = 0; tap < window_; ++tap) {
            Gather(tmp_, even_, index_, 0U, static_cast<std::uint32_t>(len));
            Adds(index, index, static_cast<std::int32_t>(kFloatBytes), count);
            Add(acc_, acc_, tmp_, count);
            PipeBarrier<PIPE_V>();
        }
        ApplyCountAndFloor(acc_, start, len);
        BuildScalePairs(tmp_, denomPairs_, len);
        const auto offset = static_cast<std::uint32_t>(2 * (start - extStart));
        if (offset % kVectorAlign == 0U) {
            CopyOutputInput(len, offset);
        } else {
            ReloadOutputInput(row, start, len);
        }
        DivideAndStore(row, start, len, denomPairs_);
    }

    __aicore__ inline void ProcessWindow(std::int64_t row, std::int64_t start, std::int64_t len)
    {
        const auto count = static_cast<std::int32_t>(len);
        const std::int64_t step = streamChunk_ > 0 ? streamChunk_ : window_;
        Duplicate(acc_, 0.0F, count);
        for (std::int64_t jo = 0; jo < window_; jo += step) {
            const std::int64_t width = window_ - jo < step ? window_ - jo : step;
            const std::int64_t base = start - radius_ + jo;
            const std::int64_t extent = len + width - 1;
            // Intersect this chunk's full input interval with the row before
            // forming any offset. An empty intersection contributes zero.
            const std::int64_t first = base < 0 ? -base : 0;
            const std::int64_t end = freq_ - base < extent ? freq_ - base : extent;
            if (end <= first) {
                continue;
            }
            const auto aligned = DeviceAlignUp(first, kVectorAlign);
            const auto bias = static_cast<std::int32_t>(aligned - first);
            LoadMagnitude(row, base + first, end - first, pairCapacity_);
            Duplicate(sumsA_, 0.0F, static_cast<std::int32_t>(prefixCapacity_));
            Adds(sumsA_[static_cast<std::uint32_t>(aligned)], mag_, 0.0F, static_cast<std::int32_t>(end - first));
            PipeBarrier<PIPE_V>();
            AccumulateWindows(count, static_cast<std::int32_t>(width), bias);
        }
        ApplyCountAndFloor(acc_, start, len);
        BuildScalePairs(tmp_, denomPairs_, len);
        const auto offset = static_cast<std::uint32_t>(2 * (start < radius_ ? start : radius_));
        if (streamChunk_ == 0 && offset % kVectorAlign == 0) {
            CopyOutputInput(len, offset);
        } else {
            ReloadOutputInput(row, start, len);
        }
        DivideAndStore(row, start, len, denomPairs_);
    }

    __aicore__ inline void ProcessUniformRow(std::int64_t row)
    {
        float total = 0.0F;
        for (std::int64_t start = 0; start < freq_; start += tileLen_) {
            const std::int64_t remaining = freq_ - start;
            const std::int64_t len = remaining < tileLen_ ? remaining : tileLen_;
            LoadMagnitude(row, start, len, pairCapacity_);
            ReduceSum(sum_, mag_, tmp_, static_cast<std::int32_t>(len));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(0U);
            WaitFlag<HardEvent::V_S>(0U);
            total += sum_.GetValue(0U);
        }
        float denom = total / static_cast<float>(freq_);
        denom = denom < epsilon_ ? epsilon_ : denom;
        const float inverse = 1.0F / denom;

        for (std::int64_t start = 0; start < freq_; start += tileLen_) {
            const std::int64_t remaining = freq_ - start;
            const std::int64_t len = remaining < tileLen_ ? remaining : tileLen_;
            LoadRawSegment(row, start, len, tileLen_, false);
            CopyOutputInput(len);
            Muls(out_, out_, inverse, static_cast<std::int32_t>(2 * len));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(kEventVToMte3);
            WaitFlag<HardEvent::V_MTE3>(kEventVToMte3);
            DataCopyExtParams copyOut{1U, static_cast<std::uint32_t>(len * kComplexBytes), 0U, 0U, 0U};
            DataCopyPad(yGm_[2 * (row * freq_ + start)], out_, copyOut);
            SetFlag<HardEvent::MTE3_V>(kEventMte3ToV);
            WaitFlag<HardEvent::MTE3_V>(kEventMte3ToV);
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> scratch_;
    LocalTensor<float> raw_;
    LocalTensor<float> even_;
    LocalTensor<float> odd_;
    LocalTensor<float> mag_;
    LocalTensor<float> sumsA_;
    LocalTensor<float> sumsB_;
    LocalTensor<float> acc_;
    LocalTensor<float> out_;
    LocalTensor<float> denomPairs_;
    LocalTensor<float> tmp_;
    LocalTensor<float> ramp_;
    LocalTensor<float> sum_;
    LocalTensor<std::uint32_t> index_;
    GlobalTensor<float> zGm_;
    GlobalTensor<float> yGm_;
    std::int64_t batch_ = 0;
    std::int64_t freq_ = 0;
    std::int64_t window_ = 0;
    std::int64_t radius_ = 0;
    std::int32_t mode_ = -1;
    std::int32_t blockDim_ = 1;
    std::int64_t tileLen_ = kOutputTile;
    std::int64_t tasksPerRow_ = 1;
    std::int64_t pairCapacity_ = 0;
    std::int64_t prefixCapacity_ = 0;
    std::int64_t streamChunk_ = 0;
    float epsilon_ = kMinEpsilon;
};

} // namespace whitening
