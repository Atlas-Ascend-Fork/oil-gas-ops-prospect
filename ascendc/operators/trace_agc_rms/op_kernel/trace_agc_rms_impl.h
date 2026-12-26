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

#ifndef TRACE_AGC_RMS_KERNEL_H
#define TRACE_AGC_RMS_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "og_resource_ledger.h"
#include "trace_agc_rms_tiling.h"

namespace NsTraceAgcRms {

using namespace AscendC;

constexpr std::uint64_t kAlignmentPad = 8U;
constexpr std::uint32_t kVecToMte3Event = 0U;
constexpr std::uint32_t kMte3ToVecEvent = 0U;

constexpr og::ascend_c::resource_ledger::HardEventOwnerLifetime kVecToMte3Owners[] = {{kVecToMte3Event, 0U, 1U}};
constexpr og::ascend_c::resource_ledger::HardEventOwnerLifetime kMte3ToVecOwners[] = {{kMte3ToVecEvent, 0U, 1U}};

static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kVecToMte3Owners, 0U, 8U),
              "V_MTE3 output publication must use one in-range event slot");
static_assert(og::ascend_c::resource_ledger::ValidateHardEventDomainOwners(kMte3ToVecOwners, 0U, 8U),
              "MTE3_V output reuse release must use one in-range event slot");
static_assert(og::ascend_c::resource_ledger::ValidateUbPipeCycleContract(
                  og::ascend_c::resource_ledger::kVectorWriteMte3ReadThenVectorReuse),
              "the reused output UB owner requires V_MTE3 then MTE3_V");

constexpr bool TraceAgcRmsUbBudgetFits(bool streaming, std::uint64_t ubElements, std::uint64_t extCap,
                                       std::uint64_t tileLen, std::uint64_t windowChunk)
{
    if (streaming) {
        return 9U * tileLen + 5U * (windowChunk + kAlignmentPad) <= ubElements;
    }
    return 5U * extCap + 4U * tileLen <= ubElements;
}

static_assert(TraceAgcRmsUbBudgetFits(false, 10536U, 1288U, 1024U, 0U),
              "halo UB owner envelope must include both queues and scratch");
static_assert(TraceAgcRmsUbBudgetFits(true, 14U * 256U + 40U, 0U, 256U, 256U),
              "streaming UB owner envelope must include both queues and all work planes");
static_assert(!TraceAgcRmsUbBudgetFits(false, 10535U, 1288U, 1024U, 0U),
              "one-float-short halo UB envelope must fail closed");
static_assert(!TraceAgcRmsUbBudgetFits(true, 14U * 256U + 40U - 1U, 0U, 256U, 256U),
              "one-float-short streaming UB envelope must fail closed");

static_assert(og::ascend_c::resource_ledger::ValidateFp32NormalizationBridge(
                  {og::ascend_c::resource_ledger::NumericStorage::Float32,
                   og::ascend_c::resource_ledger::NumericStorage::Float32,
                   og::ascend_c::resource_ledger::NumericStorage::Float32, true, true, true}),
              "FP32 trace_agc_rms must keep all compute and storage in FP32");

// TraceAgcRms: per-row clipped-window RMS automatic gain control.
//
// The two input queues, both sum planes and the index plane each fit
// one padded segment. Longer windows accumulate independent segments.
// All partial sums consist exclusively of samples inside the window.
template <typename T>
class TraceAgcRms {
    static constexpr int32_t IN_QUEUE_DEPTH = 2;

public:
    __aicore__ inline TraceAgcRms() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const TraceAgcRmsTilingData* tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessWindowOne(int64_t row, int64_t start, int64_t len);
    __aicore__ inline void ProcessWindowTask(int64_t row, int64_t start, int64_t len);
    // The source plane contains len + width - 1 samples, with zeros
    // outside the row. A shifted read never crosses this logical extent.
    __aicore__ inline LocalTensor<float> Shift(const LocalTensor<float>& src, const LocalTensor<float>& buffer,
                                               int32_t offset, int32_t count)
    {
        if ((offset & 7) == 0) {
            return src[static_cast<uint32_t>(offset)];
        }
        auto offsets = index_.template ReinterpretCast<int32_t>();
        CreateVecIndex(offsets, offset, static_cast<uint32_t>(count));
        Muls(offsets, offsets, static_cast<int32_t>(sizeof(float)), count);
        Gather(buffer, src, index_, 0U, static_cast<uint32_t>(count));
        return buffer;
    }

    // Each pass doubles the span of adjacent, nonnegative sums. The set
    // bits of width partition every window into disjoint spans from right
    // to left. A peak outside the window never enters its denominator.
    __aicore__ inline void AccumulateWindows(int32_t len, int32_t width, int32_t bias)
    {
        auto src = sumsA_;
        auto dst = sumsB_;
        const int32_t extent = len + width - 1;
        if (bias != 0) {
            src = Shift(sumsA_, sumsB_, bias, extent);
            dst = sumsA_;
        }
        int32_t end = width;
        for (int32_t span = 1; span <= width; span *= 2) {
            if ((width & span) != 0) {
                end -= span;
                auto part = Shift(src, tmp_, end, len);
                Add(acc_, acc_, part, len);
            }
            if (span * 2 > width) {
                break;
            }
            const int32_t count = extent - 2 * span + 1;
            auto next = Shift(src, dst, span, count);
            Add(dst, src, next, count);
            auto swap = src;
            src = dst;
            dst = swap;
        }
    }

    __aicore__ inline void StoreResult(int64_t row, int64_t start, int64_t len);
    __aicore__ inline void FinishDivideStore(int64_t row, int64_t start, int64_t len);

    TPipe pipe_;
    TQue<QuePosition::VECIN, IN_QUEUE_DEPTH> inQueue_;
    TBuf<TPosition::VECCALC> scratch_;
    LocalTensor<float> sumsA_;
    LocalTensor<float> sumsB_;
    LocalTensor<uint32_t> index_;
    LocalTensor<float> acc_;
    LocalTensor<float> tmp_;
    LocalTensor<float> res_;
    LocalTensor<float> out_;
    TEventID vecToMte3Event_ = 0;
    TEventID mte3ToVecEvent_ = 0;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    int64_t batch_ = 0;
    int64_t length_ = 0;
    int64_t window_ = 0;
    int64_t radius_ = 0;
    int64_t blockDim_ = 0;
    int64_t tileLen_ = 0;
    int64_t capacity_ = 0;
    int64_t windowChunk_ = 0;
    int64_t tasksPerRow_ = 0;
    float epsilon_ = 1.0e-6f;
};

template <typename T>
__aicore__ inline void TraceAgcRms<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                            const TraceAgcRmsTilingData* tiling)
{
    (void)workspace; // this schedule owns no user workspace
    batch_ = tiling->batch;
    length_ = tiling->length;
    window_ = tiling->window;
    radius_ = tiling->radius;
    blockDim_ = tiling->blockDim;
    tileLen_ = tiling->tileLen;
    capacity_ = tiling->useStreaming ? tileLen_ + tiling->windowChunk + kAlignmentPad : tiling->extCap;
    windowChunk_ = tiling->useStreaming ? tiling->windowChunk : window_;
    tasksPerRow_ = tiling->tasksPerRow;
    epsilon_ = tiling->epsilon;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    const int64_t scratchFloats = 3 * capacity_ + 4 * tileLen_;
    pipe_.InitBuffer(inQueue_, static_cast<uint8_t>(IN_QUEUE_DEPTH), static_cast<uint32_t>(capacity_ * sizeof(float)));
    pipe_.InitBuffer(scratch_, static_cast<uint32_t>(scratchFloats * sizeof(float)));
    vecToMte3Event_ = pipe_.AllocEventID<HardEvent::V_MTE3>();
    mte3ToVecEvent_ = pipe_.AllocEventID<HardEvent::MTE3_V>();
    auto base = scratch_.Get<float>();
    sumsA_ = base;
    sumsB_ = base[capacity_];
    index_ = base[2 * capacity_].ReinterpretCast<uint32_t>();
    acc_ = base[3 * capacity_];
    tmp_ = base[3 * capacity_ + tileLen_];
    res_ = base[3 * capacity_ + 2 * tileLen_];
    out_ = base[3 * capacity_ + 3 * tileLen_];
}

template <typename T>
__aicore__ inline void TraceAgcRms<T>::ProcessWindowOne(int64_t row, int64_t start, int64_t len)
{
    const int32_t lenI = static_cast<int32_t>(len);
    LocalTensor<float> xLocal = inQueue_.AllocTensor<float>();
    DataCopyParams copyIn{1, static_cast<uint16_t>(len * sizeof(float)), 0, 0};
    DataCopyPad(xLocal, xGm_[row * length_ + start], copyIn, {false, 0, 0, 0});
    inQueue_.EnQue(xLocal);
    LocalTensor<float> xReady = inQueue_.DeQue<float>();

    Abs(tmp_, xReady, lenI);
    Maxs(tmp_, tmp_, epsilon_, lenI);
    Div(res_, xReady, tmp_, lenI);
    inQueue_.FreeTensor(xReady);
    StoreResult(row, start, len);
}

template <typename T>
__aicore__ inline void TraceAgcRms<T>::ProcessWindowTask(int64_t row, int64_t start, int64_t len)
{
    const auto count = static_cast<int32_t>(len);
    Duplicate(acc_, 0.0f, count);
    for (int64_t jo = 0; jo < window_; jo += windowChunk_) {
        const int64_t width = window_ - jo < windowChunk_ ? window_ - jo : windowChunk_;
        const int64_t base = start - radius_ + jo;
        const int64_t extent = len + width - 1;
        const int64_t first = base < 0 ? -base : 0;
        const int64_t end = length_ - base < extent ? length_ - base : extent;
        if (end <= first) {
            continue;
        }
        const int64_t aligned = (first + 7) / 8 * 8;
        const int32_t bias = static_cast<int32_t>(aligned - first);
        auto xLocal = inQueue_.AllocTensor<float>();
        DataCopyParams copyIn{1, static_cast<uint16_t>((end - first) * sizeof(float)), 0, 0};
        DataCopyPad(xLocal, xGm_[row * length_ + base + first], copyIn, {false, 0, 0, 0});
        inQueue_.EnQue(xLocal);
        Duplicate(sumsA_, 0.0F, static_cast<int32_t>(capacity_));
        auto xReady = inQueue_.DeQue<float>();
        Mul(sumsA_[static_cast<uint32_t>(aligned)], xReady, xReady, static_cast<int32_t>(end - first));
        inQueue_.FreeTensor(xReady);
        PipeBarrier<PIPE_V>();
        AccumulateWindows(count, static_cast<int32_t>(width), bias);
    }

    if (start >= radius_ && start + len + radius_ <= length_) {
        Duplicate(tmp_, static_cast<float>(window_), count);
    } else {
        // Count with tile-relative coordinates to retain unit increments on long rows.
        const int64_t right = length_ - start;
        const int64_t left = start < radius_ ? start : radius_;
        CreateVecIndex(res_, 0.0F, static_cast<uint32_t>(len));
        Adds(tmp_, res_, static_cast<float>(radius_ + 1), count);
        Mins(tmp_, tmp_, static_cast<float>(right), count);
        Adds(res_, res_, -static_cast<float>(radius_), count);
        Maxs(res_, res_, -static_cast<float>(left), count);
        Sub(tmp_, tmp_, res_, count);
    }
    Div(res_, acc_, tmp_, count);
    Sqrt(tmp_, res_, count);
    Maxs(res_, tmp_, epsilon_, count);
    FinishDivideStore(row, start, len);
}

// Load x[start : start+len), divide by the denominator already in res_, and store y.
template <typename T>
__aicore__ inline void TraceAgcRms<T>::FinishDivideStore(int64_t row, int64_t start, int64_t len)
{
    const int32_t lenI = static_cast<int32_t>(len);
    LocalTensor<float> xLocal = inQueue_.AllocTensor<float>();
    DataCopyParams copyIn{1, static_cast<uint16_t>(len * sizeof(float)), 0, 0};
    DataCopyPad(xLocal, xGm_[row * length_ + start], copyIn, {false, 0, 0, 0});
    inQueue_.EnQue(xLocal);
    LocalTensor<float> xReady = inQueue_.DeQue<float>();
    Div(res_, xReady, res_, lenI);
    inQueue_.FreeTensor(xReady);
    StoreResult(row, start, len);
}

template <typename T>
__aicore__ inline void TraceAgcRms<T>::StoreResult(int64_t row, int64_t start, int64_t len)
{
    const int32_t lenI = static_cast<int32_t>(len);
    Adds(out_, res_, 0.0f, lenI);
    PipeBarrier<PIPE_V>();
    static_assert(og::ascend_c::resource_ledger::ValidateUbPublishContract(
                      og::ascend_c::resource_ledger::kVectorWriteBeforeMte3Read),
                  "Vector output must publish to MTE3 before the GM store");
    SetFlag<HardEvent::V_MTE3>(vecToMte3Event_);
    WaitFlag<HardEvent::V_MTE3>(vecToMte3Event_);
    DataCopyExtParams copyOut{1U, static_cast<uint32_t>(len * sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(yGm_[row * length_ + start], out_, copyOut);
    static_assert(og::ascend_c::resource_ledger::ValidateUbOverwriteContract(
                      {og::ascend_c::resource_ledger::UbAccessRole::Mte3Reader,
                       og::ascend_c::resource_ledger::UbAccessRole::VectorWriter,
                       og::ascend_c::resource_ledger::UbReuseEvent::MTE3_V,
                       og::ascend_c::resource_ledger::UbReuseEvent::MTE3_V, true}),
                  "the next Vector write must wait for the prior MTE3 reader");
    SetFlag<HardEvent::MTE3_V>(mte3ToVecEvent_);
    WaitFlag<HardEvent::MTE3_V>(mte3ToVecEvent_);
}

template <typename T>
__aicore__ inline void TraceAgcRms<T>::Process()
{
    const int64_t totalTasks = batch_ * tasksPerRow_;
    for (int64_t task = GetBlockIdx(); task < totalTasks; task += blockDim_) {
        const int64_t row = task / tasksPerRow_;
        const int64_t tileIndex = task % tasksPerRow_;
        const int64_t start = tileIndex * tileLen_;
        int64_t len = length_ - start;
        if (len > tileLen_) {
            len = tileLen_;
        }
        if (window_ == 1) {
            ProcessWindowOne(row, start, len);
        } else {
            ProcessWindowTask(row, start, len);
        }
    }
    pipe_.ReleaseEventID<HardEvent::V_MTE3>(vecToMte3Event_);
    pipe_.ReleaseEventID<HardEvent::MTE3_V>(mte3ToVecEvent_);
}

} // namespace NsTraceAgcRms

#endif // TRACE_AGC_RMS_KERNEL_H
