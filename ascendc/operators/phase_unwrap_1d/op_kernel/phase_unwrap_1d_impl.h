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

#ifndef PHASE_UNWRAP_1D_IMPL_H_
#define PHASE_UNWRAP_1D_IMPL_H_

#include "kernel_operator.h"
#include "basic_api/kernel_operator_block_sync_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "phase_unwrap_1d_constants.h"
#include "phase_unwrap_1d_tiling.h"

#include "og_resource_ledger.h"

namespace PhaseUnwrap1dKernel {

namespace ledger = og::ascend_c::resource_ledger;
using namespace AscendC;

constexpr uint32_t kTileElements = phase_constants::kTileElements;
constexpr uint32_t kFixedHighBits = 7U;
constexpr uint32_t kFixedLowBits = 22U;
constexpr int32_t kFixedHighScale = 128;
constexpr float kFixedHighInv = 0.0078125F;
constexpr float kFixedCombinedInv = 1.862645149230957e-9F;
constexpr float kPeriod = 6.2831853071795864769F;
constexpr float kHalfPeriod = 3.1415926535897932385F;
constexpr int64_t kFixedCombinedScale = 1LL << (kFixedHighBits + kFixedLowBits);
constexpr int64_t kCarryHighUnitScale = 1LL << kFixedLowBits;
constexpr int64_t kPeriodUnits = 3373259520LL;
constexpr uint32_t kSegmentSyncWordsPerOwner = phase_constants::kSegmentSyncWordsPerOwner;
constexpr uint32_t kSegmentSyncBytesPerBlock = phase_constants::kSegmentSyncBytesPerBlock;
static_assert(kSegmentSyncBytesPerBlock == kSegmentSyncWordsPerOwner * sizeof(int32_t));
constexpr uint32_t kMaximumAivOwners = phase_constants::kMaximumAivOwners;
static_assert(kMaximumAivOwners <= 48U, "AIV owner sync UB must fit the declared platform bound");
constexpr uint32_t kSyncUbBytes = kMaximumAivOwners * kSegmentSyncBytesPerBlock;
static_assert(kPeriodUnits == static_cast<int64_t>(6.0F * static_cast<float>(kFixedCombinedScale)) +
                                  static_cast<int64_t>((kPeriod - 6.0F) * static_cast<float>(kFixedCombinedScale)),
              "period fixed-point units must match the authored FP32 constant");
constexpr uint32_t kMaximumTileCorrection = 20010U;
constexpr uint32_t kFloatBufferCount = phase_constants::kFloatBufferCount;
constexpr uint32_t kElementBytes = phase_constants::kElementBytes;
constexpr uint32_t kTileBytes = kTileElements * kElementBytes;
static_assert(kTileBytes <= 0x7FFFFFFFU, "Gather byte offsets must fit int32_t");
constexpr uint32_t kMaskBytes = phase_constants::kMaskBytes;
constexpr uint32_t kMaskOffsetBytes = kFloatBufferCount * kTileBytes;
constexpr uint32_t kGatherIndexOffsetBytes = (kMaskOffsetBytes + kMaskBytes + 31U) & ~31U;
constexpr uint32_t kLiveUbBytes = kGatherIndexOffsetBytes + kTileBytes;
constexpr uint32_t kTotalLiveUbBytes = kLiveUbBytes + kSyncUbBytes;
constexpr uint32_t kVectorAlignment = phase_constants::kVectorAlignment;
constexpr uint32_t kPrefixElements = kVectorAlignment / kElementBytes;

constexpr uint32_t kCurrOffset = 0U;
constexpr uint32_t kPrevOffset = kTileBytes;
constexpr uint32_t kDeltaOffset = 2U * kTileBytes;
constexpr uint32_t kValueOffset = 3U * kTileBytes;
constexpr uint32_t kReducedOffset = 4U * kTileBytes;
constexpr uint32_t kCorrectionOffset = 5U * kTileBytes;
constexpr uint32_t kHigh0Offset = 6U * kTileBytes;
constexpr uint32_t kLow0Offset = 7U * kTileBytes;
constexpr uint32_t kHigh1Offset = 8U * kTileBytes;
constexpr uint32_t kLow1Offset = 9U * kTileBytes;
constexpr uint32_t kShiftHighOffset = 10U * kTileBytes;
constexpr uint32_t kShiftLowOffset = 11U * kTileBytes;
constexpr uint32_t kTemp0Offset = 12U * kTileBytes;
constexpr uint32_t kTemp1Offset = 13U * kTileBytes;
constexpr uint32_t kTemp2Offset = 14U * kTileBytes;
constexpr uint32_t kCarryHighOffset = 15U * kTileBytes;
constexpr uint32_t kCarryLowOffset = 16U * kTileBytes;
constexpr uint32_t kZeroOffset = 17U * kTileBytes;
constexpr uint32_t kOutHighOffset = 18U * kTileBytes;
constexpr uint32_t kOutLowOffset = 19U * kTileBytes;
constexpr uint32_t kOutputOffset = 20U * kTileBytes;
constexpr uint32_t kPeriodOffset = 21U * kTileBytes;
constexpr uint32_t kAdjustOffset = 22U * kTileBytes;

constexpr ledger::Region kUbRegions[] = {
    {0U, kCurrOffset, kTileBytes, kVectorAlignment, 0U, 2U, kLiveUbBytes},
    {0U, kPrevOffset, kTileBytes, kVectorAlignment, 0U, 2U, kLiveUbBytes},
    {0U, kDeltaOffset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kValueOffset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kReducedOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kCorrectionOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kHigh0Offset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kLow0Offset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kHigh1Offset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kLow1Offset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kShiftHighOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kShiftLowOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kTemp0Offset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kTemp1Offset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kTemp2Offset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kCarryHighOffset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kCarryLowOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kZeroOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kOutHighOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kOutLowOffset, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kOutputOffset, kTileBytes, kVectorAlignment, 2U, 3U, kLiveUbBytes},
    {0U, kPeriodOffset, kTileBytes, kVectorAlignment, 1U, 3U, kLiveUbBytes},
    {0U, kAdjustOffset, kTileBytes, kVectorAlignment, 2U, 3U, kLiveUbBytes},
    {0U, kMaskOffsetBytes, kMaskBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
    {0U, kGatherIndexOffsetBytes, kTileBytes, kVectorAlignment, 1U, 2U, kLiveUbBytes},
};

constexpr ledger::HardEventOwnerLifetime kMte2VectorOwner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kVectorMte2Owner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kMte2ScalarOwner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kVectorMte3Owner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kMte3Mte2Owner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kVectorScalarOwner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kScalarVectorOwner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kScalarMte3Owner[] = {{0U, 0U, 1U}};
constexpr ledger::HardEventOwnerLifetime kMte3ScalarOwner[] = {{0U, 0U, 1U}};
constexpr ledger::Region kSyncUbRegions[] = {
    {1U, 0U, kSyncUbBytes, kVectorAlignment, 0U, 1U, kSyncUbBytes},
};

constexpr ledger::UbOverwriteContract kCurrReuse = {ledger::UbAccessRole::VectorReader,
                                                    ledger::UbAccessRole::Mte2Writer, ledger::UbReuseEvent::V_MTE2,
                                                    ledger::UbReuseEvent::V_MTE2, true};
constexpr ledger::UbOverwriteContract kPrevReuse = kCurrReuse;
constexpr ledger::UbOverwriteContract kScanVectorBeforeScalar = {
    ledger::UbAccessRole::VectorWriter, ledger::UbAccessRole::ScalarReader, ledger::UbReuseEvent::V_S,
    ledger::UbReuseEvent::V_S, true};

static_assert(ledger::Validate(kUbRegions), "phase_unwrap_1d UB regions must be disjoint");
static_assert(ledger::Validate(kSyncUbRegions), "phase_unwrap_1d sync UB region must be valid");
static_assert(ledger::ValidateUbOverwriteContract(kCurrReuse));
static_assert(ledger::ValidateUbOverwriteContract(kPrevReuse));
static_assert(ledger::ValidateUbOverwriteContract(kScanVectorBeforeScalar));
static_assert(ledger::ValidateUbPipeCycleContract(ledger::kMte2WriteVectorReadThenMte2Reuse));
static_assert(ledger::ValidateUbPipeCycleContract(ledger::kVectorWriteMte3ReadThenMte2Reuse));
static_assert(ledger::ValidateUbPipeCycleContract(ledger::kScalarWriteMte3ReadThenScalarReuse));
static_assert(ledger::ValidateUbPipeCycleContract(ledger::kVectorWriteScalarReadThenVectorReuse));
static_assert(ledger::ValidateHardEventDomainOwners(kMte2VectorOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorMte2Owner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kMte2ScalarOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorMte3Owner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kMte3Mte2Owner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kVectorScalarOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kScalarVectorOwner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kScalarMte3Owner, 0U, 8U));
static_assert(ledger::ValidateHardEventDomainOwners(kMte3ScalarOwner, 0U, 8U));
static_assert(ledger::ValidateGmPublicationContract({ledger::GmWritePath::Mte3, true, false, true}));
static_assert(kLiveUbBytes <= phase_constants::kMaximumUbBytes);
static_assert(kTotalLiveUbBytes <= phase_constants::kMaximumUbBytes);
static_assert(kPrefixElements * kElementBytes == kVectorAlignment);
static_assert(static_cast<int64_t>(kTileElements) * kMaximumTileCorrection * kFixedHighScale < 2147483647LL,
              "fixed-point high prefix must fit int32");
static_assert(static_cast<int64_t>(kTileElements) * (1LL << (kFixedLowBits - 1U)) < 2147483647LL,
              "fixed-point low prefix must fit int32");

// OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: exact FP32-to-fixed-unit decomposition.
__aicore__ inline int64_t FloatToFixedUnits(float value)
{
    const int32_t integer = static_cast<int32_t>(value);
    const float fraction = value - static_cast<float>(integer);
    return static_cast<int64_t>(integer) * kFixedCombinedScale +
           static_cast<int64_t>(fraction * static_cast<float>(kFixedCombinedScale));
}

// Keep the scalar FP conversion inputs in int32 range. Converting the
// combined 2^29-scaled value directly loses high bits on CANN 9.0.
__aicore__ inline float UnitsToFloat(int64_t units)
{
    const int32_t high = static_cast<int32_t>(units / kCarryHighUnitScale);
    const int32_t low = static_cast<int32_t>(units % kCarryHighUnitScale);
    return static_cast<float>(high) * kFixedHighInv + static_cast<float>(low) * kFixedCombinedInv;
}

__aicore__ inline float ExactNormalizedRemainder(float value)
{
    const int64_t valueUnits = FloatToFixedUnits(value);
    const int64_t quotient = valueUnits / kPeriodUnits;
    int64_t remainderUnits = valueUnits - quotient * kPeriodUnits;
    if (remainderUnits < 0) {
        remainderUnits += kPeriodUnits;
    }
    return UnitsToFloat(remainderUnits);
}

template <typename T>
class PhaseUnwrap1d {
    static_assert(std::is_same<T, float>::value, "phase_unwrap_1d supports float32 only");

public:
    __aicore__ inline PhaseUnwrap1d() = default;
    __aicore__ inline void Init(GM_ADDR phase, GM_ADDR unwrapped, GM_ADDR workspace,
                                const __gm__ PhaseUnwrap1dTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeCorrection(uint32_t count, uint32_t validCount, bool firstTile,
                                             TEventID vectorToScalar, TEventID scalarToVector);
    __aicore__ inline void FixedPointScan(uint32_t count, const LocalTensor<float>& correction, TEventID vectorToScalar,
                                          TEventID scalarToVector);
    __aicore__ inline void ScanRowRange(int64_t row, int64_t rangeStart, int64_t rangeEnd, TEventID loadEvent,
                                        TEventID inputRelease, TEventID storeEvent, TEventID outputRelease,
                                        TEventID vectorToScalar, TEventID scalarToVector, int64_t& carryHighUnits,
                                        int64_t& carryLowUnits, int64_t initialUnits, bool emitOutput);
    __aicore__ inline int64_t ReadPublishedCarryPrefix(int64_t row, int64_t segment, int64_t participantCount,
                                                       TEventID carryLoadEvent, TEventID mte3ToMte2);
    __aicore__ inline void CrossBlockSync();

    TPipe pipe_;
    TBuf<TPosition::VECCALC> ub_;
    TBuf<TPosition::VECCALC> syncUb_;
    GlobalTensor<float> phaseGm_;
    GlobalTensor<float> outputGm_;
    GlobalTensor<int64_t> segmentCarryGm_;
    GlobalTensor<int32_t> segmentSyncGm_;
    const __gm__ PhaseUnwrap1dTilingData* tiling_ = nullptr;
    LocalTensor<uint8_t> storage_;
};

template <typename T>
__aicore__ inline void PhaseUnwrap1d<T>::Init(GM_ADDR phase, GM_ADDR unwrapped, GM_ADDR workspace,
                                              const __gm__ PhaseUnwrap1dTilingData* tilingData)
{
    tiling_ = tilingData;
    phaseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(phase), tilingData->batch * tilingData->length);
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(unwrapped), tilingData->batch * tilingData->length);
    if (tilingData->blocksPerRow > 1) {
        GM_ADDR userWorkspace = GetUserWorkspace(workspace);
        segmentCarryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(userWorkspace), tilingData->workspaceBlocks);
        segmentSyncGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(userWorkspace + tilingData->workspaceBlocks * sizeof(int64_t)),
            tilingData->workspaceBlocks * kSegmentSyncWordsPerOwner);
    }
    pipe_.InitBuffer(ub_, kLiveUbBytes);
    pipe_.InitBuffer(syncUb_, kSyncUbBytes);
    storage_ = ub_.Get<uint8_t>();
}

template <typename T>
__aicore__ inline void PhaseUnwrap1d<T>::ComputeCorrection(uint32_t count, uint32_t validCount, bool firstTile,
                                                           TEventID vectorToScalar, TEventID scalarToVector)
{
    auto curr = storage_[kCurrOffset].template ReinterpretCast<float>();
    auto prev = storage_[kPrevOffset].template ReinterpretCast<float>();
    auto delta = storage_[kDeltaOffset].template ReinterpretCast<float>();
    auto correction = storage_[kCorrectionOffset].template ReinterpretCast<float>();
    const int32_t countI = static_cast<int32_t>(count);

    Duplicate(correction, 0.0F, countI);
    if (firstTile) {
        // The first sample has no predecessor, and curr[1..] cannot be formed
        // as an aligned right-shifted source view. Build every adjacent first
        // tile difference with Scalar so delta[i] = curr[i] - curr[i - 1].
        Duplicate(delta, 0.0F, countI);
    } else {
        // For |phase| <= 1e4, the nearest quotient is at most 3184.
        // The high part has numerator 3217 over 512. Both quotient products
        // are exactly representable in FP32. Subtract in two steps so a
        // near-multiple retains its sign, then normalize negative residuals.
        constexpr float periodHigh = 3217.0F / 512.0F;
        constexpr float periodLow = kPeriod - periodHigh;
        auto value = storage_[kValueOffset].template ReinterpretCast<float>();
        auto residual = storage_[kReducedOffset].template ReinterpretCast<float>();
        auto tmp = storage_[kTemp0Offset].template ReinterpretCast<float>();
        auto quotient = storage_[kTemp1Offset].template ReinterpretCast<float>();
        auto qi = storage_[kTemp2Offset].template ReinterpretCast<int32_t>();
        auto mask = storage_[kMaskOffsetBytes];
        auto positive = mask[kTileElements / 8];
        auto zeros = storage_[kZeroOffset].template ReinterpretCast<float>();
        Duplicate(zeros, 0.0F, countI);
        Sub(delta, curr, prev, countI);
        PipeBarrier<PIPE_V>();
        Adds(value, delta, kHalfPeriod, countI);
        PipeBarrier<PIPE_V>();
        Muls(tmp, value, 1.0F / kPeriod, countI);
        PipeBarrier<PIPE_V>();
        Cast(qi, tmp, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(quotient, qi, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Muls(tmp, quotient, periodHigh, countI);
        PipeBarrier<PIPE_V>();
        Sub(residual, value, tmp, countI);
        PipeBarrier<PIPE_V>();
        Muls(tmp, quotient, periodLow, countI);
        PipeBarrier<PIPE_V>();
        Sub(value, residual, tmp, countI);
        PipeBarrier<PIPE_V>();
        Compare(mask, value, zeros, CMPMODE::LT, countI);
        Adds(tmp, value, kPeriod, countI);
        PipeBarrier<PIPE_V>();
        Select(residual, mask, tmp, value, SELMODE::VSEL_TENSOR_TENSOR_MODE, countI);
        PipeBarrier<PIPE_V>();
        Adds(value, residual, -kHalfPeriod, countI);
        Compare(positive, delta, zeros, CMPMODE::GT, countI);
        Duplicate(tmp, -kHalfPeriod, countI);
        PipeBarrier<PIPE_V>();
        Compare(mask, value, tmp, CMPMODE::EQ, countI);
        PipeBarrier<PIPE_V>();
        And(mask.template ReinterpretCast<uint16_t>(), mask.template ReinterpretCast<uint16_t>(),
            positive.template ReinterpretCast<uint16_t>(), countI / 16);
        Duplicate(tmp, kHalfPeriod, countI);
        PipeBarrier<PIPE_V>();
        Select(residual, mask, tmp, value, SELMODE::VSEL_TENSOR_TENSOR_MODE, countI);
        Abs(quotient, delta, countI);
        PipeBarrier<PIPE_V>();
        Compare(mask, quotient, tmp, CMPMODE::LT, countI);
        Sub(value, residual, delta, countI);
        PipeBarrier<PIPE_V>();
        Select(correction, mask, zeros, value, SELMODE::VSEL_TENSOR_TENSOR_MODE, countI);
        PipeBarrier<PIPE_V>();
        return;
    }

    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(vectorToScalar);
    WaitFlag<HardEvent::V_S>(vectorToScalar);
    const uint32_t firstIndex = 1U;
    for (uint32_t index = firstIndex; index < validCount; ++index) {
        if (firstTile) {
            delta.SetValue(index, curr.GetValue(index) - curr.GetValue(index - 1U));
        }
        const float deltaValue = delta.GetValue(index);
        float reduced = ExactNormalizedRemainder(deltaValue + kHalfPeriod) - kHalfPeriod;
        if (reduced == -kHalfPeriod && deltaValue > 0.0F) {
            reduced = kHalfPeriod;
        }
        const float correctionValue = (deltaValue > -kHalfPeriod && deltaValue < kHalfPeriod) ? 0.0F :
                                                                                                reduced - deltaValue;
        correction.SetValue(index, correctionValue);
    }
    SetFlag<HardEvent::S_V>(scalarToVector);
    WaitFlag<HardEvent::S_V>(scalarToVector);
}

template <typename T>
__aicore__ inline void PhaseUnwrap1d<T>::FixedPointScan(uint32_t count, const LocalTensor<float>& correction,
                                                        TEventID vectorToScalar, TEventID scalarToVector)
{
    auto high0 = storage_[kHigh0Offset].template ReinterpretCast<int32_t>();
    auto low0 = storage_[kLow0Offset].template ReinterpretCast<int32_t>();
    auto high1 = storage_[kHigh1Offset].template ReinterpretCast<int32_t>();
    auto low1 = storage_[kLow1Offset].template ReinterpretCast<int32_t>();
    auto shiftHigh = storage_[kShiftHighOffset].template ReinterpretCast<int32_t>();
    auto shiftLow = storage_[kShiftLowOffset].template ReinterpretCast<int32_t>();
    auto gatherIndex = storage_[kGatherIndexOffsetBytes].template ReinterpretCast<int32_t>();
    auto gatherOffset = gatherIndex.template ReinterpretCast<uint32_t>();
    auto temp0 = storage_[kTemp0Offset].template ReinterpretCast<float>();
    auto temp1 = storage_[kTemp1Offset].template ReinterpretCast<float>();
    auto temp2 = storage_[kTemp2Offset].template ReinterpretCast<float>();
    const int32_t countI = static_cast<int32_t>(count);

    // OPFORGE_DEVICE_INLINE_LAYOUT_FORMULA: two-component fixed-point conversion.
    Muls(temp0, correction, static_cast<float>(kFixedHighScale), countI);
    PipeBarrier<PIPE_V>();
    Cast(high0, temp0, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(temp1, high0, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Muls(temp1, temp1, kFixedHighInv, countI);
    PipeBarrier<PIPE_V>();
    Sub(temp2, correction, temp1, countI);
    PipeBarrier<PIPE_V>();
    Muls(temp2, temp2, static_cast<float>(1LL << (kFixedHighBits + kFixedLowBits)), countI);
    PipeBarrier<PIPE_V>();
    Cast(low0, temp2, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();

    LocalTensor<int32_t> highSource = high0;
    LocalTensor<int32_t> lowSource = low0;
    LocalTensor<int32_t> highDestination = high1;
    LocalTensor<int32_t> lowDestination = low1;
    for (int32_t distance = 1; distance < countI; distance <<= 1) {
        if (distance < static_cast<int32_t>(kPrefixElements)) {
            CreateVecIndex(gatherIndex, -distance, countI);
            Maxs(gatherIndex, gatherIndex, 0, countI);
            Muls(gatherIndex, gatherIndex, static_cast<int32_t>(kElementBytes), countI);
            Gather(shiftHigh, highSource, gatherOffset, 0U, count);
            Gather(shiftLow, lowSource, gatherOffset, 0U, count);
            SetFlag<HardEvent::V_S>(vectorToScalar);
            WaitFlag<HardEvent::V_S>(vectorToScalar);
            for (int32_t lane = 0; lane < distance; ++lane) {
                shiftHigh.SetValue(static_cast<uint32_t>(lane), 0);
                shiftLow.SetValue(static_cast<uint32_t>(lane), 0);
            }
            SetFlag<HardEvent::S_V>(scalarToVector);
            WaitFlag<HardEvent::S_V>(scalarToVector);
            Add(highDestination, highSource, shiftHigh, countI);
            Add(lowDestination, lowSource, shiftLow, countI);
        } else {
            // Aligned block shifts need only a copy and a contiguous vector add.
            Adds(highDestination, highSource, 0, distance);
            Adds(lowDestination, lowSource, 0, distance);
            Add(highDestination[distance], highSource[distance], highSource, countI - distance);
            Add(lowDestination[distance], lowSource[distance], lowSource, countI - distance);
        }
        PipeBarrier<PIPE_V>();
        LocalTensor<int32_t> swapHigh = highSource;
        LocalTensor<int32_t> swapLow = lowSource;
        highSource = highDestination;
        lowSource = lowDestination;
        highDestination = swapHigh;
        lowDestination = swapLow;
    }
    Adds(high0, highSource, 0, countI);
    Adds(low0, lowSource, 0, countI);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void PhaseUnwrap1d<T>::ScanRowRange(int64_t row, int64_t rangeStart, int64_t rangeEnd,
                                                      TEventID loadEvent, TEventID inputRelease, TEventID storeEvent,
                                                      TEventID outputRelease, TEventID vectorToScalar,
                                                      TEventID scalarToVector, int64_t& carryHighUnits,
                                                      int64_t& carryLowUnits, int64_t initialUnits, bool emitOutput)
{
    auto curr = storage_[kCurrOffset].template ReinterpretCast<float>();
    auto prev = storage_[kPrevOffset].template ReinterpretCast<float>();
    auto correction = storage_[kCorrectionOffset].template ReinterpretCast<float>();
    auto high0 = storage_[kHigh0Offset].template ReinterpretCast<int32_t>();
    auto low0 = storage_[kLow0Offset].template ReinterpretCast<int32_t>();
    auto output = storage_[kOutputOffset].template ReinterpretCast<float>();
    auto temp0 = storage_[kTemp0Offset].template ReinterpretCast<float>();
    auto temp1 = storage_[kTemp1Offset].template ReinterpretCast<float>();
    auto temp2 = storage_[kTemp2Offset].template ReinterpretCast<float>();

    // Seed every segmented scan with its exact integer prefix.
    carryHighUnits = initialUnits / kCarryHighUnitScale;
    carryLowUnits = initialUnits % kCarryHighUnitScale;
    const int64_t rowStart = row * tiling_->length;
    for (int64_t start = rangeStart; start < rangeEnd; start += kTileElements) {
        const uint32_t count = static_cast<uint32_t>(rangeEnd - start < kTileElements ? rangeEnd - start :
                                                                                        kTileElements);
        const int64_t prevStart = start == 0 ? start : start - 1;
        const int32_t countI = static_cast<int32_t>(count);
        DataCopyExtParams copy{1U, count * kElementBytes, 0U, 0U, 0U};
        DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0F};

        Duplicate(curr, 0.0F, static_cast<int32_t>(kTileElements));
        if (start != 0) {
            Duplicate(prev, 0.0F, static_cast<int32_t>(kTileElements));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(inputRelease);
        WaitFlag<HardEvent::V_MTE2>(inputRelease);
        DataCopyPad(curr, phaseGm_[rowStart + start], copy, padding);
        if (start != 0) {
            DataCopyPad(prev, phaseGm_[rowStart + prevStart], copy, padding);
        }
        SetFlag<HardEvent::MTE2_V>(loadEvent);
        WaitFlag<HardEvent::MTE2_V>(loadEvent);
        ComputeCorrection(kTileElements, count, start == 0, vectorToScalar, scalarToVector);
        FixedPointScan(count, correction, vectorToScalar, scalarToVector);
        SetFlag<HardEvent::V_S>(vectorToScalar);
        WaitFlag<HardEvent::V_S>(vectorToScalar);

        const int64_t currentHighUnits = carryHighUnits;
        const int64_t currentLowUnits = carryLowUnits;
        carryHighUnits += static_cast<int64_t>(high0.GetValue(count - 1U));
        carryLowUnits += static_cast<int64_t>(low0.GetValue(count - 1U));

        // No output is needed while publishing the per-segment prefix.
        if (emitOutput) {
            // Rebalance the scalar carry into two bounded int32 lanes. Keep
            // the correction separate so the first input is never quantized.
            const int32_t highCarry = static_cast<int32_t>(currentHighUnits + currentLowUnits / kCarryHighUnitScale);
            const int32_t lowCarry = static_cast<int32_t>(currentLowUnits % kCarryHighUnitScale);
            SetFlag<HardEvent::S_V>(scalarToVector);
            WaitFlag<HardEvent::S_V>(scalarToVector);
            Adds(high0, high0, highCarry, countI);
            Adds(low0, low0, lowCarry, countI);
            PipeBarrier<PIPE_V>();
            // Recover low bits discarded by the int32-to-FP32 conversion on long ramps.
            auto rounded = storage_[kHigh1Offset].template ReinterpretCast<int32_t>();
            auto adjust = storage_[kAdjustOffset].template ReinterpretCast<float>();
            auto part = storage_[kLow1Offset].template ReinterpretCast<float>();
            Cast(temp0, high0, RoundMode::CAST_RINT, count);
            Cast(temp1, low0, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            Cast(rounded, temp0, RoundMode::CAST_RINT, count);
            Muls(temp1, temp1, kFixedCombinedInv, countI);
            PipeBarrier<PIPE_V>();
            Sub(rounded, high0, rounded, countI);
            Muls(temp0, temp0, kFixedHighInv, countI);
            PipeBarrier<PIPE_V>();
            Cast(adjust, rounded, RoundMode::CAST_RINT, count);
            Add(temp2, curr, temp0, countI);
            PipeBarrier<PIPE_V>();

            // TwoSum keeps the phase-plus-high rounding residual until the
            // low part is available. Premature rounding can change winding.
            Muls(adjust, adjust, kFixedHighInv, countI);
            Sub(part, temp2, curr, countI);
            PipeBarrier<PIPE_V>();
            Add(temp1, temp1, adjust, countI);
            Sub(adjust, temp2, part, countI);
            PipeBarrier<PIPE_V>();
            Sub(part, temp0, part, countI);
            Sub(adjust, curr, adjust, countI);
            PipeBarrier<PIPE_V>();
            Add(part, part, adjust, countI);
            PipeBarrier<PIPE_V>();
            Add(temp1, temp1, part, countI);
            PipeBarrier<PIPE_V>();
            Add(output, temp2, temp1, countI);
            SetFlag<HardEvent::V_MTE3>(storeEvent);
            WaitFlag<HardEvent::V_MTE3>(storeEvent);
            DataCopyPad(outputGm_[rowStart + start], output, copy);
            SetFlag<HardEvent::MTE3_V>(outputRelease);
            WaitFlag<HardEvent::MTE3_V>(outputRelease);
        }
    }
}

template <typename T>
__aicore__ inline int64_t PhaseUnwrap1d<T>::ReadPublishedCarryPrefix(int64_t row, int64_t segment,
                                                                     int64_t participantCount, TEventID carryLoadEvent,
                                                                     TEventID mte3ToMte2)
{
    auto carryLocal = storage_[kCarryHighOffset].template ReinterpretCast<int64_t>();
    DataCopyExtParams copy{1U, static_cast<uint32_t>(participantCount * sizeof(int64_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int64_t> padding{false, 0U, 0U, 0};
    SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
    WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
    DataCopyPad(carryLocal, segmentCarryGm_, copy, padding);
    SetFlag<HardEvent::MTE2_S>(carryLoadEvent);
    WaitFlag<HardEvent::MTE2_S>(carryLoadEvent);

    int64_t prefixUnits = 0;
    const int64_t firstSegment = row * tiling_->blocksPerRow;
    for (int64_t segmentIndex = 0; segmentIndex < segment; ++segmentIndex) {
        prefixUnits += carryLocal.GetValue(firstSegment + segmentIndex);
    }
    return prefixUnits;
}

template <typename T>
__aicore__ inline void PhaseUnwrap1d<T>::CrossBlockSync()
{
    // The AIV-only launch has one participant per block. Unlike the software
    // counter barrier, the hardware barrier needs no initialization in GM.
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void PhaseUnwrap1d<T>::Process()
{
    const int64_t blockIdx = GetBlockIdx();
    const auto loadEvent = pipe_.AllocEventID<HardEvent::MTE2_V>();
    const auto inputRelease = pipe_.AllocEventID<HardEvent::V_MTE2>();
    const auto storeEvent = pipe_.AllocEventID<HardEvent::S_MTE3>();
    const auto outputRelease = pipe_.AllocEventID<HardEvent::MTE3_S>();
    const auto vectorToScalar = pipe_.AllocEventID<HardEvent::V_S>();
    const auto scalarToVector = pipe_.AllocEventID<HardEvent::S_V>();
    const auto carryLoadEvent = pipe_.AllocEventID<HardEvent::MTE2_S>();
    const auto vectorStoreEvent = pipe_.AllocEventID<HardEvent::V_MTE3>();
    const auto vectorRelease = pipe_.AllocEventID<HardEvent::MTE3_V>();
    const auto mte3ToMte2 = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();

    SetFlag<HardEvent::S_V>(scalarToVector);
    WaitFlag<HardEvent::S_V>(scalarToVector);
    if (tiling_->blocksPerRow <= 1) {
        const int64_t firstRow = blockIdx * tiling_->rowsPerBlock;
        const int64_t rowEnd = firstRow + tiling_->rowsPerBlock < tiling_->batch ? firstRow + tiling_->rowsPerBlock :
                                                                                   tiling_->batch;
        for (int64_t row = firstRow; row < rowEnd; ++row) {
            int64_t carryHighUnits = 0;
            int64_t carryLowUnits = 0;
            ScanRowRange(row, 0, tiling_->length, loadEvent, inputRelease, vectorStoreEvent, vectorRelease,
                         vectorToScalar, scalarToVector, carryHighUnits, carryLowUnits, 0, true);
        }
    } else {
        const int64_t row = blockIdx / tiling_->blocksPerRow;
        const int64_t segment = blockIdx % tiling_->blocksPerRow;
        const int64_t rangeStart = segment * tiling_->segmentLength;
        const int64_t rangeEnd = rangeStart + tiling_->segmentLength < tiling_->length ?
                                     rangeStart + tiling_->segmentLength :
                                     tiling_->length;
        int64_t carryHighUnits = 0;
        int64_t carryLowUnits = 0;
        ScanRowRange(row, rangeStart, rangeEnd, loadEvent, inputRelease, vectorStoreEvent, vectorRelease,
                     vectorToScalar, scalarToVector, carryHighUnits, carryLowUnits, 0, false);
        const int64_t totalUnits = carryHighUnits * kCarryHighUnitScale + carryLowUnits;
        auto carryLocal = storage_[kCarryHighOffset].template ReinterpretCast<int64_t>();
        carryLocal.SetValue(0, totalUnits);
        DataCopyExtParams carryCopy{1U, sizeof(int64_t), 0U, 0U, 0U};
        SetFlag<HardEvent::S_MTE3>(storeEvent);
        WaitFlag<HardEvent::S_MTE3>(storeEvent);
        DataCopyPad(segmentCarryGm_[blockIdx], carryLocal, carryCopy);
        SetFlag<HardEvent::MTE3_S>(outputRelease);
        WaitFlag<HardEvent::MTE3_S>(outputRelease);
        CrossBlockSync();
        // OPFORGE_SEGMENT_PREFIX_MTE_READBACK: every owner reloads the complete
        // published carry vector through MTE2 and waits MTE2_S before deriving
        // its exclusive prefix from UB. Direct scalar reads after SyncAll<true>
        // are forbidden because the public barrier does not guarantee arbitrary
        // user-GM scalar visibility.
        const int64_t prefixUnits = ReadPublishedCarryPrefix(row, segment, tiling_->workspaceBlocks, carryLoadEvent,
                                                             mte3ToMte2);
        // OPFORGE_EXACT_PREFIX_RESCAN: every segment re-scans seeded with the
        // published integer prefix. Segment 0 must run too because the carry pass
        // no longer emits output.
        ScanRowRange(row, rangeStart, rangeEnd, loadEvent, inputRelease, vectorStoreEvent, vectorRelease,
                     vectorToScalar, scalarToVector, carryHighUnits, carryLowUnits, prefixUnits, true);
    }

    pipe_.ReleaseEventID<HardEvent::MTE2_V>(loadEvent);
    pipe_.ReleaseEventID<HardEvent::V_MTE2>(inputRelease);
    pipe_.ReleaseEventID<HardEvent::S_MTE3>(storeEvent);
    pipe_.ReleaseEventID<HardEvent::MTE3_S>(outputRelease);
    pipe_.ReleaseEventID<HardEvent::V_S>(vectorToScalar);
    pipe_.ReleaseEventID<HardEvent::S_V>(scalarToVector);
    pipe_.ReleaseEventID<HardEvent::MTE2_S>(carryLoadEvent);
    pipe_.ReleaseEventID<HardEvent::V_MTE3>(vectorStoreEvent);
    pipe_.ReleaseEventID<HardEvent::MTE3_V>(vectorRelease);
    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2);
}

} // namespace PhaseUnwrap1dKernel

#endif // PHASE_UNWRAP_1D_IMPL_H_
