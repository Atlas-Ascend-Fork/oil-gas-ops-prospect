/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * SwapAlign2Nat 反向 AIV kernel。
 *
 * 快路径（tiling key 0）：
 *   grad_input 按整行分核，每个核独占若干完整输入行（核边界 64B 对齐）。
 *   对每个输入平面 (n,v,u)，遍历引用它的输出 channel (v',u')：
 *     - 前向是固定相位 λ 倍上采样，转置对每个输入像素最多只对应 1 个输出像素
 *       （λ>=2；λ=1 半相位时最多 2×2）；
 *     - 每带把需要的 output 行整段搬到 UB，用 Gather 做列抽取；
 *     - 在 UB 内累加后整行回写，单属主、无原子、确定性。
 *
 * 标量兜底（tiling key 1）：超大 W 的逐元素版本，只保证正确性。
 */

#ifndef SWAP_ALIGN2NAT_GRAD_IMPL_H
#define SWAP_ALIGN2NAT_GRAD_IMPL_H

#include "kernel_operator.h"
#include "og_index_kernel.h"

#include "swap_align2nat_grad_tiling.h"

namespace SwapAlign2NatGrad {

using namespace AscendC;

constexpr uint32_t kAlignBytes = 32;
constexpr int64_t kRowAlignFloats = 16; // 64B

__aicore__ inline uint32_t AlignBufferBytes(int64_t bytes)
{
    if (bytes <= 0) {
        return kAlignBytes;
    }
    const int64_t aligned = ((bytes + static_cast<int64_t>(kAlignBytes) - 1) / static_cast<int64_t>(kAlignBytes)) *
                            static_cast<int64_t>(kAlignBytes);
    return static_cast<uint32_t>(aligned);
}

__aicore__ inline int64_t RowStridePad(int64_t w)
{
    if (w <= 0) {
        return kRowAlignFloats;
    }
    return ((w + kRowAlignFloats - 1) / kRowAlignFloats) * kRowAlignFloats;
}

class SwapAlign2NatGradKernel {
public:
    __aicore__ inline SwapAlign2NatGradKernel() {}

    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR gradInput, const SwapAlign2NatGradTilingData& tiling,
                                TPipe* pipe, bool fast)
    {
        tiling_ = tiling;
        gradOutGm_.SetGlobalBuffer((__gm__ float*)gradOutput,
                                   tiling_.n * tiling_.vout * tiling_.uout * tiling_.hout * tiling_.wout);
        gradInGm_.SetGlobalBuffer((__gm__ float*)gradInput, tiling_.totalIn);
        fast_ = fast;
        if (!fast_) {
            return;
        }
        const int64_t w = tiling_.w > 0 ? tiling_.w : 1;
        const int64_t wout = tiling_.wout > 0 ? tiling_.wout : 1;
        const int64_t band = tiling_.rowsPerBand > 0 ? tiling_.rowsPerBand : 1;
        const int64_t outRows = tiling_.bandOutRows > 0 ? tiling_.bandOutRows : 1;
        const int64_t accFloats = band * RowStridePad(w);
        pipe->InitBuffer(accBuf_, AlignBufferBytes(accFloats * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(planeBuf_, AlignBufferBytes(outRows * wout * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(gRowBuf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(xIdx0Buf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(uint32_t))));
        pipe->InitBuffer(xIdx1Buf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(uint32_t))));
        pipe->InitBuffer(wx0Buf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(wx1Buf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(float))));
    }

    __aicore__ inline void ProcessFast()
    {
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= tiling_.blockDim) {
            return;
        }
        const int64_t rowStart = blockIdx * tiling_.rowsPerCore;
        int64_t rowEnd = rowStart + tiling_.rowsPerCore;
        if (rowEnd > tiling_.totalRows) {
            rowEnd = tiling_.totalRows;
        }
        if (rowStart >= rowEnd || tiling_.totalRows <= 0) {
            return;
        }

        int64_t cursor = rowStart;
        while (cursor < rowEnd) {
            const int64_t plane = cursor / tiling_.h;
            const int64_t rStart = cursor % tiling_.h;
            int64_t len = rowEnd - cursor;
            if (len > tiling_.h - rStart) {
                len = tiling_.h - rStart;
            }
            ProcessPlaneSegment(plane, rStart, len);
            cursor += len;
        }
    }

    __aicore__ inline void ProcessScalar()
    {
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= tiling_.blockDim) {
            return;
        }
        const int64_t rowStart = blockIdx * tiling_.rowsPerCore;
        int64_t rowEnd = rowStart + tiling_.rowsPerCore;
        if (rowEnd > tiling_.totalRows) {
            rowEnd = tiling_.totalRows;
        }
        if (rowStart >= rowEnd || tiling_.totalRows <= 0) {
            return;
        }
        ScalarRows(rowStart, rowEnd);
    }

private:
    __aicore__ inline void RefRange(int64_t idx, int64_t count, int64_t& lo, int64_t& hi) const
    {
        const float lambdaF = static_cast<float>(tiling_.lambdaVal);
        lo = OgIndex::FloorToInt(lambdaF * (static_cast<float>(idx) - 0.5F) - 0.5F) - 1;
        hi = OgIndex::CeilToInt(lambdaF * (static_cast<float>(idx) + 1.5F) - 0.5F) + 1;
        lo = lo < 0 ? 0 : lo;
        hi = hi >= count ? count - 1 : hi;
    }

    __aicore__ inline float ChannelWeight(int64_t ref, int64_t idx) const
    {
        const float lambdaF = static_cast<float>(tiling_.lambdaVal);
        const float coord = (static_cast<float>(ref) + 0.5F) / lambdaF - 0.5F;
        const int64_t lo = OgIndex::FloorToInt(coord);
        const int64_t hi = OgIndex::CeilToInt(coord);
        const float frac = coord - static_cast<float>(lo);
        float w = 0.0F;
        if (lo == idx) {
            w += 1.0F - frac;
        }
        if (hi == idx) {
            w += frac;
        }
        return w;
    }

    __aicore__ inline void SpatialShift(int64_t ref, int64_t outCount, int64_t& base, int64_t& sx, float& frac) const
    {
        const float a = static_cast<float>(ref) - static_cast<float>(outCount) * 0.5F + 0.5F;
        base = OgIndex::FloorToInt(a);
        frac = a - static_cast<float>(base);
        sx = frac > 0.0F ? 1 : 0;
    }

    __aicore__ inline void BuildXTaps(int64_t up, bool& multiTap, bool& has0, bool& has1)
    {
        LocalTensor<uint32_t> xIdx0 = xIdx0Buf_.Get<uint32_t>();
        LocalTensor<uint32_t> xIdx1 = xIdx1Buf_.Get<uint32_t>();
        LocalTensor<float> wx0 = wx0Buf_.Get<float>();
        LocalTensor<float> wx1 = wx1Buf_.Get<float>();
        int64_t fu = 0;
        int64_t sx = 0;
        float fracU = 0.0F;
        SpatialShift(up, tiling_.uout, fu, sx, fracU);
        const float wf = 1.0F - fracU;
        const float wc = fracU;
        const int64_t lam = tiling_.lambdaVal;
        has0 = false;
        has1 = false;
        // λ>=2 时同一个输入列不可能同时命中 dx=0/1，合并成单次 Gather；
        // 只有 λ=1 且 half phase 时两个抽头会同时存在。
        multiTap = (lam == 1 && sx != 0);
        for (int64_t i = 0; i < tiling_.w; ++i) {
            uint32_t i0 = 0;
            uint32_t i1 = 0;
            float v0 = 0.0F;
            float v1 = 0.0F;
            const int64_t rem0 = i - fu;
            if (rem0 >= 0 && rem0 % lam == 0) {
                const int64_t x = rem0 / lam;
                if (x >= 0 && x < tiling_.wout) {
                    i0 = static_cast<uint32_t>(x * static_cast<int64_t>(sizeof(float)));
                    v0 = wf;
                    has0 = true;
                }
            }
            if (!multiTap && sx != 0) {
                const int64_t rem1 = i - fu - 1;
                if (rem1 >= 0 && rem1 % lam == 0) {
                    const int64_t x = rem1 / lam;
                    if (x >= 0 && x < tiling_.wout) {
                        i0 = static_cast<uint32_t>(x * static_cast<int64_t>(sizeof(float)));
                        v0 = wc;
                        has0 = true;
                    }
                }
            } else if (multiTap) {
                const int64_t rem1 = i - fu - 1;
                if (rem1 >= 0 && rem1 % lam == 0) {
                    const int64_t x = rem1 / lam;
                    if (x >= 0 && x < tiling_.wout) {
                        i1 = static_cast<uint32_t>(x * static_cast<int64_t>(sizeof(float)));
                        v1 = wc;
                        has1 = true;
                    }
                }
            }
            xIdx0.SetValue(static_cast<uint32_t>(i), i0);
            wx0.SetValue(static_cast<uint32_t>(i), v0);
            xIdx1.SetValue(static_cast<uint32_t>(i), i1);
            wx1.SetValue(static_cast<uint32_t>(i), v1);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    __aicore__ inline int64_t BandYRange(int64_t rStart, int64_t len, int64_t fy, int64_t sy, int64_t& yMin,
                                         int64_t& yMax) const
    {
        const int64_t lam = tiling_.lambdaVal;
        yMin = -1;
        yMax = -1;
        for (int64_t r = rStart; r < rStart + len; ++r) {
            const int64_t rem0 = r - fy;
            if (rem0 >= 0 && rem0 % lam == 0) {
                const int64_t y = rem0 / lam;
                if (y >= 0 && y < tiling_.hout) {
                    if (yMin < 0 || y < yMin) {
                        yMin = y;
                    }
                    if (y > yMax) {
                        yMax = y;
                    }
                }
            }
            if (sy != 0) {
                const int64_t rem1 = r - fy - 1;
                if (rem1 >= 0 && rem1 % lam == 0) {
                    const int64_t y = rem1 / lam;
                    if (y >= 0 && y < tiling_.hout) {
                        if (yMin < 0 || y < yMin) {
                            yMin = y;
                        }
                        if (y > yMax) {
                            yMax = y;
                        }
                    }
                }
            }
        }
        return yMax >= 0 ? (yMax - yMin + 1) : 0;
    }

    __aicore__ inline void ProcessPlaneSegment(int64_t plane, int64_t rStart, int64_t len)
    {
        const int64_t n = plane / tiling_.c;
        const int64_t cIdx = plane % tiling_.c;
        const int64_t v = cIdx / tiling_.uin;
        const int64_t u = cIdx % tiling_.uin;

        int64_t vpLo = 0;
        int64_t vpHi = 0;
        int64_t upLo = 0;
        int64_t upHi = 0;
        RefRange(v, tiling_.vout, vpLo, vpHi);
        RefRange(u, tiling_.uout, upLo, upHi);

        LocalTensor<float> accBuf = accBuf_.Get<float>();
        LocalTensor<float> planeBuf = planeBuf_.Get<float>();
        LocalTensor<float> gRow = gRowBuf_.Get<float>();
        LocalTensor<uint32_t> xIdx0 = xIdx0Buf_.Get<uint32_t>();
        LocalTensor<uint32_t> xIdx1 = xIdx1Buf_.Get<uint32_t>();
        LocalTensor<float> wx0 = wx0Buf_.Get<float>();
        LocalTensor<float> wx1 = wx1Buf_.Get<float>();
        const int64_t wPad = RowStridePad(tiling_.w);
        if (tiling_.rowsPerBand <= 0) {
            return;
        }

        // 带外层：一条带内累加所有 ref，然后整带回写；accBand 只需 rowsPerBand 行。
        for (int64_t bandStart = rStart; bandStart < rStart + len; bandStart += tiling_.rowsPerBand) {
            int64_t bandLen = rStart + len - bandStart;
            if (bandLen > tiling_.rowsPerBand) {
                bandLen = tiling_.rowsPerBand;
            }
            Duplicate(accBuf, 0.0F, static_cast<int32_t>(tiling_.rowsPerBand * wPad));

            for (int64_t up = upLo; up <= upHi; ++up) {
                const float wu = ChannelWeight(up, u);
                if (wu <= 0.0F) {
                    continue;
                }
                bool multiTap = false;
                bool has0 = false;
                bool has1 = false;
                BuildXTaps(up, multiTap, has0, has1);
                if (!has0 && !has1) {
                    continue;
                }
                for (int64_t vp = vpLo; vp <= vpHi; ++vp) {
                    const float wv = ChannelWeight(vp, v);
                    if (wv <= 0.0F) {
                        continue;
                    }
                    int64_t fy = 0;
                    int64_t sy = 0;
                    float fracY = 0.0F;
                    SpatialShift(vp, tiling_.vout, fy, sy, fracY);
                    const float wyf = 1.0F - fracY;
                    const float wyc = fracY;
                    const float channelW = wv * wu;

                    int64_t yMin = -1;
                    int64_t yMax = -1;
                    const int64_t outCount = BandYRange(bandStart, bandLen, fy, sy, yMin, yMax);
                    if (outCount <= 0) {
                        continue;
                    }
                    const int64_t planeBase = ((n * tiling_.vout + vp) * tiling_.uout + up) * tiling_.hout *
                                              tiling_.wout;
                    DataCopyExtParams params{
                        1, static_cast<uint32_t>(outCount * tiling_.wout * static_cast<int64_t>(sizeof(float))), 0, 0,
                        0};
                    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                    DataCopyPad(planeBuf, gradOutGm_[planeBase + yMin * tiling_.wout], params, padParams);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    for (int64_t r = bandStart; r < bandStart + bandLen; ++r) {
                        LocalTensor<float> accRow = accBuf[(r - bandStart) * wPad];
                        int64_t rows[2] = {0, 0};
                        float rowW[2] = {0.0F, 0.0F};
                        int64_t rowCount = 0;
                        const int64_t rem0 = r - fy;
                        if (rem0 >= 0 && rem0 % tiling_.lambdaVal == 0) {
                            const int64_t y = rem0 / tiling_.lambdaVal;
                            if (y >= 0 && y < tiling_.hout) {
                                rows[rowCount] = y;
                                rowW[rowCount] = wyf;
                                ++rowCount;
                            }
                        }
                        if (sy != 0 && wyc > 0.0F) {
                            const int64_t rem1 = r - fy - 1;
                            if (rem1 >= 0 && rem1 % tiling_.lambdaVal == 0) {
                                const int64_t y = rem1 / tiling_.lambdaVal;
                                if (y >= 0 && y < tiling_.hout) {
                                    rows[rowCount] = y;
                                    rowW[rowCount] = wyc;
                                    ++rowCount;
                                }
                            }
                        }
                        for (int64_t t = 0; t < rowCount; ++t) {
                            const uint32_t base = static_cast<uint32_t>((rows[t] - yMin) * tiling_.wout *
                                                                        static_cast<int64_t>(sizeof(float)));
                            const float scale = channelW * rowW[t];
                            if (multiTap) {
                                if (has0) {
                                    Gather(gRow, planeBuf, xIdx0, base, static_cast<uint32_t>(tiling_.w));
                                    Mul(gRow, gRow, wx0, static_cast<int32_t>(tiling_.w));
                                    Muls(gRow, gRow, scale, static_cast<int32_t>(tiling_.w));
                                    Add(accRow, accRow, gRow, static_cast<int32_t>(tiling_.w));
                                }
                                if (has1) {
                                    Gather(gRow, planeBuf, xIdx1, base, static_cast<uint32_t>(tiling_.w));
                                    Mul(gRow, gRow, wx1, static_cast<int32_t>(tiling_.w));
                                    Muls(gRow, gRow, scale, static_cast<int32_t>(tiling_.w));
                                    Add(accRow, accRow, gRow, static_cast<int32_t>(tiling_.w));
                                }
                            } else if (has0) {
                                Gather(gRow, planeBuf, xIdx0, base, static_cast<uint32_t>(tiling_.w));
                                Mul(gRow, gRow, wx0, static_cast<int32_t>(tiling_.w));
                                Muls(gRow, gRow, scale, static_cast<int32_t>(tiling_.w));
                                Add(accRow, accRow, gRow, static_cast<int32_t>(tiling_.w));
                            }
                        }
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (int64_t r = bandStart; r < bandStart + bandLen; ++r) {
                DataCopyExtParams params{1, static_cast<uint32_t>(tiling_.w * static_cast<int64_t>(sizeof(float))), 0,
                                         0, 0};
                DataCopyPad(gradInGm_[(plane * tiling_.h + r) * tiling_.w], accBuf[(r - bandStart) * wPad], params);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void ScalarRows(int64_t rowStart, int64_t rowEnd)
    {
        const float halfUout = static_cast<float>(tiling_.uout) * 0.5F;
        const float halfVout = static_cast<float>(tiling_.vout) * 0.5F;
        for (int64_t row = rowStart; row < rowEnd; ++row) {
            const int64_t plane = row / tiling_.h;
            const int64_t r = row % tiling_.h;
            const int64_t n = plane / tiling_.c;
            const int64_t cIdx = plane % tiling_.c;
            const int64_t v = cIdx / tiling_.uin;
            const int64_t u = cIdx % tiling_.uin;
            int64_t vpLo = 0;
            int64_t vpHi = 0;
            int64_t upLo = 0;
            int64_t upHi = 0;
            RefRange(v, tiling_.vout, vpLo, vpHi);
            RefRange(u, tiling_.uout, upLo, upHi);
            for (int64_t i = 0; i < tiling_.w; ++i) {
                float sum = 0.0F;
                for (int64_t vp = vpLo; vp <= vpHi; ++vp) {
                    const float wv = ChannelWeight(vp, v);
                    if (wv <= 0.0F) {
                        continue;
                    }
                    const float av = static_cast<float>(vp) - halfVout + 0.5F;
                    const int64_t fy = OgIndex::FloorToInt(av);
                    const float fracY = av - static_cast<float>(fy);
                    const int64_t sy = fracY > 0.0F ? 1 : 0;
                    for (int64_t up = upLo; up <= upHi; ++up) {
                        const float wu = ChannelWeight(up, u);
                        if (wu <= 0.0F) {
                            continue;
                        }
                        const float au = static_cast<float>(up) - halfUout + 0.5F;
                        const int64_t fu = OgIndex::FloorToInt(au);
                        const float fracX = au - static_cast<float>(fu);
                        const int64_t sx = fracX > 0.0F ? 1 : 0;
                        const int64_t base = ((n * tiling_.vout + vp) * tiling_.uout + up) * tiling_.hout *
                                             tiling_.wout;
                        for (int64_t dy = 0; dy <= sy; ++dy) {
                            const int64_t remY = r - fy - dy;
                            if (remY < 0 || remY % tiling_.lambdaVal != 0) {
                                continue;
                            }
                            const int64_t y = remY / tiling_.lambdaVal;
                            if (y < 0 || y >= tiling_.hout) {
                                continue;
                            }
                            const float wy = dy == 0 ? 1.0F - fracY : fracY;
                            for (int64_t dx = 0; dx <= sx; ++dx) {
                                const int64_t remX = i - fu - dx;
                                if (remX < 0 || remX % tiling_.lambdaVal != 0) {
                                    continue;
                                }
                                const int64_t x = remX / tiling_.lambdaVal;
                                if (x < 0 || x >= tiling_.wout) {
                                    continue;
                                }
                                const float wx = dx == 0 ? 1.0F - fracX : fracX;
                                sum += wv * wu * wy * wx * gradOutGm_.GetValue(base + y * tiling_.wout + x);
                            }
                        }
                    }
                }
                gradInGm_.SetValue((plane * tiling_.h + r) * tiling_.w + i, sum);
            }
        }
    }

    bool fast_ = true;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> planeBuf_;
    TBuf<TPosition::VECCALC> gRowBuf_;
    TBuf<TPosition::VECCALC> xIdx0Buf_;
    TBuf<TPosition::VECCALC> xIdx1Buf_;
    TBuf<TPosition::VECCALC> wx0Buf_;
    TBuf<TPosition::VECCALC> wx1Buf_;
    GlobalTensor<float> gradOutGm_;
    GlobalTensor<float> gradInGm_;
    SwapAlign2NatGradTilingData tiling_{};
};

} // namespace SwapAlign2NatGrad

#endif // SWAP_ALIGN2NAT_GRAD_IMPL_H
