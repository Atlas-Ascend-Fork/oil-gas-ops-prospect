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
 * SwapAlign2Nat 前向 AIV kernel。
 *
 * 快路径（tiling key 0）：
 *   输出按整行分核，每个核独占若干完整输出行（核边界 64B 对齐）。
 *   o_y = y*lambda + (v' - V'/2 + 0.5)，其小数部分与 y 无关；o_x 同理。
 *   因此固定 (v', u') 后每行只有 1~2 个源行、每列只有 1~2 个源列：
 *     - 每个 chunk 把源行整段搬到 UB，向量混合 <=4 个 channel；
 *     - 每行用 Gather 按字节偏移取 lambda 步长的列；
 *     - 越界 pad_val 用解析修正项 padVal*(1 - A*B*C*xsum) 处理。
 *
 * 标量兜底（tiling key 1）：固定相位向量化缓冲放不下的超大 W，逐元素计算，
 * 只保证正确性。
 */

#ifndef SWAP_ALIGN2NAT_IMPL_H
#define SWAP_ALIGN2NAT_IMPL_H

#include "kernel_operator.h"
#include "og_index_kernel.h"

#include "swap_align2nat_tiling.h"

namespace SwapAlign2Nat {

using namespace AscendC;

constexpr uint32_t kAlignBytes = 32;
constexpr int64_t kMaxChannelTaps = 4;

__aicore__ inline uint32_t AlignBufferBytes(int64_t bytes)
{
    if (bytes <= 0) {
        return kAlignBytes;
    }
    const int64_t aligned = ((bytes + static_cast<int64_t>(kAlignBytes) - 1) / static_cast<int64_t>(kAlignBytes)) *
                            static_cast<int64_t>(kAlignBytes);
    return static_cast<uint32_t>(aligned);
}

struct ChannelTap {
    int64_t planeOff = 0; // v*U + u
    float weight = 0.0F;  // w_v * w_u
};

struct PlaneCtx {
    int64_t n = 0;
    int64_t plane = 0;
    int64_t vp = 0;
    int64_t up = 0;
    int64_t h = 0;
    int64_t w = 0;
    int64_t hout = 0;
    int64_t wout = 0;
    int64_t c = 0;
    int64_t lam = 1;
    float aSum = 0.0F;
    float bSum = 0.0F;
    int64_t fy = 0;
    float fracY = 0.0F;
    int64_t sy = 0;
    ChannelTap taps[kMaxChannelTaps];
    int64_t tapCount = 0;
    bool hasX0 = false;
    bool hasX1 = false;
};

class SwapAlign2NatKernel {
public:
    __aicore__ inline SwapAlign2NatKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SwapAlign2NatTilingData& tiling, TPipe* pipe, bool fast)
    {
        tiling_ = tiling;
        xGm_.SetGlobalBuffer((__gm__ float*)x, tiling_.n * tiling_.c * tiling_.h * tiling_.w);
        yGm_.SetGlobalBuffer((__gm__ float*)y, tiling_.totalOut);
        fast_ = fast;
        if (!fast_) {
            return;
        }
        const int64_t w = tiling_.w > 0 ? tiling_.w : 1;
        const int64_t wout = tiling_.wout > 0 ? tiling_.wout : 1;
        const int64_t bandRows = tiling_.chunkSrcRows > 0 ? tiling_.chunkSrcRows : 1;
        const int64_t bandFloats = bandRows * w;
        pipe->InitBuffer(mixBandBuf_, AlignBufferBytes(bandFloats * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(loadBandBuf_, AlignBufferBytes(bandFloats * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(rowABuf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(rowBBuf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(yIdxBuf_, AlignBufferBytes(w * static_cast<int64_t>(sizeof(uint32_t))));
        pipe->InitBuffer(gRowBuf_, AlignBufferBytes(wout * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(outRowBuf_, AlignBufferBytes(wout * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(xIdx0Buf_, AlignBufferBytes(wout * static_cast<int64_t>(sizeof(uint32_t))));
        pipe->InitBuffer(xIdx1Buf_, AlignBufferBytes(wout * static_cast<int64_t>(sizeof(uint32_t))));
        pipe->InitBuffer(wx0Buf_, AlignBufferBytes(wout * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(wx1Buf_, AlignBufferBytes(wout * static_cast<int64_t>(sizeof(float))));
        pipe->InitBuffer(xsumBuf_, AlignBufferBytes(wout * static_cast<int64_t>(sizeof(float))));

        // 行内取列的固定字节偏移：i * sizeof(float)。
        LocalTensor<uint32_t> yIdx = yIdxBuf_.Get<uint32_t>();
        for (int64_t i = 0; i < w; ++i) {
            yIdx.SetValue(static_cast<uint32_t>(i), static_cast<uint32_t>(i * static_cast<int64_t>(sizeof(float))));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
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
            const int64_t plane = cursor / tiling_.hout;
            const int64_t yStart = cursor % tiling_.hout;
            int64_t len = rowEnd - cursor;
            if (len > tiling_.hout - yStart) {
                len = tiling_.hout - yStart;
            }
            ProcessPlaneSegment(plane, yStart, len);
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
    __aicore__ inline void CollectChannelTaps(PlaneCtx& ctx, int64_t vp, int64_t up)
    {
        const float lambdaF = static_cast<float>(tiling_.lambdaVal);
        const float ov = (static_cast<float>(vp) + 0.5F) / lambdaF - 0.5F;
        int64_t vf = OgIndex::FloorToInt(ov);
        const float vfrac = ov - static_cast<float>(vf);
        const int64_t vc = vf + (vfrac > 0.0F ? 1 : 0);
        const float ou = (static_cast<float>(up) + 0.5F) / lambdaF - 0.5F;
        int64_t uf = OgIndex::FloorToInt(ou);
        const float ufrac = ou - static_cast<float>(uf);
        const int64_t uc = uf + (ufrac > 0.0F ? 1 : 0);

        int64_t vIdx[2] = {vf, vc};
        float vW[2] = {1.0F - vfrac, vfrac};
        int64_t vCnt = 1 + (vfrac > 0.0F ? 1 : 0);
        int64_t uIdx[2] = {uf, uc};
        float uW[2] = {1.0F - ufrac, ufrac};
        int64_t uCnt = 1 + (ufrac > 0.0F ? 1 : 0);

        ctx.aSum = 0.0F;
        ctx.bSum = 0.0F;
        ctx.tapCount = 0;
        for (int64_t i = 0; i < vCnt; ++i) {
            if (vIdx[i] < 0 || vIdx[i] >= tiling_.vin) {
                continue;
            }
            ctx.aSum += vW[i];
            for (int64_t j = 0; j < uCnt; ++j) {
                if (uIdx[j] < 0 || uIdx[j] >= tiling_.uin) {
                    continue;
                }
                if (vW[i] * uW[j] <= 0.0F) {
                    continue;
                }
                if (ctx.tapCount < kMaxChannelTaps) {
                    ctx.taps[ctx.tapCount].planeOff = vIdx[i] * tiling_.uin + uIdx[j];
                    ctx.taps[ctx.tapCount].weight = vW[i] * uW[j];
                    ++ctx.tapCount;
                }
            }
        }
        for (int64_t j = 0; j < uCnt; ++j) {
            if (uIdx[j] >= 0 && uIdx[j] < tiling_.uin) {
                ctx.bSum += uW[j];
            }
        }
    }

    __aicore__ inline void BuildXTaps(int64_t up, PlaneCtx& ctx)
    {
        LocalTensor<uint32_t> xIdx0 = xIdx0Buf_.Get<uint32_t>();
        LocalTensor<uint32_t> xIdx1 = xIdx1Buf_.Get<uint32_t>();
        LocalTensor<float> wx0 = wx0Buf_.Get<float>();
        LocalTensor<float> wx1 = wx1Buf_.Get<float>();
        LocalTensor<float> xsum = xsumBuf_.Get<float>();
        const float lambdaF = static_cast<float>(tiling_.lambdaVal);
        const float au = static_cast<float>(up) - static_cast<float>(tiling_.uout) * 0.5F + 0.5F;
        ctx.hasX0 = false;
        ctx.hasX1 = false;
        for (int64_t x = 0; x < ctx.wout; ++x) {
            const float ox = static_cast<float>(x) * lambdaF + au;
            const int64_t fx = OgIndex::FloorToInt(ox);
            const float frac = ox - static_cast<float>(fx);
            uint32_t i0 = 0;
            uint32_t i1 = 0;
            float v0 = 0.0F;
            float v1 = 0.0F;
            if (fx >= 0 && fx < ctx.w) {
                i0 = static_cast<uint32_t>(fx * static_cast<int64_t>(sizeof(float)));
                v0 = 1.0F - frac;
                ctx.hasX0 = true;
            }
            if (frac > 0.0F && fx + 1 >= 0 && fx + 1 < ctx.w) {
                i1 = static_cast<uint32_t>((fx + 1) * static_cast<int64_t>(sizeof(float)));
                v1 = frac;
                ctx.hasX1 = true;
            }
            xIdx0.SetValue(static_cast<uint32_t>(x), i0);
            xIdx1.SetValue(static_cast<uint32_t>(x), i1);
            wx0.SetValue(static_cast<uint32_t>(x), v0);
            wx1.SetValue(static_cast<uint32_t>(x), v1);
            xsum.SetValue(static_cast<uint32_t>(x), 1.0F - (v0 + v1));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    __aicore__ inline void ProcessPlaneSegment(int64_t plane, int64_t yStart, int64_t len)
    {
        const int64_t perPlane = tiling_.vout * tiling_.uout;
        const int64_t n = plane / perPlane;
        const int64_t rem = plane % perPlane;
        const int64_t vp = rem / tiling_.uout;
        const int64_t up = rem % tiling_.uout;

        PlaneCtx ctx;
        ctx.n = n;
        ctx.plane = plane;
        ctx.vp = vp;
        ctx.up = up;
        ctx.h = tiling_.h;
        ctx.w = tiling_.w;
        ctx.hout = tiling_.hout;
        ctx.wout = tiling_.wout;
        ctx.c = tiling_.c;
        ctx.lam = tiling_.lambdaVal;

        const float a = static_cast<float>(vp) - static_cast<float>(tiling_.vout) * 0.5F + 0.5F;
        ctx.fy = OgIndex::FloorToInt(a);
        ctx.fracY = a - static_cast<float>(ctx.fy);
        ctx.sy = ctx.fracY > 0.0F ? 1 : 0;

        CollectChannelTaps(ctx, vp, up);
        BuildXTaps(up, ctx);

        if (tiling_.chunkSrcRows >= 2) {
            ProcessBandRows(ctx, yStart, len);
        } else {
            ProcessSingleRows(ctx, yStart, len);
        }
    }

    __aicore__ inline void ComputeRowTaps(const PlaneCtx& ctx, int64_t y, int64_t* rows, float* weights,
                                          int64_t& rowCount, float& cSum)
    {
        rowCount = 0;
        cSum = 0.0F;
        const int64_t r0 = ctx.lam * y + ctx.fy;
        if (r0 >= 0 && r0 < ctx.h) {
            rows[rowCount] = r0;
            weights[rowCount] = 1.0F - ctx.fracY;
            cSum += weights[rowCount];
            ++rowCount;
        }
        if (ctx.sy != 0 && r0 + 1 >= 0 && r0 + 1 < ctx.h) {
            rows[rowCount] = r0 + 1;
            weights[rowCount] = ctx.fracY;
            cSum += weights[rowCount];
            ++rowCount;
        }
    }

    __aicore__ inline void AccumulateXTaps(const LocalTensor<float>& row, const PlaneCtx& ctx,
                                           const LocalTensor<float>& outRow, float rowWeight)
    {
        LocalTensor<float> gRow = gRowBuf_.Get<float>();
        LocalTensor<uint32_t> xIdx0 = xIdx0Buf_.Get<uint32_t>();
        LocalTensor<uint32_t> xIdx1 = xIdx1Buf_.Get<uint32_t>();
        LocalTensor<float> wx0 = wx0Buf_.Get<float>();
        LocalTensor<float> wx1 = wx1Buf_.Get<float>();
        if (ctx.hasX0) {
            Gather(gRow, row, xIdx0, 0, static_cast<uint32_t>(ctx.wout));
            Mul(gRow, gRow, wx0, static_cast<int32_t>(ctx.wout));
            Muls(gRow, gRow, rowWeight, static_cast<int32_t>(ctx.wout));
            Add(outRow, outRow, gRow, static_cast<int32_t>(ctx.wout));
        }
        if (ctx.hasX1) {
            Gather(gRow, row, xIdx1, 0, static_cast<uint32_t>(ctx.wout));
            Mul(gRow, gRow, wx1, static_cast<int32_t>(ctx.wout));
            Muls(gRow, gRow, rowWeight, static_cast<int32_t>(ctx.wout));
            Add(outRow, outRow, gRow, static_cast<int32_t>(ctx.wout));
        }
    }

    __aicore__ inline void ApplyPadCorrection(const LocalTensor<float>& outRow, float abc)
    {
        LocalTensor<float> gRow = gRowBuf_.Get<float>();
        LocalTensor<float> xsum = xsumBuf_.Get<float>();
        const float padVal = tiling_.padVal;
        Muls(gRow, xsum, padVal * abc, static_cast<int32_t>(tiling_.wout));
        Adds(gRow, gRow, padVal * (1.0F - abc), static_cast<int32_t>(tiling_.wout));
        Add(outRow, outRow, gRow, static_cast<int32_t>(tiling_.wout));
    }

    __aicore__ inline void WriteOutRow(int64_t offset, const LocalTensor<float>& outRow)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams params{1, static_cast<uint32_t>(tiling_.wout * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPad(yGm_[offset], outRow, params);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void ProcessBandRows(const PlaneCtx& ctx, int64_t yStart, int64_t len)
    {
        LocalTensor<float> mixBand = mixBandBuf_.Get<float>();
        LocalTensor<float> loadBand = loadBandBuf_.Get<float>();
        LocalTensor<float> rowA = rowABuf_.Get<float>();
        LocalTensor<float> outRow = outRowBuf_.Get<float>();
        LocalTensor<uint32_t> yIdx = yIdxBuf_.Get<uint32_t>();
        if (tiling_.rowsPerChunk <= 0) {
            return;
        }
        const int64_t yEnd = yStart + len;

        for (int64_t y0 = yStart; y0 < yEnd;) {
            int64_t chunk = tiling_.rowsPerChunk;
            if (chunk > yEnd - y0) {
                chunk = yEnd - y0;
            }
            const int64_t rStart = ctx.lam * y0 + ctx.fy;
            const int64_t rEnd = ctx.lam * (y0 + chunk - 1) + ctx.fy + ctx.sy;
            const int64_t rLo = rStart < 0 ? 0 : rStart;
            const int64_t rHi = rEnd >= ctx.h ? ctx.h - 1 : rEnd;
            const bool hasBand = (rLo <= rHi) && ctx.tapCount > 0;
            const int64_t bandLen = hasBand ? (rHi - rLo + 1) * ctx.w : 0;

            if (hasBand) {
                for (int64_t k = 0; k < ctx.tapCount; ++k) {
                    const int64_t srcOff = ((ctx.n * ctx.c + ctx.taps[k].planeOff) * ctx.h + rLo) * ctx.w;
                    DataCopyExtParams params{1, static_cast<uint32_t>(bandLen * static_cast<int64_t>(sizeof(float))), 0,
                                             0, 0};
                    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                    DataCopyPad(loadBand, xGm_[srcOff], params, padParams);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (k == 0) {
                        Muls(mixBand, loadBand, ctx.taps[k].weight, static_cast<int32_t>(bandLen));
                    } else {
                        Muls(loadBand, loadBand, ctx.taps[k].weight, static_cast<int32_t>(bandLen));
                        Add(mixBand, mixBand, loadBand, static_cast<int32_t>(bandLen));
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
            }

            for (int64_t y = y0; y < y0 + chunk; ++y) {
                int64_t rows[2] = {0, 0};
                float weights[2] = {0.0F, 0.0F};
                int64_t rowCount = 0;
                float cSum = 0.0F;
                ComputeRowTaps(ctx, y, rows, weights, rowCount, cSum);
                const float abc = ctx.aSum * ctx.bSum * cSum;
                Duplicate(outRow, 0.0F, static_cast<int32_t>(tiling_.wout));
                if (hasBand && abc > 0.0F) {
                    for (int64_t t = 0; t < rowCount; ++t) {
                        const int64_t rel = rows[t] - rLo;
                        const uint32_t base = static_cast<uint32_t>(rel * ctx.w * static_cast<int64_t>(sizeof(float)));
                        Gather(rowA, mixBand, yIdx, base, static_cast<uint32_t>(ctx.w));
                        AccumulateXTaps(rowA, ctx, outRow, weights[t]);
                    }
                }
                ApplyPadCorrection(outRow, abc);
                WriteOutRow((ctx.plane * tiling_.hout + y) * tiling_.wout, outRow);
            }
            y0 += chunk;
        }
    }

    __aicore__ inline void ProcessSingleRows(const PlaneCtx& ctx, int64_t yStart, int64_t len)
    {
        LocalTensor<float> rowA = rowABuf_.Get<float>();
        LocalTensor<float> rowB = rowBBuf_.Get<float>();
        LocalTensor<float> outRow = outRowBuf_.Get<float>();
        const int64_t yEnd = yStart + len;
        for (int64_t y = yStart; y < yEnd; ++y) {
            int64_t rows[2] = {0, 0};
            float weights[2] = {0.0F, 0.0F};
            int64_t rowCount = 0;
            float cSum = 0.0F;
            ComputeRowTaps(ctx, y, rows, weights, rowCount, cSum);
            const float abc = ctx.aSum * ctx.bSum * cSum;
            Duplicate(outRow, 0.0F, static_cast<int32_t>(tiling_.wout));
            if (abc > 0.0F) {
                for (int64_t t = 0; t < rowCount; ++t) {
                    bool first = true;
                    for (int64_t k = 0; k < ctx.tapCount; ++k) {
                        const int64_t srcOff = ((ctx.n * ctx.c + ctx.taps[k].planeOff) * ctx.h + rows[t]) * ctx.w;
                        DataCopyExtParams params{1, static_cast<uint32_t>(ctx.w * static_cast<int64_t>(sizeof(float))),
                                                 0, 0, 0};
                        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                        DataCopyPad(rowB, xGm_[srcOff], params, padParams);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        const float scale = ctx.taps[k].weight * weights[t];
                        if (first) {
                            Muls(rowA, rowB, scale, static_cast<int32_t>(ctx.w));
                            first = false;
                        } else {
                            Muls(rowB, rowB, scale, static_cast<int32_t>(ctx.w));
                            Add(rowA, rowA, rowB, static_cast<int32_t>(ctx.w));
                        }
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    }
                    if (!first) {
                        AccumulateXTaps(rowA, ctx, outRow, 1.0F);
                    }
                }
            }
            ApplyPadCorrection(outRow, abc);
            WriteOutRow((ctx.plane * tiling_.hout + y) * tiling_.wout, outRow);
        }
    }

    __aicore__ inline float PixelOrPad(int64_t n, int64_t v, int64_t u, int64_t y, int64_t x) const
    {
        if (v < 0 || v >= tiling_.vin || u < 0 || u >= tiling_.uin || y < 0 || y >= tiling_.h || x < 0 ||
            x >= tiling_.w) {
            return tiling_.padVal;
        }
        return xGm_.GetValue(((n * tiling_.c + v * tiling_.uin + u) * tiling_.h + y) * tiling_.w + x);
    }

    __aicore__ inline void ScalarRows(int64_t rowStart, int64_t rowEnd)
    {
        const float lambdaF = static_cast<float>(tiling_.lambdaVal);
        const float halfUout = static_cast<float>(tiling_.uout) * 0.5F;
        const float halfVout = static_cast<float>(tiling_.vout) * 0.5F;
        for (int64_t row = rowStart; row < rowEnd; ++row) {
            const int64_t plane = row / tiling_.hout;
            const int64_t y = row % tiling_.hout;
            const int64_t n = plane / (tiling_.vout * tiling_.uout);
            const int64_t rem = plane % (tiling_.vout * tiling_.uout);
            const int64_t vp = rem / tiling_.uout;
            const int64_t up = rem % tiling_.uout;
            const float oy = static_cast<float>(y) * lambdaF + static_cast<float>(vp) - halfVout + 0.5F;
            const float ou = (static_cast<float>(up) + 0.5F) / lambdaF - 0.5F;
            const int64_t yf = OgIndex::FloorToInt(oy);
            const int64_t yc = OgIndex::CeilToInt(oy);
            const float ywc = oy - static_cast<float>(yf);
            const float ywf = 1.0F - ywc;
            const int64_t uf = OgIndex::FloorToInt(ou);
            const int64_t uc = OgIndex::CeilToInt(ou);
            const float uwc = ou - static_cast<float>(uf);
            const float uwf = 1.0F - uwc;
            for (int64_t x = 0; x < tiling_.wout; ++x) {
                const float ox = static_cast<float>(x) * lambdaF + static_cast<float>(up) - halfUout + 0.5F;
                const float ov = (static_cast<float>(vp) + 0.5F) / lambdaF - 0.5F;
                const int64_t xf = OgIndex::FloorToInt(ox);
                const int64_t xc = OgIndex::CeilToInt(ox);
                const float xwc = ox - static_cast<float>(xf);
                const float xwf = 1.0F - xwc;
                const int64_t vf = OgIndex::FloorToInt(ov);
                const int64_t vc = OgIndex::CeilToInt(ov);
                const float vwc = ov - static_cast<float>(vf);
                const float vwf = 1.0F - vwc;

                const int64_t yIdx[2] = {yf, yc};
                const int64_t xIdx[2] = {xf, xc};
                const int64_t vIdx[2] = {vf, vc};
                const int64_t uIdx[2] = {uf, uc};
                const float yW[2] = {ywf, ywc};
                const float xW[2] = {xwf, xwc};
                const float vW[2] = {vwf, vwc};
                const float uW[2] = {uwf, uwc};

                float value = 0.0F;
                for (int a = 0; a < 2; ++a) {
                    for (int b = 0; b < 2; ++b) {
                        for (int d = 0; d < 2; ++d) {
                            for (int e = 0; e < 2; ++e) {
                                const float weight = yW[a] * xW[b] * vW[d] * uW[e];
                                if (weight == 0.0F) {
                                    continue;
                                }
                                value += weight * PixelOrPad(n, vIdx[d], uIdx[e], yIdx[a], xIdx[b]);
                            }
                        }
                    }
                }
                yGm_.SetValue(row * tiling_.wout + x, value);
            }
        }
    }

    bool fast_ = true;
    TBuf<TPosition::VECCALC> mixBandBuf_;
    TBuf<TPosition::VECCALC> loadBandBuf_;
    TBuf<TPosition::VECCALC> rowABuf_;
    TBuf<TPosition::VECCALC> rowBBuf_;
    TBuf<TPosition::VECCALC> yIdxBuf_;
    TBuf<TPosition::VECCALC> gRowBuf_;
    TBuf<TPosition::VECCALC> outRowBuf_;
    TBuf<TPosition::VECCALC> xIdx0Buf_;
    TBuf<TPosition::VECCALC> xIdx1Buf_;
    TBuf<TPosition::VECCALC> wx0Buf_;
    TBuf<TPosition::VECCALC> wx1Buf_;
    TBuf<TPosition::VECCALC> xsumBuf_;
    GlobalTensor<float> xGm_;
    GlobalTensor<float> yGm_;
    SwapAlign2NatTilingData tiling_{};
};

} // namespace SwapAlign2Nat

#endif // SWAP_ALIGN2NAT_IMPL_H
