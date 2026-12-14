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
 * See the License for the specific language.
 */

/**
 * Complex64MulGrad：
 *   gur =  gwr*vr + gwi*vi
 *   gui = -gwr*vi + gwi*vr
 *   gvr =  gwr*ur + gwi*ui
 *   gvi = -gwr*ui + gwi*ur
 *
 * 搬运与前向相同：连续搬 + 按 64 复数对齐的 B32 TransDataTo5HD 16×8 拆合。
 */

#ifndef COMPLEX64_MUL_GRAD_IMPL_H
#define COMPLEX64_MUL_GRAD_IMPL_H

#include "og_elementwise_kernel.h"

#include "complex64_mul_grad_tiling.h"

namespace Complex64MulGrad {

using namespace AscendC;

constexpr int32_t IN_SLOTS = 3;
constexpr int32_t OUT_SLOTS = 1;

class Complex64MulGradKernel : public OgOpsKernel::ElementwiseTileKernel<Complex64MulGradKernel> {
public:
    __aicore__ inline Complex64MulGradKernel() {}

    __aicore__ inline void Init(GM_ADDR gw, GM_ADDR u, GM_ADDR v, GM_ADDR gu, GM_ADDR gv,
                                const Complex64MulGradTilingData& tiling, TPipe* pipe)
    {
        const int64_t numel = tiling.totalElems;
        gwGm_.SetGlobalBuffer((__gm__ float*)gw, numel * 2);
        uGm_.SetGlobalBuffer((__gm__ float*)u, numel * 2);
        vGm_.SetGlobalBuffer((__gm__ float*)v, numel * 2);
        guGm_.SetGlobalBuffer((__gm__ float*)gu, numel * 2);
        gvGm_.SetGlobalBuffer((__gm__ float*)gv, numel * 2);
        InitTiles(numel, tiling.tileFloats, tiling.coreNum, IN_SLOTS, OUT_SLOTS, pipe, OgOpsKernel::INTERLEAVE_FLOATS,
                  0, OgOpsKernel::C64_SIMD_COMPLEXES);
        const uint32_t tileBytes = SlotStride() * sizeof(float);
        pipe->InitBuffer(gwNchwBuf_, tileBytes);
        pipe->InitBuffer(uNchwBuf_, tileBytes);
        pipe->InitBuffer(vNchwBuf_, tileBytes);
        pipe->InitBuffer(colPingBuf_, tileBytes);
    }

    __aicore__ inline void Process()
    {
        if (len_ <= 0 || tileFloats_ <= 0) {
            return;
        }
        PipeBarrier<PIPE_ALL>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        IssueLoad(offset_, TileLen(0));
        for (int64_t done = 0; done < len_; done += tileFloats_) {
            const int32_t cur = TileLen(done);
            const int64_t gmOff = offset_ + done;
            const int64_t next = done + tileFloats_;
            LocalTensor<float> in = inQue_.DeQue<float>();
            if (next < len_) {
                IssueLoad(offset_ + next, TileLen(next));
            }
            ProcessInTile(gmOff, cur, tmp, in);
        }
    }

    __aicore__ inline void IssueLoad(int64_t gmOff, int32_t cur)
    {
        const uint32_t t = SlotStride();
        const int64_t base = gmOff * 2;
        const int32_t floats = cur * 2;
        LocalTensor<float> in = inQue_.AllocTensor<float>();
        if ((cur % OgOpsKernel::C64_SIMD_COMPLEXES) != 0) {
            ZeroSimdTail(in[0], cur);
            ZeroSimdTail(in[t], cur);
            ZeroSimdTail(in[2 * t], cur);
            WaitVectorBeforeCopyIn();
        }
        CopyInPad(in[0], gwGm_[base], floats);
        CopyInPad(in[t], uGm_[base], floats);
        CopyInPad(in[2 * t], vGm_[base], floats);
        inQue_.EnQue(in);
    }

    __aicore__ inline LocalTensor<float> LoadTile(int64_t gmOff, int32_t cur)
    {
        IssueLoad(gmOff, cur);
        return inQue_.DeQue<float>();
    }

    __aicore__ inline void ProcessTile(int64_t gmOff, int32_t cur, LocalTensor<float> tmp)
    {
        ProcessInTile(gmOff, cur, tmp, LoadTile(gmOff, cur));
    }

    __aicore__ inline void ProcessInTile(int64_t gmOff, int32_t cur, LocalTensor<float> tmp, LocalTensor<float> in)
    {
        const int32_t n = AlignSimdComplexes(cur);
        const uint32_t t = SlotStride();
        LocalTensor<float> gwN = gwNchwBuf_.Get<float>();
        LocalTensor<float> uN = uNchwBuf_.Get<float>();
        LocalTensor<float> vN = vNchwBuf_.Get<float>();

        DeinterleaveC2(gwN, in[0], n);
        DeinterleaveC2(uN, in[t], n);
        DeinterleaveC2(vN, in[2 * t], n);
        inQue_.FreeTensor(in);
        LocalTensor<float> colPing = colPingBuf_.Get<float>();

        LocalTensor<float> gwr = gwN;
        LocalTensor<float> gwi = gwN[n];
        LocalTensor<float> ur = uN;
        LocalTensor<float> ui = uN[n];
        LocalTensor<float> vr = vN;
        LocalTensor<float> vi = vN[n];

        Mul(tmp, gwr, vr, n);
        Mul(tmp[n], gwi, vi, n);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[n], n);
        PipeBarrier<PIPE_V>();
        Mul(tmp[n], gwi, vr, n);
        Mul(vN, gwr, vi, n);
        PipeBarrier<PIPE_V>();
        Sub(tmp[n], tmp[n], vN, n);

        LocalTensor<float> out = outQue_.AllocTensor<float>();
        InterleaveC2(out, tmp, colPing, colPing, n);
        outQue_.EnQue(out);
        out = outQue_.DeQue<float>();
        CopyOutPad(guGm_[gmOff * 2], out, cur * 2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        outQue_.FreeTensor(out);

        Mul(tmp, gwr, ur, n);
        Mul(tmp[n], gwi, ui, n);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[n], n);
        PipeBarrier<PIPE_V>();
        Mul(tmp[n], gwi, ur, n);
        Mul(vN, gwr, ui, n);
        PipeBarrier<PIPE_V>();
        Sub(tmp[n], tmp[n], vN, n);
        StoreInterleaved(gvGm_[gmOff * 2], tmp, colPing, colPing, n, cur);
    }

private:
    __aicore__ inline void StoreInterleaved(GlobalTensor<float> dstGm, LocalTensor<float> planar,
                                            LocalTensor<float> scratchA, LocalTensor<float> scratchB, int32_t n,
                                            int32_t cur)
    {
        LocalTensor<float> out = outQue_.AllocTensor<float>();
        InterleaveC2(out, planar, scratchA, scratchB, n);
        outQue_.EnQue(out);
        out = outQue_.DeQue<float>();
        CopyOutPad(dstGm, out, cur * 2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        outQue_.FreeTensor(out);
    }

    GlobalTensor<float> gwGm_, uGm_, vGm_, guGm_, gvGm_;
    TBuf<TPosition::VECCALC> gwNchwBuf_;
    TBuf<TPosition::VECCALC> uNchwBuf_;
    TBuf<TPosition::VECCALC> vNchwBuf_;
    TBuf<TPosition::VECCALC> colPingBuf_;
};

} // namespace Complex64MulGrad

#endif
