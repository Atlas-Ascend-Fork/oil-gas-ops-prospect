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
 * Complex64Mul AIV kernel。
 *
 * GM 上 complex64 为 [r,i,r,i,...]。连续搬入后 16×8 拆成平面做复数乘，再合回。
 * 三路流水：MTE2 搬下一拍，V 算本拍，MTE3 写上一拍。合回是向量 16×8，不占 MTE3。
 *
 * 见 SKILLS/ascendc-c64-copy-split。
 */

#ifndef COMPLEX64_MUL_IMPL_H
#define COMPLEX64_MUL_IMPL_H

#include "og_elementwise_kernel.h"

#include "complex64_mul_tiling.h"

namespace Complex64Mul {

using namespace AscendC;

constexpr int32_t IN_SLOTS = 2;
constexpr int32_t OUT_SLOTS = 1;

class Complex64MulKernel : public OgOpsKernel::ElementwiseTileKernel<Complex64MulKernel> {
public:
    __aicore__ inline Complex64MulKernel() {}

    __aicore__ inline void Init(GM_ADDR u, GM_ADDR v, GM_ADDR w, const Complex64MulTilingData& tiling, TPipe* pipe)
    {
        const int64_t numel = tiling.totalElems;
        uGm_.SetGlobalBuffer((__gm__ float*)u, numel * 2);
        vGm_.SetGlobalBuffer((__gm__ float*)v, numel * 2);
        wGm_.SetGlobalBuffer((__gm__ float*)w, numel * 2);
        InitTiles(numel, tiling.tileFloats, tiling.coreNum, IN_SLOTS, OUT_SLOTS, pipe, OgOpsKernel::INTERLEAVE_FLOATS,
                  0, OgOpsKernel::C64_SIMD_COMPLEXES);
        const uint32_t tileBytes = SlotStride() * sizeof(float);
        pipe->InitBuffer(uNchwBuf_, tileBytes);
        pipe->InitBuffer(vNchwBuf_, tileBytes);
    }

    /**
     * 三路流水：MTE2 搬下一拍，V 算本拍（拆、乘、合回），MTE3 写上一拍。
     * 合回是 16×8，不占 MTE3，所以能和 GM 写出重叠。
     */
    __aicore__ inline void Process()
    {
        if (len_ <= 0 || tileFloats_ <= 0) {
            return;
        }
        IssueLoad(offset_, TileLen(0));
        LocalTensor<float> inflight;
        bool hasInflight = false;
        for (int64_t done = 0; done < len_; done += tileFloats_) {
            const int32_t cur = TileLen(done);
            const int64_t gmOff = offset_ + done;
            const int64_t next = done + tileFloats_;
            LocalTensor<float> in = inQue_.DeQue<float>();
            if (next < len_) {
                IssueLoad(offset_ + next, TileLen(next));
            }
            LocalTensor<float> out = ComputePack(in, AlignSimdComplexes(cur));
            if (hasInflight) {
                WaitStore(inflight);
            }
            CopyOutPad(wGm_[gmOff * 2], out, cur * 2);
            inflight = out;
            hasInflight = true;
        }
        if (hasInflight) {
            WaitStore(inflight);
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
            WaitVectorBeforeCopyIn();
        }
        CopyInPad(in[0], uGm_[base], floats);
        CopyInPad(in[t], vGm_[base], floats);
        inQue_.EnQue(in);
    }

    __aicore__ inline LocalTensor<float> LoadTile(int64_t gmOff, int32_t cur)
    {
        IssueLoad(gmOff, cur);
        return inQue_.DeQue<float>();
    }

    __aicore__ inline void ProcessTile(int64_t gmOff, int32_t cur, LocalTensor<float> tmp)
    {
        LocalTensor<float> out = ComputePack(LoadTile(gmOff, cur), AlignSimdComplexes(cur));
        CopyOutPad(wGm_[gmOff * 2], out, cur * 2);
        WaitStore(out);
        (void)tmp;
    }

    __aicore__ inline LocalTensor<float> ComputePack(LocalTensor<float> in, int32_t n)
    {
        const uint32_t stride = SlotStride();
        LocalTensor<float> uN = uNchwBuf_.Get<float>();
        LocalTensor<float> vN = vNchwBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        DeinterleaveC2(uN, in[0], n);
        DeinterleaveC2(vN, in[stride], n);
        inQue_.FreeTensor(in);

        LocalTensor<float> ur = uN;
        LocalTensor<float> ui = uN[n];
        LocalTensor<float> vr = vN;
        LocalTensor<float> vi = vN[n];
        Mul(tmp, ur, vr, n);
        Mul(tmp[n], ui, vi, n);
        PipeBarrier<PIPE_V>();
        Sub(tmp, tmp, tmp[n], n);
        PipeBarrier<PIPE_V>();
        Mul(tmp[n], ur, vi, n);
        Mul(uN, ui, vr, n);
        PipeBarrier<PIPE_V>();
        Add(tmp[n], tmp[n], uN, n);

        LocalTensor<float> out = outQue_.AllocTensor<float>();
        InterleaveFromPlanes(out, tmp, tmp[n], n);
        outQue_.EnQue(out);
        return outQue_.DeQue<float>();
    }

    __aicore__ inline void WaitStore(LocalTensor<float> out)
    {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        outQue_.FreeTensor(out);
    }

    /** 实部 wr[0:n]、虚部 wi[0:n] 直接作 16×8 的源，不再 DataCopy 铺列。 */
    __aicore__ inline void InterleaveFromPlanes(LocalTensor<float> dst, LocalTensor<float> wr, LocalTensor<float> wi,
                                                int32_t n)
    {
        const uint8_t repeats = static_cast<uint8_t>(n / OgOpsKernel::C64_SIMD_COMPLEXES);
        if (repeats == 0) {
            return;
        }
        const int32_t planeOff[8] = {0, 16, 32, 48, 8, 24, 40, 56};
        uint64_t dstList[16];
        uint64_t srcList[16];
        for (int32_t i = 0; i < 8; ++i) {
            srcList[2 * i] = (uint64_t)(wr[planeOff[i]].GetPhyAddr());
            srcList[2 * i + 1] = (uint64_t)(wi[planeOff[i]].GetPhyAddr());
            const int32_t dstEven = (i * 8);
            const int32_t dstOdd = 64 + (i * 8);
            dstList[2 * i] = (uint64_t)(dst[dstEven].GetPhyAddr());
            dstList[2 * i + 1] = (uint64_t)(dst[dstOdd].GetPhyAddr());
        }
        const uint16_t srcStride = (repeats > 1) ? 8 : 0;
        const uint16_t dstStride = (repeats > 1) ? static_cast<uint16_t>(OgOpsKernel::C64_SIMD_FLOATS / 8) : 0;
        TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, repeats, dstStride, srcStride));
        PipeBarrier<PIPE_V>();
    }

private:
    GlobalTensor<float> uGm_, vGm_, wGm_;
    TBuf<TPosition::VECCALC> uNchwBuf_;
    TBuf<TPosition::VECCALC> vNchwBuf_;
};

} // namespace Complex64Mul

#endif
