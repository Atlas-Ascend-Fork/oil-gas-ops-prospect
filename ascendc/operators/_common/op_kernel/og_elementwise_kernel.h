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
 * 逐元素 AIV 算子的公共 kernel 基建（方案 C：多路拼接单槽 + double buffer）。
 *
 * complex_mul / complex_mul_grad 的 kernel 只在"搬哪几路、算什么"上不同，
 * 核间切分、UB 队列布局、DataCopyPad 样板、tile 循环骨架完全一致，抽到这里。
 *
 * 用 CRTP 而不是虚函数：AIV 上没有虚表，模板在编译期展开为直调。派生类需提供
 *   LocalTensor<float> LoadTile(int64_t gmOff, int32_t cur)                 搬入一拍
 * 默认同拍计算/搬出：
 *   void ComputeTile(...) / void StoreTile(...)
 * 需要「每路单独 EnQue/DeQue/CopyOut」时覆盖
 *   void ProcessTile(int64_t gmOff, int32_t cur, LocalTensor<float> tmp)
 *
 * 本文件由 scripts/merge_operators.py 从 operators/_common/op_kernel/ 拷进每个算子
 * 合并后的 op_kernel/<op>/ 目录，故用无路径 include。
 */

#ifndef OG_ELEMENTWISE_KERNEL_H
#define OG_ELEMENTWISE_KERNEL_H

#include "kernel_operator.h"

namespace OgOpsKernel {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
/** 32B / sizeof(float)：四路 float 核间切分粒度。 */
constexpr int64_t ALIGN_FLOATS = 8;
/** 910B float 一拍：8 个 DataBlock = 64 个 float。 */
constexpr int32_t VEC_TICK_FLOATS = 64;
/** 一次 B32 TransDataTo5HD = 16 DataBlock = 128 float = 64 复数。 */
constexpr int32_t C64_SIMD_COMPLEXES = 64;
constexpr int32_t C64_SIMD_FLOATS = 128;
/** 910B DataCopyPad Normal：每个 4B float 块 pad 到 32B，UB 占用放大倍数。 */
constexpr int32_t SPARSE_PAD_FLOATS = 8;
/** 每个 32B DataBlock 只算第 0 个 float（bit0,8,16,...）。 */
constexpr uint64_t SPARSE_LANE_MASK = 0x0101010101010101ULL;
/** GM 交错 complex64 连续搬时，每复数两个 float。 */
constexpr int32_t INTERLEAVE_FLOATS = 2;
/** 一次向量迭代 64 个 float；src/dst 偏移 1 个 float 时槽尾要多留一拍。 */
constexpr int32_t VEC_TAIL_FLOATS = 64;
/** 交错布局里的偶数 lane（实部）：bit 0,2,4,...。 */
constexpr uint64_t EVEN_LANE_MASK = 0x5555555555555555ULL;
/** 16×8 ping-pong 1KB，再留 1KB 给对齐余量。须与 host TRANS_TMP_BYTES 一致。 */
constexpr uint32_t C64_TRANS_TMP_BYTES = 2 * 1024;

/** 向上对齐到 kAlign 的倍数（除数是编译期正常量）。 */
template <int64_t kAlign>
__aicore__ inline int64_t AlignUp(int64_t v)
{
    static_assert(kAlign > 0, "kAlign must be positive");
    return (v + kAlign - 1) / kAlign * kAlign;
}

/**
 * 核间切分：per = ceil(total / cores) 上取整到 align，start = blockIdx * per。
 * 越界核拿到 len = 0，由调用方直接返回。
 * c64 传 64（一拍 SIMD）；四路 float 保持默认 8。
 */
__aicore__ inline void SplitByCore(int64_t total, int64_t coreNum, int64_t& offset, int64_t& len,
                                   int64_t align = ALIGN_FLOATS)
{
    offset = 0;
    len = 0;
    if (total <= 0) {
        return;
    }
    const int64_t cores = coreNum > 0 ? coreNum : 1;
    const int64_t per = (total + cores - 1) / cores;
    const int64_t perAlign = (align == C64_SIMD_COMPLEXES) ? AlignUp<C64_SIMD_COMPLEXES>(per) :
                                                             AlignUp<ALIGN_FLOATS>(per);
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * perAlign;
    if (start >= total) {
        return;
    }
    offset = start;
    len = total - start < perAlign ? total - start : perAlign;
}

/** 把 GM 上的 tiling POD 按 uint32 逐字读进片上结构体。 */
template <typename TilingT>
__aicore__ inline void CopyTilingData(TilingT* dst, GM_ADDR tilingGm)
{
    auto* out = reinterpret_cast<uint32_t*>(dst);
    auto* src = reinterpret_cast<__gm__ uint32_t*>(tilingGm);
    for (uint32_t i = 0; i < sizeof(TilingT) / sizeof(uint32_t); ++i) {
        out[i] = src[i];
    }
}

template <typename Derived>
class ElementwiseTileKernel {
public:
    __aicore__ inline ElementwiseTileKernel() {}

    /** tile 循环骨架：默认搬入 → 计算 → 搬出；派生类可覆盖 ProcessTile。 */
    __aicore__ inline void Process()
    {
        if (len_ <= 0 || tileFloats_ <= 0) {
            return;
        }
        Derived* self = static_cast<Derived*>(this);
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        for (int64_t done = 0; done < len_; done += tileFloats_) {
            const int32_t cur = TileLen(done);
            const int64_t gmOff = offset_ + done;
            self->ProcessTile(gmOff, cur, tmp);
        }
    }

    __aicore__ inline void ProcessTile(int64_t gmOff, int32_t cur, LocalTensor<float> tmp)
    {
        Derived* self = static_cast<Derived*>(this);
        LocalTensor<float> in = self->LoadTile(gmOff, cur);
        LocalTensor<float> out = outQue_.AllocTensor<float>();
        self->ComputeTile(in, out, tmp, cur, gmOff);
        inQue_.FreeTensor(in);
        outQue_.EnQue(out);
        out = outQue_.DeQue<float>();
        self->StoreTile(gmOff, out, cur);
        outQue_.FreeTensor(out);
    }

    __aicore__ inline void ComputeTile(LocalTensor<float> in, LocalTensor<float> out, LocalTensor<float> tmp,
                                       int32_t cur, int64_t gmOff)
    {
        (void)in;
        (void)out;
        (void)tmp;
        (void)cur;
        (void)gmOff;
    }

    __aicore__ inline void StoreTile(int64_t gmOff, LocalTensor<float> out, int32_t cur)
    {
        (void)gmOff;
        (void)out;
        (void)cur;
    }

protected:
    /**
     * 记录切分并申请 UB：inQue 单槽拼 inSlots 路、outQue 单槽拼 outSlots 路，
     * 外加一路 tmp。份数必须与 host 侧 UB_SLOT_FACTOR 一致
     * （BUFFER_NUM * (inSlots + outSlots) + 1）。
     * slotExpand：stride-2 稀疏传 SPARSE_PAD_FLOATS；交错连续搬传 INTERLEAVE_FLOATS。
     * slotTail：交错路径 src/dst 会偏 1 个 float，向量一拍 64 个，传 VEC_TAIL_FLOATS。
     */
    __aicore__ inline void InitTiles(int64_t totalElems, int64_t tileFloats, int64_t coreNum, int32_t inSlots,
                                     int32_t outSlots, TPipe* pipe, int32_t slotExpand = 1, int32_t slotTail = 0,
                                     int64_t coreAlign = ALIGN_FLOATS)
    {
        totalElems_ = totalElems;
        tileFloats_ = tileFloats;
        coreNum_ = coreNum;
        slotExpand_ = slotExpand > 0 ? slotExpand : 1;
        slotTail_ = slotTail > 0 ? slotTail : 0;
        SplitByCore(totalElems_, coreNum_, offset_, len_, coreAlign);

        const uint32_t tileBytes = (static_cast<uint32_t>(tileFloats_) * static_cast<uint32_t>(slotExpand_) +
                                    static_cast<uint32_t>(slotTail_)) *
                                   sizeof(float);
        pipe->InitBuffer(inQue_, BUFFER_NUM, static_cast<uint32_t>(inSlots) * tileBytes);
        pipe->InitBuffer(outQue_, BUFFER_NUM, static_cast<uint32_t>(outSlots) * tileBytes);
        pipe->InitBuffer(tmpBuf_, tileBytes);
    }

    /** 每路在单槽内的元素步长（第 k 路为 tensor[k * SlotStride()]）。 */
    __aicore__ inline uint32_t SlotStride() const
    {
        return static_cast<uint32_t>(tileFloats_) * static_cast<uint32_t>(slotExpand_) +
               static_cast<uint32_t>(slotTail_);
    }

    /** 本拍实际元素数（尾拍可能短于 tileFloats_）。 */
    __aicore__ inline int32_t TileLen(int64_t done) const
    {
        const int64_t rest = len_ - done;
        return static_cast<int32_t>(rest < tileFloats_ ? rest : tileFloats_);
    }

    __aicore__ inline LocalTensor<float> EnqueueIn(LocalTensor<float> in)
    {
        inQue_.EnQue(in);
        return inQue_.DeQue<float>();
    }

    __aicore__ inline void CopyInPad(LocalTensor<float> dst, GlobalTensor<float> src, int32_t cur)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(cur) * sizeof(float);
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, params, pad);
    }

    /**
     * 不满 64 复数时，5HD 仍会读满一拍。先把这一拍清零，再搬入有效数据。
     * Duplicate 是 V，DataCopy 是 MTE2，中间必须等 V 结束，否则清零会盖掉刚搬进来的数，
     * 或者没清掉的旧 UB 被 16×8 卷进有效输出。
     */
    __aicore__ inline void ZeroSimdTail(LocalTensor<float> dst, int32_t complexCount)
    {
        if ((complexCount % C64_SIMD_COMPLEXES) == 0 || complexCount <= 0) {
            return;
        }
        Duplicate(dst, 0.0f, AlignSimdComplexes(complexCount) * 2);
    }

    __aicore__ inline void WaitVectorBeforeCopyIn() { PipeBarrier<PIPE_ALL>(); }

    __aicore__ inline void CopyOutPad(GlobalTensor<float> dst, LocalTensor<float> src, int32_t cur)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(cur) * sizeof(float);
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPad(dst, src, params);
    }

    /** 向上对齐到 8 个 float（32B），给四路 float 向量指令 / DataCopy 用。 */
    __aicore__ inline int32_t Align8Floats(int32_t v) const
    {
        return static_cast<int32_t>((static_cast<uint32_t>(v) + 7u) & ~7u);
    }

    /** 向上对齐到 64 个复数（一拍 SIMD / 一次 B32 5HD）。 */
    __aicore__ inline int32_t AlignSimdComplexes(int32_t v) const
    {
        return static_cast<int32_t>(AlignUp<C64_SIMD_COMPLEXES>(static_cast<int64_t>(v)));
    }

    /**
     * GM 交错 [r,i,r,i,...] → UB 稀疏：每个 float 占一个 32B DataBlock。
     * blockLen=4B，srcStride=4B（跳过另一分量），dstStride=0（UB 按 32B 紧挨）。
     * isPad=true、paddingValue=0，pad 到 32B 的通道为 0。
     */
    __aicore__ inline void CopyInStride2(LocalTensor<float> dst, GlobalTensor<float> src, int32_t cur)
    {
        if (cur <= 0) {
            return;
        }
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(cur);
        params.blockLen = static_cast<uint32_t>(sizeof(float));
        params.srcStride = static_cast<uint32_t>(sizeof(float));
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPadExtParams<float> pad{true, 0, 0, 0.0f};
        DataCopyPad(dst, src, params, pad);
    }

    /**
     * UB 稀疏 → GM 交错：只把每个 32B 块的前 4B 写到 GM，dstStride=4B 留给另一分量。
     */
    __aicore__ inline void CopyOutStride2(GlobalTensor<float> dst, LocalTensor<float> src, int32_t cur)
    {
        if (cur <= 0) {
            return;
        }
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(cur);
        params.blockLen = static_cast<uint32_t>(sizeof(float));
        params.srcStride = 0;
        params.dstStride = static_cast<uint32_t>(sizeof(float));
        params.rsv = 0;
        DataCopyPad(dst, src, params);
    }

    /** 只计算每个 32B DataBlock 的第 0 个 float，跳过 pad。 */
    __aicore__ inline void MaskedMul(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                     int32_t cur)
    {
        if (cur <= 0) {
            return;
        }
        uint64_t mask[2] = {SPARSE_LANE_MASK, 0ULL};
        const uint8_t repeats = static_cast<uint8_t>((static_cast<uint32_t>(cur) + 7u) >> 3);
        Mul(dst, src0, src1, mask, repeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }

    __aicore__ inline void MaskedAdd(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                     int32_t cur)
    {
        if (cur <= 0) {
            return;
        }
        uint64_t mask[2] = {SPARSE_LANE_MASK, 0ULL};
        const uint8_t repeats = static_cast<uint8_t>((static_cast<uint32_t>(cur) + 7u) >> 3);
        Add(dst, src0, src1, mask, repeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }

    __aicore__ inline void MaskedSub(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                     int32_t cur)
    {
        if (cur <= 0) {
            return;
        }
        uint64_t mask[2] = {SPARSE_LANE_MASK, 0ULL};
        const uint8_t repeats = static_cast<uint8_t>((static_cast<uint32_t>(cur) + 7u) >> 3);
        Sub(dst, src0, src1, mask, repeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }

    __aicore__ inline void MaskedMuls(LocalTensor<float> dst, LocalTensor<float> src, float scalar, int32_t cur)
    {
        if (cur <= 0) {
            return;
        }
        uint64_t mask[2] = {SPARSE_LANE_MASK, 0ULL};
        const uint8_t repeats = static_cast<uint8_t>((static_cast<uint32_t>(cur) + 7u) >> 3);
        Muls(dst, src, scalar, mask, repeats, UnaryRepeatParams(1, 1, 8, 8));
    }

    /**
     * 交错 [r,i,r,i,...]：只动偶数 lane。一次迭代 32 个复数。
     * 虚部必须来自 32B 对齐的槽（CopyInPad(gm+1)），不要用 tensor[1]。
     */
    __aicore__ inline uint8_t EvenRepeats(int32_t cur) const
    {
        if (cur <= 0) {
            return 0;
        }
        const uint32_t r = (static_cast<uint32_t>(cur) + 31u) >> 5;
        return static_cast<uint8_t>(r > 255u ? 255u : r);
    }

    __aicore__ inline void EvenMul(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                   int32_t cur)
    {
        const uint8_t repeats = EvenRepeats(cur);
        if (repeats == 0) {
            return;
        }
        uint64_t mask[2] = {EVEN_LANE_MASK, 0ULL};
        Mul(dst, src0, src1, mask, repeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }

    __aicore__ inline void EvenAdd(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                   int32_t cur)
    {
        const uint8_t repeats = EvenRepeats(cur);
        if (repeats == 0) {
            return;
        }
        uint64_t mask[2] = {EVEN_LANE_MASK, 0ULL};
        Add(dst, src0, src1, mask, repeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }

    __aicore__ inline void EvenSub(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1,
                                   int32_t cur)
    {
        const uint8_t repeats = EvenRepeats(cur);
        if (repeats == 0) {
            return;
        }
        uint64_t mask[2] = {EVEN_LANE_MASK, 0ULL};
        Sub(dst, src0, src1, mask, repeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }

    __aicore__ inline void ZeroSlot(LocalTensor<float> dst)
    {
        Duplicate(dst, 0.0f, static_cast<int32_t>(SlotStride()));
    }

    /**
     * B32 16×8。n 个复数，n 是 64 的倍数。repeatTimes=n/64；
     * 一次以上时 src/dst 步长 16 DataBlock（128 float）。repeatTimes=1 时 stride 必须为 0。
     * 连续地址的该变换阶为 7。列布局 → 交错的逆是 unzip src + zip dst 的一次 16×8，
     * 不是连做 6 次连续地址 16×8。
     */
    __aicore__ inline uint8_t SimdChunks(int32_t n) const { return static_cast<uint8_t>(n / C64_SIMD_COMPLEXES); }

    __aicore__ inline void VnchwConv16x8(LocalTensor<float> dst, LocalTensor<float> src, uint8_t repeats)
    {
        if (repeats == 0) {
            return;
        }
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
            dstList[i] = (uint64_t)(dst[i * 8].GetPhyAddr());
            srcList[i] = (uint64_t)(src[i * 8].GetPhyAddr());
        }
        const uint16_t stride = (repeats > 1) ? static_cast<uint16_t>(C64_SIMD_FLOATS / 8) : 0;
        TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, repeats, stride, stride));
    }

    /** 列布局 → 交错：src 先偶行再奇行，dst 低 8 行与高 8 行成对。 */
    __aicore__ inline void VnchwConvUnzipZip(LocalTensor<float> dst, LocalTensor<float> src, uint8_t repeats)
    {
        if (repeats == 0) {
            return;
        }
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
            const int32_t srcOff = (i < 8) ? (i * 16) : (8 + (i - 8) * 16);
            const int32_t dstOff = ((i & 1) == 0) ? ((i / 2) * 8) : (64 + (i / 2) * 8);
            srcList[i] = (uint64_t)(src[srcOff].GetPhyAddr());
            dstList[i] = (uint64_t)(dst[dstOff].GetPhyAddr());
        }
        const uint16_t stride = (repeats > 1) ? static_cast<uint16_t>(C64_SIMD_FLOATS / 8) : 0;
        TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, repeats, stride, stride));
    }

    /**
     * 交错 → 残差主序平面。dstList 偶数列写实部、奇数列写虚部；
     * 整 tile 一次 5HD（dst 步长 8 DataBlock = 64 float）。
     */
    __aicore__ inline void DeinterleaveC2(LocalTensor<float> nchw, LocalTensor<float> interleaved, int32_t n)
    {
        const uint8_t repeats = SimdChunks(n);
        if (repeats == 0) {
            return;
        }
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
            srcList[i] = (uint64_t)(interleaved[i * 8].GetPhyAddr());
        }
        for (int32_t k = 0; k < 4; ++k) {
            dstList[4 * k + 0] = (uint64_t)(nchw[k * 16].GetPhyAddr());
            dstList[4 * k + 1] = (uint64_t)(nchw[k * 16 + 8].GetPhyAddr());
            dstList[4 * k + 2] = (uint64_t)(nchw[n + k * 16].GetPhyAddr());
            dstList[4 * k + 3] = (uint64_t)(nchw[n + k * 16 + 8].GetPhyAddr());
        }
        const uint16_t srcStride = (repeats > 1) ? static_cast<uint16_t>(C64_SIMD_FLOATS / 8) : 0;
        const uint16_t dstStride = (repeats > 1) ? static_cast<uint16_t>(C64_SIMD_COMPLEXES / 8) : 0;
        TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, repeats, dstStride, srcStride));
        PipeBarrier<PIPE_V>();
    }

    /**
     * 残差主序平面 → 交错。scratchA 须放下整段交错 tile（2*n float），TPosition 用 VECCALC。
     * 一次 UB DataCopy 铺列布局，再一次 unzip/zip 16×8。scratchB 保留给调用方兼容，本路径不用。
     */
    __aicore__ inline void InterleaveC2(LocalTensor<float> interleaved, LocalTensor<float> nchw,
                                        LocalTensor<float> scratchA, LocalTensor<float> scratchB, int32_t n)
    {
        (void)scratchB;
        const uint8_t repeats = SimdChunks(n);
        if (repeats == 0) {
            return;
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopyParams scatter(static_cast<uint16_t>(4 * repeats), 2, 0, 2);
        DataCopy(scratchA, nchw, scatter);
        DataCopy(scratchA[16], nchw[n], scatter);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        VnchwConvUnzipZip(interleaved, scratchA, repeats);
        PipeBarrier<PIPE_V>();
    }

    TQue<TPosition::VECIN, BUFFER_NUM> inQue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQue_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    int64_t totalElems_ = 0;
    int64_t tileFloats_ = 0;
    int64_t coreNum_ = 0;
    int64_t offset_ = 0;
    int64_t len_ = 0;
    int32_t slotExpand_ = 1;
    int32_t slotTail_ = 0;
};

} // namespace OgOpsKernel

#endif // OG_ELEMENTWISE_KERNEL_H
