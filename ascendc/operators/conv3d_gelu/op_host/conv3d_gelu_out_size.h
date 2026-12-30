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
 * Conv3DGelu 输出空间尺寸与步长/膨胀校验。
 *
 * 与平台、CANN 头文件无关，供 InferShape / TilingFunc 与 ophost UT 共用。
 * 调用 Conv3dGeluOutSize 前必须先通过 Conv3dGeluScaleValid，避免 stride 为 0 时除零。
 * 算出 dout/hout/wout 后必须通过 Conv3dGeluOutputValid，拒绝非正输出尺寸。
 */
#ifndef CONV3D_GELU_OUT_SIZE_H
#define CONV3D_GELU_OUT_SIZE_H

#include <cstdint>

inline bool Conv3dGeluScaleValid(int64_t stride, int64_t dilation) { return stride > 0 && dilation > 0; }

/** stride、dilation 为 D/H/W 三个轴，长度均为 3。 */
inline bool Conv3dGeluScaleValid(const int64_t stride[3], const int64_t dilation[3])
{
    if (stride == nullptr || dilation == nullptr) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!Conv3dGeluScaleValid(stride[i], dilation[i])) {
            return false;
        }
    }
    return true;
}

inline int64_t Conv3dGeluOutSize(int64_t inSize, int64_t padBefore, int64_t padAfter, int64_t kernel, int64_t dilation,
                                 int64_t stride)
{
    // C++ truncates a negative quotient toward zero. Match floor division
    // so a window that misses by less than one stride still fails validation.
    const int64_t available = inSize + padBefore + padAfter - dilation * (kernel - 1) - 1;
    return available / stride + 1 - (available % stride < 0);
}

/** D/H/W 输出尺寸都必须为正。窗口落不进输入时公式会得到 0 或负数。 */
inline bool Conv3dGeluOutputValid(int64_t dout, int64_t hout, int64_t wout) { return dout > 0 && hout > 0 && wout > 0; }

#endif
