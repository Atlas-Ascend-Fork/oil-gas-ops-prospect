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
 * 本仓自定义算子的 aclnn 两段式接口声明，供 examples/ 与 tests/st/ 共用。
 *
 * 装了算子包时优先用 op_api/include 下生成的 aclnn_*.h；没装时回落到手写声明，
 * 这样源码树里的 examples / ST 工程仍可独立编译。声明按算子逐个用 __has_include
 * 判定，只装了部分算子也能正常编译。
 */

#ifndef OG_ACLNN_DECLS_H
#define OG_ACLNN_DECLS_H

#include "acl/acl.h"
#include "aclnn/acl_meta.h"

#if __has_include("aclnn_complex_mul.h")
#include "aclnn_complex_mul.h"
#else
extern "C" {
aclnnStatus aclnnComplexMulGetWorkspaceSize(const aclTensor* ur, const aclTensor* ui, const aclTensor* vr,
                                            const aclTensor* vi, const aclTensor* wrOut, const aclTensor* wiOut,
                                            uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnComplexMul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_complex_mul_grad.h")
#include "aclnn_complex_mul_grad.h"
#else
extern "C" {
aclnnStatus aclnnComplexMulGradGetWorkspaceSize(const aclTensor* gwr, const aclTensor* gwi, const aclTensor* ur,
                                                const aclTensor* ui, const aclTensor* vr, const aclTensor* vi,
                                                const aclTensor* gurOut, const aclTensor* guiOut,
                                                const aclTensor* gvrOut, const aclTensor* gviOut,
                                                uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnComplexMulGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_complex64_mul.h")
#include "aclnn_complex64_mul.h"
#else
extern "C" {
aclnnStatus aclnnComplex64MulGetWorkspaceSize(const aclTensor* u, const aclTensor* v, const aclTensor* wOut,
                                              uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnComplex64Mul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_complex64_mul_grad.h")
#include "aclnn_complex64_mul_grad.h"
#else
extern "C" {
aclnnStatus aclnnComplex64MulGradGetWorkspaceSize(const aclTensor* gw, const aclTensor* u, const aclTensor* v,
                                                  const aclTensor* guOut, const aclTensor* gvOut,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnComplex64MulGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_fused_bias_softmax.h")
#include "aclnn_fused_bias_softmax.h"
#else
extern "C" {
aclnnStatus aclnnFusedBiasSoftmaxGetWorkspaceSize(const aclTensor* x, const aclTensor* bias1, const aclTensor* bias2,
                                                  const aclTensor* y, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor);
aclnnStatus aclnnFusedBiasSoftmax(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_conv3d_gelu_custom.h")
#include "aclnn_conv3d_gelu_custom.h"
#else
extern "C" {
aclnnStatus aclnnConv3dGeluCustomGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                  const aclTensor* biasOptional, const aclIntArray* stride,
                                                  const aclIntArray* padding, const aclIntArray* dilation,
                                                  int64_t groups, aclTensor* out, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor);
aclnnStatus aclnnConv3dGeluCustom(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_fused_softmax_grad.h")
#include "aclnn_fused_softmax_grad.h"
#else
extern "C" {
aclnnStatus aclnnFusedSoftmaxGradGetWorkspaceSize(const aclTensor* probs, const aclTensor* gradOutput,
                                                  const aclTensor* values, const aclTensor* out,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnFusedSoftmaxGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_custom_gruv2.h")
#include "aclnn_custom_gruv2.h"
#else
// CustomGRUV2：自研单层 GRU 融合算子（tanh=2·sigmoid(2x)−1 稳定形式），单向/双向。
extern "C" {
aclnnStatus aclnnCustomGRUV2GetWorkspaceSize(const aclTensor* x, const aclTensor* weightIh, const aclTensor* weightHh,
                                             const aclTensor* biasIh, const aclTensor* biasHh, bool bidirectional,
                                             const aclTensor* y, const aclTensor* outputH, uint64_t* workspaceSize,
                                             aclOpExecutor** executor);
aclnnStatus aclnnCustomGRUV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_roi_align_rotated.h")
#include "aclnn_roi_align_rotated.h"
#else
extern "C" {
aclnnStatus aclnnROIAlignRotatedGetWorkspaceSize(const aclTensor* input, const aclTensor* rois, double spatialScale,
                                                 int64_t pooledHeight, int64_t pooledWidth, int64_t samplingRatio,
                                                 const aclTensor* out, uint64_t* workspaceSize,
                                                 aclOpExecutor** executor);
aclnnStatus aclnnROIAlignRotated(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_roi_align_rotated_grad.h")
#include "aclnn_roi_align_rotated_grad.h"
#else
extern "C" {
aclnnStatus aclnnROIAlignRotatedGradGetWorkspaceSize(const aclTensor* gradOutput, const aclTensor* rois,
                                                     double spatialScale, int64_t pooledHeight, int64_t pooledWidth,
                                                     int64_t samplingRatio, int64_t batchSize, int64_t channels,
                                                     int64_t height, int64_t width, const aclTensor* out,
                                                     uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnROIAlignRotatedGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream);
}
#endif

#if __has_include("aclnn_swap_align2_nat.h")
#include "aclnn_swap_align2_nat.h"
#else
extern "C" {
aclnnStatus aclnnSwapAlign2NatGetWorkspaceSize(const aclTensor* x, int64_t lambdaVal, double padVal,
                                               const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnSwapAlign2Nat(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}
#endif

#if __has_include("aclnn_swap_align2_nat_grad.h")
#include "aclnn_swap_align2_nat_grad.h"
#else
extern "C" {
aclnnStatus aclnnSwapAlign2NatGradGetWorkspaceSize(const aclTensor* gradOutput, int64_t lambdaVal, int64_t batchSize,
                                                   int64_t channels, int64_t height, int64_t width,
                                                   const aclTensor* out, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor);
aclnnStatus aclnnSwapAlign2NatGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   aclrtStream stream);
}
#endif

#endif // OG_ACLNN_DECLS_H
