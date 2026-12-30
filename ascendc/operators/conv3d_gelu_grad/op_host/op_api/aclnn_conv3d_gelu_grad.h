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
 * Conv3DGelu 的反向算子。
 * 调用方传入 dy、x、weight、bias 和卷积属性，取回 dx、dW、db。
 * 预激活 z 和 dz 只活在本算子的 workspace 里。
 */

#ifndef ACLNN_CONV3D_GELU_GRAD_H
#define ACLNN_CONV3D_GELU_GRAD_H

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus aclnnConv3dGeluGradGetWorkspaceSize(
    const aclTensor* gradY, const aclTensor* x, const aclTensor* weight, const aclTensor* biasOptional,
    const aclIntArray* stride, const aclIntArray* padding, const aclIntArray* dilation, int64_t groups, bool enableHf32,
    aclTensor* gradX, aclTensor* gradWeight, aclTensor* gradBias, uint64_t* workspaceSize, aclOpExecutor** executor);

// left/right count extra depth planes used for dx only (0 or 1, N=1).
// Execute this plan using aclnnConv3dGeluGrad, just like the whole-volume plan.
__attribute__((visibility("default"))) aclnnStatus aclnnConv3dGeluGradWindowGetWorkspaceSize(
    int64_t left, int64_t right, const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
    const aclTensor* biasOptional, const aclIntArray* stride, const aclIntArray* padding, const aclIntArray* dilation,
    int64_t groups, bool enableHf32, aclTensor* gradX, aclTensor* gradWeight, aclTensor* gradBias,
    uint64_t* workspaceSize, aclOpExecutor** executor);

// cache is an in/out FP32 NDC1HWC0 window. The caller provides up to
// two previously computed planes on each side. gradY contains only the
// new interior. Execute on the cache owner's stream after producer events.
__attribute__((visibility("default"))) aclnnStatus aclnnConv3dGeluGradReuseGetWorkspaceSize(
    aclTensor* cache, int64_t skipLeft, int64_t skipRight, int64_t left, int64_t right, const aclTensor* gradY,
    const aclTensor* x, const aclTensor* weight, const aclTensor* biasOptional, const aclIntArray* stride,
    const aclIntArray* padding, const aclIntArray* dilation, int64_t groups, bool enableHf32, aclTensor* gradX,
    aclTensor* gradWeight, aclTensor* gradBias, uint64_t* workspaceSize, aclOpExecutor** executor);

// For a valid depth convolution with kernel 3, return only the central
// x.depth - 2 - left - right planes of dx. dW and db are unchanged.
__attribute__((visibility("default"))) aclnnStatus aclnnConv3dGeluGradInteriorGetWorkspaceSize(
    int64_t left, int64_t right, const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
    const aclTensor* biasOptional, const aclIntArray* stride, const aclIntArray* padding, const aclIntArray* dilation,
    int64_t groups, bool enableHf32, aclTensor* gradX, aclTensor* gradWeight, aclTensor* gradBias,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnConv3dGeluGrad(void* workspace, uint64_t workspaceSize,
                                                                       aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_CONV3D_GELU_GRAD_H
