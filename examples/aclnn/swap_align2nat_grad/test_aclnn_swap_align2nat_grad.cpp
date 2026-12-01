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
 * 内联小 tensor 两段式 aclnnSwapAlign2NatGrad。
 *
 * 对应前向样例：X [1,4,2,2]，lambda=2，grad_output 全 1 的 [1,16,1,1]，
 * 期望 grad_input 由仓内纯 torch 参考实现反向生成。
 */

#include "aclnn_example.h"
#include "og_aclnn_decls.h"

namespace {

constexpr int64_t kOutNumel = 16;
const std::vector<int64_t> kGradShape = {1, 16, 1, 1};
const std::vector<int64_t> kOutShape = {1, 4, 2, 2};
const std::vector<float> kGrad(16, 1.0f);
const std::vector<float> kExpected = {0.25f, 0.0625f, 0.0625f, 0.015625f, 0.25f, 0.375f, 0.0625f, 0.09375f,
                                      0.25f, 0.0625f, 0.375f,  0.09375f,  0.25f, 0.375f, 0.375f,  0.5625f};

struct Tensors {
    void* gradDev = nullptr;
    void* outDev = nullptr;
    aclTensor* gradT = nullptr;
    aclTensor* outT = nullptr;
};

int SetupTensors(Tensors& t)
{
    auto ret = CreateAclTensor(kGrad, kGradShape, &t.gradDev, aclDataType::ACL_FLOAT, &t.gradT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    const std::vector<float> zeros(kOutNumel, 0.0f);
    return CreateAclTensor(zeros, kOutShape, &t.outDev, aclDataType::ACL_FLOAT, &t.outT);
}

int LaunchOp(const Tensors& t, aclrtStream stream, void** workspaceAddr)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSwapAlign2NatGradGetWorkspaceSize(t.gradT, 2, 1, 4, 2, 2, t.outT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwapAlign2NatGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    ret = MallocWorkspace(workspaceSize, workspaceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclnnSwapAlign2NatGrad(*workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwapAlign2NatGrad failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

std::vector<float> Expected(const Tensors&) { return kExpected; }

void Release(Tensors& t)
{
    DestroyTensors(&t.gradT, 1);
    DestroyTensors(&t.outT, 1);
    FreeDeviceBuffers(&t.gradDev, 1);
    FreeDeviceBuffers(&t.outDev, 1);
}

} // namespace

int main()
{
    const AclnnExampleOps<Tensors> ops{SetupTensors, LaunchOp, &Tensors::outDev, Expected, Release};
    return RunAclnnExample(ops, kOutNumel);
}
