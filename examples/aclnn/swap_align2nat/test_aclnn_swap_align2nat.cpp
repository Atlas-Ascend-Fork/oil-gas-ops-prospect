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
 * 内联小 tensor 两段式 aclnnSwapAlign2Nat。
 *
 * X [1,4,2,2] = arange(16)，V=U=2，lambda=2，pad=0 -> Y [1,16,1,1]。
 * 期望值由仓内纯 torch 参考实现生成。
 */

#include "aclnn_example.h"
#include "og_aclnn_decls.h"

namespace {

constexpr int64_t kOutNumel = 16;
const std::vector<int64_t> kInputShape = {1, 4, 2, 2};
const std::vector<int64_t> kOutShape = {1, 16, 1, 1};
const std::vector<float> kInput = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
const std::vector<float> kExpected = {0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.75f,   2.75f,   1.3125f,
                                      0.0f, 4.0f, 10.5f, 4.5f, 0.0f, 2.0625f, 5.0625f, 2.109375f};

struct Tensors {
    void* xDev = nullptr;
    void* yDev = nullptr;
    aclTensor* xT = nullptr;
    aclTensor* yT = nullptr;
};

int SetupTensors(Tensors& t)
{
    auto ret = CreateAclTensor(kInput, kInputShape, &t.xDev, aclDataType::ACL_FLOAT, &t.xT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    const std::vector<float> zeros(kOutNumel, 0.0f);
    return CreateAclTensor(zeros, kOutShape, &t.yDev, aclDataType::ACL_FLOAT, &t.yT);
}

int LaunchOp(const Tensors& t, aclrtStream stream, void** workspaceAddr)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSwapAlign2NatGetWorkspaceSize(t.xT, 2, 0.0, t.yT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwapAlign2NatGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    ret = MallocWorkspace(workspaceSize, workspaceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclnnSwapAlign2Nat(*workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwapAlign2Nat failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

std::vector<float> Expected(const Tensors&) { return kExpected; }

void Release(Tensors& t)
{
    DestroyTensors(&t.xT, 1);
    DestroyTensors(&t.yT, 1);
    FreeDeviceBuffers(&t.xDev, 1);
    FreeDeviceBuffers(&t.yDev, 1);
}

} // namespace

int main()
{
    const AclnnExampleOps<Tensors> ops{SetupTensors, LaunchOp, &Tensors::yDev, Expected, Release};
    return RunAclnnExample(ops, kOutNumel);
}
