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
 * 内联小 tensor，两段式 aclnnComplex64Mul。complex64 交错存放 [r,i,r,i,...]。
 */

#include "aclnn_example.h"
#include "og_aclnn_decls.h"

namespace {

constexpr size_t kNumel = 4;
constexpr size_t kPackedNumel = kNumel * 2;

const std::vector<int64_t> kShape = {2, 2};
const std::vector<float> kU = {1, 0, 2, 1, 3, -1, 4, 0.5f};
const std::vector<float> kV = {0.5f, 1, 1, 0, 1, 0.5f, 2, -1};

struct Tensors {
    void* uDev = nullptr;
    void* vDev = nullptr;
    void* wDev = nullptr;
    aclTensor* uT = nullptr;
    aclTensor* vT = nullptr;
    aclTensor* wT = nullptr;
};

int SetupTensors(Tensors& t)
{
    auto ret = CreateAclTensor(kU, kShape, &t.uDev, aclDataType::ACL_COMPLEX64, &t.uT, kNumel);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kV, kShape, &t.vDev, aclDataType::ACL_COMPLEX64, &t.vT, kNumel);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    const std::vector<float> packed(kPackedNumel, 0.0f);
    return CreateAclTensor(packed, kShape, &t.wDev, aclDataType::ACL_COMPLEX64, &t.wT, kNumel);
}

int LaunchOp(const Tensors& t, aclrtStream stream, void** workspaceAddr)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnComplex64MulGetWorkspaceSize(t.uT, t.vT, t.wT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnComplex64MulGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    ret = MallocWorkspace(workspaceSize, workspaceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclnnComplex64Mul(*workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnComplex64Mul failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

std::vector<float> Expected(const Tensors&)
{
    std::vector<float> expected(kPackedNumel, 0.0f);
    for (size_t i = 0; i < kNumel; ++i) {
        const float ur = kU[2 * i];
        const float ui = kU[2 * i + 1];
        const float vr = kV[2 * i];
        const float vi = kV[2 * i + 1];
        expected[2 * i] = ur * vr - ui * vi;
        expected[2 * i + 1] = ur * vi + ui * vr;
    }
    return expected;
}

void Release(Tensors& t)
{
    aclTensor* ts[] = {t.uT, t.vT, t.wT};
    DestroyTensors(ts, 3);
    t.uT = t.vT = t.wT = nullptr;
    void* bufs[] = {t.uDev, t.vDev, t.wDev};
    FreeDeviceBuffers(bufs, 3);
    t.uDev = t.vDev = t.wDev = nullptr;
}

} // namespace

int main()
{
    const AclnnExampleOps<Tensors> ops{SetupTensors, LaunchOp, &Tensors::wDev, Expected, Release};
    return RunAclnnExample(ops, kPackedNumel);
}
