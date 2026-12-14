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
 * 内联小 tensor，两段式 aclnnComplex64MulGrad。
 * gu、gv 放在同一块缓冲的前后两半，各自作为独立输出传给 aclnn。
 */

#include <cstdint>

#include "aclnn_example.h"
#include "og_aclnn_decls.h"

namespace {

constexpr size_t kNumel = 4;
constexpr size_t kPackedNumel = kNumel * 4;

const std::vector<int64_t> kShape = {2, 2};
const std::vector<float> kGw = {1, 0, 0, 1, 0.5f, -0.5f, -1, 0.25f};
const std::vector<float> kU = {1, 0, 2, 1, 3, -1, 4, 0.5f};
const std::vector<float> kV = {0.5f, 1, 1, 0, 1, 0.5f, 2, -1};

struct Tensors {
    void* inDev[3] = {};
    aclTensor* inT[3] = {};
    void* packedDev = nullptr;
    aclTensor* guT = nullptr;
    aclTensor* gvT = nullptr;
};

int SetupTensors(Tensors& t)
{
    const std::vector<float>* hosts[3] = {&kGw, &kU, &kV};
    for (size_t i = 0; i < 3; ++i) {
        auto ret = CreateAclTensor(*hosts[i], kShape, &t.inDev[i], aclDataType::ACL_COMPLEX64, &t.inT[i], kNumel);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    const std::vector<float> packed(kPackedNumel, 0.0f);
    auto ret = CreateAclTensor(packed, kShape, &t.packedDev, aclDataType::ACL_COMPLEX64, &t.guT, kNumel);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    void* gvDev = static_cast<uint8_t*>(t.packedDev) + kNumel * 2 * sizeof(float);
    return CreateAclTensorView(gvDev, kShape, aclDataType::ACL_COMPLEX64, &t.gvT, kNumel);
}

int LaunchOp(const Tensors& t, aclrtStream stream, void** workspaceAddr)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnComplex64MulGradGetWorkspaceSize(t.inT[0], t.inT[1], t.inT[2], t.guT, t.gvT, &workspaceSize,
                                                     &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnComplex64MulGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    ret = MallocWorkspace(workspaceSize, workspaceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclnnComplex64MulGrad(*workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnComplex64MulGrad failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

std::vector<float> Expected(const Tensors&)
{
    std::vector<float> expected(kPackedNumel, 0.0f);
    for (size_t i = 0; i < kNumel; ++i) {
        const float gwr = kGw[2 * i];
        const float gwi = kGw[2 * i + 1];
        const float ur = kU[2 * i];
        const float ui = kU[2 * i + 1];
        const float vr = kV[2 * i];
        const float vi = kV[2 * i + 1];
        expected[2 * i] = gwr * vr + gwi * vi;
        expected[2 * i + 1] = -gwr * vi + gwi * vr;
        expected[2 * kNumel + 2 * i] = gwr * ur + gwi * ui;
        expected[2 * kNumel + 2 * i + 1] = -gwr * ui + gwi * ur;
    }
    return expected;
}

void Release(Tensors& t)
{
    DestroyTensors(t.inT, 3);
    DestroyTensors(&t.guT, 1);
    DestroyTensors(&t.gvT, 1);
    FreePackedBuffers(t.inDev, 3, &t.packedDev);
}

} // namespace

int main()
{
    const AclnnExampleOps<Tensors> ops{SetupTensors, LaunchOp, &Tensors::packedDev, Expected, Release};
    return RunAclnnExample(ops, kPackedNumel);
}
