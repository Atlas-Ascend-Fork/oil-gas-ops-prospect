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

#include <vector>

#include "aclnn_example.h"
#include "../../../ascendc/operators/conv3d_gelu_grad/op_host/op_api/aclnn_conv3d_gelu_grad.h"

namespace {
// A unit impulse filter and bias -1 make z=0 for an all-ones input.
// With dy=1, GELU'(0)=0.5, so dx=0.5 and db=32 for this 4^3 volume.
constexpr size_t kVolume = 64;
const std::vector<int64_t> kShape{1, 1, 4, 4, 4};
const std::vector<int64_t> kFilter{1, 1, 3, 3, 3};

enum Slot { X, W, B, DY, DX, DW, DB, COUNT };

struct Tensors {
    void* buffers[COUNT]{};
    aclTensor* tensors[COUNT]{};
    aclIntArray* ones = nullptr;
    void* result = nullptr;
};

int Setup(Tensors& t)
{
    const std::vector<int64_t> shapes[COUNT] = {kShape, kFilter, {1}, kShape, kShape, kFilter, {1}};
    for (int i = 0; i < COUNT; ++i) {
        const auto& shape = shapes[i];
        std::vector<float> data(GetShapeSize(shape), i == X || i == DY ? 1.0f : 0.0f);
        if (i == W) {
            data[13] = 1.0f;
        } else if (i == B) {
            data[0] = -1.0f;
        }
        int ret = CreateAclTensor(data, shape, &t.buffers[i], ACL_FLOAT, &t.tensors[i]);
        CHECK_RET(ret == ACL_SUCCESS && t.tensors[i] != nullptr, return 1);
        if (shape.size() == 5) {
            DestroyTensors(&t.tensors[i], 1);
            const auto strides = ContiguousStrides(shape);
            t.tensors[i] = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_NCDHW,
                                           shape.data(), shape.size(), t.buffers[i]);
            CHECK_RET(t.tensors[i] != nullptr, return 1);
        }
    }
    const int64_t ones[] = {1, 1, 1};
    t.ones = aclCreateIntArray(ones, 3);
    t.result = t.buffers[DX];
    return t.ones ? 0 : 1;
}

int Launch(const Tensors& t, aclrtStream stream, void** workspace)
{
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    const auto& v = t.tensors;
    auto ret = aclnnConv3dGeluGradGetWorkspaceSize(v[DY], v[X], v[W], v[B], t.ones, t.ones, t.ones, 1, false, v[DX],
                                                   v[DW], v[DB], &bytes, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    CHECK_RET(MallocWorkspace(bytes, workspace) == ACL_SUCCESS, return 1);
    CHECK_RET(aclnnConv3dGeluGrad(*workspace, bytes, executor, stream) == ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, return 1);
    std::vector<float> dw, db;
    CHECK_RET(CopyOut(t.buffers[DW], dw, 27) == ACL_SUCCESS, return 1);
    CHECK_RET(CopyOut(t.buffers[DB], db, 1) == ACL_SUCCESS, return 1);
    std::vector<float> expected;
    for (int d : {3, 4, 3}) {
        for (int h : {3, 4, 3}) {
            for (int w : {3, 4, 3}) {
                expected.push_back(0.5f * d * h * w);
            }
        }
    }
    return HostClose(dw, expected) && HostClose(db, {32.0f}) ? 0 : 1;
}

std::vector<float> Expected(const Tensors&) { return std::vector<float>(kVolume, 0.5f); }

void Release(Tensors& t)
{
    DestroyTensors(t.tensors, COUNT);
    FreeDeviceBuffers(t.buffers, COUNT);
    if (t.ones != nullptr) {
        aclDestroyIntArray(t.ones);
    }
}
} // namespace

int main()
{
    const AclnnExampleOps<Tensors> ops{Setup, Launch, &Tensors::result, Expected, Release};
    return RunAclnnExample(ops, kVolume);
}
