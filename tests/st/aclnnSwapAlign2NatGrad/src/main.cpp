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
 * aclnnSwapAlign2NatGrad 两段式 ST：
 *   grad_output [N,V'*U',H',W'] -> grad_input [N,C,H,W]
 */

#include <fstream>
#include <vector>

#include "common.h"
#include "og_aclnn_decls.h"

namespace {

constexpr int kDeviceId = 0;

bool ReadLambda(const char* path, int64_t& lambdaVal)
{
    std::ifstream file(path);
    if (!file.is_open()) {
        ERROR_LOG("open attrs failed: %s", path);
        return false;
    }
    file >> lambdaVal;
    return static_cast<bool>(file);
}

} // namespace

int main()
{
    aclrtStream stream = nullptr;
    bool isDevice = false;
    if (!InitResource(kDeviceId, &stream, &isDevice)) {
        return 1;
    }
    std::vector<int64_t> inputShape;
    std::vector<int64_t> gradShape;
    int64_t lambdaVal = 1;
    if (!ReadShapeFile("../input/shape.txt", inputShape) || !ReadShapeFile("../input/grad_shape.txt", gradShape) ||
        !ReadLambda("../input/attrs.txt", lambdaVal) || inputShape.size() != 4 || gradShape.size() != 4) {
        DestroyResource(kDeviceId, stream);
        return 1;
    }

    const size_t gradBytes = TensorBytes(gradShape, ACL_FLOAT);
    const size_t outBytes = TensorBytes(inputShape, ACL_FLOAT);
    void* gradHost = nullptr;
    void* gradDev = nullptr;
    void* outHost = nullptr;
    void* outDev = nullptr;
    aclTensor* gradT = nullptr;
    aclTensor* outT = nullptr;
    void* workspace = nullptr;

    auto release = [&]() {
        DestroyTensors(&gradT, 1);
        DestroyTensors(&outT, 1);
        FreeHostDevice(gradHost, gradDev, isDevice);
        FreeHostDevice(outHost, outDev, isDevice);
        if (workspace != nullptr) {
            (void)aclrtFree(workspace);
        }
        DestroyResource(kDeviceId, stream);
    };

    if (!MallocHostDevice(gradBytes, isDevice, &gradHost, &gradDev) ||
        !MallocHostDevice(outBytes, isDevice, &outHost, &outDev) ||
        !ReadFile("../input/grad_output.bin", gradHost, gradBytes) ||
        !HostToDevice(gradDev, gradHost, gradBytes, isDevice)) {
        release();
        return 1;
    }
    gradT = CreateNdTensor(gradShape, ACL_FLOAT, gradDev);
    outT = CreateNdTensor(inputShape, ACL_FLOAT, outDev);
    if (gradT == nullptr || outT == nullptr) {
        release();
        return 1;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSwapAlign2NatGradGetWorkspaceSize(gradT, lambdaVal, inputShape[0], inputShape[1], inputShape[2],
                                                      inputShape[3], outT, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        ERROR_LOG("aclnnSwapAlign2NatGradGetWorkspaceSize failed: %d", static_cast<int>(ret));
        release();
        return 1;
    }
    if (workspaceSize > 0 && aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        release();
        return 1;
    }
    if (!RunAclnnOp(aclnnSwapAlign2NatGrad, workspaceSize, executor, stream, "aclnnSwapAlign2NatGrad") ||
        !DeviceToHost(outHost, outDev, outBytes, isDevice) || !WriteFile("../output/output.bin", outHost, outBytes)) {
        release();
        return 1;
    }
    release();
    INFO_LOG("SwapAlign2NatGrad ST done: out=[%ld,%ld,%ld,%ld]", static_cast<long>(inputShape[0]),
             static_cast<long>(inputShape[1]), static_cast<long>(inputShape[2]), static_cast<long>(inputShape[3]));
    return 0;
}
