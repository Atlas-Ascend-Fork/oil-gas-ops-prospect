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
 * aclnnSwapAlign2Nat 两段式 ST：
 *   x [N,C,H,W] -> y [N,V'*U',H',W']
 */

#include <cmath>
#include <fstream>
#include <vector>

#include "common.h"
#include "og_aclnn_decls.h"

namespace {

constexpr int kDeviceId = 0;

bool ReadAttrs(const char* path, int64_t& lambdaVal, double& padVal)
{
    std::ifstream file(path);
    if (!file.is_open()) {
        ERROR_LOG("open attrs failed: %s", path);
        return false;
    }
    file >> lambdaVal >> padVal;
    return static_cast<bool>(file);
}

int64_t CeilDiv(int64_t v, int64_t d) { return v <= 0 ? 0 : v / d + ((v % d) != 0 ? 1 : 0); }

} // namespace

int main()
{
    aclrtStream stream = nullptr;
    bool isDevice = false;
    if (!InitResource(kDeviceId, &stream, &isDevice)) {
        return 1;
    }
    std::vector<int64_t> inputShape;
    int64_t lambdaVal = 1;
    double padVal = -6.0;
    if (!ReadShapeFile("../input/shape.txt", inputShape) || !ReadAttrs("../input/attrs.txt", lambdaVal, padVal) ||
        inputShape.size() != 4) {
        DestroyResource(kDeviceId, stream);
        return 1;
    }
    const int64_t n = inputShape[0];
    const int64_t c = inputShape[1];
    const int64_t h = inputShape[2];
    const int64_t w = inputShape[3];
    const int64_t v = static_cast<int64_t>(std::sqrt(static_cast<long double>(c)));
    if (v * v != c) {
        ERROR_LOG("channels must be a perfect square, got C=%ld", static_cast<long>(c));
        DestroyResource(kDeviceId, stream);
        return 1;
    }
    const int64_t vout = lambdaVal * v;
    const std::vector<int64_t> outShape{n, vout * vout, CeilDiv(h, lambdaVal), CeilDiv(w, lambdaVal)};

    const size_t inBytes = TensorBytes(inputShape, ACL_FLOAT);
    const size_t outBytes = TensorBytes(outShape, ACL_FLOAT);
    void* inHost = nullptr;
    void* inDev = nullptr;
    void* outHost = nullptr;
    void* outDev = nullptr;
    aclTensor* inT = nullptr;
    aclTensor* outT = nullptr;
    void* workspace = nullptr;

    auto release = [&]() {
        DestroyTensors(&inT, 1);
        DestroyTensors(&outT, 1);
        FreeHostDevice(inHost, inDev, isDevice);
        FreeHostDevice(outHost, outDev, isDevice);
        if (workspace != nullptr) {
            (void)aclrtFree(workspace);
        }
        DestroyResource(kDeviceId, stream);
    };

    if (!MallocHostDevice(inBytes, isDevice, &inHost, &inDev) ||
        !MallocHostDevice(outBytes, isDevice, &outHost, &outDev) || !ReadFile("../input/input.bin", inHost, inBytes) ||
        !HostToDevice(inDev, inHost, inBytes, isDevice)) {
        release();
        return 1;
    }
    inT = CreateNdTensor(inputShape, ACL_FLOAT, inDev);
    outT = CreateNdTensor(outShape, ACL_FLOAT, outDev);
    if (inT == nullptr || outT == nullptr) {
        release();
        return 1;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSwapAlign2NatGetWorkspaceSize(inT, lambdaVal, padVal, outT, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        ERROR_LOG("aclnnSwapAlign2NatGetWorkspaceSize failed: %d", static_cast<int>(ret));
        release();
        return 1;
    }
    if (workspaceSize > 0 && aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        release();
        return 1;
    }
    if (!RunAclnnOp(aclnnSwapAlign2Nat, workspaceSize, executor, stream, "aclnnSwapAlign2Nat") ||
        !DeviceToHost(outHost, outDev, outBytes, isDevice) || !WriteFile("../output/output.bin", outHost, outBytes)) {
        release();
        return 1;
    }
    release();
    INFO_LOG("SwapAlign2Nat ST done: out=[%ld,%ld,%ld,%ld]", static_cast<long>(outShape[0]),
             static_cast<long>(outShape[1]), static_cast<long>(outShape[2]), static_cast<long>(outShape[3]));
    return 0;
}
