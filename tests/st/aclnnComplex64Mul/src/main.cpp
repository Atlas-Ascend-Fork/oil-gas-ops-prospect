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

#include "common.h"
#include "og_aclnn_decls.h"

namespace {

constexpr int kDeviceId = 0;
constexpr size_t kInputCount = 2;

int deviceId = kDeviceId;
aclrtStream stream = nullptr;
bool gIsDevice = false;
void* hostIn[kInputCount] = {};
void* devIn[kInputCount] = {};
void* hostOut = nullptr;
void* devOut = nullptr;
aclTensor* inT[kInputCount] = {};
aclTensor* wT = nullptr;
size_t oneBytes = 0;
std::vector<int64_t> gShape{8, 64};

const char* kInFiles[kInputCount] = {"../input/input_u.bin", "../input/input_v.bin"};

void ReleaseTensors()
{
    DestroyTensors(inT, kInputCount);
    DestroyTensors(&wT, 1);
    for (size_t i = 0; i < kInputCount; ++i) {
        FreeHostDevice(hostIn[i], devIn[i], gIsDevice);
        hostIn[i] = nullptr;
        devIn[i] = nullptr;
    }
    FreeHostDevice(hostOut, devOut, gIsDevice);
    hostOut = nullptr;
    devOut = nullptr;
}

bool ProcessInput()
{
    (void)ReadShapeFile("../input/shape.txt", gShape);
    oneBytes = TensorBytes(gShape, ACL_COMPLEX64);
    for (size_t i = 0; i < kInputCount; ++i) {
        if (!MallocHostDevice(oneBytes, gIsDevice, &hostIn[i], &devIn[i])) {
            return false;
        }
        if (!ReadFile(kInFiles[i], hostIn[i], oneBytes) || !HostToDevice(devIn[i], hostIn[i], oneBytes, gIsDevice)) {
            return false;
        }
        inT[i] = CreateNdTensor(gShape, ACL_COMPLEX64, devIn[i]);
    }
    if (!MallocHostDevice(oneBytes, gIsDevice, &hostOut, &devOut)) {
        return false;
    }
    wT = CreateNdTensor(gShape, ACL_COMPLEX64, devOut);
    INFO_LOG("Set input success.");
    return wT != nullptr && inT[0] != nullptr && inT[1] != nullptr;
}

bool ExecuteOp()
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnComplex64MulGetWorkspaceSize(inT[0], inT[1], wT, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        ERROR_LOG("aclnnComplex64MulGetWorkspaceSize failed. error code is %d", static_cast<int32_t>(ret));
        return false;
    }
    INFO_LOG("GetWorkspaceSize success, workspace size %lu", static_cast<unsigned long>(workspaceSize));
    return RunAclnnOp(aclnnComplex64Mul, workspaceSize, executor, stream, "aclnnComplex64Mul");
}

bool GetResult()
{
    if (!DeviceToHost(hostOut, devOut, oneBytes, gIsDevice)) {
        return false;
    }
    return WriteFile("../output/output_w.bin", hostOut, oneBytes);
}

} // namespace

int main() { return RunStMain(deviceId, &stream, &gIsDevice, {ProcessInput, ExecuteOp, GetResult, ReleaseTensors}); }
