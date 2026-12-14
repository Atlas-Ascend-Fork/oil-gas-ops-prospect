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

#include <cstdint>
#include <vector>

#include "common.h"
#include "og_aclnn_decls.h"

namespace {

constexpr int kDeviceId = 0;
constexpr size_t kInputCount = 3;
constexpr size_t kOutputCount = 2;

int deviceId = kDeviceId;
aclrtStream stream = nullptr;
bool gIsDevice = false;
void* hostIn[kInputCount] = {};
void* devIn[kInputCount] = {};
void* hostPacked = nullptr;
void* devPacked = nullptr;
aclTensor* inT[kInputCount] = {};
aclTensor* outT[kOutputCount] = {};
size_t oneBytes = 0;
std::vector<int64_t> gShape{8, 64};

const char* kInFiles[kInputCount] = {"../input/input_gw.bin", "../input/input_u.bin", "../input/input_v.bin"};
const char* kOutFiles[kOutputCount] = {"../output/output_gu.bin", "../output/output_gv.bin"};

void ReleaseTensors()
{
    DestroyTensors(inT, kInputCount);
    DestroyTensors(outT, kOutputCount);
    for (size_t i = 0; i < kInputCount; ++i) {
        FreeHostDevice(hostIn[i], devIn[i], gIsDevice);
        hostIn[i] = nullptr;
        devIn[i] = nullptr;
    }
    FreeHostDevice(hostPacked, devPacked, gIsDevice);
    hostPacked = nullptr;
    devPacked = nullptr;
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
    if (!MallocHostDevice(oneBytes * kOutputCount, gIsDevice, &hostPacked, &devPacked)) {
        return false;
    }
    outT[0] = CreateNdTensor(gShape, ACL_COMPLEX64, devPacked);
    outT[1] = CreateNdTensor(gShape, ACL_COMPLEX64, static_cast<uint8_t*>(devPacked) + oneBytes);
    INFO_LOG("Set input success.");
    return outT[0] != nullptr && outT[1] != nullptr;
}

bool ExecuteOp()
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnComplex64MulGradGetWorkspaceSize(inT[0], inT[1], inT[2], outT[0], outT[1], &workspaceSize,
                                                     &executor);
    if (ret != ACL_SUCCESS) {
        ERROR_LOG("aclnnComplex64MulGradGetWorkspaceSize failed. error code is %d", static_cast<int32_t>(ret));
        return false;
    }
    INFO_LOG("GetWorkspaceSize success, workspace size %lu", static_cast<unsigned long>(workspaceSize));
    return RunAclnnOp(aclnnComplex64MulGrad, workspaceSize, executor, stream, "aclnnComplex64MulGrad");
}

bool GetResult()
{
    if (!DeviceToHost(hostPacked, devPacked, oneBytes * kOutputCount, gIsDevice)) {
        return false;
    }
    auto* packed = static_cast<char*>(hostPacked);
    bool ok = true;
    for (size_t i = 0; i < kOutputCount; ++i) {
        ok = WriteFile(kOutFiles[i], packed + i * oneBytes, oneBytes) && ok;
    }
    return ok;
}

} // namespace

int main() { return RunStMain(deviceId, &stream, &gIsDevice, {ProcessInput, ExecuteOp, GetResult, ReleaseTensors}); }
