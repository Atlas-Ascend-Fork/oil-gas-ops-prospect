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

#include <cstring>
#include <vector>

#include "common.h"
#include "og_aclnn_decls.h"

namespace {

constexpr int kDeviceId = 0;

int deviceId = kDeviceId;
aclrtStream stream = nullptr;
bool gIsDevice = false;
void* hostX = nullptr;
void* hostWi = nullptr;
void* hostWh = nullptr;
void* hostBi = nullptr;
void* hostBh = nullptr;
void* hostY = nullptr;
void* hostH = nullptr;
void* devX = nullptr;
void* devWi = nullptr;
void* devWh = nullptr;
void* devBi = nullptr;
void* devBh = nullptr;
void* devY = nullptr;
void* devH = nullptr;
aclTensor* xT = nullptr;
aclTensor* wiT = nullptr;
aclTensor* whT = nullptr;
aclTensor* biT = nullptr;
aclTensor* bhT = nullptr;
aclTensor* yT = nullptr;
aclTensor* hT = nullptr;
size_t xBytes = 0;
size_t wiBytes = 0;
size_t whBytes = 0;
size_t biasBytes = 0;
size_t yBytes = 0;
size_t hBytes = 0;
int64_t gB = 2;
int64_t gT = 4;
int64_t gF = 4;
int64_t gH = 5;
bool gBidir = false;

void ReleaseTensors()
{
    DestroyTensors(&xT, 1);
    DestroyTensors(&wiT, 1);
    DestroyTensors(&whT, 1);
    DestroyTensors(&biT, 1);
    DestroyTensors(&bhT, 1);
    DestroyTensors(&yT, 1);
    DestroyTensors(&hT, 1);
    FreeHostDevice(hostX, devX, gIsDevice);
    FreeHostDevice(hostWi, devWi, gIsDevice);
    FreeHostDevice(hostWh, devWh, gIsDevice);
    FreeHostDevice(hostBi, devBi, gIsDevice);
    FreeHostDevice(hostBh, devBh, gIsDevice);
    FreeHostDevice(hostY, devY, gIsDevice);
    FreeHostDevice(hostH, devH, gIsDevice);
    hostX = hostWi = hostWh = hostBi = hostBh = hostY = hostH = nullptr;
    devX = devWi = devWh = devBi = devBh = devY = devH = nullptr;
}

bool LoadOne(const char* path, const std::vector<int64_t>& shape, void** host, void** device, size_t* bytes,
             aclTensor** tensor)
{
    *bytes = TensorBytes(shape, ACL_FLOAT);
    if (!MallocHostDevice(*bytes, gIsDevice, host, device)) {
        return false;
    }
    if (!ReadFile(path, *host, *bytes) || !HostToDevice(*device, *host, *bytes, gIsDevice)) {
        return false;
    }
    *tensor = CreateNdTensor(shape, ACL_FLOAT, *device);
    return *tensor != nullptr;
}

bool ProcessInput()
{
    std::vector<int64_t> dims;
    if (!ReadShapeFile("../input/shape.txt", dims) || dims.size() != 5) {
        ERROR_LOG("custom_gru_v2 expects B T F H dirs");
        return false;
    }
    gB = dims[0];
    gT = dims[1];
    gF = dims[2];
    gH = dims[3];
    if (dims[4] != 1 && dims[4] != 2) {
        ERROR_LOG("custom_gru_v2 dirs must be 1 or 2");
        return false;
    }
    gBidir = dims[4] == 2;
    const int64_t dirs = gBidir ? 2 : 1;
    const std::vector<int64_t> xShape{gB, gT, gF};
    const std::vector<int64_t> wiShape{dirs * 3 * gH, gF};
    const std::vector<int64_t> whShape{dirs * 3 * gH, gH};
    const std::vector<int64_t> biasShape{dirs * 3 * gH};
    const std::vector<int64_t> yShape{dirs, gB, gT, gH};
    const std::vector<int64_t> hShape{dirs, gB, gH};
    if (!LoadOne("../input/input_x.bin", xShape, &hostX, &devX, &xBytes, &xT) ||
        !LoadOne("../input/input_wi.bin", wiShape, &hostWi, &devWi, &wiBytes, &wiT) ||
        !LoadOne("../input/input_wh.bin", whShape, &hostWh, &devWh, &whBytes, &whT) ||
        !LoadOne("../input/input_bi.bin", biasShape, &hostBi, &devBi, &biasBytes, &biT) ||
        !LoadOne("../input/input_bh.bin", biasShape, &hostBh, &devBh, &biasBytes, &bhT)) {
        return false;
    }
    yBytes = TensorBytes(yShape, ACL_FLOAT);
    hBytes = TensorBytes(hShape, ACL_FLOAT);
    if (!MallocHostDevice(yBytes, gIsDevice, &hostY, &devY) || !MallocHostDevice(hBytes, gIsDevice, &hostH, &devH)) {
        return false;
    }
    yT = CreateNdTensor(yShape, ACL_FLOAT, devY);
    hT = CreateNdTensor(hShape, ACL_FLOAT, devH);
    INFO_LOG("Set input success.");
    return yT != nullptr && hT != nullptr;
}

bool ExecuteOp()
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnCustomGRUV2GetWorkspaceSize(xT, wiT, whT, biT, bhT, gBidir, yT, hT, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        ERROR_LOG("aclnnCustomGRUV2GetWorkspaceSize failed. error code is %d", static_cast<int32_t>(ret));
        return false;
    }
    INFO_LOG("GetWorkspaceSize success, workspace size %lu", static_cast<unsigned long>(workspaceSize));
    return RunAclnnOp(aclnnCustomGRUV2, workspaceSize, executor, stream, "aclnnCustomGRUV2");
}

bool GetResult()
{
    if (!DeviceToHost(hostY, devY, yBytes, gIsDevice) || !DeviceToHost(hostH, devH, hBytes, gIsDevice)) {
        return false;
    }
    std::vector<char> packed(yBytes + hBytes);
    memcpy(packed.data(), hostY, yBytes);
    memcpy(packed.data() + yBytes, hostH, hBytes);
    return WriteFile("../output/output_yh.bin", packed.data(), packed.size());
}

} // namespace

int main() { return RunStMain(deviceId, &stream, &gIsDevice, {ProcessInput, ExecuteOp, GetResult, ReleaseTensors}); }
