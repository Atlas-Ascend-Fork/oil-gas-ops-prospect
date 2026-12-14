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
#include <cstdlib>
#include <map>
#include <vector>

#include <ATen/ATen.h>
#include <torch/extension.h>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "acl_tensor_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" {
aclnnStatus aclnnComplex64MulGetWorkspaceSize(const aclTensor* u, const aclTensor* v, const aclTensor* wOut,
                                              uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnComplex64Mul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

aclnnStatus aclnnComplex64MulGradGetWorkspaceSize(const aclTensor* gw, const aclTensor* u, const aclTensor* v,
                                                  const aclTensor* guOut, const aclTensor* gvOut,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnComplex64MulGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

using OgPybind::Destroy;
using OgPybind::DestroyExecutor;
using OgPybind::MakeExecutorRepeatable;
using OgPybind::ShapeOf;
using OgPybind::StableWorkspace;

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return strides;
}

int64_t NumelOf(const std::vector<int64_t>& shape)
{
    int64_t numel = 1;
    for (auto d : shape) {
        numel *= d;
    }
    return numel;
}

aclTensor* CreateC64(const std::vector<int64_t>& shape, void* deviceData, int64_t storageNumel = -1)
{
    auto strides = ContiguousStrides(shape);
    const int64_t numel = storageNumel > 0 ? storageNumel : NumelOf(shape);
    std::vector<int64_t> storageDims = {numel};
    return aclCreateTensor(shape.data(), shape.size(), ACL_COMPLEX64, strides.data(), 0, ACL_FORMAT_ND,
                           storageDims.data(), 1, deviceData);
}

void CheckC64(const char* name, const at::Tensor& t, const at::Tensor& like)
{
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kComplexFloat, name, " requires complex64");
    TORCH_CHECK(t.sizes() == like.sizes(), name, " shape mismatch");
}

// 做成 repeatable 之后，aclDestroyTensor / aclDestroyAclOpExecutor 会把描述符里的
// 设备地址交给 DeAllocate。那块内存属于 PyTorch 缓存分配器，释放后换 shape 会
// free(): invalid size，或者偶发把结果写坏。所以每个 (device, stream, shape)
// 留一只 executor，只改地址，不销毁。
struct ReplayKey {
    int32_t device = -1;
    uintptr_t stream = 0;
    std::vector<int64_t> shape;

    bool operator<(const ReplayKey& other) const
    {
        if (device != other.device) {
            return device < other.device;
        }
        if (stream != other.stream) {
            return stream < other.stream;
        }
        return shape < other.shape;
    }
};

struct FwdSlot {
    aclTensor* uT = nullptr;
    aclTensor* vT = nullptr;
    aclTensor* wT = nullptr;
    aclOpExecutor* executor = nullptr;
    uint64_t workspace = 0;
};

struct BwdSlot {
    aclTensor* gwT = nullptr;
    aclTensor* uT = nullptr;
    aclTensor* vT = nullptr;
    aclTensor* guT = nullptr;
    aclTensor* gvT = nullptr;
    aclOpExecutor* executor = nullptr;
    uint64_t workspace = 0;
};

void BindReplayInput(aclOpExecutor* executor, size_t index, aclTensor* tensor, void* addr)
{
    auto ret = aclSetInputTensorAddr(executor, index, tensor, addr);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclSetInputTensorAddr failed, ret=", static_cast<int>(ret));
}

void BindReplayOutput(aclOpExecutor* executor, size_t index, aclTensor* tensor, void* addr)
{
    auto ret = aclSetOutputTensorAddr(executor, index, tensor, addr);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclSetOutputTensorAddr failed, ret=", static_cast<int>(ret));
}

ReplayKey MakeKey(const at::Tensor& like, const std::vector<int64_t>& shape, aclrtStream stream)
{
    ReplayKey key;
    key.device = static_cast<int32_t>(like.get_device());
    key.stream = reinterpret_cast<uintptr_t>(stream);
    key.shape = shape;
    return key;
}

void ReleaseFresh(aclTensor* const* tensors, size_t count, aclOpExecutor* executor)
{
    for (size_t i = 0; i < count; ++i) {
        Destroy(tensors[i]);
    }
    DestroyExecutor(executor);
}

at::Tensor complex64_mul_forward(const at::Tensor& u, const at::Tensor& v)
{
    CheckC64("u", u, u);
    CheckC64("v", v, u);
    if (u.numel() == 0) {
        return at::empty_like(u);
    }
    const auto shape = ShapeOf(u);
    at::Tensor w = at::empty_like(u);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    thread_local std::map<ReplayKey, FwdSlot> cache;
    const ReplayKey key = MakeKey(u, shape, stream);
    auto found = cache.find(key);
    if (found == cache.end()) {
        FwdSlot created;
        created.uT = CreateC64(shape, u.data_ptr());
        created.vT = CreateC64(shape, v.data_ptr());
        created.wT = CreateC64(shape, w.data_ptr());
        TORCH_CHECK(created.uT != nullptr && created.vT != nullptr && created.wT != nullptr, "aclCreateTensor failed");
        auto ret = aclnnComplex64MulGetWorkspaceSize(created.uT, created.vT, created.wT, &created.workspace,
                                                     &created.executor);
        if (ret != ACL_SUCCESS || created.executor == nullptr) {
            aclTensor* fresh[] = {created.uT, created.vT, created.wT};
            ReleaseFresh(fresh, 3, created.executor);
            TORCH_CHECK(false, "aclnnComplex64MulGetWorkspaceSize failed, ret=", static_cast<int>(ret));
        }
        MakeExecutorRepeatable(created.executor);
        found = cache.emplace(key, created).first;
    }
    FwdSlot& slot = found->second;
    BindReplayInput(slot.executor, 0, slot.uT, u.data_ptr());
    BindReplayInput(slot.executor, 1, slot.vT, v.data_ptr());
    BindReplayOutput(slot.executor, 0, slot.wT, w.data_ptr());

    void* workspace = nullptr;
    at::Tensor& workspaceTensor = StableWorkspace(false, slot.workspace, u);
    if (slot.workspace > 0) {
        workspace = workspaceTensor.data_ptr();
    }
    auto ret = aclnnComplex64Mul(workspace, slot.workspace, slot.executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnComplex64Mul failed, ret=", static_cast<int>(ret));
    return w;
}

std::vector<at::Tensor> complex64_mul_backward(const at::Tensor& gw, const at::Tensor& u, const at::Tensor& v)
{
    CheckC64("gw", gw, u);
    CheckC64("u", u, u);
    CheckC64("v", v, u);
    if (u.numel() == 0) {
        return {at::empty_like(u), at::empty_like(u)};
    }
    const auto shape = ShapeOf(u);
    const int64_t numel = u.numel();
    // gu 和 gv 中间隔 64 个复数。核如果仍把 gv 写到 gu 后面，会改到这段哨兵，gv 本身对不上。
    constexpr int64_t kGuard = 64;
    at::Tensor blob = at::empty({numel + kGuard + numel}, u.options());
    at::Tensor gu = blob.narrow(0, 0, numel).view(u.sizes());
    at::Tensor guard = blob.narrow(0, numel, kGuard);
    at::Tensor gv = blob.narrow(0, numel + kGuard, numel).view(u.sizes());
    const bool checkGuard = []() {
        const char* env = std::getenv("OIL_GAS_OPS_COMPLEX64_MUL_GUARD");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    if (checkGuard) {
        guard.fill_(at::Scalar(c10::complex<float>(7.f, -3.f)));
    }

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    thread_local std::map<ReplayKey, BwdSlot> cache;
    const ReplayKey key = MakeKey(u, shape, stream);
    auto found = cache.find(key);
    if (found == cache.end()) {
        BwdSlot created;
        created.gwT = CreateC64(shape, gw.data_ptr());
        created.uT = CreateC64(shape, u.data_ptr());
        created.vT = CreateC64(shape, v.data_ptr());
        created.guT = CreateC64(shape, gu.data_ptr());
        created.gvT = CreateC64(shape, gv.data_ptr());
        TORCH_CHECK(created.gwT && created.uT && created.vT && created.guT && created.gvT, "aclCreateTensor failed");
        auto ret = aclnnComplex64MulGradGetWorkspaceSize(created.gwT, created.uT, created.vT, created.guT, created.gvT,
                                                         &created.workspace, &created.executor);
        if (ret != ACL_SUCCESS || created.executor == nullptr) {
            aclTensor* fresh[] = {created.gwT, created.uT, created.vT, created.guT, created.gvT};
            ReleaseFresh(fresh, 5, created.executor);
            TORCH_CHECK(false, "aclnnComplex64MulGradGetWorkspaceSize failed, ret=", static_cast<int>(ret));
        }
        MakeExecutorRepeatable(created.executor);
        found = cache.emplace(key, created).first;
    }
    BwdSlot& slot = found->second;
    BindReplayInput(slot.executor, 0, slot.gwT, gw.data_ptr());
    BindReplayInput(slot.executor, 1, slot.uT, u.data_ptr());
    BindReplayInput(slot.executor, 2, slot.vT, v.data_ptr());
    BindReplayOutput(slot.executor, 0, slot.guT, gu.data_ptr());
    BindReplayOutput(slot.executor, 1, slot.gvT, gv.data_ptr());

    void* workspace = nullptr;
    at::Tensor& workspaceTensor = StableWorkspace(true, slot.workspace, u);
    if (slot.workspace > 0) {
        workspace = workspaceTensor.data_ptr();
    }
    auto ret = aclnnComplex64MulGrad(workspace, slot.workspace, slot.executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnComplex64MulGrad failed, ret=", static_cast<int>(ret));
    if (checkGuard) {
        aclrtSynchronizeStream(stream);
        at::Tensor host = guard.detach().to(at::kCPU);
        const auto* words = static_cast<const float*>(host.data_ptr());
        for (int64_t i = 0; i < kGuard * 2; i += 2) {
            TORCH_CHECK(words[i] == 7.f && words[i + 1] == -3.f,
                        "Complex64MulGrad overwrote the gap between gu and gv");
        }
    }
    return {gu, gv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("complex64_mul_forward", &complex64_mul_forward, "Complex64Mul forward");
    m.def("complex64_mul_backward", &complex64_mul_backward, "Complex64MulGrad backward");
}
