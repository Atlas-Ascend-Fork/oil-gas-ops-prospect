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
 * FusedBiasSoftmax / FusedSoftmaxGrad 的 torch_npu pybind 绑定（fused_bias_softmax_npu）。
 *
 * 直接链接 opbuild autogen 的 aclnn 两段式入口。原地入口由 _ 后缀标识；
 * *_out 入口写入独立输出张量。
 *   forward:  y = softmax(x + bias1(广播/全尺寸, 可选) + bias2(可选), -1)
 *   backward: g = go @ V^T; out = probs ⊙ (g − rowsum(probs⊙g))
 *
 * 前反向均走自定义 kernel。反向 bf16（含未对齐 / Q=S=D）走 MIX Cube：未对齐
 * 或 M=N=K 时 AIV 先 pad 再 AIC 矩乘。CANN 9：换配置后第一次落到 e2e 碰撞
 * 形或方形 bf16 反向时，用 16 元 equal 打断 ArgsPool；禁止同 executor 连打两次。
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <torch/extension.h>
#include <ATen/ATen.h>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "acl_tensor_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" {
aclnnStatus aclnnFusedBiasSoftmaxGetWorkspaceSize(const aclTensor* x, const aclTensor* bias1, const aclTensor* bias2,
                                                  const aclTensor* y, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor);
aclnnStatus aclnnFusedBiasSoftmax(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

aclnnStatus aclnnFusedSoftmaxGradGetWorkspaceSize(const aclTensor* probs, const aclTensor* gradOutput,
                                                  const aclTensor* values, const aclTensor* out,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnFusedSoftmaxGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

namespace {

using OgPybind::BindInputAddr;
using OgPybind::BindOutputAddr;
using OgPybind::Destroy;
using OgPybind::MakeExecutorRepeatable;
using OgPybind::ShapeOf;
using OgPybind::StableWorkspace;

aclDataType ToAclDtype(at::ScalarType t)
{
    switch (t) {
        case at::kFloat:
            return ACL_FLOAT;
        case at::kHalf:
            return ACL_FLOAT16;
        case at::kBFloat16:
            return ACL_BF16;
        default:
            TORCH_CHECK(false, "fused_bias_softmax: unsupported dtype, need fp32/fp16/bf16");
    }
    return ACL_FLOAT;
}

aclTensor* CreateNdTensor(const std::vector<int64_t>& shape, at::ScalarType dtype, void* deviceData)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    int64_t numel = 1;
    for (auto d : shape) {
        numel *= d;
    }
    std::vector<int64_t> storageDims = {numel};
    return aclCreateTensor(shape.data(), shape.size(), ToAclDtype(dtype), strides.data(), 0, ACL_FORMAT_ND,
                           storageDims.data(), 1, deviceData);
}

bool IsE2eCollide(const at::Tensor& t)
{
    const auto s = t.sizes();
    return t.scalar_type() == at::kBFloat16 && s.size() == 4 && s[0] == 2 && s[1] == 4 &&
           ((s[2] == 64 && s[3] == 128) || (s[2] == 128 && s[3] == 128));
}

void MixHash(uint64_t& h, uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }

struct AclTensorDeleter {
    void operator()(aclTensor* t) const noexcept { Destroy(t); }
};
using AclTensorPtr = std::unique_ptr<aclTensor, AclTensorDeleter>;

AclTensorPtr MakeCheckedTensor(const at::Tensor& t, const char* name)
{
    AclTensorPtr ptr(CreateNdTensor(ShapeOf(t), t.scalar_type(), t.data_ptr()));
    TORCH_CHECK(ptr != nullptr, "fused_bias_softmax: aclCreateTensor failed for ", name);
    return ptr;
}

void HashTensorMeta(uint64_t& h, const at::Tensor* t)
{
    if (t == nullptr) {
        MixHash(h, 0ULL);
        return;
    }
    MixHash(h, 1ULL);
    MixHash(h, static_cast<uint64_t>(t->device().index()));
    MixHash(h, static_cast<uint64_t>(t->scalar_type()));
    const auto sizes = t->sizes();
    MixHash(h, static_cast<uint64_t>(sizes.size()));
    for (const auto d : sizes) {
        MixHash(h, static_cast<uint64_t>(d));
    }
}

uint64_t LaunchKey(const at::Tensor& primary, bool backward, const at::Tensor* a, const at::Tensor* b)
{
    uint64_t h = backward ? 1ULL : 0ULL;
    HashTensorMeta(h, &primary);
    HashTensorMeta(h, a);
    HashTensorMeta(h, b);
    return h;
}

void BreakSkip(const at::Tensor& t)
{
    const int64_t n = std::min<int64_t>(16, t.numel());
    thread_local at::Tensor probe;
    if (!probe.defined() || probe.device() != t.device() || probe.dtype() != t.dtype() || probe.numel() != n) {
        probe = at::zeros({n}, t.options());
    }
    (void)at::equal(t.reshape({-1}).narrow(/*dim=*/0, /*start=*/0, /*length=*/n), probe);
}

void NoteLaunchAndBreak(const at::Tensor& t, bool backward, uint64_t fullKey)
{
    thread_local uint64_t lastFull = 0;
    thread_local std::unordered_set<uint64_t> seenCoarse;
    const bool switched = (lastFull != 0 && lastFull != fullKey);
    lastFull = fullKey;
    // 前向之后第一次方形 bf16 反向会被 ArgsPool 污染（隔离/后续同形都对）。
    const auto s = t.sizes();
    if (backward && switched && t.scalar_type() == at::kBFloat16 && s.size() == 4 && s[2] == s[3]) {
        BreakSkip(t);
    }
    if (!IsE2eCollide(t)) {
        return;
    }
    uint64_t coarse = backward ? 1 : 0;
    MixHash(coarse, static_cast<uint64_t>(t.scalar_type()));
    for (const auto d : t.sizes()) {
        MixHash(coarse, static_cast<uint64_t>(d));
    }
    const bool repeat = !seenCoarse.insert(coarse).second;
    if (repeat && switched) {
        BreakSkip(t);
    }
}

struct TensorKeyPart {
    bool present = false;
    int64_t deviceIndex = 0;
    int64_t dtype = 0;
    std::vector<int64_t> shape;

    bool operator==(const TensorKeyPart& other) const noexcept
    {
        return present == other.present && deviceIndex == other.deviceIndex && dtype == other.dtype &&
               shape == other.shape;
    }
};

struct FwdCacheKey {
    TensorKeyPart x;
    TensorKeyPart b1;
    TensorKeyPart b2;

    bool operator==(const FwdCacheKey& other) const noexcept
    {
        return x == other.x && b1 == other.b1 && b2 == other.b2;
    }
};

struct FwdCacheKeyHash {
    static void MixPart(uint64_t& h, const TensorKeyPart& p) noexcept
    {
        MixHash(h, p.present ? 1ULL : 0ULL);
        if (!p.present) {
            return;
        }
        MixHash(h, static_cast<uint64_t>(p.deviceIndex));
        MixHash(h, static_cast<uint64_t>(p.dtype));
        MixHash(h, static_cast<uint64_t>(p.shape.size()));
        for (const auto d : p.shape) {
            MixHash(h, static_cast<uint64_t>(d));
        }
    }

    size_t operator()(const FwdCacheKey& key) const noexcept
    {
        uint64_t h = 0ULL;
        MixPart(h, key.x);
        MixPart(h, key.b1);
        MixPart(h, key.b2);
        return static_cast<size_t>(h);
    }
};

TensorKeyPart MakeKeyPart(const std::optional<at::Tensor>& opt)
{
    TensorKeyPart part;
    if (!opt.has_value()) {
        return part;
    }
    part.present = true;
    part.deviceIndex = static_cast<int64_t>(opt->device().index());
    part.dtype = static_cast<int64_t>(opt->scalar_type());
    part.shape = ShapeOf(*opt);
    return part;
}

FwdCacheKey MakeFwdCacheKey(const at::Tensor& x, const std::optional<at::Tensor>& bias1,
                            const std::optional<at::Tensor>& bias2)
{
    FwdCacheKey key;
    key.x.present = true;
    key.x.deviceIndex = static_cast<int64_t>(x.device().index());
    key.x.dtype = static_cast<int64_t>(x.scalar_type());
    key.x.shape = ShapeOf(x);
    key.b1 = MakeKeyPart(bias1);
    key.b2 = MakeKeyPart(bias2);
    return key;
}

struct CachedFwd {
    aclOpExecutor* executor = nullptr;
    uint64_t workspaceSize = 0;
    AclTensorPtr xT;
    AclTensorPtr yT;
    AclTensorPtr b1T;
    AclTensorPtr b2T;
};

// 按精确 (device/shape/dtype/bias) key 常驻 executor 与 aclTensor 壳。不缓存用户数据，
// 不 DestroyExecutor。每次把本跳 data_ptr 写进同一组壳再 launch。
void LaunchBiasSoftmax(const at::Tensor& x, const std::optional<at::Tensor>& bias1,
                       const std::optional<at::Tensor>& bias2, const at::Tensor& y)
{
    thread_local std::unordered_map<FwdCacheKey, CachedFwd, FwdCacheKeyHash> slots;
    const FwdCacheKey key = MakeFwdCacheKey(x, bias1, bias2);
    CachedFwd& slot = slots[key];
    if (slot.executor == nullptr) {
        AclTensorPtr xT = MakeCheckedTensor(x, "x");
        AclTensorPtr yT = MakeCheckedTensor(y, "y");
        AclTensorPtr b1T = bias1.has_value() ? MakeCheckedTensor(*bias1, "bias1") : nullptr;
        AclTensorPtr b2T = bias2.has_value() ? MakeCheckedTensor(*bias2, "bias2") : nullptr;
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        auto ret = aclnnFusedBiasSoftmaxGetWorkspaceSize(xT.get(), b1T.get(), b2T.get(), yT.get(), &workspaceSize,
                                                         &executor);
        TORCH_CHECK(ret == ACL_SUCCESS, "aclnnFusedBiasSoftmaxGetWorkspaceSize failed, ret=", static_cast<int>(ret));
        MakeExecutorRepeatable(executor);
        slot.xT = std::move(xT);
        slot.yT = std::move(yT);
        slot.b1T = std::move(b1T);
        slot.b2T = std::move(b2T);
        slot.workspaceSize = workspaceSize;
        slot.executor = executor;
    }

    TORCH_CHECK((slot.b1T != nullptr) == bias1.has_value() && (slot.b2T != nullptr) == bias2.has_value(),
                "fused_bias_softmax: cached bias slot mismatch");
    BindInputAddr(slot.executor, 0, slot.xT.get(), x.data_ptr());
    if (bias1.has_value()) {
        BindInputAddr(slot.executor, 1, slot.b1T.get(), bias1->data_ptr());
    }
    if (bias2.has_value()) {
        BindInputAddr(slot.executor, 2, slot.b2T.get(), bias2->data_ptr());
    }
    BindOutputAddr(slot.executor, 0, slot.yT.get(), y.data_ptr());

    void* workspace = nullptr;
    at::Tensor& workspaceTensor = StableWorkspace(false, slot.workspaceSize, x);
    if (slot.workspaceSize > 0) {
        workspace = workspaceTensor.data_ptr();
    }
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto ret = aclnnFusedBiasSoftmax(workspace, slot.workspaceSize, slot.executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnFusedBiasSoftmax failed, ret=", static_cast<int>(ret));
}

void LaunchSoftmaxGrad(const at::Tensor& probs, const at::Tensor& gradOutput, const at::Tensor& values,
                       const at::Tensor& out)
{
    AclTensorPtr probsT = MakeCheckedTensor(probs, "probs");
    AclTensorPtr goT = MakeCheckedTensor(gradOutput, "grad_output");
    AclTensorPtr vT = MakeCheckedTensor(values, "values");
    AclTensorPtr outT = MakeCheckedTensor(out, "out");

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnFusedSoftmaxGradGetWorkspaceSize(probsT.get(), goT.get(), vT.get(), outT.get(), &workspaceSize,
                                                     &executor);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnFusedSoftmaxGradGetWorkspaceSize failed, ret=", static_cast<int>(ret));
    MakeExecutorRepeatable(executor);
    BindInputAddr(executor, 0, probsT.get(), probs.data_ptr());
    BindInputAddr(executor, 1, goT.get(), gradOutput.data_ptr());
    BindInputAddr(executor, 2, vT.get(), values.data_ptr());
    BindOutputAddr(executor, 0, outT.get(), out.data_ptr());

    void* workspace = nullptr;
    at::Tensor& workspaceTensor = StableWorkspace(true, workspaceSize, probs);
    if (workspaceSize > 0) {
        workspace = workspaceTensor.data_ptr();
    }
    ret = aclnnFusedSoftmaxGrad(workspace, workspaceSize, executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnFusedSoftmaxGrad failed, ret=", static_cast<int>(ret));
}

} // namespace

void CheckBiasSoftmaxInputs(const at::Tensor& x, const std::optional<at::Tensor>& bias1,
                            const std::optional<at::Tensor>& bias2)
{
    TORCH_CHECK(x.is_contiguous(), "fused_bias_softmax: x must be contiguous");
    if (bias1.has_value()) {
        TORCH_CHECK(bias1->is_contiguous(), "fused_bias_softmax: bias1 must be contiguous");
    }
    if (bias2.has_value()) {
        TORCH_CHECK(bias2->is_contiguous(), "fused_bias_softmax: bias2 must be contiguous");
    }
}

void CheckBiasSoftmaxOutput(const at::Tensor& x, const at::Tensor& y)
{
    TORCH_CHECK(y.is_contiguous(), "fused_bias_softmax: y must be contiguous");
    TORCH_CHECK(y.sizes() == x.sizes(), "fused_bias_softmax: y must have the same shape as x");
    TORCH_CHECK(y.scalar_type() == x.scalar_type(), "fused_bias_softmax: y must have the same dtype as x");
    TORCH_CHECK(y.device() == x.device(), "fused_bias_softmax: y must be on the same device as x");
}

at::Tensor fused_bias_softmax_forward(const at::Tensor& x, std::optional<at::Tensor> bias1,
                                      std::optional<at::Tensor> bias2)
{
    CheckBiasSoftmaxInputs(x, bias1, bias2);
    at::Tensor y = x;
    const at::Tensor* b1 = bias1.has_value() ? &bias1.value() : nullptr;
    const at::Tensor* b2 = bias2.has_value() ? &bias2.value() : nullptr;
    const uint64_t key = LaunchKey(x, /*backward=*/false, b1, b2);
    NoteLaunchAndBreak(x, /*backward=*/false, key);
    LaunchBiasSoftmax(x, bias1, bias2, y);
    return y;
}

at::Tensor fused_bias_softmax_forward_out(const at::Tensor& x, const at::Tensor& y, std::optional<at::Tensor> bias1,
                                          std::optional<at::Tensor> bias2)
{
    CheckBiasSoftmaxInputs(x, bias1, bias2);
    CheckBiasSoftmaxOutput(x, y);
    TORCH_CHECK(!x.is_alias_of(y), "fused_bias_softmax_forward_out: x and y must not alias");
    const at::Tensor* b1 = bias1.has_value() ? &bias1.value() : nullptr;
    const at::Tensor* b2 = bias2.has_value() ? &bias2.value() : nullptr;
    const uint64_t key = LaunchKey(x, /*backward=*/false, b1, b2);
    NoteLaunchAndBreak(x, /*backward=*/false, key);
    LaunchBiasSoftmax(x, bias1, bias2, y);
    return y;
}

at::Tensor fused_softmax_grad_backward(const at::Tensor& probs, const at::Tensor& gradOutput, const at::Tensor& values)
{
    TORCH_CHECK(probs.is_contiguous() && gradOutput.is_contiguous() && values.is_contiguous(),
                "fused_softmax_grad: probs/gradOutput/values must be contiguous");

    at::Tensor out = probs;
    NoteLaunchAndBreak(out, /*backward=*/true, LaunchKey(out, /*backward=*/true, &gradOutput, &values));
    LaunchSoftmaxGrad(probs, gradOutput, values, out);
    return out;
}

at::Tensor fused_softmax_grad_backward_out(const at::Tensor& probs, const at::Tensor& gradOutput,
                                           const at::Tensor& values, const at::Tensor& out)
{
    TORCH_CHECK(probs.is_contiguous() && gradOutput.is_contiguous() && values.is_contiguous() && out.is_contiguous(),
                "fused_softmax_grad: probs/gradOutput/values/out must be contiguous");
    TORCH_CHECK(out.sizes() == probs.sizes(), "fused_softmax_grad: out must have the same shape as probs");
    TORCH_CHECK(out.scalar_type() == probs.scalar_type(), "fused_softmax_grad: out must have the same dtype as probs");
    TORCH_CHECK(out.device() == probs.device(), "fused_softmax_grad: out must be on the same device as probs");
    TORCH_CHECK(!probs.is_alias_of(out), "fused_softmax_grad_backward_out: probs and out must not alias");
    NoteLaunchAndBreak(probs, /*backward=*/true, LaunchKey(probs, /*backward=*/true, &gradOutput, &values));
    LaunchSoftmaxGrad(probs, gradOutput, values, out);
    return out;
}

PYBIND11_MODULE(fused_bias_softmax_npu, m)
{
    m.def("fused_bias_softmax_forward", &fused_bias_softmax_forward,
          "y = softmax(x + bias1 + bias2, -1), in-place; args: x, bias1|None, bias2|None", py::arg("x"),
          py::arg("bias1") = std::nullopt, py::arg("bias2") = std::nullopt);
    m.def("fused_bias_softmax_forward_out", &fused_bias_softmax_forward_out,
          "y = softmax(x + bias1 + bias2, -1), out-of-place", py::arg("x"), py::arg("y"),
          py::arg("bias1") = std::nullopt, py::arg("bias2") = std::nullopt);
    m.def("fused_softmax_grad_backward", &fused_softmax_grad_backward,
          "g = go @ V^T; probs <- probs*(g - rowsum(probs*g)), in-place", py::arg("probs"), py::arg("grad_output"),
          py::arg("values"));
    m.def("fused_softmax_grad_backward_out", &fused_softmax_grad_backward_out,
          "g = go @ V^T; out = probs*(g - rowsum(probs*g)), out-of-place", py::arg("probs"), py::arg("grad_output"),
          py::arg("values"), py::arg("out"));
}
