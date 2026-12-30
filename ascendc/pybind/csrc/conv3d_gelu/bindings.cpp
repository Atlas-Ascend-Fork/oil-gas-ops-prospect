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

#include <array>
#include <memory>
#include "aclnnop/aclnn_convolution.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <tuple>
#include <vector>

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/util/Optional.h>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// Conv3DGelu 现在提供了对齐 native conv3d 的自定义 L2 aclnn 接口
// aclnnConv3dGeluCustom：**直接接收 NCDHW 的 x/weight/y**，内部用 l0op::TransData
// 在同一 executor 内完成 NCDHW<->私有格式（NDC1HWC0 / FRACTAL_Z_3D）的转换并 launch
// cube conv + vector gelu。所以 binding 不再做任何 host 侧 transdata，直接把 torch 的
// NCDHW 张量喂进去即可（与 torch_npu 调 conv3d 的体验一致）。
//
// 该函数从 cust_opapi.so 导出（visibility=default），此处直接声明其原型。
extern "C" {
aclnnStatus aclnnConv3dGeluGradReuseGetWorkspaceSize(
    aclTensor* cache, int64_t skipLeft, int64_t skipRight, int64_t left, int64_t right, const aclTensor* gradY,
    const aclTensor* x, const aclTensor* weight, const aclTensor* biasOptional, const aclIntArray* stride,
    const aclIntArray* padding, const aclIntArray* dilation, int64_t groups, bool enableHf32, aclTensor* gradX,
    aclTensor* gradWeight, aclTensor* gradBias, uint64_t* workspaceSize, aclOpExecutor** executor)
    __attribute__((weak));
aclnnStatus aclnnConv3dGeluGradWindowGetWorkspaceSize(int64_t left, int64_t right, const aclTensor* gradY,
                                                      const aclTensor* x, const aclTensor* weight,
                                                      const aclTensor* biasOptional, const aclIntArray* stride,
                                                      const aclIntArray* padding, const aclIntArray* dilation,
                                                      int64_t groups, bool enableHf32, aclTensor* gradX,
                                                      aclTensor* gradWeight, aclTensor* gradBias,
                                                      uint64_t* workspaceSize, aclOpExecutor** executor);
// Older OPP installations expose only the full-window entry point.
extern __typeof__(aclnnConv3dGeluGradWindowGetWorkspaceSize) aclnnConv3dGeluGradInteriorGetWorkspaceSize
    __attribute__((weak));
aclnnStatus aclnnConv3dGeluCustomGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                  const aclTensor* biasOptional, const aclIntArray* stride,
                                                  const aclIntArray* padding, const aclIntArray* dilation,
                                                  int64_t groups, aclTensor* out, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor);
aclnnStatus aclnnConv3dGeluCustom(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
aclnnStatus aclnnConv3dGeluGradGetWorkspaceSize(const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
                                                const aclTensor* biasOptional, const aclIntArray* stride,
                                                const aclIntArray* padding, const aclIntArray* dilation, int64_t groups,
                                                bool enableHf32, aclTensor* gradX, aclTensor* gradWeight,
                                                aclTensor* gradBias, uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnConv3dGeluGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

namespace {

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return strides;
}

std::vector<int64_t> Normalize3(c10::IntArrayRef values, int64_t fallback)
{
    if (values.size() == 1) {
        return {values[0], values[0], values[0]};
    }
    if (values.size() == 3) {
        return {values[0], values[1], values[2]};
    }
    return {fallback, fallback, fallback};
}

std::array<int64_t, 6> NormalizePads(c10::IntArrayRef padding)
{
    std::array<int64_t, 6> pads = {0, 0, 0, 0, 0, 0};
    if (padding.size() == 1) {
        for (int i = 0; i < 3; ++i) {
            pads[i * 2] = padding[0];
            pads[i * 2 + 1] = padding[0];
        }
    } else if (padding.size() == 3) {
        for (int i = 0; i < 3; ++i) {
            pads[i * 2] = padding[i];
            pads[i * 2 + 1] = padding[i];
        }
    } else if (padding.size() == 6) {
        for (int i = 0; i < 6; ++i) {
            pads[i] = padding[i];
        }
    }
    return pads;
}

int64_t ConvOutDim(int64_t in, int64_t padBefore, int64_t padAfter, int64_t kernel, int64_t dilation, int64_t stride)
{
    const int64_t available = in + padBefore + padAfter - dilation * (kernel - 1) - 1;
    return available < 0 ? 0 : available / stride + 1;
}

void CheckPositive3(const std::vector<int64_t>& values, const char* name)
{
    TORCH_CHECK(values.size() == 3, name, " must have 3 values");
    for (int64_t v : values) {
        TORCH_CHECK(v > 0, name, " must be > 0, got ", v);
    }
}

struct AclResourceGuard {
    std::vector<aclTensor*> tensors;
    std::vector<aclIntArray*> intArrays;
    std::vector<aclBoolArray*> boolArrays;

    AclResourceGuard() = default;
    AclResourceGuard(const AclResourceGuard&) = delete;
    AclResourceGuard& operator=(const AclResourceGuard&) = delete;

    ~AclResourceGuard()
    {
        for (auto* tensor : tensors) {
            if (tensor != nullptr) {
                (void)aclDestroyTensor(tensor);
            }
        }
        for (auto* array : intArrays) {
            if (array != nullptr) {
                (void)aclDestroyIntArray(array);
            }
        }
        for (auto* array : boolArrays) {
            if (array != nullptr) {
                (void)aclDestroyBoolArray(array);
            }
        }
    }

    void Add(aclTensor* tensor) { tensors.push_back(tensor); }

    void Add(aclIntArray* array) { intArrays.push_back(array); }

    void Add(aclBoolArray* array) { boolArrays.push_back(array); }
};

// 逻辑/存储 shape 一致的 NCDHW(或 ND) aclTensor，device buffer 取自 torch 张量。
aclTensor* CreateNcdhwTensor(const std::vector<int64_t>& shape, aclFormat format, void* deviceData)
{
    auto strides = ContiguousStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, format, shape.data(), shape.size(),
                           deviceData);
}

// Only the profiled A3 schedule uses these plans. Unlike the global ACLNN
// cache, every invocation explicitly binds all input and output addresses.
// No PyTorch tensor or workspace survives a call.
struct WindowPlan {
    AclResourceGuard resources;
    std::vector<aclTensor*> inputs, outputs;
    aclOpExecutor* executor = nullptr;
    uint64_t bytes = 0;
    aclrtStream stream = nullptr;
    int device = -1;
    std::vector<int64_t> key;

    ~WindowPlan()
    {
        if (executor)
            (void)aclDestroyAclOpExecutor(executor);
    }

    void Save(AclResourceGuard& source, aclOpExecutor* op, uint64_t size, std::vector<aclTensor*> in,
              std::vector<aclTensor*> out)
    {
        // Never publish a partially prepared executor to the next caller.
        auto status = aclSetAclOpExecutorRepeatable(op);
        if (status != ACL_SUCCESS) {
            (void)aclDestroyAclOpExecutor(op);
            TORCH_CHECK(false, "Cannot prepare repeatable window: ", status);
        }
        executor = op;
        resources.tensors.swap(source.tensors);
        resources.intArrays.swap(source.intArrays);
        inputs = std::move(in);
        outputs = std::move(out);
        bytes = size;
    }

    void Bind(std::initializer_list<void*> in, std::initializer_list<void*> out)
    {
        TORCH_CHECK(in.size() == inputs.size() && out.size() == outputs.size(), "Window signature mismatch");
        for (size_t i = 0; i < in.size(); ++i) {
            TORCH_CHECK(aclSetInputTensorAddr(executor, i, inputs[i], in.begin()[i]) == ACL_SUCCESS,
                        "Cannot bind window input ", i);
        }
        for (size_t i = 0; i < out.size(); ++i) {
            TORCH_CHECK(aclSetOutputTensorAddr(executor, i, outputs[i], out.begin()[i]) == ACL_SUCCESS,
                        "Cannot bind window output ", i);
        }
    }
};

// Two forward streams and six backward windows. Additional shapes/streams
// replace old entries, so applications creating new streams stay bounded.
template <size_t N>
static WindowPlan& GetWindowPlan(int device, aclrtStream stream, std::vector<int64_t> key)
{
    static thread_local std::array<std::unique_ptr<WindowPlan>, N> slots;
    static thread_local size_t next = 0;
    for (auto& slot : slots) {
        if (slot && slot->device == device && slot->stream == stream && slot->key == key)
            return *slot;
    }
    auto& slot = slots[next];
    next = (next + 1) % N;
    slot = std::make_unique<WindowPlan>();
    slot->device = device;
    slot->stream = stream;
    slot->key = std::move(key);
    return *slot;
}

static at::Tensor ConvWindow64(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && w.device() == x.device() &&
                    b.device() == x.device() && x.scalar_type() == at::kFloat && w.scalar_type() == at::kFloat &&
                    b.scalar_type() == at::kFloat && x.is_contiguous() && w.is_contiguous() && b.is_contiguous() &&
                    x.sizes() == c10::IntArrayRef({1, 16, 10, 256, 256}) &&
                    w.sizes() == c10::IntArrayRef({32, 16, 3, 3, 3}) && b.sizes() == c10::IntArrayRef({32}),
                "Unsupported forward window");
    auto y = at::empty({1, 32, 8, 256, 256}, x.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    auto& plan = GetWindowPlan<2>(x.get_device(), stream, {});
    if (!plan.executor) {
        AclResourceGuard guard;
        auto tensor = [&](const at::Tensor& t) {
            auto* v = CreateNcdhwTensor(t.sizes().vec(), t.dim() == 1 ? ACL_FORMAT_ND : ACL_FORMAT_NCDHW, t.data_ptr());
            guard.Add(v);
            TORCH_CHECK(v, "Failed to create forward tensor");
            return v;
        };
        auto array = [&](std::array<int64_t, 3> values) {
            auto* v = aclCreateIntArray(values.data(), values.size());
            guard.Add(v);
            TORCH_CHECK(v, "Failed to create convolution parameters");
            return v;
        };
        auto *input = tensor(x), *weight = tensor(w), *bias = tensor(b), *output = tensor(y);
        auto *unit = array({1, 1, 1}), *pads = array({0, 1, 1}), *zeros = array({0, 0, 0});
        uint64_t size = 0;
        aclOpExecutor* op = nullptr;
        auto ret = aclnnConvolutionGetWorkspaceSize(input, weight, bias, unit, pads, unit, false, zeros, 1, output, 0,
                                                    &size, &op);
        TORCH_CHECK(ret == ACL_SUCCESS, "Cannot plan forward window: ", ret);
        plan.Save(guard, op, size, {input, weight, bias}, {output});
    } else {
        plan.Bind({x.data_ptr(), w.data_ptr(), b.data_ptr()}, {y.data_ptr()});
    }
    auto temp = at::empty({static_cast<int64_t>(plan.bytes)}, x.options().dtype(at::kByte));
    auto ret = aclnnConvolution(temp.data_ptr(), plan.bytes, plan.executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "Cannot run forward window: ", ret);
    return y;
}

using Conv3dGeluCustomV2GetWorkspaceSizeFn = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                                             const aclIntArray*, const aclIntArray*, const aclIntArray*,
                                                             int64_t, bool, aclTensor*, uint64_t*, aclOpExecutor**);

aclnnStatus GetWorkspaceSize(const aclTensor* xTensor, const aclTensor* wTensor, const aclTensor* biasTensor,
                             const aclIntArray* strideArr, const aclIntArray* padArr, const aclIntArray* dilArr,
                             int64_t groups, bool enableHf32, aclTensor* yTensor, uint64_t* workspaceSize,
                             aclOpExecutor** executor)
{
    if (!enableHf32) {
        return aclnnConv3dGeluCustomGetWorkspaceSize(xTensor, wTensor, biasTensor, strideArr, padArr, dilArr, groups,
                                                     yTensor, workspaceSize, executor);
    }

    const char* symbolName = "aclnnConv3dGeluCustomV2GetWorkspaceSize";
    auto* symbol = dlsym(RTLD_DEFAULT, symbolName);
    if (symbol == nullptr) {
        void* handle = dlopen("libcust_opapi.so", RTLD_NOW | RTLD_LOCAL);
        TORCH_CHECK(
            handle != nullptr,
            "enable_hf32=True requires libcust_opapi.so from the rebuilt conv3d_gelu OPP package. dlopen failed: ",
            dlerror());
        symbol = dlsym(handle, symbolName);
        if (symbol == nullptr) {
            const char* err = dlerror();
            const std::string message = err ? err : "unknown";
            (void)dlclose(handle);
            TORCH_CHECK(false, "enable_hf32=True requires rebuilt and reinstalled conv3d_gelu OPP package with ",
                        symbolName, ". dlsym failed: ", message);
        }
    }
    TORCH_CHECK(symbol != nullptr, "enable_hf32=True requires rebuilt and reinstalled conv3d_gelu OPP package with ",
                symbolName, ". dlsym failed: ", dlerror());
    auto fn = reinterpret_cast<Conv3dGeluCustomV2GetWorkspaceSizeFn>(symbol);
    return fn(xTensor, wTensor, biasTensor, strideArr, padArr, dilArr, groups, enableHf32, yTensor, workspaceSize,
              executor);
}

} // namespace

// Conv3D + GELU 融合算子前向：y = gelu(conv3d(x, weight, bias))（tanh 近似），全程 NCDHW。
static at::Tensor ForwardImpl(const at::Tensor& x, const at::Tensor& weight, const c10::optional<at::Tensor>& bias,
                              c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation,
                              int64_t groups, bool enableHf32, bool splitBatch, const at::Tensor& destination = {})
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on NPU");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
                "Conv3DGelu only supports float32");
    TORCH_CHECK(x.dim() == 5 && weight.dim() == 5, "x/weight must be 5D NCDHW");

    auto stride3 = Normalize3(stride, 1);
    auto dilation3 = Normalize3(dilation, 1);
    auto pads = NormalizePads(padding);
    CheckPositive3(stride3, "stride");
    CheckPositive3(dilation3, "dilation");

    int64_t n = x.size(0);
    int64_t di = x.size(2);
    int64_t hi = x.size(3);
    int64_t wi = x.size(4);
    int64_t cout = weight.size(0);
    int64_t kd = weight.size(2);
    int64_t kh = weight.size(3);
    int64_t kw = weight.size(4);
    int64_t dout = ConvOutDim(di, pads[0], pads[1], kd, dilation3[0], stride3[0]);
    int64_t hout = ConvOutDim(hi, pads[2], pads[3], kh, dilation3[1], stride3[1]);
    int64_t wout = ConvOutDim(wi, pads[4], pads[5], kw, dilation3[2], stride3[2]);
    TORCH_CHECK(dout > 0 && hout > 0 && wout > 0, "invalid conv output size [", dout, ", ", hout, ", ", wout, "]");

    // 直接传 NCDHW 连续张量，输出也分配为 NCDHW（无任何 host transdata）。
    // A sample is contiguous in NCDHW. Write directly into the final allocation
    // so splitting N requires neither a depth halo nor a concatenation.
    at::Tensor out = destination.defined() ? destination : at::empty({n, cout, dout, hout, wout}, x.options());
    if (splitBatch && n > 1) {
        for (int64_t i = 0; i < n; ++i) {
            ForwardImpl(x.narrow(0, i, 1), weight, bias, stride, padding, dilation, groups, enableHf32, false,
                        out.narrow(0, i, 1));
        }
        return out;
    }
    at::Tensor xc = x.contiguous();
    at::Tensor wc = weight.contiguous();

    std::vector<int64_t> xShape = {n, x.size(1), di, hi, wi};
    std::vector<int64_t> wShape = {cout, weight.size(1), kd, kh, kw};
    std::vector<int64_t> yShape = {n, cout, dout, hout, wout};

    AclResourceGuard aclRes;
    aclTensor* xTensor = CreateNcdhwTensor(xShape, ACL_FORMAT_NCDHW, xc.data_ptr());
    aclTensor* wTensor = CreateNcdhwTensor(wShape, ACL_FORMAT_NCDHW, wc.data_ptr());
    aclTensor* yTensor = CreateNcdhwTensor(yShape, ACL_FORMAT_NCDHW, out.data_ptr());
    aclRes.Add(xTensor);
    aclRes.Add(wTensor);
    aclRes.Add(yTensor);

    at::Tensor biasC;
    aclTensor* biasTensor = nullptr;
    if (bias.has_value() && bias->defined()) {
        biasC = bias->contiguous();
        std::vector<int64_t> bShape = {cout};
        auto bStrides = ContiguousStrides(bShape);
        biasTensor = aclCreateTensor(bShape.data(), bShape.size(), ACL_FLOAT, bStrides.data(), 0, ACL_FORMAT_ND,
                                     bShape.data(), bShape.size(), biasC.data_ptr());
        aclRes.Add(biasTensor);
    }

    std::vector<int64_t> strideV = {stride3[0], stride3[1], stride3[2]};
    std::vector<int64_t> padV(pads.begin(), pads.end());
    std::vector<int64_t> dilV = {dilation3[0], dilation3[1], dilation3[2]};
    aclIntArray* strideArr = aclCreateIntArray(strideV.data(), strideV.size());
    aclIntArray* padArr = aclCreateIntArray(padV.data(), padV.size());
    aclIntArray* dilArr = aclCreateIntArray(dilV.data(), dilV.size());
    aclRes.Add(strideArr);
    aclRes.Add(padArr);
    aclRes.Add(dilArr);

    // Submit queued PyTorch copies before issuing ACLNN directly on the same stream.
    // Draining the host queue does not wait for the device to finish.
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = GetWorkspaceSize(xTensor, wTensor, biasTensor, strideArr, padArr, dilArr, groups, enableHf32, yTensor,
                                &workspaceSize, &executor);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnConv3dGeluCustomGetWorkspaceSize failed, ret=", static_cast<int>(ret));

    if (std::getenv("CONV3D_GELU_DEBUG") != nullptr) {
        fprintf(stderr, "[conv3d_gelu] workspaceSize = %.2f MB (out=%.2f MB)\n", workspaceSize / (1024.0 * 1024.0),
                (out.numel() * 4.0) / (1024.0 * 1024.0));
    }

    at::Tensor workspace;
    void* workspacePtr = nullptr;
    if (workspaceSize > 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)}, x.options().dtype(at::kByte));
        workspacePtr = workspace.data_ptr();
    }
    ret = aclnnConv3dGeluCustom(workspacePtr, workspaceSize, executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnConv3dGeluCustom failed, ret=", static_cast<int>(ret));
    // 不在此处同步。workspace / contiguous 临时张量由 torch_npu 缓存分配器按当前流回收，
    // 与原生 conv3d 一样异步返回，避免每次调用都把流水线打断。

    return out;
}

at::Tensor conv3d_gelu_forward(const at::Tensor& x, const at::Tensor& weight, const c10::optional<at::Tensor>& bias,
                               c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation,
                               int64_t groups, bool enableHf32, bool splitBatch)
{
    return ForwardImpl(x, weight, bias, stride, padding, dilation, groups, enableHf32, splitBatch);
}

// A depth interval is dense within each channel. Let the ACLNN executor
// own the contiguous copy so its storage can be recycled after TransData.
static bool IsDepthView(const at::Tensor& t)
{
    return t.dim() == 5 && t.size(0) == 1 && t.size(2) > 0 && t.size(3) == 256 && t.size(4) == 256 &&
           t.stride(4) == 1 && t.stride(3) == 256 && t.stride(2) == 65536 && t.stride(1) == 64 * 65536 &&
           t.storage_offset() % 65536 == 0 && t.storage_offset() / 65536 + t.size(2) <= 64 &&
           t.storage().nbytes() >= t.size(1) * 64 * 65536 * sizeof(float);
}

static aclTensor* DepthDescriptor(const at::Tensor& t, const std::vector<int64_t>& shape)
{
    if (t.is_contiguous()) {
        return CreateNcdhwTensor(shape, ACL_FORMAT_NCDHW, t.data_ptr());
    }
    std::vector<int64_t> storage = {1, t.size(1), 64, 256, 256};
    // Describe the entire backing volume. The offset is in FP32 elements.
    TORCH_CHECK(IsDepthView(t), "Unsupported Conv3DGelu depth view");
    auto strides = ContiguousStrides(storage);
    return aclCreateTensor(shape.data(), 5, ACL_FLOAT, strides.data(), t.storage_offset(), ACL_FORMAT_NCDHW,
                           storage.data(), 5, t.data_ptr<float>() - t.storage_offset());
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> BackwardImpl(
    const at::Tensor& gradOutput, const at::Tensor& x, const at::Tensor& weight, const c10::optional<at::Tensor>& bias,
    c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, bool needInput,
    bool needWeight, bool needBias, bool enableHf32, const at::Tensor& destination, int64_t left = 0, int64_t right = 0,
    bool trimDx = false, const c10::optional<at::Tensor>& cache = {}, int64_t skipLeft = 0, int64_t skipRight = 0)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on NPU");
    TORCH_CHECK(
        gradOutput.scalar_type() == at::kFloat && x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
        "Conv3DGeluGrad only supports float32");
    TORCH_CHECK(needInput || needWeight || needBias, "conv3d_gelu backward needs at least one gradient");

    auto stride3 = Normalize3(stride, 1);
    auto dilation3 = Normalize3(dilation, 1);
    auto pads = NormalizePads(padding);
    CheckPositive3(stride3, "stride");
    CheckPositive3(dilation3, "dilation");
    const bool direct = trimDx && destination.defined() && cache.has_value();
    at::Tensor gradOutC = direct && IsDepthView(gradOutput) ? gradOutput : gradOutput.contiguous();
    at::Tensor xc = x.contiguous();
    at::Tensor wc = weight.contiguous();

    std::vector<int64_t> xShape(xc.sizes().begin(), xc.sizes().end());
    std::vector<int64_t> wShape(wc.sizes().begin(), wc.sizes().end());
    std::vector<int64_t> dyShape(gradOutC.sizes().begin(), gradOutC.sizes().end());
    auto dxShape = xShape;
    if (trimDx) {
        TORCH_CHECK(aclnnConv3dGeluGradInteriorGetWorkspaceSize && needInput && dxShape.size() == 5 &&
                        dxShape[2] > 2 + left + right,
                    "Invalid compact dX request");
        dxShape[2] -= 2 + left + right;
    }
    if (trimDx && destination.defined()) {
        TORCH_CHECK(cache && IsDepthView(destination) && destination.sizes() == c10::IntArrayRef(dxShape) &&
                        destination.scalar_type() == at::kFloat && destination.device() == x.device(),
                    "Invalid dX destination");
    }
    at::Tensor gradX = destination;
    if (needInput && !gradX.defined()) {
        gradX = trimDx ? at::empty(dxShape, xc.options()) : at::empty_like(xc);
    }
    at::Tensor gradW = needWeight ? at::empty_like(wc) : at::Tensor();
    at::Tensor gradB;

    AclResourceGuard aclRes;
    aclTensor* xTensor = CreateNcdhwTensor(xShape, ACL_FORMAT_NCDHW, xc.data_ptr());
    aclTensor* wTensor = CreateNcdhwTensor(wShape, ACL_FORMAT_NCDHW, wc.data_ptr());
    aclTensor* dyTensor = DepthDescriptor(gradOutC, dyShape);
    aclRes.Add(xTensor);
    aclRes.Add(wTensor);
    aclRes.Add(dyTensor);
    aclTensor* gradXTensor = needInput ? DepthDescriptor(gradX, dxShape) : nullptr;
    aclTensor* gradWTensor = needWeight ? CreateNcdhwTensor(wShape, ACL_FORMAT_NCDHW, gradW.data_ptr()) : nullptr;
    aclRes.Add(gradXTensor);
    aclRes.Add(gradWTensor);
    TORCH_CHECK(dyTensor && (!needInput || gradXTensor), "Invalid gradient descriptor");
    aclTensor* gradBTensor = nullptr;
    aclTensor* biasTensor = nullptr;
    at::Tensor biasC;
    if (bias.has_value() && bias->defined()) {
        biasC = bias->contiguous();
        std::vector<int64_t> biasSizes = {biasC.size(0)};
        auto bStrides = ContiguousStrides(biasSizes);
        biasTensor = aclCreateTensor(biasSizes.data(), biasSizes.size(), ACL_FLOAT, bStrides.data(), 0, ACL_FORMAT_ND,
                                     biasSizes.data(), biasSizes.size(), biasC.data_ptr());
        aclRes.Add(biasTensor);
        if (needBias) {
            gradB = at::empty_like(biasC);
            gradBTensor = aclCreateTensor(biasSizes.data(), biasSizes.size(), ACL_FLOAT, bStrides.data(), 0,
                                          ACL_FORMAT_ND, biasSizes.data(), biasSizes.size(), gradB.data_ptr());
            aclRes.Add(gradBTensor);
        }
    }

    std::vector<int64_t> strideV = {stride3[0], stride3[1], stride3[2]};
    std::vector<int64_t> padV(pads.begin(), pads.end());
    std::vector<int64_t> dilV = {dilation3[0], dilation3[1], dilation3[2]};
    aclIntArray* strideArr = aclCreateIntArray(strideV.data(), strideV.size());
    aclIntArray* padArr = aclCreateIntArray(padV.data(), padV.size());
    aclIntArray* dilArr = aclCreateIntArray(dilV.data(), dilV.size());
    aclRes.Add(strideArr);
    aclRes.Add(padArr);
    aclRes.Add(dilArr);

    // Submit queued PyTorch copies before issuing ACLNN directly on the same stream.
    // Draining the host queue does not wait for the device to finish.
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto plan = trimDx ? aclnnConv3dGeluGradInteriorGetWorkspaceSize : aclnnConv3dGeluGradWindowGetWorkspaceSize;
    aclTensor* saved = nullptr;
    if (cache.has_value()) {
        const auto& buf = *cache;
        TORCH_CHECK(trimDx && aclnnConv3dGeluGradReuseGetWorkspaceSize && x.dim() == 5 && x.size(0) == 1 &&
                        x.size(1) == 16 && x.size(3) == 256 && x.size(4) == 256 && weight.size(0) == 32 &&
                        buf.is_contiguous() && buf.device() == x.device() && buf.scalar_type() == at::kFloat &&
                        buf.numel() == (x.size(2) - 2) * 32 * 256 * 256 && (skipLeft == 0 || skipLeft == 2) &&
                        (skipRight == 0 || skipRight == 2) && gradOutput.dim() == 5 && gradOutput.size(0) == 1 &&
                        gradOutput.size(1) == 32 && gradOutput.size(3) == 256 && gradOutput.size(4) == 256 &&
                        gradOutput.size(2) + skipLeft + skipRight == x.size(2) - 2,
                    "Invalid dZ buffer");
        std::vector<int64_t> logical{1, 32, x.size(2) - 2, 256, 256};
        std::vector<int64_t> storage{1, x.size(2) - 2, 4, 256, 256, 8};
        auto st = ContiguousStrides(logical);
        saved = aclCreateTensor(logical.data(), 5, ACL_FLOAT, st.data(), 0, ACL_FORMAT_NDC1HWC0, storage.data(), 6,
                                buf.data_ptr());
        TORCH_CHECK(saved, "Failed to create dZ descriptor");
        aclRes.Add(saved);
    }
    WindowPlan* repeat = nullptr;
    if (cache && needInput && needWeight && needBias && biasC.defined() && !enableHf32 && groups == 1 &&
        strideV == std::vector<int64_t>{1, 1, 1} && dilV == strideV && padV == std::vector<int64_t>{0, 0, 1, 1, 1, 1} &&
        wShape == std::vector<int64_t>{32, 16, 3, 3, 3} && biasC.sizes() == c10::IntArrayRef({32})) {
        repeat = &GetWindowPlan<6>(x.get_device(), stream,
                                   {x.size(2), left, right, skipLeft, skipRight, direct,
                                    gradOutC.is_contiguous() ? -1 : gradOutC.storage_offset(),
                                    gradX.is_contiguous() ? -1 : gradX.storage_offset()});
    }
    if (repeat && repeat->executor) {
        // DepthDescriptor describes a strided view relative to the allocation
        // base. Do not apply its storage offset twice on subsequent launches.
        auto address = [](const at::Tensor& t) {
            return t.data_ptr<float>() - (t.is_contiguous() ? 0 : t.storage_offset());
        };
        repeat->Bind({address(gradOutC), xc.data_ptr(), wc.data_ptr(), biasC.data_ptr()},
                     {address(gradX), gradW.data_ptr(), gradB.data_ptr(), cache->data_ptr()});
        workspaceSize = repeat->bytes;
        executor = repeat->executor;
    } else {
        auto ret = saved ? aclnnConv3dGeluGradReuseGetWorkspaceSize(
                               saved, skipLeft, skipRight, left, right, dyTensor, xTensor, wTensor, biasTensor,
                               strideArr, padArr, dilArr, groups, enableHf32, gradXTensor, gradWTensor, gradBTensor,
                               &workspaceSize, &executor) :
                           plan(left, right, dyTensor, xTensor, wTensor, biasTensor, strideArr, padArr, dilArr, groups,
                                enableHf32, gradXTensor, gradWTensor, gradBTensor, &workspaceSize, &executor);
        TORCH_CHECK(ret == ACL_SUCCESS,
                    "aclnnConv3dGeluGradWindowGetWorkspaceSize failed, ret=", static_cast<int>(ret));

        if (repeat) {
            repeat->Save(aclRes, executor, workspaceSize, {dyTensor, xTensor, wTensor, biasTensor},
                         {gradXTensor, gradWTensor, gradBTensor, saved});
        }
    }
    at::Tensor workspace;
    void* workspacePtr = nullptr;
    if (workspaceSize > 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)}, x.options().dtype(at::kByte));
        workspacePtr = workspace.data_ptr();
    }
    auto ret = aclnnConv3dGeluGrad(workspacePtr, workspaceSize, executor, stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnConv3dGeluGrad failed, ret=", static_cast<int>(ret));

    return {gradX, gradW, gradB};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> conv3d_gelu_backward(
    const at::Tensor& gradOutput, const at::Tensor& x, const at::Tensor& weight, const c10::optional<at::Tensor>& bias,
    c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, bool needInput,
    bool needWeight, bool needBias, bool enableHf32, bool splitBatch, int64_t left, int64_t right, bool trimDx,
    const c10::optional<at::Tensor>& cache, int64_t skipLeft, int64_t skipRight, const c10::optional<at::Tensor>& dest)
{
    TORCH_CHECK(!dest.has_value() || (trimDx && cache.has_value()), "Expected compact dX");
    TORCH_CHECK((left == 0 && right == 0) || (x.size(0) == 1 && (left == 0 || left == 1) && (right == 0 || right == 1)),
                "Depth halos require N=1 and left/right in {0,1}");
    if (!splitBatch || x.size(0) <= 1) {
        return BackwardImpl(gradOutput, x, weight, bias, stride, padding, dilation, groups, needInput, needWeight,
                            needBias, enableHf32, dest.value_or(at::Tensor()), left, right, trimDx, cache, skipLeft,
                            skipRight);
    }
    TORCH_CHECK(!trimDx, "Interior dX requires a single sample");
    auto dx = needInput ? at::empty(x.sizes(), x.options()) : at::Tensor();
    at::Tensor dw, db;
    for (int64_t i = 0; i < x.size(0); ++i) {
        auto [gx, gw, gb] = BackwardImpl(gradOutput.narrow(0, i, 1), x.narrow(0, i, 1), weight, bias, stride, padding,
                                         dilation, groups, needInput, needWeight, needBias, enableHf32,
                                         needInput ? dx.narrow(0, i, 1) : at::Tensor());
        if (gw.defined()) {
            dw = dw.defined() ? dw.add_(gw) : gw;
        }
        if (gb.defined()) {
            db = db.defined() ? db.add_(gb) : gb;
        }
    }
    return {dx, dw, db};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("conv_window64", &ConvWindow64);
    m.def("conv3d_gelu_forward", &conv3d_gelu_forward, "Conv3D+GELU fused forward (cube conv + vector gelu)",
          pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("bias"), pybind11::arg("stride"),
          pybind11::arg("padding"), pybind11::arg("dilation"), pybind11::arg("groups"),
          pybind11::arg("enable_hf32") = false, pybind11::arg("split_batch") = false);
    m.attr("supports_window_destination") = (aclnnConv3dGeluGradReuseGetWorkspaceSize != nullptr);
    m.attr("supports_dz_reuse") = (aclnnConv3dGeluGradReuseGetWorkspaceSize != nullptr);
    m.attr("supports_interior_dx") = (aclnnConv3dGeluGradInteriorGetWorkspaceSize != nullptr);
    m.def("conv3d_gelu_backward", &conv3d_gelu_backward,
          "Conv3D+GELU backward operator. z and dz stay inside the operator workspace.", pybind11::arg("grad_output"),
          pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("bias"), pybind11::arg("stride"),
          pybind11::arg("padding"), pybind11::arg("dilation"), pybind11::arg("groups"), pybind11::arg("need_input"),
          pybind11::arg("need_weight"), pybind11::arg("need_bias"), pybind11::arg("enable_hf32") = false,
          pybind11::arg("split_batch") = false, pybind11::arg("left") = 0, pybind11::arg("right") = 0,
          pybind11::arg("trim_dx") = false, pybind11::arg("cache") = pybind11::none(), pybind11::arg("skip_left") = 0,
          pybind11::arg("skip_right") = 0, pybind11::arg("dest") = pybind11::none());
}
