// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#pragma once

#include <memory>
#include <type_traits>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "acl_tensor_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace OgPybind {
inline void CheckNpuTensor(const at::Tensor& tensor, const char* name, at::ScalarType dtype)
{
    TORCH_CHECK(tensor.device().is_privateuseone(), name, " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous ND");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype");
}

using TensorDesc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

inline TensorDesc Describe(const at::Tensor& t)
{
    aclDataType dtype = ACL_FLOAT;
    if (t.scalar_type() == at::kBool) {
        dtype = ACL_BOOL;
    } else if (t.scalar_type() == at::kComplexFloat) {
        dtype = ACL_COMPLEX64;
    } else {
        TORCH_CHECK(t.scalar_type() == at::kFloat, "Expected float, complex64 or bool");
    }
    const auto sizes = t.sizes();
    TensorDesc desc(aclCreateTensor(sizes.data(), sizes.size(), dtype, t.strides().data(), 0, ACL_FORMAT_ND,
                                    sizes.data(), sizes.size(), t.data_ptr()),
                    aclDestroyTensor);
    TORCH_CHECK(desc != nullptr, "aclCreateTensor failed");
    return desc;
}

// Generated ACLNN entry points acquire the non-repeatable executor from
// their own pool. No descriptors or PyTorch storage survive across calls.
template <class Query, class Launch, class... Attrs>
void RunSingleInput(const char* name, const at::Tensor& x, const at::Tensor& y, const at::Tensor* z, Query query,
                    Launch launch, Attrs... attrs)
{
    // Use the same queue as PyTorch. Capture the caller's stream and all
    // tensor handles by value, including the optional second output.
    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const at::Tensor other = z == nullptr ? at::Tensor() : *z;
    at_npu::native::OpCommand::RunOpApiV2(name, [=]() -> int {
        auto input = Describe(x);
        auto first = Describe(y);
        TensorDesc second(nullptr, aclDestroyTensor);
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        aclnnStatus status;
        if constexpr (std::is_invocable_v<Query, aclTensor*, Attrs..., aclTensor*, aclTensor*, uint64_t*,
                                          aclOpExecutor**>) {
            TORCH_CHECK(other.defined(), "Missing second output");
            second = Describe(other);
            status = query(input.get(), attrs..., first.get(), second.get(), &bytes, &executor);
        } else {
            status = query(input.get(), attrs..., first.get(), &bytes, &executor);
        }
        TORCH_CHECK(status == ACL_SUCCESS && executor != nullptr, "ACLNN workspace query failed: ", status);
        // Allocate on the originating stream, not the task worker's default stream.
        using namespace c10_npu::NPUCachingAllocator;
        std::unique_ptr<void, decltype(&raw_delete)> workspace(bytes ? raw_alloc_with_stream(bytes, stream) : nullptr,
                                                               raw_delete);
        status = launch(workspace.get(), bytes, executor, stream);
        TORCH_CHECK(status == ACL_SUCCESS, "ACLNN launch failed: ", status);
        return ACL_SUCCESS;
    });
}
} // namespace OgPybind
