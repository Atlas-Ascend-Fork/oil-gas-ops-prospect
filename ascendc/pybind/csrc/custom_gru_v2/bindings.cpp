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

#include <memory>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "aclnn_custom_gruv2.h"

namespace custom_gru {

using AclTensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

static AclTensorPtr make_acl_tensor(const at::Tensor& contiguous_tensor)
{
    TORCH_CHECK(contiguous_tensor.is_contiguous(), "make_acl_tensor expects a contiguous tensor");
    auto ndim = (uint64_t)contiguous_tensor.dim();
    std::vector<int64_t> shape(contiguous_tensor.sizes().begin(), contiguous_tensor.sizes().end());
    std::vector<int64_t> strides(contiguous_tensor.strides().begin(), contiguous_tensor.strides().end());
    aclTensor* raw = aclCreateTensor(shape.data(), ndim, ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, nullptr, 0,
                                     contiguous_tensor.data_ptr());
    TORCH_CHECK(raw != nullptr, "aclCreateTensor failed");
    return AclTensorPtr(raw, &aclDestroyTensor);
}

std::tuple<at::Tensor, at::Tensor> custom_gru_v2(const at::Tensor& x, const at::Tensor& weight_ih,
                                                 const at::Tensor& weight_hh, const at::Tensor& bias_ih,
                                                 const at::Tensor& bias_hh, int64_t hidden, bool bidir)
{
    auto x_c = x.contiguous();
    auto wi_c = weight_ih.contiguous();
    auto wh_c = weight_hh.contiguous();
    int64_t B = x_c.size(0), T = x_c.size(1);
    int64_t num_dirs = bidir ? 2 : 1;
    auto opts = x_c.options();
    auto y = at::empty({num_dirs, B, T, hidden}, opts);
    auto output_h = at::empty({num_dirs, B, hidden}, opts);

    auto x_acl = make_acl_tensor(x_c);
    auto wi_acl = make_acl_tensor(wi_c);
    auto wh_acl = make_acl_tensor(wh_c);
    bool has_bias = bias_ih.defined() && bias_ih.numel() > 0 && bias_hh.defined() && bias_hh.numel() > 0;
    at::Tensor bi_c;
    at::Tensor bh_c;
    AclTensorPtr bi_acl(nullptr, &aclDestroyTensor);
    AclTensorPtr bh_acl(nullptr, &aclDestroyTensor);
    if (has_bias) {
        bi_c = bias_ih.contiguous();
        bh_c = bias_hh.contiguous();
        bi_acl = make_acl_tensor(bi_c);
        bh_acl = make_acl_tensor(bh_c);
    }
    auto y_acl = make_acl_tensor(y);
    auto oh_acl = make_acl_tensor(output_h);

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnCustomGRUV2GetWorkspaceSize(x_acl.get(), wi_acl.get(), wh_acl.get(), bi_acl.get(), bh_acl.get(),
                                                bidir, y_acl.get(), oh_acl.get(), &ws_size, &executor);
    TORCH_CHECK(ret == 0, "aclnnCustomGRUV2GetWorkspaceSize failed: ", ret);

    auto ws_tensor = (ws_size > 0) ? at::empty({(int64_t)((ws_size + 7) / 8 * 8)}, opts.dtype(at::kByte)) :
                                     at::empty({0}, opts.dtype(at::kByte));
    void* workspace = ws_size > 0 ? ws_tensor.data_ptr() : nullptr;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    ret = aclnnCustomGRUV2(workspace, ws_size, executor, stream);
    auto sync_ret = aclrtSynchronizeStream(stream);
    TORCH_CHECK(ret == 0, "aclnnCustomGRUV2 failed: ", ret);
    TORCH_CHECK(sync_ret == ACL_SUCCESS, "aclrtSynchronizeStream failed: ", sync_ret);

    return {y, output_h};
}

} // namespace custom_gru

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("custom_gru_v2", &custom_gru::custom_gru_v2); }
