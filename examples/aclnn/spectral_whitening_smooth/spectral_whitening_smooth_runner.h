// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#pragma once

#include <complex>
#include <cstring>
#include <stdexcept>
#include <string>
#include "aclnn_example.h"
#include "aclnn_spectral_whitening_smooth.h"

namespace spectral_whitening_smooth_test {
using Input = std::complex<float>;
using Output = std::complex<float>;
using Shape = std::vector<int64_t>;

inline void Check(int status, const char* step)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(step) + " failed: " + std::to_string(status));
    }
}

struct Device {
    aclrtStream stream = nullptr;
    Device() { Check(Init(0, &stream), "Init"); }
    ~Device() { Finalize(0, stream, nullptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Buffers {
    void* mem[2] = {};
    aclTensor* t[2] = {};
    void* workspace = nullptr;

    ~Buffers()
    {
        DestroyTensors(t, 2);
        FreeDeviceBuffers(mem, 2);
        FreeDeviceBuffers(&workspace, 1);
    }
};

inline std::vector<Output> Run(aclrtStream stream, const Shape& dims, const std::vector<Input>& data, int64_t window,
                               double epsilon)
{
    if (dims.size() != 2 || GetShapeSize(dims) != static_cast<int64_t>(data.size())) {
        throw std::invalid_argument("invalid input shape");
    }
    const Shape outShape = dims;
    const size_t length = GetShapeSize(outShape);
    const size_t bytes = length * sizeof(Output);
    Buffers b;
    Check(CreateAclTensor(data, dims, &b.mem[0], ACL_COMPLEX64, &b.t[0]), "input");
    if (!b.t[0]) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    for (int i = 1; i <= 1; ++i) {
        Check(aclrtMalloc(&b.mem[i], bytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate output");
        Check(CreateAclTensorView(b.mem[i], outShape, ACL_COMPLEX64, &b.t[i]), "output");
    }

    uint64_t size = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnSpectralWhiteningSmoothGetWorkspaceSize(b.t[0], window, epsilon, b.t[1], &size, &executor),
          "GetWorkspaceSize");
    Check(MallocWorkspace(size, &b.workspace), "workspace");
    Check(aclnnSpectralWhiteningSmooth(b.workspace, size, executor, stream), "launch");
    Check(aclrtSynchronizeStream(stream), "synchronize");

    std::vector<Output> result(1 * length);
    for (int i = 0; i < 1; ++i) {
        Check(aclrtMemcpy(result.data() + i * length, bytes, b.mem[i + 1], bytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "copy output");
    }
    return result;
}
} // namespace spectral_whitening_smooth_test
