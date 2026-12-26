// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include "trace_zero_crossing_rate_runner.h"

int main()
{
    using namespace trace_zero_crossing_rate_test;
    try {
        Device device;
        const Shape shape = {2, 3};
        const std::vector<Input> input = {-1, 0, -1, 0, 1, 1};
        const std::vector<Output> expected = {1, 0};
        const auto actual = Run(device.stream, shape, input);
        if (actual.size() != expected.size()) {
            return 1;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!(std::abs(actual[i] - expected[i]) <= 1e-5F)) {
                std::cerr << "Mismatch at " << i << std::endl;
                return 1;
            }
        }
        std::cout << "aclnnTraceZeroCrossingRate device UT passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
