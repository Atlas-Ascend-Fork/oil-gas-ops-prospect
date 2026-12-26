// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include "phase_unwrap_1d_runner.h"

int main()
{
    using namespace phase_unwrap_1d_test;
    try {
        Device device;
        const Shape shape = {2, 2};
        const std::vector<Input> input = {3, -3, -3, 3};
        const std::vector<Output> expected = {3, 3.2831853F, -3, -3.2831853F};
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
        std::cout << "aclnnPhaseUnwrap1d device UT passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
