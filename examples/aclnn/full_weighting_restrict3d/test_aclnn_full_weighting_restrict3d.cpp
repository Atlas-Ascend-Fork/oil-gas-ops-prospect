// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include "full_weighting_restrict3d_runner.h"

int main()
{
    using namespace full_weighting_restrict3d_test;
    try {
        Device device;
        const Shape shape = {1, 2, 2, 2};
        const std::vector<Input> input = {1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<Output> expected = {4.5F};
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
        std::cout << "aclnnFullWeightingRestrict3d device UT passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
