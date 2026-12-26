// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include "local_peak_mask1d_runner.h"

int main()
{
    using namespace local_peak_mask1d_test;
    try {
        Device device;
        const Shape shape = {1, 5};
        const std::vector<Input> input = {-3, -1, -2, -2, -3};
        const std::vector<Output> expected = {0, 1, 0, 0, 0};
        const auto actual = Run(device.stream, shape, input);
        if (actual.size() != expected.size()) {
            return 1;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (actual[i] != expected[i]) {
                std::cerr << "Mismatch at " << i << std::endl;
                return 1;
            }
        }
        std::cout << "aclnnLocalPeakMask1d device UT passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
