// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include "ricker_wavelet_runner.h"

int main()
{
    using namespace ricker_wavelet_test;
    try {
        Device device;
        const Shape shape = {3};
        const std::vector<Input> input = {-1, 0, 1};
        const std::vector<Output> expected = {0, -2, 0};
        const auto actual = Run(device.stream, shape, input, 10, 0, -2);
        if (actual.size() != expected.size()) {
            return 1;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!(std::abs(actual[i] - expected[i]) <= 1e-5F)) {
                std::cerr << "Mismatch at " << i << std::endl;
                return 1;
            }
        }
        std::cout << "aclnnRickerWavelet device UT passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
