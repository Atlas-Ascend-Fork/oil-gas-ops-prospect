// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include "spectral_whitening_smooth_runner.h"

int main()
{
    using namespace spectral_whitening_smooth_test;
    try {
        Device device;
        const Shape shape = {1, 3};
        const std::vector<Input> input = {{3, 4}, {0, 0}, {0, -5}};
        const std::vector<Output> expected = {{1.2F, 1.6F}, {0, 0}, {0, -2}};
        const auto actual = Run(device.stream, shape, input, 3, 1e-06);
        if (actual.size() != expected.size()) {
            return 1;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!(std::abs(actual[i] - expected[i]) <= 1e-5F)) {
                std::cerr << "Mismatch at " << i << std::endl;
                return 1;
            }
        }
        std::cout << "aclnnSpectralWhiteningSmooth device UT passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
