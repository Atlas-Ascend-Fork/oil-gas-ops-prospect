// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <fstream>
#include "ricker_wavelet_runner.h"

int main()
{
    using namespace ricker_wavelet_test;
    try {
        Device device;
        std::ifstream cases("../input/shape.txt");
        Shape shape(1);
        for (auto& dim : shape) {
            if (!(cases >> dim) || dim <= 0) {
                throw std::runtime_error("invalid shape");
            }
        }
        double f;
        double tc;
        double amplitude;
        if (!(cases >> f >> tc >> amplitude)) {
            throw std::runtime_error("invalid attributes");
        }
        std::ifstream file("../input/input.bin", std::ios::binary | std::ios::ate);
        if (!file || file.tellg() <= 0) {
            throw std::runtime_error("missing input");
        }
        const size_t bytes = static_cast<size_t>(file.tellg());
        file.seekg(0);
        std::vector<Input> data(bytes / sizeof(Input));
        if (bytes % sizeof(Input) || !file.read(reinterpret_cast<char*>(data.data()), bytes)) {
            throw std::runtime_error("invalid input");
        }
        const auto result = Run(device.stream, shape, data, f, tc, amplitude);
        std::ofstream output("result.bin", std::ios::binary);
        output.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(Output));
        output.close();
        if (!output) {
            throw std::runtime_error("cannot write output");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
