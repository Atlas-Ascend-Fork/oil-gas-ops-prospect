// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <fstream>
#include "full_weighting_restrict3d_runner.h"

int main()
{
    using namespace full_weighting_restrict3d_test;
    try {
        Device device;
        std::ifstream cases("../input/shape.txt");
        Shape shape(4);
        for (auto& dim : shape) {
            if (!(cases >> dim) || dim <= 0) {
                throw std::runtime_error("invalid shape");
            }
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
        const auto result = Run(device.stream, shape, data);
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
