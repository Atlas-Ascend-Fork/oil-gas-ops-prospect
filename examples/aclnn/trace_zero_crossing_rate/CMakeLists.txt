# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").

cmake_minimum_required(VERSION 3.16)
project(test_aclnn_trace_zero_crossing_rate LANGUAGES CXX)
set(ACLNN_TARGET test_aclnn_trace_zero_crossing_rate)
set(ACLNN_EXAMPLE_SRC test_aclnn_trace_zero_crossing_rate.cpp)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../_common/aclnn_example.cmake")
