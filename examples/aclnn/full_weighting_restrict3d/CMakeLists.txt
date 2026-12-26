# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").

cmake_minimum_required(VERSION 3.16)
project(test_aclnn_full_weighting_restrict3d LANGUAGES CXX)
set(ACLNN_TARGET test_aclnn_full_weighting_restrict3d)
set(ACLNN_EXAMPLE_SRC test_aclnn_full_weighting_restrict3d.cpp)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../_common/aclnn_example.cmake")
