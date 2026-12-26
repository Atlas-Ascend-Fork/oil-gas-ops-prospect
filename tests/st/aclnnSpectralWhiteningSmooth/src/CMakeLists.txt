# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").

cmake_minimum_required(VERSION 3.16)
project(execute_spectral_whitening_smooth_op LANGUAGES CXX)
set(ACLNN_TARGET execute_spectral_whitening_smooth_op)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../_common/aclnn/cmake/aclnn_invocation.cmake")

target_include_directories(${ACLNN_TARGET} PRIVATE
    "${OG_REPO_ROOT}/examples/_common"
    "${OG_REPO_ROOT}/examples/aclnn/spectral_whitening_smooth")
