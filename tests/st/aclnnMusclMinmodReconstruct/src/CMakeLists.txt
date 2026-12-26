# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").

cmake_minimum_required(VERSION 3.16)
project(execute_muscl_minmod_reconstruct_op LANGUAGES CXX)
set(ACLNN_TARGET execute_muscl_minmod_reconstruct_op)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../_common/aclnn/cmake/aclnn_invocation.cmake")

target_include_directories(${ACLNN_TARGET} PRIVATE
    "${OG_REPO_ROOT}/examples/_common"
    "${OG_REPO_ROOT}/examples/aclnn/muscl_minmod_reconstruct")
