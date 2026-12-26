#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
set -eo pipefail
CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACLNN_EXE=execute_muscl_minmod_reconstruct_op
root="$(cd "$CURRENT_DIR/../../.." && pwd)"
active="$root/output/active-muscl_minmod_reconstruct"
if [[ -f "$active" && ! -f "${ASCEND_HOME_PATH:-}/opp/vendors/customize/op_api/include/aclnn_muscl_minmod_reconstruct.h" ]]; then
    read -r name < "$active"
    if [[ "$name" != muscl_minmod_reconstruct-* || "$name" == */* ]]; then exit 2; fi
    export ASCEND_CUSTOM_OPP_PATH="$root/output/$name/opp/vendors/customize"
    export ASCEND_INSTALL_PATH="$root/output/$name/sdk"
fi
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
ACLNN_VERIFY_ARGS=""
source "$CURRENT_DIR/../../_common/aclnn/run_aclnn.sh"
