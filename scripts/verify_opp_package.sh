#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -----------------------------------------------------------------------------------------------------------

# msopgen 默认安装会生成卸载脚本依赖的 vendors/config.ini。
set -eu
if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
    echo "Expected one OPP installer, got: $*" >&2
    exit 1
fi
root=$(mktemp -d "$PWD/verify-opp.XXXXXXXX")
vendor="$root/vendors/customize"
unset ASCEND_CUSTOM_OPP_PATH
export ASCEND_OPP_PATH="$root"
bash "$1" --quiet >compile_log.txt 2>&1 || { cat compile_log.txt; exit 1; }
cat compile_log.txt
if grep -q ERROR compile_log.txt; then exit 1; fi
test -s "$vendor/op_api/lib/libcust_opapi.so"
bash "$vendor/scripts/uninstall.sh" >compile_uninstall_log.txt 2>&1 || { cat compile_uninstall_log.txt; exit 1; }
cat compile_uninstall_log.txt
if grep -q ERROR compile_uninstall_log.txt; then exit 1; fi
if [ -d "$root/vendors" ]; then rmdir "$root/vendors"; fi
rmdir "$root"
