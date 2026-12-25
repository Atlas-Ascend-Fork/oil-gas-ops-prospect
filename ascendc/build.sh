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

# AscendC 构建入口（对齐 ops-nn / ops-transformer 用法）
#
#   bash build.sh --pkg                 # 编译并打包 OPP .run → <repo>/output/<target>/cann<version>/
#   bash build.sh -u --ophost           # 编译并运行 ophost 侧 UT
#
# 兼容旧用法：
#   bash build.sh -v 910b --ops complex_mul complex_mul_grad
#   bash build.sh clean | list-ops
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_PY="${SCRIPT_DIR}/build.py"
MODE=""
UT_TARGET=""
HAS_SOC=0
FORWARD_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash build.sh                              Build OPP .run and Python whl, no install (default)
  bash build.sh --pkg [options]              Build and package OPP .run only
  bash build.sh -u --ophost [options]        Build and run ophost unit tests
  bash build.sh clean                        Clean ascendc/_work/ and <repo>/output/
  bash build.sh list-ops                     List operators in manifest

Options (forwarded to build.py when packaging):
  -v, --soc-version <SOC>   910b or 910c, default: detect NPU, else 910b
  --ops <ops...>            operator names (default: all)
  -j, --jobs <N>            compile parallelism
  --vendor-name <name>      OPP vendor dir name
  --package-name <name>     .run filename prefix

Examples:
  bash build.sh --pkg
  bash build.sh --pkg -v 910b --ops complex_mul complex_mul_grad -j 16
  bash build.sh -u --ophost
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --pkg)
      MODE="pkg"
      shift
      ;;
    -u)
      MODE="ut"
      shift
      ;;
    --ophost|--opapi|--opkernel)
      UT_TARGET="${1#--}"
      shift
      ;;
    -v|--soc-version)
      HAS_SOC=1
      FORWARD_ARGS+=("-v" "$2")
      shift 2
      ;;
    clean|list-ops)
      exec python3 "${BUILD_PY}" "$1"
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

run_pkg() {
  local args=()
  if [[ "${HAS_SOC}" -eq 0 ]]; then
    local soc
    soc="$(python3 "${SCRIPT_DIR}/scripts/soc_ops.py" detect)"
    args+=("-v" "${soc}")
  fi
  if [[ ${#FORWARD_ARGS[@]} -gt 0 ]]; then
    args+=("${FORWARD_ARGS[@]}")
  fi
  [[ -n "${MODE}" ]] || args+=("--wheel")
  echo "[build.sh] packaging via: python3 build.py ${args[*]}"
  python3 "${BUILD_PY}" "${args[@]}"

  # GitCode PR 使用目标分支的工作流。旧版无参数调用只收集 *_opp_*.run。
  # 新工作流显式传入 -v，普通构建和发布构建不生成兼容副本。
  if [[ "$HAS_SOC" == 0 && -z "$MODE" && "${task_name:-}" =~ ^Compile_Ascend_(ARM|X86)$ ]]; then
    local installer
    installer="$(OIL_GAS_OPS_RUN_PKG= python3 "$SCRIPT_DIR/scripts/soc_ops.py" run-package "$soc")"
    bash "$SCRIPT_DIR/../scripts/verify_opp_package.sh" "$installer"
    cp "$installer" "$(dirname "$installer")/oil_gas_ops_prospect_opp_linux-$(uname -m).run"
  fi
}

run_ut() {
  if [[ -z "${UT_TARGET}" ]]; then
    echo "错误: -u 需指定测试目标，例如 --ophost" >&2
    usage >&2
    exit 2
  fi
  if [[ "${UT_TARGET}" != "ophost" ]]; then
    echo "错误: 当前仅支持 -u --ophost（收到 --${UT_TARGET}）" >&2
    exit 2
  fi

  echo "[build.sh] running ophost UT (bash build.sh -u --ophost)..."
  local args=("ut-ophost")
  if [[ ${#FORWARD_ARGS[@]} -gt 0 ]]; then
    args+=("${FORWARD_ARGS[@]}")
  fi
  exec python3 "${BUILD_PY}" "${args[@]}"
}

case "${MODE}" in
  pkg)
    run_pkg
    ;;
  ut)
    run_ut
    ;;
  "")
    # 无参数 = 编译 .run 与 whl，不安装
    run_pkg
    ;;
  *)
    echo "未知模式: ${MODE}" >&2
    usage >&2
    exit 2
    ;;
esac
