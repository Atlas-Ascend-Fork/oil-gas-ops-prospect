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

"""custom_multi_op_gen 公共配置与路径。"""

import json
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT_DIR.parent
WORK_ROOT = ROOT_DIR / "_work"
MANIFEST_PATH = ROOT_DIR / "operators" / "manifest.tsv"
OPERATORS_DIR = ROOT_DIR / "operators"

# 所有编译产物统一落到仓库根目录 output/：
#   output/<target>/cann<version>/cann-<target>-oil-gas-ops_*.run   OPP 算子包
#   output/<target>/cann<version>/wheels/<abi>/cann_<target>_oil_gas_ops-*.whl                Python whl
# 可用 OIL_GAS_OPS_OUTPUT_DIR 覆盖（CI 里把产物导到别处时用）。
OUTPUT_DIR = Path(os.environ.get("OIL_GAS_OPS_OUTPUT_DIR") or (REPO_ROOT / "output")).resolve()

# 跨算子共用的 host/kernel 头（不是算子，不在 manifest 里）：
#   _common/op_host/*.h   → 平铺进 CustomOp/op_host/
#   _common/op_kernel/*.h → 拷进每个 CustomOp/op_kernel/<op>/
COMMON_DIR = OPERATORS_DIR / "_common"

DEFAULT_VENDOR_NAME = "customize"
DEFAULT_PACKAGE_NAME = "oil-gas-ops"

# msopgen 脚手架用占位算子 IR（合并真实算子前会被 dummy 源文件覆盖/删除）
DUMMY_OP_IR = [
    {
        "op": "DummyOp",
        "input_desc": [
            {
                "name": "x",
                "param_type": "required",
                "format": ["ND"],
                "type": ["float16"],
            }
        ],
        "output_desc": [
            {
                "name": "y",
                "param_type": "required",
                "format": ["ND"],
                "type": ["float16"],
            }
        ],
    }
]


def ensure_private_dir(path: Path) -> Path:
    """创建目录，并去掉自身及 `_work` 祖先的 group/other 写权限。

    NFS 上即使 `_work` 已是 0700，新建的 `cann*` 子目录仍可能继承成 0777。
    msopgen 会检查 `-out` 的父目录，权限过宽会直接失败。
    """
    relative = path.relative_to(WORK_ROOT)
    if ".." in relative.parts:
        raise ValueError(f"工作目录不能越出 {WORK_ROOT}: {path}")
    # 从根向下创建，逐层拒绝符号链接，避免修改其他目录的权限。
    current = WORK_ROOT
    for part in ("", *relative.parts):
        current = current / part
        if current.is_symlink():
            raise ValueError(f"工作目录不能是符号链接: {current}")
        current.mkdir(mode=0o700, exist_ok=True)
        current.chmod(0o700)
    return path


def ensure_private_work_root() -> Path:
    """创建 `_work` 并去掉 group/other 写权限。

    NFS 默认 umask 经常给出 0775；msopgen 会拒绝这类目录（security risks）。
    """
    return ensure_private_dir(WORK_ROOT)


def write_dummy_op_ir_json(path: Path | None = None) -> Path:
    """写入 msopgen -i 所需的 JSON，默认放在 _work/ 下（已 gitignore）。"""
    out = path or (WORK_ROOT / ".msopgen_dummy.json")
    ensure_private_dir(out.parent)
    out.write_text(json.dumps(DUMMY_OP_IR, indent=4) + "\n", encoding="utf-8")
    # msopgen 拒绝 group/other 可写的输入文件（NFS 默认 umask 会踩中）。
    os.chmod(out, 0o600)
    return out


# 用户只选择系列。msopgen 接收系列级目标，无需绑定构建机的具体 SKU。
# 值依次为 msopgen 名称和 manifest 第四列标签。
SOC_TARGETS = {"910b": ("Ascend910B", "a2"), "910c": ("Ascend910_93", "a3")}
SOC_COMPUTE_OVERRIDE = {"Ascend910B": "ascend910b"}
DEFAULT_SOC_VERSION = "910b"


def resolve_soc(soc: str) -> str:
    name = soc.strip().lower()
    if name not in SOC_TARGETS:
        raise SystemExit(f"Unsupported SOC {name!r}: {', '.join(SOC_TARGETS)}")
    return name


def soc_family(soc: str) -> str:
    return SOC_TARGETS[resolve_soc(soc)][1]


def cann_tag() -> str:
    from scripts.version import cann_version

    version = cann_version()
    if not version or not all(c.isascii() and (c.isalnum() or c in ".-_") for c in version):
        raise SystemExit("无法读取 CANN 版本，请检查 ASCEND_HOME_PATH 和 compiler/version.info")
    return f"cann{version}"


def artifact_dir(soc: str) -> Path:
    return OUTPUT_DIR / resolve_soc(soc) / cann_tag()


def custom_op_dir(soc: str) -> Path:
    return WORK_ROOT / cann_tag() / f"CustomOp_{resolve_soc(soc)}"


def operators_for_soc(soc: str) -> tuple[str, ...] | None:
    """从 manifest 读取目标清单。"""
    from scripts.manifest import load_manifest

    family = soc_family(soc)
    return tuple(entry.dir_name for entry in load_manifest() if family in entry.families)


def ops_arg_is_all(ops: list[str] | None) -> bool:
    if ops is None or len(ops) == 0:
        return True
    return len(ops) == 1 and ops[0] in ("all", "")


def select_ops_for_soc(soc: str, requested: list[str], *, default_all: bool) -> list[str]:
    """按 SOC 算子清单裁剪默认 all；显式点名不支持的算子则报错。"""
    allowed = operators_for_soc(soc)
    if allowed is None:
        return requested
    if not allowed:
        raise SystemExit(f"没有为 {soc} 登记算子")
    allowed_set = set(allowed)
    if default_all:
        return list(allowed)
    unsupported = [op for op in requested if op not in allowed_set]
    if unsupported:
        raise SystemExit(
            f"[ERROR] SOC '{soc}' 当前仅支持 AscendC 算子 [{', '.join(allowed)}]，"
            f"不支持: {', '.join(unsupported)}"
        )
    return requested


def _cann_python_paths() -> list[str]:
    roots: list[Path] = []
    if env := os.environ.get("ASCEND_HOME_PATH"):
        roots.append(Path(env))
    roots.extend(
        [
            Path("/usr/local/Ascend/cann-9.0.0"),
            Path("/usr/local/Ascend/ascend-toolkit/latest"),
            Path("/usr/local/Ascend/cann"),
        ]
    )
    paths: list[str] = []
    for root in roots:
        site = root / "python" / "site-packages"
        if site.is_dir():
            paths.append(str(site))
    return paths


_DETECTED_SOC: str | None = None
_DETECT_ATTEMPTED = False


def detect_runtime_soc() -> str | None:
    """从环境变量或本机 NPU 读取 SOC；失败返回 None。

    不调用 ``acl.finalize()``：测试进程里 torch_npu 可能已经初始化 ACL，
    finalize 会拆掉当前上下文，后续 kernel 写到错误地址。
    """
    global _DETECTED_SOC, _DETECT_ATTEMPTED
    for key in ("OIL_GAS_OPS_SOC_VERSION", "SOC_VERSION"):
        value = (os.environ.get(key) or "").strip()
        if value:
            return value
    if _DETECT_ATTEMPTED:
        return _DETECTED_SOC
    _DETECT_ATTEMPTED = True

    # torch_npu 已接管设备时不要再 acl.init()，否则后续 launch 可能写错地址。
    try:
        import torch
        import torch_npu  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            name = str(torch.npu.get_device_name(0) or "").strip()
            _DETECTED_SOC = name or None
            return _DETECTED_SOC
    except Exception:
        pass

    import sys

    for path in _cann_python_paths():
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        import acl  # type: ignore
    except Exception:
        return None
    try:
        acl.init()
        name = acl.get_soc_name()
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="ignore")
        name = str(name or "").strip()
        _DETECTED_SOC = name or None
        return _DETECTED_SOC
    except Exception:
        return None


def resolve_default_soc() -> str:
    detected = detect_runtime_soc()
    if not detected:
        return DEFAULT_SOC_VERSION
    name = detected.lower()
    for target, (unit, _) in SOC_TARGETS.items():
        if name.startswith(unit.lower()) or name.startswith(target) or name.startswith("ascend" + target):
            return target
    return resolve_soc(detected)


KERNEL_CMAKE_HEADER = """\
# Multi-operator overlay (custom_multi_op_gen) — 覆盖 msopgen 单算子 op_kernel/CMakeLists.txt

if("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
    npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g -O0)
endif()

"""

KERNEL_CMAKE_FOOTER = """\
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name} LIBRARY ascendc_kernels)
"""

DUMMY_HOST_FILES = ("dummy_op.cpp",)
DUMMY_KERNEL_FILES = ("dummy_op.cpp", "dummy_op_tiling.h")
