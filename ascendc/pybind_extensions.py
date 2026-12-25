#!/usr/bin/env python3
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

"""AscendC 算子 pybind 扩展的统一定义。

约定：`ascendc/pybind/csrc/<op_family>/` 下的 `*.cpp` 编译成扩展模块 `<op_family>_npu`，
新增算子只要建目录、放源码，两个构建入口都会自动带上，无需改本文件。
`csrc/_common/` 只放共享头，不单独编成扩展。

被两处复用：
  - 仓库根 `setup.py`：把扩展打进 `oil_gas_ops_prospect` whl；
  - `ascendc/pybind_setup.py`：就地编译，供 NPU 测试直接 import。

aclnn 头与 ``libcust_opapi.so`` 的取用顺序（见 ``_vendor_opapi``）：

1. msopgen 构建工作区产物（``ascendc/_work/CustomOp_*/build_out/``）——
   构建流程内无需安装 OPP 即可编扩展，且与刚构建的 `.run` 严格同源；
2. 已安装的 CANN vendor 目录（``opp/vendors/customize/op_api/``，两种
   历史布局）—— 适合 `pybind_setup.py` 就地编译等仅有安装件的环境。
"""
# pyright: reportMissingImports=false

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import CppExtension

from scripts.config import custom_op_dir, resolve_default_soc, select_ops_for_soc
from scripts.manifest import list_operator_names

ASCENDC_DIR = Path(__file__).resolve().parent
PYBIND_DIR = ASCENDC_DIR / "pybind"
CSRC_DIR = PYBIND_DIR / "csrc"

# 置 1 可在无 CANN / 无 torch_npu 的环境下跳过扩展编译（仅构建纯 Python 部分）。
SKIP_ENV = "OIL_GAS_OPS_SKIP_EXT"
OP_FILTER_ENV = "OIL_GAS_OPS_ASCENDC_OPS"

_PYBIND_FAMILY_OPERATORS = {
    "complex64_mul": {"complex64_mul", "complex64_mul_grad"},
    "conv3d_gelu": {"conv3d_gelu", "conv3d_gelu_grad"},
    "complex_mul": {"complex_mul", "complex_mul_grad"},
    "fused_bias_softmax": {"fused_bias_softmax", "fused_softmax_grad"},
    "roi_align_rotated": {"roi_align_rotated", "roi_align_rotated_grad"},
    "swap_align2nat": {"swap_align2nat", "swap_align2nat_grad"},
}

ASCEND_DIR = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.0.0")


def _torch_npu_include_root() -> Path:
    try:
        import torch_npu

        return Path(torch_npu.__file__).parent
    except ImportError:
        return Path(torch.__file__).parent / ".." / "torch_npu"


def _vendor_opapi(soc: str) -> tuple[Path, Path]:
    """返回 (aclnn 头目录, libcust_opapi 库目录)。

    优先 msopgen 构建工作区（``_work`` 会随 ``build.sh clean`` 清理，
    每次打包重新生成，与刚构建的 `.run` 同源）；回退已安装 vendor 目录
    （不同 CANN 版本布局略有差异）；均不存在时返回安装布局的默认路径，
    让编译以缺头文件的明确报错终止。
    """
    build_out = custom_op_dir(soc) / "build_out"
    headers, libdir = build_out / "autogen", build_out / "op_host"
    if (libdir / "libcust_opapi.so").is_file() and any(headers.glob("aclnn_*.h")):
        return headers, libdir
    if os.environ.get("OIL_GAS_OPS_REQUIRE_BUILD_OPAPI") == "1":
        raise FileNotFoundError(f"缺少目标 {soc} 的 op_api 构建产物: {build_out}")
    candidates = [
        Path(ASCEND_DIR) / "opp" / "vendors" / "customize" / "op_api",
        Path(ASCEND_DIR) / "vendors" / "customize" / "op_api",
    ]
    for p in candidates:
        if (p / "lib" / "libcust_opapi.so").is_file():
            return p / "include", p / "lib"
    return candidates[0] / "include", candidates[0] / "lib"


def discover() -> list[Path]:
    """返回 ``pybind/csrc/<op_family>/`` 下带 C++ 源码的算子目录，按目录名排序。"""
    if not CSRC_DIR.is_dir():
        return []
    return sorted(
        d
        for d in CSRC_DIR.iterdir()
        if d.is_dir() and not d.name.startswith("_") and any(d.glob("*.cpp"))
    )


def _selected_ops_from_env() -> set[str] | None:
    raw = os.environ.get(OP_FILTER_ENV)
    if raw is None:
        return None

    selected = set(raw.replace(",", " ").split())
    return None if not selected or selected == {"all"} else selected


def _filter_extension_dirs(
    extension_dirs: list[Path], selected_ops: set[str] | None
) -> list[Path]:
    if selected_ops is None:
        return extension_dirs

    unknown = selected_ops - set(list_operator_names())
    if unknown:
        raise ValueError(f"operators not present in manifest: {', '.join(sorted(unknown))}")

    known_family_ops = set().union(*_PYBIND_FAMILY_OPERATORS.values()) if _PYBIND_FAMILY_OPERATORS else set()
    # 选中 family 中任一算子就要构建该扩展；否则 `--ops=<forward>` 会漏掉
    # 与 grad 共用一个 csrc 目录的扩展。
    selected_families = {
        family
        for family, required_ops in _PYBIND_FAMILY_OPERATORS.items()
        if required_ops & selected_ops
    }
    selected_families.update(op for op in selected_ops if op not in known_family_ops)
    return [op_dir for op_dir in extension_dirs if op_dir.name in selected_families]


def build_extensions(relative_to: Path | None = None) -> list[CppExtension]:
    """构造全部 AscendC pybind 扩展。

    ``relative_to`` 是调用方 setup.py 所在目录；源码路径按它取相对路径，
    否则 setuptools 在打包时会把绝对路径写进产物。
    """
    if os.environ.get(SKIP_ENV, "0") == "1":
        return []

    base = Path(relative_to).resolve() if relative_to is not None else PYBIND_DIR
    torch_npu_root = _torch_npu_include_root()
    soc = resolve_default_soc()
    requested = _selected_ops_from_env()
    selected = select_ops_for_soc(soc, sorted(requested or ()), default_all=requested is None)
    opapi_include, opapi_lib = _vendor_opapi(soc)

    include_dirs = [
        str(CSRC_DIR / "_common"),
        str(torch_npu_root / "include"),
        str(torch_npu_root / "include" / "third_party" / "acl" / "inc"),
        str(torch_npu_root / "include" / "third_party" / "op-plugin"),
        f"{ASCEND_DIR}/include",
        str(opapi_include),
    ]
    library_dirs = [
        f"{ASCEND_DIR}/lib64",
        str(opapi_lib),
        str(torch_npu_root / "lib"),
    ]
    libraries = ["cust_opapi", "ascendcl", "nnopbase", "opapi", "torch_npu"]

    extensions = []
    extension_dirs = _filter_extension_dirs(discover(), set(selected) if selected else None)
    for op_dir in extension_dirs:
        sources = sorted(op_dir.glob("*.cpp"))
        extensions.append(
            CppExtension(
                name=f"{op_dir.name}_npu",
                sources=[str(src.relative_to(base)) for src in sources],
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                libraries=libraries,
                extra_compile_args=["-O2", "-std=c++17"],
            )
        )
    return extensions
