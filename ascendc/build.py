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

"""custom_multi_op_gen — 基于 install.sh + msopgen 的多算子、多机型构建入口。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

# ``scripts`` resolves because Python puts this script's directory (ascendc/) at
# the head of sys.path; build.py is always invoked as ``python3 <...>/build.py``
# (see ascendc/build.sh and the repo-root build.sh), never imported as a library.
from scripts.cann_env import resolve_cann_root, run_in_cann_shell
from scripts.config import (
    DEFAULT_PACKAGE_NAME,
    DEFAULT_VENDOR_NAME,
    OUTPUT_DIR,
    REPO_ROOT,
    SOC_TARGETS,
    artifact_dir,
    custom_op_dir,
    resolve_soc,
    WORK_ROOT,
    ensure_private_dir,
    ensure_private_work_root,
    operators_for_soc,
    ops_arg_is_all,
    select_ops_for_soc,
    write_dummy_op_ir_json,
)
from scripts.manifest import list_operator_names
from scripts.merge_operators import merge_operators
from scripts.patch_op_host import append_op_host_extra_cmake, patch_op_host_includes
from scripts.patch_package import patch_package_config, renamed_run_filename
from scripts.patch_presets import patch_presets
from scripts.version import repo_version


def _default_jobs() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, NotImplementedError):
        return os.cpu_count() or 4


_EPILOG = """
示例:
  bash build.sh --pkg
  bash build.sh --pkg -v 910b --ops complex_mul complex_mul_grad
  bash build.sh -u --ophost
  python3 build.py -v 910b --ops complex_mul
  python3 build.py clean
  python3 build.py list-ops
"""


def _add_target_args(parser: argparse.ArgumentParser) -> None:
    """构建目标：芯片型号与算子选择。"""
    parser.add_argument(
        "-v",
        "--soc-version",
        help="msopgen 芯片型号，逗号分隔（同 install.sh -v）",
    )
    parser.add_argument(
        "--ops",
        nargs="*",
        default=None,
        help="算子目录名；可多个或用逗号分隔；默认 all",
    )


def _add_toolchain_args(parser: argparse.ArgumentParser) -> None:
    """工具链：CANN 路径与并行度。"""
    parser.add_argument(
        "-i",
        "--install-path",
        help="CANN 安装路径",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=_default_jobs(),
        help="并行编译线程数",
    )


def _add_package_args(parser: argparse.ArgumentParser) -> None:
    """OPP 包命名（vendor 目录名与 .run 前缀）。"""
    parser.add_argument(
        "--vendor-name",
        default=DEFAULT_VENDOR_NAME,
        help=f"OPP vendor 目录名（默认 {DEFAULT_VENDOR_NAME}）",
    )
    parser.add_argument(
        "--package-name",
        default=DEFAULT_PACKAGE_NAME,
        help=f".run 发布包名称（默认 {DEFAULT_PACKAGE_NAME}）",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="多算子 OPP 构建（msopgen 脚手架 + 算子合并）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    parser.add_argument("--wheel", action="store_true", help="同时构建对应 SOC 的 wheel")
    _add_target_args(parser)
    _add_toolchain_args(parser)
    _add_package_args(parser)
    parser.add_argument(
        "command",
        nargs="?",
        default="build",
        choices=("build", "wheel", "clean", "list-ops", "ut-ophost"),
        help="子命令（默认 build）",
    )
    return parser.parse_args(argv)


def resolve_ops(ops_arg: list[str] | None) -> list[str]:
    if ops_arg_is_all(ops_arg):
        return list_operator_names()
    result: list[str] = []
    for item in ops_arg or []:
        result.extend(p.strip() for p in item.split(",") if p.strip())
    if not result:
        raise SystemExit("错误: 未选中任何算子")
    return result


def parse_soc_list(soc_version: str) -> list[str]:
    return [resolve_soc(s) for s in soc_version.split(",") if s.strip()]


def find_run_package(custom_op: Path) -> Path:
    candidates = sorted(custom_op.glob("build_out/custom_opp_*.run"))
    if not candidates:
        candidates = sorted(custom_op.glob("build_out/*.run"))
    if not candidates:
        raise SystemExit(f"错误: 未找到 OPP 包 {custom_op}/build_out/custom_opp_*.run")
    return candidates[0]


def build_one_soc(
    soc: str,
    selected_ops: list[str],
    *,
    install_path: str | None,
    jobs: int,
    vendor_name: str,
    package_name: str,
) -> Path:
    custom_op = custom_op_dir(soc)
    ensure_private_dir(custom_op.parent)
    out_dir = artifact_dir(soc)
    out_dir.mkdir(parents=True, exist_ok=True)

    unit = SOC_TARGETS[soc][0]
    print(f"\n========== SOC: {soc} ==========")
    print(f"[1/3] msopgen gen (dummy 脚手架, ai_core-{unit})...")
    if custom_op.exists():
        shutil.rmtree(custom_op)

    dummy_json = write_dummy_op_ir_json(custom_op.parent / f".{soc}.json")
    run_in_cann_shell(
        f'msopgen gen -i "{dummy_json}" -c "ai_core-{unit}" -lan cpp -out "{custom_op}"',
        install_path=install_path,
    )

    patch_presets(custom_op, unit)
    patch_package_config(custom_op, vendor_name, package_name)

    print(f"[2/3] 合并算子: {' '.join(selected_ops)}...")
    merge_operators(custom_op, selected_ops)
    patch_op_host_includes(custom_op)
    append_op_host_extra_cmake(custom_op, selected_ops)

    print("[3/3] 编译 (CustomOp/build.sh)...")
    run_in_cann_shell(
        f'export MAKEFLAGS="-j{jobs}" && bash build.sh',
        cwd=custom_op,
        install_path=install_path,
    )

    run_pkg = find_run_package(custom_op)
    dest = out_dir / renamed_run_filename(run_pkg.name, package_name, soc, repo_version())
    shutil.copy2(run_pkg, dest)
    (custom_op / "selected_ops.json").write_text(json.dumps(selected_ops), encoding="utf-8")
    print(f"产物: {dest}")
    return dest


def build_wheel(soc: str, ops: list[str]) -> None:
    record = custom_op_dir(soc) / "selected_ops.json"
    if not record.is_file() or not set(ops).issubset(json.loads(record.read_text(encoding="utf-8"))):
        raise SystemExit(f"缺少匹配的 OPP 构建结果，请先执行 bash build.sh --pkg --soc={soc} 并包含所需算子")
    wheel_dir = artifact_dir(soc) / "wheels" / f"torchnpu{version('torch-npu')}"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OIL_GAS_OPS_SOC_VERSION=soc,
        OIL_GAS_OPS_ASCENDC_OPS=",".join(ops),
        OIL_GAS_OPS_REQUIRE_BUILD_OPAPI="1",
    )
    # 每次使用空目录，避免 setuptools 将上一次其他 SOC 或子集的扩展带入 wheel。
    with tempfile.TemporaryDirectory(dir=WORK_ROOT) as tmp:
        subprocess.run(
            [sys.executable, "setup.py", "egg_info", "--egg-base", tmp, "build", "--build-base", tmp,
             "bdist_wheel", "--skip-build", "--dist-dir", str(wheel_dir)],
            cwd=REPO_ROOT, env=env, check=True,
        )


def cmd_build(args: argparse.Namespace) -> None:
    if not args.soc_version:
        raise SystemExit("错误: 必须指定 -v/--soc-version（与 install.sh 相同）")

    selected_ops = resolve_ops(args.ops)
    default_all = ops_arg_is_all(args.ops)
    for soc in parse_soc_list(args.soc_version):
        soc_ops = select_ops_for_soc(soc, selected_ops, default_all=default_all)
        if soc_ops != selected_ops:
            print(f"[soc] {soc} 使用算子清单: {' '.join(soc_ops)}", flush=True)
        if args.command == "wheel":
            build_wheel(soc, soc_ops)
            continue
        build_one_soc(
            soc,
            soc_ops,
            install_path=args.install_path,
            jobs=args.jobs,
            vendor_name=args.vendor_name,
            package_name=args.package_name,
        )
        if args.wheel:
            build_wheel(soc, soc_ops)
    print(f"\n全部完成。产物目录: {OUTPUT_DIR}/")


def cmd_clean(soc: str | None = None) -> None:
    if soc is not None:
        paths = (custom_op_dir(soc), artifact_dir(soc))
    else:
        paths = (WORK_ROOT, OUTPUT_DIR)
    for path in paths:
        if path.exists():
            shutil.rmtree(path)
            print(f"已清理 {path}")
    ensure_private_work_root()


def cmd_list_ops() -> None:
    print("manifest 算子:")
    for name in list_operator_names():
        print(f"  {name}")

    print("按机型默认交付:")
    for soc in SOC_TARGETS:
        print(f"  {soc}: {' '.join(operators_for_soc(soc) or ())}")


def cmd_ut_ophost(args: argparse.Namespace) -> None:
    """编译并运行 ophost 侧单元测试（googletest，无需 NPU 设备）。

    测试用例统一收在仓库根目录的 tests/ 下，算子目录只放实现。
    """
    ut_src = REPO_ROOT / "tests" / "ascendc" / "ophost"
    if not (ut_src / "CMakeLists.txt").is_file():
        raise SystemExit(f"错误: 未找到 ophost UT 工程 {ut_src}/CMakeLists.txt")

    build_dir = WORK_ROOT / "ophost_ut"
    # CMake 缓存记录了绝对源码路径，UT 工程搬家后复用旧缓存会直接报错退出。
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        cached_src = next(
            (
                line.split("=", 1)[1].strip()
                for line in cache.read_text(errors="ignore").splitlines()
                if line.startswith("CMAKE_HOME_DIRECTORY:")
            ),
            None,
        )
        if cached_src and Path(cached_src) != ut_src:
            print(f"[ut-ophost] 源码目录已变更（{cached_src} -> {ut_src}），清理旧缓存")
            shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] 配置并编译 ophost UT ({build_dir})...")
    run_in_cann_shell(
        f'cmake -S "{ut_src}" -B "{build_dir}" -DCMAKE_BUILD_TYPE=Release'
        f" && cmake --build \"{build_dir}\" -j{args.jobs}",
        install_path=args.install_path,
    )

    print("[2/2] 运行 ophost UT...")
    run_in_cann_shell(
        "ctest --output-on-failure",
        cwd=build_dir,
        install_path=args.install_path,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.install_path or (args.command in ("build", "wheel") and not os.environ.get("ASCEND_HOME_PATH")):
        os.environ["ASCEND_HOME_PATH"] = str(resolve_cann_root(args.install_path))
    try:
        if args.command == "clean":
            cmd_clean(args.soc_version)
        elif args.command == "list-ops":
            cmd_list_ops()
        elif args.command == "ut-ophost":
            cmd_ut_ophost(args)
        else:
            cmd_build(args)
        return 0
    except subprocess.CalledProcessError as e:
        return e.returncode or 1


if __name__ == "__main__":
    sys.exit(main())
