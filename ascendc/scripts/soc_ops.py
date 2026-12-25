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

"""给 build.sh 用的 SOC 探测与按机型裁剪算子列表。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# build.sh 以脚本路径调用，需把 ascendc/ 放进 sys.path 才能 import scripts.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.config import (  # noqa: E402
    artifact_dir,
    resolve_soc,
    detect_runtime_soc,
    ops_arg_is_all,
    resolve_default_soc,
    select_ops_for_soc,
)
from scripts.manifest import list_operator_names  # noqa: E402


def _parse_ops(raw: str) -> list[str]:
    items = [p.strip() for p in raw.replace(",", " ").split() if p.strip()]
    return items


def cmd_detect(_args: argparse.Namespace) -> int:
    # CANN 可能在初始化或进程退出时向 stdout 写日志，保留独立的结果通道。
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as result:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        print(resolve_default_soc(), file=result)
    return 0


def cmd_detect_raw(_args: argparse.Namespace) -> int:
    detected = detect_runtime_soc()
    if detected:
        print(detected)
    return 0


def cmd_wheel_dir(args: argparse.Namespace) -> int:
    from importlib.metadata import version

    print(artifact_dir(args.soc) / "wheels" / f"torchnpu{version('torch-npu')}")
    return 0


def cmd_run_package(args: argparse.Namespace) -> int:
    override = os.environ.get("OIL_GAS_OPS_RUN_PKG")
    if override:
        print(override)
        return 0
    packages = list(artifact_dir(args.soc).glob(f"cann-{resolve_soc(args.soc)}-oil-gas-ops_*.run"))
    if len(packages) > 1:
        raise SystemExit("多个匹配的 OPP 包，请指定 OIL_GAS_OPS_RUN_PKG")
    if packages:
        print(packages[0])
    return 0


def cmd_ops(args: argparse.Namespace) -> int:
    requested = _parse_ops(args.ops)
    default_all = ops_arg_is_all(requested)
    if default_all:
        requested = list_operator_names()
    selected = select_ops_for_soc(args.soc, requested, default_all=default_all)
    print(",".join(selected))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SOC detect / per-SOC operator list")
    sub = parser.add_subparsers(dest="command", required=True)

    p_detect = sub.add_parser("detect", help="print default SOC for this machine")
    p_detect.set_defaults(func=cmd_detect)

    for command, func in (("resolve", resolve_soc), ("output", artifact_dir)):
        child = sub.add_parser(command)
        child.add_argument("soc")
        child.set_defaults(func=lambda args, fn=func: print(fn(args.soc)))

    wheel = sub.add_parser("wheel-dir")
    wheel.add_argument("soc")
    wheel.set_defaults(func=cmd_wheel_dir)

    package = sub.add_parser("run-package")
    package.add_argument("soc")
    package.set_defaults(func=cmd_run_package)

    p_raw = sub.add_parser("detect-raw", help="print runtime SOC or empty")
    p_raw.set_defaults(func=cmd_detect_raw)

    p_ops = sub.add_parser("ops", help="print comma-separated operators for a SOC")
    p_ops.add_argument("--soc", required=True)
    p_ops.add_argument("--ops", default="all")
    p_ops.set_defaults(func=cmd_ops)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
