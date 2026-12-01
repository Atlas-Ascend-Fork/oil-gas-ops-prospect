#!/usr/bin/python3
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

"""SwapAlign2Nat ST 数据生成：input + 纯 torch 参考 golden。"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[3] / "_common" / "aclnn" / "scripts"
sys.path.insert(0, str(_SCRIPTS))
from shape_args import add_shape_argument, parse_ints, write_shape  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
_spec = importlib.util.spec_from_file_location("local_pkg", REPO_ROOT / "scripts" / "local_pkg.py")
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.activate(REPO_ROOT)

import torch  # noqa: E402
from oil_gas_ops_prospect.swap_align2nat import torch_swap_align2nat  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    add_shape_argument(parser, (2, 4, 10, 10))
    parser.add_argument("--lambda", dest="lambda_val", type=int, default=2)
    parser.add_argument("--pad", type=float, default=-6.0)
    args = parser.parse_args()
    shape = parse_ints(args.shape)
    if len(shape) != 4:
        raise ValueError(f"input shape must be 4D, got {shape}")

    rng = np.random.default_rng(0)
    inp = rng.standard_normal(shape).astype(np.float32)
    golden = torch_swap_align2nat(torch.from_numpy(inp), args.lambda_val, args.pad).numpy().astype(np.float32)

    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    write_shape("input/shape.txt", shape)
    Path("input/attrs.txt").write_text(f"{args.lambda_val} {args.pad}\n")
    inp.tofile("input/input.bin")
    golden.tofile("output/golden.bin")
    print(f"[INFO] gen_data swap_align2nat: input={shape} lambda={args.lambda_val} pad={args.pad}")


if __name__ == "__main__":
    main()
