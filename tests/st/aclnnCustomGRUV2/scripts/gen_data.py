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

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[3] / "_common" / "aclnn" / "scripts"
sys.path.insert(0, str(_SCRIPTS))
from shape_args import add_shape_argument, parse_ints, write_shape  # noqa: E402


def tanh_stable(v: np.ndarray) -> np.ndarray:
    return 2.0 / (1.0 + np.exp(-2.0 * v)) - 1.0


def gru_forward(x, wi, wh, bi, bh, hidden, bidir):
    batch, time, _ = x.shape
    num_dirs = 2 if bidir else 1
    y = np.zeros((num_dirs, batch, time, hidden), dtype=np.float32)
    hout = np.zeros((num_dirs, batch, hidden), dtype=np.float32)
    for direction in range(num_dirs):
        w_i = wi[direction * 3 * hidden:(direction + 1) * 3 * hidden]
        w_h = wh[direction * 3 * hidden:(direction + 1) * 3 * hidden]
        b_i = bi[direction * 3 * hidden:(direction + 1) * 3 * hidden]
        b_h = bh[direction * 3 * hidden:(direction + 1) * 3 * hidden]
        steps = range(time) if direction == 0 else range(time - 1, -1, -1)
        for b in range(batch):
            h = np.zeros((hidden,), dtype=np.float32)
            for t in steps:
                gi = w_i @ x[b, t] + b_i
                gh = w_h @ h + b_h
                r = 1.0 / (1.0 + np.exp(-(gi[:hidden] + gh[:hidden])))
                z = 1.0 / (1.0 + np.exp(-(gi[hidden:2 * hidden] + gh[hidden:2 * hidden])))
                n = tanh_stable(gi[2 * hidden:] + r * gh[2 * hidden:])
                h = (1.0 - z) * n + z * h
                y[direction, b, t] = h
            hout[direction, b] = h
    return y, hout


def main() -> None:
    parser = argparse.ArgumentParser()
    add_shape_argument(parser, (2, 4, 4, 5))
    parser.add_argument("--bidir", type=int, default=0)
    args = parser.parse_args()
    dims = parse_ints(args.shape)
    if len(dims) != 4:
        raise ValueError(f"custom_gru_v2 shape must be B,T,F,H, got {dims}")
    batch, time, feat, hidden = dims
    bidir = int(args.bidir) != 0
    num_dirs = 2 if bidir else 1
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 0.5, (batch, time, feat)).astype(np.float32)
    wi = (rng.normal(0.0, 0.1, (num_dirs * 3 * hidden, feat))).astype(np.float32)
    wh = (rng.normal(0.0, 0.1, (num_dirs * 3 * hidden, hidden))).astype(np.float32)
    bi = (rng.normal(0.0, 0.1, (num_dirs * 3 * hidden,))).astype(np.float32)
    bh = (rng.normal(0.0, 0.1, (num_dirs * 3 * hidden,))).astype(np.float32)
    y, hout = gru_forward(x, wi, wh, bi, bh, hidden, bidir)
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    # ReadShapeFile 拒绝 <=0 的维，单向不能写 bidir=0，这里写方向数 1 或 2。
    write_shape("input/shape.txt", (batch, time, feat, hidden, 2 if bidir else 1))
    x.tofile("input/input_x.bin")
    wi.tofile("input/input_wi.bin")
    wh.tofile("input/input_wh.bin")
    bi.tofile("input/input_bi.bin")
    bh.tofile("input/input_bh.bin")
    np.concatenate([y.reshape(-1), hout.reshape(-1)]).astype(np.float32).tofile("output/golden.bin")


if __name__ == "__main__":
    main()
