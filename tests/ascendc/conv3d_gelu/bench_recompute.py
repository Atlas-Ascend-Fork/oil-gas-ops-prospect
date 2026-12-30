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
"""Time the cost of activation recomputation independently of the fusion."""
import json
import os

from bench_depth_windows import CASES, measure
from test_conv3d_gelu_npu import F, torch, torch_npu, conv3d_gelu


def run(name):
    n, channels, depth, side = CASES[name]
    torch.manual_seed(0)
    x = torch.randn(n, channels, depth, side, side, device="npu:0", requires_grad=True)
    w = torch.randn(32, channels, 3, 3, 3, device=x.device, requires_grad=True)
    b = torch.randn(32, device=x.device, requires_grad=True)
    dy = torch.randn(n, 32, depth, side, side, device=x.device)

    def convolution():
        return F.conv3d(x, w, b, padding=1)

    def native():
        return F.gelu(convolution(), approximate="tanh")

    def step(fn):
        y = fn()
        return y, *torch.autograd.grad(y, (x, w, b), dy)

    def recompute():
        with torch.no_grad():
            y = native()
        return y, *torch.autograd.grad(native(), (x, w, b), dy)

    # Replaying the full native forward includes a second GELU and full
    # materialization. This is a diagnostic comparison, not a lower bound.
    results = {}
    for label, fn in (
        ("conv_only", convolution),
        ("native", lambda: step(native)),
        ("native_replay", recompute),
        ("fused", lambda: step(lambda: conv3d_gelu(x, w, b, padding=1))),
    ):
        results[label] = measure(fn, 3)
    print(json.dumps({"case": name, **results}), flush=True)


if __name__ == "__main__":
    os.environ["OIL_GAS_OPS_CONV3D_GELU_IMPL"] = "ascendc"
    torch.npu.set_device(0)
    torch_npu.npu.conv.allow_hf32 = False
    for case in CASES:
        run(case)
