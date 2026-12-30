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
"""A3 FP32 training with identical inputs, gradients, and actual PyTorch checkpoint."""
import argparse
import json
import os

from bench_depth_windows import CASES, measure
from test_conv3d_gelu_npu import F, _sync, conv3d_gelu, torch, torch_npu
from torch.utils.checkpoint import checkpoint


def run(name, rounds, seed, check_performance):
    n, channels, depth, side = CASES[name]
    torch.manual_seed(seed)

    def leaf(*shape):
        return torch.randn(*shape, device="npu:0", dtype=torch.float32, requires_grad=True)

    args = leaf(n, channels, depth, side, side), leaf(32, channels, 3, 3, 3), leaf(32)
    dy = torch.randn(n, 32, depth, side, side, device="npu:0")

    def native(x, w, b):
        return F.gelu(F.conv3d(x, w, b, padding=1), approximate="tanh")

    def native_forward():
        return native(*args)

    def step():
        y = forward()
        return y, *torch.autograd.grad(y, args, dy)

    def compare():
        got = step()
        _sync()
        err = [(a - b).abs() for a, b in zip(got, ref)]
        return dict(y_rel=(err[0].max() / ref[0].abs().max().clamp_min(1e-8)).item(),
                    dx_max=err[1].max().item(),
                    dw_rel=(err[2].norm() / ref[2].norm().clamp_min(1e-8)).item(),
                    db_rel=(err[3].norm() / ref[3].norm().clamp_min(1e-8)).item())

    forward = native_forward
    ref = step()
    _sync()
    valid = True
    baselines = {}
    for label, forward in (
        ("native", native_forward),
        ("checkpoint", lambda: checkpoint(native, *args, use_reentrant=False, preserve_rng_state=False)),
        ("memory", lambda: conv3d_gelu(*args, padding=1, policy="memory")),
        ("speed", lambda: conv3d_gelu(*args, padding=1, policy="speed")),
    ):
        errors = compare()
        ok = errors["y_rel"] < 1e-5 and all(errors[k] < 1e-4 for k in ("dx_max", "dw_rel", "db_rel"))
        valid &= ok
        if rounds == 0:
            print(json.dumps(dict(case=name, policy=label, seed=seed, precision=ok, **errors)), flush=True)
            continue
        before = torch.npu.memory_allocated()
        y = forward()
        _sync()
        held = (torch.npu.memory_allocated() - before) / 2**20
        del y
        row = dict(case=name, policy=label, seed=seed, precision=ok, held_MiB=held, **errors,
                   forward=measure(forward, rounds), step=measure(step, rounds))
        if label in ("native", "checkpoint"):
            baselines[label] = row
        else:
            base = baselines["checkpoint" if label == "memory" else "native"]
            row["step_speedup"] = base["step"]["median_ms"] / row["step"]["median_ms"]
            row["meets_baseline"] = (
                ok and row["step_speedup"] >= 1 and held <= base["held_MiB"] + 0.01
                and all(row[k]["extra_MiB"] < base[k]["extra_MiB"] if label == "memory"
                        else row[k]["extra_MiB"] <= base[k]["extra_MiB"] + 0.01
                        for k in ("forward", "step"))
            )
            if check_performance:
                valid &= row["meets_baseline"]
        print(json.dumps(row), flush=True)
    return valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-performance", action="store_true", help="Fail if a training step misses its baseline.")
    parser.add_argument("--precision-seeds", type=int, nargs="+", help="Only check accuracy for these seeds.")
    opts = parser.parse_args()
    if opts.precision_seeds and opts.check_performance:
        parser.error("precision-only checks cannot enforce performance")
    if opts.rounds < 1:
        parser.error("--rounds must be positive")
    os.environ["OIL_GAS_OPS_CONV3D_GELU_IMPL"] = "ascendc"
    torch.npu.set_device(0)
    torch_npu.npu.conv.allow_hf32 = False
    rounds = 0 if opts.precision_seeds else opts.rounds
    results = [run(name, rounds, seed, opts.check_performance)
               for seed in (opts.precision_seeds or [opts.seed]) for name in opts.cases]
    raise SystemExit(0 if all(results) else 1)
