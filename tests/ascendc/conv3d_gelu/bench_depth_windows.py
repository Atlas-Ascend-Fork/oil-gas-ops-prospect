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
"""Compare depth windows on identical NPU inputs, including all gradients."""
import argparse
import json
import os
from statistics import median

from test_conv3d_gelu_npu import _bench, _conv_ref, _sync, conv3d_gelu, torch, torch_npu
from conv3d_gelu import _npu_depth_planes

CASES = {
    "96x192": (1, 32, 96, 192),
    "128x160": (1, 32, 128, 160),
    "64x256": (1, 16, 64, 256),
    "n2_112": (2, 16, 112, 160),
    "160": (2, 32, 160, 160),
}
CHUNK = "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK"


def measure(fn, rounds):
    times = [_bench(fn, warmup=2, repeat=4) for _ in range(rounds)]
    _sync()
    torch.npu.empty_cache()
    reserved = torch.npu.memory_reserved()
    start = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    result = fn()
    _sync()
    peak = torch.npu.max_memory_allocated() - start
    cache_peak = torch.npu.max_memory_reserved() - reserved
    del result
    return {"median_ms": median(times), "samples_ms": times, "extra_MiB": peak / 2**20,
            "reserved_extra_MiB": cache_peak / 2**20}


def sweep(name, windows, rounds, require_parity=False):
    n, channels, depth, side = CASES[name]
    torch.manual_seed(0)

    def tensor(*shape):
        return torch.randn(*shape, device="npu:0", dtype=torch.float32, requires_grad=True)

    args = tensor(n, channels, depth, side, side), tensor(32, channels, 3, 3, 3), tensor(32)
    upstream = torch.randn(n, 32, depth, side, side, device="npu:0", dtype=torch.float32)

    def step():
        y = forward()
        return (y, *torch.autograd.grad(y, args, upstream))

    def native():
        return _conv_ref(*args, 1, 1, 1, "zeros")

    def fused():
        return conv3d_gelu(*args, padding=1)

    forward = native
    reference = step()
    _sync()
    os.environ.pop(CHUNK, None)
    auto = _npu_depth_planes(args[0], args[1], depth, side, side)
    passed = True
    for planes in [None, "auto", *dict.fromkeys([auto, *(min(w or depth, depth) for w in windows)])]:
        row = {"case": name, "planes": planes, "default": planes == "auto"}
        if planes is not None:
            if planes != "auto":
                os.environ[CHUNK] = str(planes)
            forward = fused
            got = step()
            _sync()
            y, dx, dw, db = [(a - b).abs() for a, b in zip(got, reference)]
            row["y_rel"] = (y.max() / reference[0].abs().max().clamp_min(1e-8)).item()
            row["dx_max"] = dx.max().item()
            for key, delta, ref in zip(("dw_rel", "db_rel"), (dw, db), reference[2:]):
                row[key] = (delta.norm() / ref.norm().clamp_min(1e-8)).item()
            del got, y, dx, dw, db
            row["pass"] = row["y_rel"] < 1e-5 and all(
                row[key] < 1e-4 for key in ("dx_max", "dw_rel", "db_rel")
            )
            passed &= row["pass"]
        row["forward"] = measure(forward, rounds)
        row["step"] = measure(step, rounds)
        if planes is None:
            baseline = row
        else:
            for metric in ("forward", "step"):
                current, ref = row[metric], baseline[metric]
                current["speedup"] = ref["median_ms"] / current["median_ms"]
                current["saved_MiB"] = ref["extra_MiB"] - current["extra_MiB"]
            row["parity"] = row["pass"] and all(
                row[key]["speedup"] >= 1 and row[key]["saved_MiB"] > 0
                for key in ("forward", "step")
            )
            if require_parity and row["default"]:
                passed &= row["parity"]
        print(json.dumps(row), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["96x192"])
    parser.add_argument("--windows", nargs="+", type=int, default=[10, 12, 16, 24, 32, 48, 0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--require-parity", action="store_true",
                        help="Require default forward and training to match native latency and reduce both peaks.")
    args = parser.parse_args()
    if args.rounds < 1 or min(args.windows) < 0:
        parser.error("rounds must be positive and windows nonnegative (0 means full depth)")
    os.environ.pop("OIL_GAS_OPS_CONV3D_GELU_BWD_MB", None)
    os.environ["OIL_GAS_OPS_CONV3D_GELU_IMPL"] = "ascendc"
    os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_CONV3D_GELU"] = "1"
    torch.npu.set_device(0)
    torch_npu.npu.conv.allow_hf32 = False
    results = [sweep(name, args.windows, args.rounds, args.require_parity) for name in args.cases]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
