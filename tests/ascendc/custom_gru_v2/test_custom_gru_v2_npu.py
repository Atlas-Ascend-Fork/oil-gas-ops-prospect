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
"""CustomGRUV2 精度 / 性能对拍。

官方 ``build.sh -u --precision/--perf`` 通过本脚本接入。脚本接受
``--mode {all,precision,perf}`` 与 ``--build-ext``。NPU 上强制走
``custom_gru_v2_npu``。910B 上 fp32 ``nn.GRU`` 不可用，精度参考为 CPU 循环，
性能标杆为同卡 PyTorch 循环。前向最大绝对误差门槛 ``0.003``。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

os.environ.setdefault("ACLNN_CACHE_LIMIT", "0")

import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ascendc"))
sys.path.insert(0, os.path.join(REPO, "ascendc", "pybind"))

if os.getenv("OIL_GAS_OPS_WHL_TEST") == "1":
    from oil_gas_ops_prospect.custom_gru_v2 import _torch_gru_forward, custom_gru_v2
else:
    from custom_gru_v2 import _torch_gru_forward, custom_gru_v2

PYBIND_DIR = os.path.join(REPO, "ascendc", "pybind")
PREC_ATOL = 0.003


def build_ext() -> None:
    subprocess.run(
        [sys.executable, os.path.join(REPO, "ascendc", "pybind_setup.py"), "build_ext", "--inplace"],
        cwd=PYBIND_DIR,
        env=dict(os.environ, OIL_GAS_OPS_ASCENDC_OPS="custom_gru_v2"),
        check=True,
    )


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-ext", action="store_true", help="先就地编译 custom_gru_v2_npu 扩展")
    parser.add_argument(
        "--mode",
        choices=("all", "precision", "perf"),
        default="all",
        help="all=精度+性能；precision=只精度；perf=只计时",
    )
    return parser.parse_args(argv)


def _sync() -> None:
    torch.npu.synchronize()


def _as_weight_dirs(weight):
    if weight.dim() == 2:
        return weight.unsqueeze(0)
    if weight.dim() == 3:
        return weight
    raise ValueError(f"unexpected GRU weight rank {weight.dim()}")


def _as_bias_dirs(bias):
    if bias.dim() == 1:
        return bias.unsqueeze(0)
    if bias.dim() == 2:
        return bias
    raise ValueError(f"unexpected GRU bias rank {bias.dim()}")


def _gru_ref(x, wi, wh, bi, bh, hidden, bidir):
    """独立的 CPU 逐步参考实现。"""
    x = x.cpu()
    wi = _as_weight_dirs(wi.cpu())
    wh = _as_weight_dirs(wh.cpu())
    bi = _as_bias_dirs(bi.cpu())
    bh = _as_bias_dirs(bh.cpu())
    batch, time, _ = x.shape
    num_dirs = 2 if bidir else 1
    y = x.new_zeros(num_dirs, batch, time, hidden)
    hout = x.new_zeros(num_dirs, batch, hidden)
    for direction in range(num_dirs):
        steps = range(time) if direction == 0 else range(time - 1, -1, -1)
        h = x.new_zeros(batch, hidden)
        for t in steps:
            gi = torch.nn.functional.linear(x[:, t, :], wi[direction], bi[direction])
            gh = torch.nn.functional.linear(h, wh[direction], bh[direction])
            r = torch.sigmoid(gi[:, :hidden] + gh[:, :hidden])
            z = torch.sigmoid(gi[:, hidden:2 * hidden] + gh[:, hidden:2 * hidden])
            n = torch.tanh(gi[:, 2 * hidden:] + r * gh[:, 2 * hidden:])
            h = (1 - z) * n + z * h
            y[direction, :, t, :] = h
        hout[direction] = h
    return y, hout


def _make_weights(batch, time, hidden, feat, bidir, seed):
    torch.manual_seed(seed)
    num_dirs = 2 if bidir else 1
    x = torch.randn(batch, time, feat)
    wi = torch.randn(num_dirs, 3 * hidden, feat) * 0.1
    wh = torch.randn(num_dirs, 3 * hidden, hidden) * 0.1
    bi = torch.randn(num_dirs, 3 * hidden) * 0.1
    bh = torch.randn(num_dirs, 3 * hidden) * 0.1
    if not bidir:
        wi, wh, bi, bh = wi[0], wh[0], bi[0], bh[0]
    return x, wi, wh, bi, bh


def run_precision_case(name, batch, time, hidden, feat, bidir=False, seed=42):
    x, wi, wh, bi, bh = _make_weights(batch, time, hidden, feat, bidir, seed)
    y_ref, h_ref = _gru_ref(x, wi, wh, bi, bh, hidden, bidir)
    device = torch.device("npu:0")
    y, h = custom_gru_v2(x.to(device), wi.to(device), wh.to(device), bi.to(device), bh.to(device), hidden, bidir)
    _sync()
    y_cpu = y.detach().float().cpu()
    h_cpu = h.detach().float().cpu()
    max_y = (y_cpu - y_ref).abs().max().item()
    max_h = (h_cpu - h_ref).abs().max().item()
    denom = y_ref.abs().max().clamp_min(1e-8).item()
    rel = max_y / denom
    print(f"[precision] {name} y_max={max_y:.3e} h_max={max_h:.3e} rel={rel:.3e}")
    ok = max_y <= PREC_ATOL and max_h <= PREC_ATOL
    if y.device.type != "npu" or h.device.type != "npu":
        print(f"[precision] {name} output is not on NPU")
        return False
    return ok


def run_backward_case(bidir):
    """反向由 Python autograd 承担；输入放在 NPU 上，确认前向 kernel 可回传。"""
    batch, time, hidden, feat = 1, 10, 8, 3
    x, wi, wh, bi, bh = _make_weights(batch, time, hidden, feat, bidir, 7)
    device = torch.device("npu:0")
    leaves = [t.to(device).detach().clone().requires_grad_(True) for t in (x, wi, wh, bi, bh)]
    y, h = custom_gru_v2(*leaves, hidden, bidir)
    (y.sum() + h.sum()).backward()
    _sync()
    ref_leaves = [t.detach().clone().requires_grad_(True) for t in (x, wi, wh, bi, bh)]
    yr, hr = _gru_ref(*ref_leaves, hidden, bidir)
    (yr.sum() + hr.sum()).backward()
    ok = True
    for name, got, ref in zip(("x", "wi", "wh", "bi", "bh"), leaves, ref_leaves):
        diff = (got.grad.detach().cpu() - ref.grad).abs().max().item()
        print(f"[precision] backward bidir={bidir} {name} max={diff:.3e}")
        if not diff <= 1e-3:
            ok = False
    return ok


def _bench(fn, warmup=3, repeats=8) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    _sync()
    return (time.perf_counter() - start) * 1000.0 / repeats


def run_perf_case(name, batch, time, hidden, feat):
    device = torch.device("npu:0")
    x, wi, wh, bi, bh = _make_weights(batch, time, hidden, feat, False, 42)
    x, wi, wh, bi, bh = x.to(device), wi.to(device), wh.to(device), bi.to(device), bh.to(device)

    def baseline():
        return _torch_gru_forward(x, wi, wh, bi, bh, hidden, False)

    def custom():
        return custom_gru_v2(x, wi, wh, bi, bh, hidden, False)

    base_ms = _bench(baseline)
    custom_ms = _bench(custom)
    speedup = base_ms / custom_ms if custom_ms > 0 else float("inf")
    print(f"[perf] {name} torch_loop={base_ms:.3f}ms ascendc={custom_ms:.3f}ms speedup={speedup:.3f}x")
    return custom_ms > 0 and speedup > 1.0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.build_ext:
        build_ext()
    os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_CUSTOM_GRU_V2"] = "1"
    if torch_npu is None or not torch.npu.is_available():
        print("NPU 不可用")
        return 1
    torch.npu.set_device(0)
    try:
        import custom_gru_v2_npu  # noqa: F401
    except ImportError as exc:
        print(f"custom_gru_v2_npu 扩展不可用: {exc}")
        return 1

    want_prec = args.mode in ("all", "precision")
    want_perf = args.mode in ("all", "perf")
    prec_ok = True
    perf_ok = True
    if want_prec:
        cases = [
            ("std_b1_t100_h24", 1, 100, 24, 3, False),
            ("long_b1_t1000_h24", 1, 1000, 24, 3, False),
            ("batch_b32_t100_h24", 32, 100, 24, 3, False),
            ("unaligned_h7", 1, 50, 7, 3, False),
            ("bidir_b4_t50_h8", 4, 50, 8, 3, True),
        ]
        for name, batch, steps, hidden, feat, bidir in cases:
            prec_ok = run_precision_case(name, batch, steps, hidden, feat, bidir=bidir) and prec_ok
        for bidir in (False, True):
            prec_ok = run_backward_case(bidir) and prec_ok
        print("precision PASS" if prec_ok else "precision FAIL")
    if want_perf:
        perf_ok = run_perf_case("single_long_seq", 1, 1000, 24, 3) and perf_ok
        perf_ok = run_perf_case("batch", 32, 100, 24, 3) and perf_ok
        print("perf PASS" if perf_ok else "perf FAIL")
    if args.mode == "precision":
        return 0 if prec_ok else 1
    if args.mode == "perf":
        return 0 if perf_ok else 1
    return 0 if (prec_ok and perf_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
