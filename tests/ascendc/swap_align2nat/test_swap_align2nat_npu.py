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

"""SwapAlign2Nat / SwapAlign2NatGrad 的 NPU 精度、autograd 与性能对比。

基准：纯 torch 参考实现 `torch_swap_align2nat`（逐行对齐 detectron2 CUDA 语义）。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../../.."))
PYBIND_DIR = os.path.join(REPO_ROOT, "ascendc", "pybind")
sys.path.insert(0, PYBIND_DIR)

import _aclnn_cache  # noqa: E402,F401
import torch  # noqa: E402
import torch_npu  # noqa: E402,F401

_spec = importlib.util.spec_from_file_location("local_pkg", os.path.join(REPO_ROOT, "scripts", "local_pkg.py"))
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.activate(REPO_ROOT)


def build_ext() -> None:
    import subprocess

    env = dict(os.environ)
    env["OIL_GAS_OPS_ASCENDC_OPS"] = "swap_align2nat"
    subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "ascendc", "pybind_setup.py"), "build_ext", "--inplace", "--force"],
        cwd=PYBIND_DIR,
        check=True,
        env=env,
    )


def rel_err(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    a64 = a.detach().float().cpu()
    b64 = b.detach().float().cpu()
    max_abs = float((a64 - b64).abs().max())
    den = torch.linalg.norm(a64.reshape(-1)).clamp_min(1e-30)
    rel = float(torch.linalg.norm((a64 - b64).reshape(-1)) / den)
    return max_abs, rel


def load_extension():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        print("[SKIP] 未检测到 NPU 设备；精度/性能对比必须在真实 910B 上运行")
        return None
    try:
        import swap_align2nat_npu as ext
    except ImportError as exc:
        print(f"[FAIL] 无法导入 swap_align2nat_npu 扩展（先跑 --build-ext）: {exc}")
        return None
    return ext


def check_precision(ext, rtol: float) -> list[float]:
    from oil_gas_ops_prospect.swap_align2nat import torch_swap_align2nat

    cases = [
        ((2, 4, 10, 10), 2, -6.0),
        ((1, 16, 100, 100), 2, -6.0),
        ((1, 64, 50, 50), 4, -6.0),
        ((1, 4, 33, 33), 2, 0.0),
        ((1, 16, 7, 9), 1, -6.0),
        ((1, 16, 128, 128), 2, -6.0),
        ((1, 16, 200, 200), 2, -6.0),
    ]
    errors: list[float] = []
    torch.manual_seed(3)
    for shape, lam, pad in cases:
        x = torch.randn(*shape, device="npu", dtype=torch.float32)
        ref = torch_swap_align2nat(x.cpu(), lam, pad)
        got = ext.swap_align2nat_forward(x, lam, pad)
        torch.npu.synchronize()
        fwd_max, fwd_rel = rel_err(ref, got)

        grad_out = torch.randn_like(got)
        got_bwd = ext.swap_align2nat_backward(grad_out, lam, shape[0], shape[1], shape[2], shape[3])
        torch.npu.synchronize()

        x_ref = x.cpu().detach().requires_grad_(True)
        ref_out = torch_swap_align2nat(x_ref, lam, pad)
        (ref_bwd,) = torch.autograd.grad(ref_out, x_ref, grad_out.cpu())
        bwd_max, bwd_rel = rel_err(ref_bwd, got_bwd)

        # 伴随恒等式（含 pad 常数项）：Y = A X + b，gX = A^T gY
        #   <Y, gY> == <X, gX> + <b, gY>
        # b = Forward(0)（pad 贡献）；不依赖外部 golden，验证自定义前/反向自洽。
        zero = torch.zeros_like(x)
        bias = ext.swap_align2nat_forward(zero, lam, pad)
        lhs = float((got * grad_out).sum().cpu())
        rhs = float((x * got_bwd).sum().cpu())
        bias_term = float((bias * grad_out).sum().cpu())
        adjoint = abs(lhs - (rhs + bias_term)) / (abs(lhs) + 1e-12)

        print(
            f"[precision] {shape} lambda={lam} pad={pad} "
            f"fwd(max={fwd_max:.3e},rel={fwd_rel:.3e}) bwd(max={bwd_max:.3e},rel={bwd_rel:.3e}) "
            f"adjoint_rel={adjoint:.3e}"
        )
        errors.extend([fwd_max, fwd_rel, bwd_max, bwd_rel, adjoint])
        if fwd_max > rtol or bwd_max > rtol or adjoint > rtol:
            raise RuntimeError(
                f"precision failed: {shape}, fwd={fwd_max}, bwd={bwd_max}, adjoint={adjoint}, rtol={rtol}"
            )
    return errors


def check_autograd() -> list[float]:
    os.environ["OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL"] = "ascendc"
    os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_SWAP_ALIGN2NAT"] = "1"
    from oil_gas_ops_prospect.swap_align2nat import SwapAlign2Nat, swap_align2nat, torch_swap_align2nat

    x = torch.randn(1, 16, 20, 20, device="npu", requires_grad=True)
    out = swap_align2nat(x, 2, -6.0)
    grad_out = torch.randn_like(out)
    torch.autograd.backward(out, grad_out)
    torch.npu.synchronize()

    x_ref = x.detach().cpu().requires_grad_(True)
    ref_out = torch_swap_align2nat(x_ref, 2, -6.0)
    (ref_grad,) = torch.autograd.grad(ref_out, x_ref, grad_out.cpu())
    max_abs, rel = rel_err(ref_grad, x.grad)
    print(f"[autograd] grad max={max_abs:.3e} rel={rel:.3e}")

    module = SwapAlign2Nat(2)
    module_out = module(x.detach())
    if tuple(module_out.shape) != (1, 64, 10, 10):
        raise RuntimeError(f"module output shape mismatch: {tuple(module_out.shape)}")
    print(f"[module] out shape={tuple(module_out.shape)}")
    return [max_abs, rel]


def check_gradcheck() -> None:
    from oil_gas_ops_prospect.swap_align2nat import torch_swap_align2nat

    x = torch.rand(1, 4, 6, 6, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda t: torch_swap_align2nat(t, 2, -6.0), (x,), eps=1e-6, atol=1e-4, rtol=1e-3)
    if not ok:
        raise RuntimeError("gradcheck failed for torch_swap_align2nat")
    print("[gradcheck] CPU float64 PASS")


def check_edges() -> None:
    from oil_gas_ops_prospect.swap_align2nat import swap_align2nat

    xh = torch.randn(1, 4, 10, 10, device="npu", dtype=torch.float16)
    yh = swap_align2nat(xh, 2)
    torch.npu.synchronize()
    if yh.dtype != torch.float16 or tuple(yh.shape) != (1, 16, 5, 5):
        raise RuntimeError(f"fp16 path mismatch: dtype={yh.dtype}, shape={tuple(yh.shape)}")
    print(f"[fp16] dtype={yh.dtype} shape={tuple(yh.shape)}")

    y0 = swap_align2nat(torch.randn(0, 4, 10, 10, device="npu"), 2)
    if tuple(y0.shape) != (0, 16, 5, 5):
        raise RuntimeError(f"empty batch mismatch: {tuple(y0.shape)}")
    print(f"[empty] shape={tuple(y0.shape)}")

    try:
        swap_align2nat(torch.randn(1, 6, 4, 4, device="npu"), 2)
    except ValueError:
        pass
    else:
        raise RuntimeError("non-square channel count should raise ValueError")
    try:
        swap_align2nat(torch.randn(1, 4, 4, 4, device="npu"), 0)
    except ValueError:
        pass
    else:
        raise RuntimeError("lambda_val=0 should raise ValueError")
    print("[invalid] non-square / lambda=0 rejected")


def bench(fn, n_warm: int = 10, n_iter: int = 30) -> float:
    """单次测量：warmup 后连续 n_iter 次，整体同步再取平均（ms）。"""
    for _ in range(n_warm):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / n_iter * 1e3


def bench_median(fn, repeat: int = 3) -> float:
    return statistics.median(bench(fn) for _ in range(repeat))


def report_perf(ext) -> None:
    """测量口径：
    - 参考前向单独计时；
    - 参考反向只计 backward：前向图只构建一次，再用 retain_graph 反复求梯度，
      不再把参考前向的 ~30ms 固定开销算进反向；
    - 自定义前向 / 反向 / 端到端分别计时；
    - 大 shape 覆盖 50x50 / 128x128 / 200x200。
    """
    from oil_gas_ops_prospect.swap_align2nat import torch_swap_align2nat

    cases = [
        ((2, 4, 10, 10), 2),
        ((1, 16, 50, 50), 2),
        ((1, 64, 50, 50), 4),
        ((1, 16, 128, 128), 2),
        ((1, 16, 200, 200), 2),
    ]
    pad = -6.0
    torch.manual_seed(11)
    for shape, lam in cases:
        x = torch.randn(*shape, device="npu", dtype=torch.float32)
        out_shape = (shape[0], shape[1] * lam * lam, (shape[2] + lam - 1) // lam,
                     (shape[3] + lam - 1) // lam)
        grad_out = torch.randn(*out_shape, device="npu")

        # 参考反向：图只构建一次，反向计时不含参考前向。
        x_ref = x.detach().clone().requires_grad_(True)
        ref_out = torch_swap_align2nat(x_ref, lam, pad)
        ms_ref_fwd = bench_median(lambda: torch_swap_align2nat(x, lam, pad))
        ms_ref_bwd = bench_median(
            lambda: torch.autograd.grad(ref_out, x_ref, grad_out, retain_graph=True))
        ms_ref_e2e = bench_median(
            lambda: torch.autograd.grad(torch_swap_align2nat(x_ref, lam, pad), x_ref, grad_out))

        # 自定义算子：前向 / 反向 / 端到端。
        ms_fwd = bench_median(lambda: ext.swap_align2nat_forward(x, lam, pad))
        ms_bwd = bench_median(
            lambda: ext.swap_align2nat_backward(grad_out, lam, shape[0], shape[1], shape[2], shape[3]))

        def e2e() -> None:
            ext.swap_align2nat_forward(x, lam, pad)
            ext.swap_align2nat_backward(grad_out, lam, shape[0], shape[1], shape[2], shape[3])

        ms_e2e = bench_median(e2e)
        print(
            f"[perf] {shape} lambda={lam} "
            f"ref_fwd={ms_ref_fwd:.3f}ms asc_fwd={ms_fwd:.3f}ms speedup_fwd={ms_ref_fwd / ms_fwd:.2f}x "
            f"ref_bwd={ms_ref_bwd:.3f}ms asc_bwd={ms_bwd:.3f}ms speedup_bwd={ms_ref_bwd / ms_bwd:.2f}x "
            f"ref_e2e={ms_ref_e2e:.3f}ms asc_e2e={ms_e2e:.3f}ms speedup_e2e={ms_ref_e2e / ms_e2e:.2f}x"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--build-ext", action="store_true", help="先就地编译 swap_align2nat_npu 扩展")
    p.add_argument("--mode", choices=("all", "precision", "perf"), default="all")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.build_ext:
        build_ext()
    ext = load_extension()
    if ext is None:
        return 1
    torch.npu.set_device(0)
    errors: list[float] = []
    if args.mode in ("all", "precision"):
        errors = check_precision(ext, args.rtol)
        errors.extend(check_autograd())
        check_gradcheck()
        check_edges()
    if args.mode in ("all", "perf"):
        report_perf(ext)
    if args.mode != "perf" and errors and max(errors) > args.rtol:
        print(f"FAIL max_err={max(errors):.3e} > rtol={args.rtol}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
