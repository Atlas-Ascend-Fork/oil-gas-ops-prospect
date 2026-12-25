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

"""ComplexMul / ComplexMulGrad 精度与性能微基准。"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import _aclnn_cache  # noqa: F401
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# 仓库根：tests/ascendc/complex_mul -> 上三层
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../../.."))
# pybind 封装是算子交付件的一部分，就地编译产物落在 ascendc/pybind/。
PYBIND_DIR = os.path.join(REPO_ROOT, "ascendc", "pybind")
sys.path.insert(0, PYBIND_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "ascendc"))

_spec = importlib.util.spec_from_file_location("local_pkg", os.path.join(REPO_ROOT, "scripts", "local_pkg.py"))
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.activate(REPO_ROOT)


def build_ext() -> None:
    """就地编译 complex_mul_npu pybind 扩展（前置条件：已安装 OPP 包）。"""
    import subprocess

    subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "ascendc", "pybind_setup.py"), "build_ext", "--inplace"],
        cwd=PYBIND_DIR,
        check=True,
    )


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a64 = a.detach().float().cpu()
    b64 = b.detach().float().cpu()
    num = torch.linalg.norm((a64 - b64).reshape(-1))
    den = torch.linalg.norm(a64.reshape(-1)).clamp_min(1e-30)
    return float(num / den)


def torch_fwd(ur, ui, vr, vi):
    return ur * vr - ui * vi, ur * vi + ui * vr


def torch_bwd(gwr, gwi, ur, ui, vr, vi):
    gur = gwr * vr + gwi * vi
    gui = -gwr * vi + gwi * vr
    gvr = gwr * ur + gwi * ui
    gvi = -gwr * ui + gwi * ur
    return gur, gui, gvr, gvi


def bench(fn, n_warm=5, n_iter=20):
    for _ in range(n_warm):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / n_iter * 1e3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", type=int, nargs="+", default=[1, 1, 192, 320, 320])
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--build-ext", action="store_true", help="先就地编译 complex_mul_npu 扩展")
    p.add_argument("--mode", choices=("all", "precision", "perf"), default="all",
                   help="all=精度+性能；precision=只精度；perf=只性能")
    return p.parse_args(argv)


def grad_supported() -> bool:
    """A3 当前只交付 ComplexMul；官方精度脚本在该机型上只跑前向。"""
    try:
        from scripts.config import operators_for_soc, resolve_default_soc
    except Exception:
        return True
    allowed = operators_for_soc(resolve_default_soc())
    return allowed is None or "complex_mul_grad" in allowed


def load_extension():
    """导入 NPU 扩展；缺少 NPU 环境或扩展时返回 None（调用方跳过）。"""
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        print("[SKIP] torch_npu 不可用，本测试需要 NPU 环境")
        return None
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        print("[SKIP] 未检测到 NPU 设备；精度/性能对比必须在目标 NPU 上运行")
        return None
    try:
        import complex_mul_npu as ext
    except ImportError as exc:
        print(f"[FAIL] 无法导入 complex_mul_npu 扩展（先跑 --build-ext）: {exc}")
        return None
    return ext


def make_inputs(shape: tuple[int, ...], device: torch.device):
    """(ur, ui, vr, vi, gwr, gwi)：全部同 shape 的 float32 随机张量。"""
    ur = torch.randn(*shape, device=device, dtype=torch.float32)
    return (ur, *(torch.randn_like(ur) for _ in range(5)))


def check_repeated_forward(ext, device) -> None:
    """连续生成输入并立即下发 ACL，覆盖 torch_npu 队列尚未提交的情形。"""
    for _ in range(32):
        inputs = tuple(torch.randn(8, 64, device=device, dtype=torch.float32) for _ in range(4))
        wr, wi = ext.complex_mul_forward(*inputs)
        ref_wr, ref_wi = torch_fwd(*inputs)
        torch.testing.assert_close(wr, ref_wr)
        torch.testing.assert_close(wi, ref_wi)
    print("[fwd] repeated 8x64: 32 calls passed")


def check_accuracy(ext, tensors, shape) -> list[float]:
    """自定义算子 vs torch 闭式解的相对误差（前向 2 项 + 反向 4 项）。"""
    ur, ui, vr, vi, gwr, gwi = tensors

    run_bwd = grad_supported()
    # 910B 上 warmup 后要换新缓冲，否则可能写到旧指针。
    if run_bwd:
        warmup_outs = []
        for _ in range(2):
            warmup_outs.append(ext.complex_mul_forward(ur, ui, vr, vi))
            warmup_outs.append(ext.complex_mul_backward(gwr, gwi, ur, ui, vr, vi))
        torch.npu.synchronize()
        del warmup_outs
        ur, ui, vr, vi, gwr, gwi = (x.detach().clone().contiguous() for x in (ur, ui, vr, vi, gwr, gwi))

    wr_t, wi_t = torch_fwd(ur, ui, vr, vi)
    wr_c, wi_c = ext.complex_mul_forward(ur, ui, vr, vi)
    torch.npu.synchronize()
    e_wr = rel_err(wr_t, wr_c)
    e_wi = rel_err(wi_t, wi_c)
    print(f"[fwd] shape={shape} rel_err wr={e_wr:.3e} wi={e_wi:.3e}")
    if not run_bwd:
        print("[bwd] skip: ComplexMulGrad is not in the current SOC operator list")
        return [e_wr, e_wi]

    ref_bwd = torch_bwd(gwr, gwi, ur, ui, vr, vi)
    got_bwd = ext.complex_mul_backward(gwr, gwi, ur, ui, vr, vi)
    torch.npu.synchronize()
    errs = {
        name: rel_err(ref, got)
        for name, ref, got in zip(("gur", "gui", "gvr", "gvi"), ref_bwd, got_bwd)
    }
    print("[bwd] rel_err " + " ".join(f"{k}={v:.3e}" for k, v in errs.items()))
    return [e_wr, e_wi, *errs.values()]


# 与 community/master 开源报告 5.3 代表形态对齐。
PERF_SHAPES = (
    (4, 1024),
    (1, 1, 32, 32, 32),
    (1, 1, 96, 160, 160),
    (1, 1, 192, 320, 320),
)


def _shape_tag(shape: tuple[int, ...]) -> str:
    return "[" + ",".join(str(x) for x in shape) + "]"


def report_perf(ext, tensors, shape: tuple[int, ...]) -> None:
    ur, ui, vr, vi, gwr, gwi = tensors
    ms_t = bench(lambda: torch_fwd(ur, ui, vr, vi))
    ms_c = bench(lambda: ext.complex_mul_forward(ur, ui, vr, vi))
    tag = _shape_tag(shape)
    print(f"[perf] fwd {tag} torch={ms_t:.3f}ms ascendc={ms_c:.3f}ms speedup={ms_t/ms_c:.3f}x")
    if not grad_supported():
        print(f"[perf] bwd {tag} skip: ComplexMulGrad is not in the current SOC operator list")
        return
    ms_tb = bench(lambda: torch_bwd(gwr, gwi, ur, ui, vr, vi))
    ms_cb = bench(lambda: ext.complex_mul_backward(gwr, gwi, ur, ui, vr, vi))
    print(f"[perf] bwd {tag} torch={ms_tb:.3f}ms ascendc={ms_cb:.3f}ms speedup={ms_tb/ms_cb:.3f}x")


def check_autograd(tensors) -> list[float]:
    """经 autograd 封装再对一遍，验证 Function 的接线（强制走自定义算子）。"""
    os.environ["OIL_GAS_OPS_COMPLEX_MUL_IMPL"] = "ascendc"
    os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL"] = "1"

    from oil_gas_ops_prospect.complex_mul import complex_mul

    ur, ui, vr, vi, gwr, gwi = tensors
    ref_bwd = torch_bwd(gwr, gwi, ur, ui, vr, vi)
    try:
        torch.npu.empty_cache()
    except Exception:
        pass
    leaves = [t.detach().requires_grad_(True) for t in (ur, ui, vr, vi)]
    wr2, wi2 = complex_mul(*leaves)
    torch.autograd.backward((wr2, wi2), (gwr, gwi))
    errs = []
    parts = []
    for name, ref, leaf in zip(("gur", "gui", "gvr", "gvi"), ref_bwd, leaves):
        if leaf.grad is None:
            raise RuntimeError(f"autograd missing grad for {name}")
        err = rel_err(ref, leaf.grad)
        errs.append(err)
        parts.append(f"{name}={err:.3e}")
    print(f"[autograd] {' '.join(parts)}")
    return errs


def check_autograd_alias(tensors) -> list[float]:
    """前向输出必须互不共享 storage：写一路不能污染另一路。

    C++ 侧把两路输出写进同一块 packed 缓冲，封装层需在返回前 clone 断开别名。
    若被误删，PyTorch 会在下游原地写时报
    ``Output 0 ... is a view and is being modified inplace``。
    """
    os.environ["OIL_GAS_OPS_COMPLEX_MUL_IMPL"] = "ascendc"
    os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL"] = "1"

    from oil_gas_ops_prospect.complex_mul import complex_mul

    ur, ui, vr, vi, _, _ = tensors
    wr, wi = complex_mul(
        *(t.detach().requires_grad_(True) for t in (ur, ui, vr, vi))
    )
    shared = wr.untyped_storage().data_ptr() == wi.untyped_storage().data_ptr()
    if shared:
        raise RuntimeError("complex_mul forward 的两路输出共享 storage")

    before = wi.detach().clone()
    wr.detach().add_(1.0)
    torch.npu.synchronize()
    if not torch.equal(wi.detach(), before):
        raise RuntimeError("写 wr 污染了 wi：输出别名未断开")

    # 反向必须能处理「两路 grad 互为同一 view」的调用形态。
    leaves = [t.detach().requires_grad_(True) for t in (ur, ui, vr, vi)]
    wr2, wi2 = complex_mul(*leaves)
    torch.autograd.backward((wr2, wi2), (torch.ones_like(wr2), torch.ones_like(wi2)))
    torch.npu.synchronize()
    missing = [n for n, t in zip(("gur", "gui", "gvr", "gvi"), leaves) if t.grad is None]
    if missing:
        raise RuntimeError(f"autograd missing grad for {missing}")
    if not all(torch.isfinite(t.grad).all() for t in leaves):
        raise RuntimeError("autograd 产生了非有限梯度")

    print("[autograd] 输出别名已断开，反向梯度有限")
    return [0.0]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.build_ext:
        build_ext()

    ext = load_extension()
    if ext is None:
        return 1

    device = torch.device("npu:0")
    torch.npu.set_device(0)
    shape = tuple(args.shape)
    tensors = make_inputs(shape, device)

    errs: list[float] = []
    if args.mode in ("all", "precision"):
        check_repeated_forward(ext, device)
        errs = check_accuracy(ext, tensors, shape)
        if grad_supported():
            errs.extend(check_autograd(tensors))
            errs.extend(check_autograd_alias(tensors))
        else:
            print("[autograd] skip: ComplexMulGrad is not in the current SOC operator list")
    if args.mode in ("all", "perf"):
        for perf_shape in PERF_SHAPES:
            report_perf(ext, make_inputs(perf_shape, device), perf_shape)

    if args.mode != "perf" and errs and max(errs) > args.rtol:
        print(f"FAIL max_rel_err={max(errs):.3e} > rtol={args.rtol}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
