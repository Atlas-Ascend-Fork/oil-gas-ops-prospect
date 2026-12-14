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

"""Complex64Mul / Complex64MulGrad：复数进、复数出，对拍同设备 `u * v`。

标杆是同一张 NPU 上的 `u * v` 与 `gw * conj(v)`、`gw * conj(u)`。
四路 float 的 ComplexMul 只做共存探测，不作为本算子的标杆。

不设置 `ACLNN_CACHE_LIMIT`。性能数字是 PyTorch 默认 aclnn 缓存下的同卡对比。
精度模式设置 `OIL_GAS_OPS_COMPLEX64_MUL_GUARD=1`，检查 gu 与 gv 之间的哨兵没有被写到。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../../.."))
PYBIND_DIR = os.path.join(REPO_ROOT, "ascendc", "pybind")
sys.path.insert(0, PYBIND_DIR)

_spec = importlib.util.spec_from_file_location("local_pkg", os.path.join(REPO_ROOT, "scripts", "local_pkg.py"))
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.activate(REPO_ROOT)


def build_ext() -> None:
    """只编本算子和四路 float ComplexMul，避免把未打包的算子拉进同一次扩展编译。"""
    import subprocess

    env = os.environ.copy()
    env["OIL_GAS_OPS_ASCENDC_OPS"] = "complex64_mul complex64_mul_grad complex_mul complex_mul_grad"
    subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "ascendc", "pybind_setup.py"), "build_ext", "--inplace"],
        cwd=PYBIND_DIR,
        check=True,
        env=env,
    )


def _as_real_cpu(t: torch.Tensor) -> torch.Tensor:
    """先搬到 CPU 再 view_as_real。NPU 上对 complex 做 view_as_real 会读错布局。"""
    if t.device.type != "cpu":
        t = t.detach().cpu()
    else:
        t = t.detach()
    return torch.view_as_real(t).float()


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return float((_as_real_cpu(a) - _as_real_cpu(b)).abs().max())


def max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """max(|a-b|) / max(|b|)。空张量记 0。"""
    if a.numel() == 0:
        return 0.0
    diff = (_as_real_cpu(a) - _as_real_cpu(b)).abs()
    den = _as_real_cpu(b).abs().max().clamp_min(1e-30)
    return float(diff.max() / den)


def torch_fwd(u, v):
    return u * v


def torch_bwd(gw, u, v):
    return gw * torch.conj(v), gw * torch.conj(u)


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
    p.add_argument("--build-ext", action="store_true", help="先就地编译 complex64_mul_npu 扩展")
    p.add_argument("--mode", choices=("all", "precision", "perf"), default="all",
                   help="all=精度+性能；precision=只精度；perf=只性能")
    return p.parse_args(argv)


def load_extension():
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        print("[SKIP] torch_npu 不可用，本测试需要 NPU 环境")
        return None
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        print("[SKIP] 未检测到 NPU 设备；精度/性能对比必须在真实 910B 上运行")
        return None
    try:
        import complex64_mul_npu as ext
    except ImportError as exc:
        print(f"[FAIL] 无法导入 complex64_mul_npu 扩展（先跑 --build-ext）: {exc}")
        return None
    return ext


def rand_c64(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    # 910B 上 aclnnInplaceNormal 不支持 complex64，拆成两路 float 再合成。
    real = torch.randn(*shape, device=device, dtype=torch.float32)
    imag = torch.randn(*shape, device=device, dtype=torch.float32)
    return torch.complex(real, imag)


def make_inputs(shape: tuple[int, ...], device: torch.device):
    return rand_c64(shape, device), rand_c64(shape, device), rand_c64(shape, device)


def check_pair(name: str, got: torch.Tensor, ref: torch.Tensor) -> float:
    abs_err = max_abs(got, ref)
    rel = max_rel(got, ref)
    print(f"[prec] {name} max_abs={abs_err:.3e} max_rel={rel:.3e}")
    return rel


def check_accuracy(ext, tensors, shape) -> list[float]:
    u, v, gw = tensors
    if u.numel() > 0:
        for _ in range(2):
            ext.complex64_mul_forward(u, v)
            ext.complex64_mul_backward(gw, u, v)
        torch.npu.synchronize()
        u, v, gw = (t.detach().clone().contiguous() for t in (u, v, gw))

    tag = _shape_tag(shape)
    # 精度标杆用 CPU。NPU 上 complex 的 view 在第一次 materialize 时会把对的结果读错。
    cpu_u = u.detach().cpu() if u.numel() else u.detach()
    cpu_v = v.detach().cpu() if v.numel() else v.detach()
    cpu_gw = gw.detach().cpu() if gw.numel() else gw.detach()
    w_ref = cpu_u * cpu_v
    w_got = ext.complex64_mul_forward(u, v)
    torch.npu.synchronize()
    errs = [check_pair(f"fwd {tag}", w_got, w_ref)]

    ref_gu = cpu_gw * torch.conj(cpu_v)
    ref_gv = cpu_gw * torch.conj(cpu_u)
    got_gu, got_gv = ext.complex64_mul_backward(gw, u, v)
    torch.npu.synchronize()
    errs.append(check_pair(f"bwd-u {tag}", got_gu, ref_gu))
    errs.append(check_pair(f"bwd-v {tag}", got_gv, ref_gv))
    return errs


# 精度：空、最小、非 64 对齐、一拍 SIMD 边界，以及和 ComplexMul 报告对齐的代表形态。
PRECISION_SHAPES = (
    (0,),
    (2, 0, 4),
    (1,),
    (7,),
    (8,),
    (63,),
    (64,),
    (65,),
    (4, 1024),
    (1, 1, 32, 32, 32),
    (1, 1, 96, 160, 160),
    (1, 1, 192, 320, 320),
)

# 性能标杆与精度用同一组代表形态。标杆是同设备 `u * v`，不是四路 float ComplexMul。
PERF_SHAPES = (
    (4, 1024),
    (1, 1, 32, 32, 32),
    (1, 1, 96, 160, 160),
    (1, 1, 192, 320, 320),
)

MEMORY_SHAPES = (
    (4, 1024),
    (1, 1, 192, 320, 320),
)


def _shape_tag(shape: tuple[int, ...]) -> str:
    return "[" + ",".join(str(x) for x in shape) + "]"


def report_perf(ext, tensors, shape: tuple[int, ...]) -> None:
    """标杆是同设备 `u * v` / `gw * conj(*)`，预热 5 次、计时 20 次取均值。"""
    u, v, gw = tensors
    ms_t = bench(lambda: torch_fwd(u, v))
    ms_c = bench(lambda: ext.complex64_mul_forward(u, v))
    ms_tb = bench(lambda: torch_bwd(gw, u, v))
    ms_cb = bench(lambda: ext.complex64_mul_backward(gw, u, v))
    tag = _shape_tag(shape)
    print(f"[perf] fwd {tag} torch={ms_t:.3f}ms ascendc={ms_c:.3f}ms speedup={ms_t / ms_c:.3f}x")
    print(f"[perf] bwd {tag} torch={ms_tb:.3f}ms ascendc={ms_cb:.3f}ms speedup={ms_tb / ms_cb:.3f}x")


def _peak_mb(fn) -> float:
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    fn()
    torch.npu.synchronize()
    return torch.npu.max_memory_allocated() / (1024 ** 2)


def report_memory(ext, tensors, shape: tuple[int, ...]) -> None:
    """输入已经分配。峰值是这次调用期间的 max_memory_allocated，含输入和输出。"""
    u, v, gw = tensors
    tag = _shape_tag(shape)
    fwd_ref = _peak_mb(lambda: torch_fwd(u, v))
    fwd_op = _peak_mb(lambda: ext.complex64_mul_forward(u, v))
    bwd_ref = _peak_mb(lambda: torch_bwd(gw, u, v))
    bwd_op = _peak_mb(lambda: ext.complex64_mul_backward(gw, u, v))
    print(f"[mem] fwd {tag} torch={fwd_ref:.1f}MB ascendc={fwd_op:.1f}MB")
    print(f"[mem] bwd {tag} torch={bwd_ref:.1f}MB ascendc={bwd_op:.1f}MB")


def check_autograd(tensors, tag: str) -> list[float]:
    os.environ["OIL_GAS_OPS_COMPLEX64_MUL_IMPL"] = "ascendc"
    os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL"] = "1"

    from oil_gas_ops_prospect.complex64_mul import complex64_mul

    u, v, gw = tensors
    cpu_u, cpu_v, cpu_gw = u.detach().cpu(), v.detach().cpu(), gw.detach().cpu()
    ref_gu = cpu_gw * torch.conj(cpu_v)
    ref_gv = cpu_gw * torch.conj(cpu_u)
    leaves = [t.detach().requires_grad_(True) for t in (u, v)]
    w = complex64_mul(*leaves)
    torch.autograd.backward(w, gw)
    errs = [
        check_pair(f"autograd-u {tag}", leaves[0].grad, ref_gu),
        check_pair(f"autograd-v {tag}", leaves[1].grad, ref_gv),
    ]
    return errs


def check_noncontiguous(device: torch.device) -> float:
    os.environ["OIL_GAS_OPS_COMPLEX64_MUL_IMPL"] = "ascendc"
    os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL"] = "1"
    from oil_gas_ops_prospect.complex64_mul import complex64_mul

    u = rand_c64((8, 16), device)[:, ::2]
    v = rand_c64((8, 16), device)[:, ::2]
    if u.is_contiguous() or v.is_contiguous():
        raise RuntimeError("expected a non-contiguous complex64 view")
    cpu_u, cpu_v = u.detach().cpu(), v.detach().cpu()
    got = complex64_mul(u, v)
    torch.npu.synchronize()
    return check_pair("fwd noncontiguous [8,8]", got, cpu_u * cpu_v)


def check_shape_change(ext, device: torch.device) -> list[float]:
    """同一进程里交替 (1,) 和 (7,)。换 shape 不能 abort，也不能偶发大误差。"""
    errs: list[float] = []
    for i in range(20):
        shape = (1,) if i % 2 == 0 else (7,)
        errs.extend(check_accuracy(ext, make_inputs(shape, device), shape))
    print(f"[prec] shape-change (1,)/(7,) rounds=20 max_rel={max(errs):.3e}")
    return errs


def check_rejects(ext, device: torch.device) -> None:
    u = rand_c64((4,), device)
    v = rand_c64((8,), device)
    try:
        ext.complex64_mul_forward(u, v)
    except Exception as exc:
        print(f"[reject] shape mismatch {type(exc).__name__}")
    else:
        raise RuntimeError("shape mismatch was accepted")
    real = torch.randn(4, device=device)
    try:
        ext.complex64_mul_forward(real, real)
    except Exception as exc:
        print(f"[reject] float32 {type(exc).__name__}")
    else:
        raise RuntimeError("float32 was accepted")


def check_split_complex_mul_still_runs(device: torch.device) -> None:
    """四路 float ComplexMul 是另一条入口。能导入时确认它仍对得上自己的公式。"""
    try:
        import complex_mul_npu as ext4
    except ImportError:
        print("[coexist] complex_mul_npu 未安装，跳过四路 float 探测")
        return
    n = 128
    ur, ui, vr, vi = (torch.randn(n, device=device, dtype=torch.float32) for _ in range(4))
    wr, wi = ext4.complex_mul_forward(ur, ui, vr, vi)
    torch.npu.synchronize()
    ref_r = ur * vr - ui * vi
    ref_i = ur * vi + ui * vr
    rel_r = float((wr - ref_r).abs().max() / ref_r.abs().max().clamp_min(1e-30))
    rel_i = float((wi - ref_i).abs().max() / ref_i.abs().max().clamp_min(1e-30))
    rel = max(rel_r, rel_i)
    print(f"[coexist] complex_mul fwd max_rel={rel:.3e}")
    if rel > 1e-5:
        raise RuntimeError(f"split ComplexMul drifted, max_rel={rel:.3e}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.build_ext:
        build_ext()

    ext = load_extension()
    if ext is None:
        return 1

    device = torch.device("npu:0")
    torch.npu.set_device(0)
    errs: list[float] = []
    if args.mode in ("all", "precision"):
        os.environ["OIL_GAS_OPS_COMPLEX64_MUL_GUARD"] = "1"
        shapes = list(PRECISION_SHAPES)
        extra = tuple(args.shape)
        if extra not in shapes:
            shapes.append(extra)
        for shape in shapes:
            errs.extend(check_accuracy(ext, make_inputs(shape, device), shape))
        for shape in ((65,), (4, 1024)):
            errs.extend(check_autograd(make_inputs(shape, device), _shape_tag(shape)))
        errs.append(check_noncontiguous(device))
        errs.extend(check_shape_change(ext, device))
        check_rejects(ext, device)
        check_split_complex_mul_still_runs(device)
        os.environ.pop("OIL_GAS_OPS_COMPLEX64_MUL_GUARD", None)
    if args.mode in ("all", "perf"):
        for shape in PERF_SHAPES:
            report_perf(ext, make_inputs(shape, device), shape)
        for shape in MEMORY_SHAPES:
            report_memory(ext, make_inputs(shape, device), shape)

    if args.mode != "perf" and errs and max(errs) > args.rtol:
        print(f"FAIL max_rel_err={max(errs):.3e} > rtol={args.rtol}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
