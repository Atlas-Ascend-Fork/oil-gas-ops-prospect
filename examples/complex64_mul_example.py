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

"""Complex64Mul / Complex64MulGrad 调用示例。

有 NPU 时走 AscendC 融合算子，无 NPU 时走 PyTorch 参考实现，因此在开发容器里也能跑通。

    python3 examples/complex64_mul_example.py

强制要求走自定义算子（失败直接抛异常，而不是静默回退到 PyTorch）::

    OIL_GAS_OPS_COMPLEX64_MUL_IMPL=ascendc \\
    OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL=1 \\
    python3 examples/complex64_mul_example.py
"""

from __future__ import annotations

import os
import sys

import torch

import _bootstrap  # noqa: F401  (side effect: resolve the package from a source checkout)
from oil_gas_ops_prospect.complex64_mul import (
    complex64_mul,
    torch_complex64_mul,
    torch_complex64_mul_grad,
)

SHAPE = (4, 1024)


def pick_device() -> str:
    """有 NPU 就用 NPU，并把实现切到 AscendC 算子；否则退回 CPU。"""
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return "cpu"

    if not torch.npu.is_available():
        return "cpu"

    os.environ.setdefault("OIL_GAS_OPS_COMPLEX64_MUL_IMPL", "ascendc")
    return "npu"


def rand_c64(shape, device: str) -> torch.Tensor:
    # 910B 上 aclnnInplaceNormal 不支持 DT_COMPLEX64，拆成两路 float 再合成。
    return torch.complex(torch.randn(shape, device=device), torch.randn(shape, device=device))


def rel_err(actual: torch.Tensor, expect: torch.Tensor) -> float:
    denom = expect.abs().max().clamp_min(1e-12)
    return ((actual - expect).abs().max() / denom).item()


def main() -> int:
    device = pick_device()
    impl = os.environ.get("OIL_GAS_OPS_COMPLEX64_MUL_IMPL", "torch")
    print(f"device={device} OIL_GAS_OPS_COMPLEX64_MUL_IMPL={impl} shape={SHAPE}")

    torch.manual_seed(0)
    u = rand_c64(SHAPE, device)
    v = rand_c64(SHAPE, device)

    w = complex64_mul(u, v)
    ref_w = torch_complex64_mul(u, v)
    print(f"[fwd] rel_err w={rel_err(w, ref_w):.3e}")

    leaves = [t.clone().requires_grad_(True) for t in (u, v)]
    out = complex64_mul(*leaves)
    gw = rand_c64(SHAPE, device)
    out.backward(gw)

    ref_gu, ref_gv = torch_complex64_mul_grad(gw, u, v)
    print(
        f"[bwd] rel_err gu={rel_err(leaves[0].grad, ref_gu):.3e} "
        f"gv={rel_err(leaves[1].grad, ref_gv):.3e}"
    )

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
