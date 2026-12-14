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

"""Complex64Mul / Complex64MulGrad：两个 complex64 张量逐点乘（含反向）。

NPU 上 complex64 按 [r,i,r,i,...] 交错存放。AscendC 整段连续搬入 UB 后再拆分量，
计算与四路 float ComplexMul 相同。

环境变量：
- ``OIL_GAS_OPS_COMPLEX64_MUL_IMPL=torch|ascendc|auto``（默认 torch）
- ``OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL=1`` 强制要求自定义算子
"""

from __future__ import annotations

import importlib
import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _load_extension():
    return importlib.import_module("complex64_mul_npu")


def _require_custom() -> bool:
    return os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL", "0") == "1"


def _impl() -> str:
    return os.environ.get("OIL_GAS_OPS_COMPLEX64_MUL_IMPL", "torch").strip().lower()


def _is_npu(x: torch.Tensor) -> bool:
    return x.device.type == "npu"


def torch_complex64_mul(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return u * v


def torch_complex64_mul_grad(
    gw: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return gw * torch.conj(v), gw * torch.conj(u)


def _ascendc_forward(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return _load_extension().complex64_mul_forward(u.contiguous(), v.contiguous())


def _ascendc_backward(gw: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
    return _load_extension().complex64_mul_backward(gw.contiguous(), u.contiguous(), v.contiguous())


class _Complex64MulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, v, use_ascendc: bool):
        ctx.use_ascendc = bool(use_ascendc)
        ctx.save_for_backward(u, v)
        if use_ascendc:
            try:
                return _ascendc_forward(u, v)
            except Exception:
                if _require_custom():
                    raise
                return torch_complex64_mul(u, v)
        return torch_complex64_mul(u, v)

    @staticmethod
    def backward(ctx, gw):
        u, v = ctx.saved_tensors
        if ctx.use_ascendc:
            try:
                gu, gv = _ascendc_backward(gw, u, v)
                return gu, gv, None
            except Exception:
                if _require_custom():
                    raise
        gu, gv = torch_complex64_mul_grad(gw, u, v)
        return gu, gv, None


def complex64_mul(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """两个 complex64 逐点乘；NPU 且 IMPL=ascendc/auto 时走融合算子。"""
    impl = _impl()
    use_ascendc = impl in ("ascendc", "auto") and _is_npu(u)
    if impl == "ascendc" and not _is_npu(u) and _require_custom():
        raise RuntimeError("OIL_GAS_OPS_COMPLEX64_MUL_IMPL=ascendc requires NPU tensors")
    if use_ascendc or impl == "ascendc":
        return _Complex64MulFn.apply(u, v, True)
    return _Complex64MulFn.apply(u, v, False)
