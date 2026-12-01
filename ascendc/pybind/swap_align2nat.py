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

"""SwapAlign2Nat：detectron2 TensorMask 的 NPU 版本（含反向）。

语义对齐 detectron2
`projects/TensorMask/tensormask/layers/csrc/SwapAlign2Nat/SwapAlign2Nat_cuda.cu`：

    X [N,C,H,W], C=V*U, V==U -> Y [N,V'*U',H',W']
    V'=lambda*V, U'=lambda*U, H'=ceil(H/lambda), W'=ceil(W/lambda)

环境变量：
- ``OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL=torch|ascendc|auto``（默认 auto）
- ``OIL_GAS_OPS_REQUIRE_ASCENDC_SWAP_ALIGN2NAT=1`` 强制要求自定义算子
"""

from __future__ import annotations

import importlib
import math
import os
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


@lru_cache(maxsize=1)
def _load_extension():
    return importlib.import_module("swap_align2nat_npu")


def _require_custom() -> bool:
    return os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_SWAP_ALIGN2NAT", "0") == "1"


def _impl() -> str:
    return os.environ.get("OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL", "auto").strip().lower()


def _is_npu(x: torch.Tensor) -> bool:
    return x.device.type == "npu"


def _validate(x: torch.Tensor, lambda_val: int) -> tuple[int, int, int, int, int]:
    if x.dim() != 4:
        raise ValueError(f"x must be 4D, got {tuple(x.shape)}")
    if lambda_val < 1:
        raise ValueError(f"lambda_val must be >= 1, got {lambda_val}")
    n, c, h, w = x.shape
    v = int(math.isqrt(int(c)))
    if v * v != c:
        raise ValueError(f"channels must be a perfect square, got C={c}")
    return n, c, h, w, v


def torch_swap_align2nat(x: torch.Tensor, lambda_val: int, pad_val: float = -6.0) -> torch.Tensor:
    """纯 PyTorch 参考实现，向量化 16 点四维线性插值。"""
    n, c, h, w, v = _validate(x, lambda_val)
    u = v
    vout = lambda_val * v
    uout = lambda_val * u
    hout = (h + lambda_val - 1) // lambda_val if h > 0 else 0
    wout = (w + lambda_val - 1) // lambda_val if w > 0 else 0
    if vout * uout * hout * wout == 0:
        return x.new_zeros((n, vout * uout, hout, wout))

    dtype = x.dtype
    device = x.device
    lam = float(lambda_val)

    xcoord = torch.arange(wout, device=device, dtype=dtype)
    ycoord = torch.arange(hout, device=device, dtype=dtype)
    ucoord = torch.arange(uout, device=device, dtype=dtype)
    vcoord = torch.arange(vout, device=device, dtype=dtype)

    ox = xcoord[None, None, None, :] * lam + ucoord[None, :, None, None] - uout / 2.0 + 0.5
    oy = ycoord[None, None, :, None] * lam + vcoord[:, None, None, None] - vout / 2.0 + 0.5
    ou = (ucoord[None, :, None, None] + 0.5) / lam - 0.5
    ov = (vcoord[:, None, None, None] + 0.5) / lam - 0.5

    xf = torch.floor(ox).long()
    xc = torch.ceil(ox).long()
    xwc = ox - xf.to(dtype)
    xwf = 1.0 - xwc
    yf = torch.floor(oy).long()
    yc = torch.ceil(oy).long()
    ywc = oy - yf.to(dtype)
    ywf = 1.0 - ywc
    uf = torch.floor(ou).long()
    uc = torch.ceil(ou).long()
    uwc = ou - uf.to(dtype)
    uwf = 1.0 - uwc
    vf = torch.floor(ov).long()
    vc = torch.ceil(ov).long()
    vwc = ov - vf.to(dtype)
    vwf = 1.0 - vwc

    # [N,V,U,H,W] -> pad V/U/H/W 各 1，越界值写 pad_val。
    padded = F.pad(x.view(n, v, u, h, w), (1, 1, 1, 1, 1, 1, 1, 1), mode="constant", value=float(pad_val))

    def gather(vidx: torch.Tensor, uidx: torch.Tensor, yidx: torch.Tensor, xidx: torch.Tensor) -> torch.Tensor:
        vc_idx = vidx.clamp(-1, v) + 1
        uc_idx = uidx.clamp(-1, u) + 1
        yc_idx = yidx.clamp(-1, h) + 1
        xc_idx = xidx.clamp(-1, w) + 1
        value = padded[:, vc_idx, uc_idx, yc_idx, xc_idx]
        valid = (
            (vidx >= 0)
            & (vidx < v)
            & (uidx >= 0)
            & (uidx < u)
            & (yidx >= 0)
            & (yidx < h)
            & (xidx >= 0)
            & (xidx < w)
        )
        return torch.where(valid, value, torch.full_like(value, float(pad_val)))

    y_idx = (yf, yc)
    x_idx = (xf, xc)
    v_idx = (vf, vc)
    u_idx = (uf, uc)
    y_w = (ywf, ywc)
    x_w = (xwf, xwc)
    v_w = (vwf, vwc)
    u_w = (uwf, uwc)

    out = torch.zeros((n, vout, uout, hout, wout), device=device, dtype=dtype)
    for a in range(2):
        for b in range(2):
            for d in range(2):
                for e in range(2):
                    weight = y_w[a] * x_w[b] * v_w[d] * u_w[e]
                    out = out + weight * gather(v_idx[d], u_idx[e], y_idx[a], x_idx[b])
    return out.reshape(n, vout * uout, hout, wout)


def _ascendc_forward(x, lambda_val, pad_val):
    ext = _load_extension()
    return ext.swap_align2nat_forward(x.contiguous(), int(lambda_val), float(pad_val))


def _ascendc_backward(grad_output, lambda_val, n, c, h, w):
    ext = _load_extension()
    return ext.swap_align2nat_backward(grad_output.contiguous(), int(lambda_val), n, c, h, w)


class _SwapAlign2NatFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_val, pad_val, use_ascendc: bool):
        ctx.lambda_val = int(lambda_val)
        ctx.pad_val = float(pad_val)
        ctx.input_shape = tuple(x.shape)
        ctx.use_ascendc = bool(use_ascendc)
        ctx.save_for_backward(x)
        if use_ascendc:
            try:
                return _ascendc_forward(x, lambda_val, pad_val)
            except Exception:
                if _require_custom():
                    raise
        return torch_swap_align2nat(x, lambda_val, pad_val)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        n, c, h, w = ctx.input_shape
        if ctx.use_ascendc:
            try:
                grad_input = _ascendc_backward(grad_output, ctx.lambda_val, n, c, h, w)
                return grad_input, None, None, None
            except Exception:
                if _require_custom():
                    raise

        inp = x.detach().requires_grad_(True)
        out = torch_swap_align2nat(inp, ctx.lambda_val, ctx.pad_val)
        (grad_input,) = torch.autograd.grad(out, inp, grad_output)
        return grad_input, None, None, None


def swap_align2nat(x: torch.Tensor, lambda_val: int, pad_val: float = -6.0) -> torch.Tensor:
    """TensorMask SwapAlign2Nat。NPU + auto/ascendc 时走 AscendC 融合算子，否则走 torch 参考。"""
    _validate(x, int(lambda_val))
    orig_dtype = x.dtype
    if orig_dtype == torch.float16:
        x = x.float()
    impl = _impl()
    use_ascendc = impl in ("ascendc", "auto") and _is_npu(x) and x.dtype == torch.float32
    if impl == "ascendc" and not _is_npu(x) and _require_custom():
        raise RuntimeError("OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL=ascendc requires NPU tensors")

    out = _SwapAlign2NatFn.apply(x, int(lambda_val), float(pad_val), use_ascendc)
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out


class SwapAlign2Nat(nn.Module):
    """detectron2 TensorMask `SwapAlign2Nat` 的等价模块。"""

    def __init__(self, lambda_val, pad_val=-6.0):
        super().__init__()
        self.lambda_val = int(lambda_val)
        self.pad_val = float(pad_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swap_align2nat(x, self.lambda_val, self.pad_val)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lambda_val={self.lambda_val}, pad_val={self.pad_val})"
