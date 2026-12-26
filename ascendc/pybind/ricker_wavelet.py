# SPDX-License-Identifier: Apache-2.0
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

"""Ricker wavelet generation."""

from __future__ import annotations
import importlib
import math
import os
from ctypes import c_float
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("ricker_wavelet_npu")


def _npu_phase(t: torch.Tensor, f: float, tc: float) -> torch.Tensor:
    # Valid phases can pair a very small frequency with a center outside
    # FP32 range, or vice versa. Rescale by exact powers of two so the
    # center, the multiplier and the time difference stay representable.
    if not math.isfinite(f) or f <= 0:
        raise ValueError("frequency must be positive and finite")
    step = 2.0 ** 100
    while f < 1.0 / step:
        t = t * (1.0 / step)
        tc /= step
        f *= step
    tiny = torch.finfo(torch.float32).tiny
    if f >= 1.0 and 0.0 < abs(tc) < tiny:
        # Normalize subnormal samples and the center together before subtraction.
        # With |pi * f * (t - tc)| <= 16, scaling by 2**100 is safe for f >= 1.
        t = t * step
        tc *= step
        f /= step
    high = c_float(tc).value if abs(tc) >= tiny else 0.0
    # Scale the low part in binary64 before it can underflow on the device.
    correction = (tc - high) * f
    delta = t - high
    while f > step:
        delta = delta * step
        f /= step
    return (delta * f - correction) * math.pi


def torch_ricker_wavelet(t: torch.Tensor, f: float, tc: float, amplitude: float = 1.0) -> torch.Tensor:
    if t.device.type == "npu":
        u = _npu_phase(t, float(f), float(tc))
    else:
        u = (t.double() - float(tc)) * float(f) * math.pi
    square = u.square()
    return (float(amplitude) * (1.0 - 2.0 * square) * torch.exp(-square)).float()


class _RickerWavelet(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, f, tc, amplitude, use_ascendc):
        if t.requires_grad:
            ctx.save_for_backward(t)
            ctx.attrs = (f, tc, amplitude,)
        if not use_ascendc:
            return torch_ricker_wavelet(t, f, tc, amplitude)
        return _ext().ricker_wavelet_forward(t, float(f), float(tc), float(amplitude))

    @staticmethod
    def backward(ctx, *grad_outputs):
        (t,) = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            output = torch_ricker_wavelet(t, *ctx.attrs)
            (grad,) = torch.autograd.grad(output, t, grad_outputs, create_graph=create_graph)
        return grad, None, None, None, None


def ricker_wavelet(t: torch.Tensor, f: float, tc: float, amplitude: float = 1.0) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.dim() != 1:
        raise TypeError("ricker_wavelet requires float32 [N]")
    if (
        t.numel() < 1
        or not t.is_contiguous()
        or not math.isfinite(f)
        or f <= 0
        or not math.isfinite(tc)
        or not math.isfinite(amplitude)
        or abs(amplitude) > 1e6
    ):
        raise ValueError("invalid ricker_wavelet input or attributes")
    mode = os.environ.get("OIL_GAS_OPS_RICKER_WAVELET_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_RICKER_WAVELET_IMPL={mode!r}")
    if mode == "torch" or t.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_RICKER_WAVELET") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _RickerWavelet.apply(t, f, tc, amplitude, False)
    return _RickerWavelet.apply(t, f, tc, amplitude, True)
