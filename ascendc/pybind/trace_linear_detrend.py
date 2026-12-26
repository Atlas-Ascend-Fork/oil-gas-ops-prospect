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

"""Per-trace least-squares linear detrending."""

from __future__ import annotations
import importlib
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("trace_linear_detrend_npu")


def torch_trace_linear_detrend(x: torch.Tensor) -> torch.Tensor:
    t = x.shape[1]
    if t <= 2:
        return x * 0.0
    dtype = torch.float32 if x.device.type == "npu" else torch.float64
    u = torch.arange(t, dtype=dtype, device=x.device) - (t - 1) / 2
    xd = x.to(dtype)
    mean = xd.mean(1, keepdim=True)
    slope = (u[None, :] * xd).sum(1, keepdim=True) / (u * u).sum()
    return (xd - mean - slope * u[None, :]).float()


class _TraceLinearDetrendReference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch_trace_linear_detrend(x)

    @staticmethod
    def backward(ctx, grad_output):
        # The residual projection is self-adjoint.
        return torch_trace_linear_detrend(grad_output)


def trace_linear_detrend(x: torch.Tensor) -> torch.Tensor:
    mode = os.environ.get("OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL", "torch").strip().lower()
    if mode in ("ascendc", "auto") and getattr(x, "is_npu", False):
        # The extension calls torch::autograd::Function::apply and validates the input.
        return _ext().apply(x)
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.dim() != 2:
        raise TypeError("trace_linear_detrend requires float32 [B,T]")
    if x.size(0) < 1 or not 1 <= x.size(1) <= 2**24 or not x.is_contiguous():
        raise ValueError("trace_linear_detrend requires positive contiguous ND input")
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL={mode!r}")
    if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_LINEAR_DETREND") == "1":
        raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
    return _TraceLinearDetrendReference.apply(x)
