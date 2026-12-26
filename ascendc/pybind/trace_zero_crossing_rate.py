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

"""Trace-wise sign transition rate."""

from __future__ import annotations
import importlib
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("trace_zero_crossing_rate_npu")


def torch_trace_zero_crossing_rate(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 1:
        return torch.zeros((x.shape[0],), dtype=torch.float32, device=x.device)
    return (x[:, 1:].lt(0) != x[:, :-1].lt(0)).sum(1).float() / (x.shape[1] - 1)


class _TraceZeroCrossingRateReference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        result = torch_trace_zero_crossing_rate(x)
        ctx.mark_non_differentiable(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        return None


def trace_zero_crossing_rate(x: torch.Tensor) -> torch.Tensor:
    mode = os.environ.get("OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL", "torch").strip().lower()
    if mode in ("ascendc", "auto") and getattr(x, "is_npu", False):
        # The extension calls torch::autograd::Function::apply and validates the input.
        return _ext().apply(x)
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.dim() != 2:
        raise TypeError("trace_zero_crossing_rate requires float32 [B,T]")
    if x.size(0) < 1 or x.size(1) < 1 or not x.is_contiguous():
        raise ValueError("trace_zero_crossing_rate requires positive contiguous ND input")
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL={mode!r}")
    if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_ZERO_CROSSING_RATE") == "1":
        raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
    return _TraceZeroCrossingRateReference.apply(x)
