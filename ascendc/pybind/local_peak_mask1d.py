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

"""Strict local peak mask for one-dimensional traces."""

from __future__ import annotations
import importlib
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("local_peak_mask1d_npu")


def torch_local_peak_mask1d(x: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(x, dtype=torch.bool)
    if x.shape[1] >= 3:
        mask[:, 1:-1] = (x[:, 1:-1] > x[:, :-2]) & (x[:, 1:-1] > x[:, 2:])
    return mask


class _LocalPeakMask1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, use_ascendc):
        result = _ext().local_peak_mask1d_forward(x) if use_ascendc else torch_local_peak_mask1d(x)
        if x.requires_grad:
            ctx.mark_non_differentiable(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        return None, None


def local_peak_mask1d(x: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.dim() != 2:
        raise TypeError("local_peak_mask1d requires a float32 [B,T] tensor")
    if x.size(0) < 1 or x.size(1) < 1 or not x.is_contiguous():
        raise ValueError("local_peak_mask1d requires positive contiguous ND input")
    mode = os.environ.get("OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL={mode!r}")
    if mode == "torch" or x.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_LOCAL_PEAK_MASK1D") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _LocalPeakMask1d.apply(x, False)
    return _LocalPeakMask1d.apply(x, True)
