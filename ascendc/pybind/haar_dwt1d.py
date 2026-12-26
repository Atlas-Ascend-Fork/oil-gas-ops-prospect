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

"""Single-level Haar wavelet decomposition."""

from __future__ import annotations
import importlib
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("haar_dwt1d_npu")


def torch_haar_dwt1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    even = x[:, 0::2]
    odd = x[:, 1::2]
    if x.shape[1] % 2:
        odd = torch.cat((odd, x[:, -1:]), 1)
    return (even + odd) / (2.0**0.5), (even - odd) / (2.0**0.5)


class _HaarDwt1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, use_ascendc):
        if x.requires_grad:
            ctx.save_for_backward(x)
        if not use_ascendc:
            return torch_haar_dwt1d(x)
        return tuple(_ext().haar_dwt1d_forward(x))

    @staticmethod
    def backward(ctx, *grad_outputs):
        (x,) = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            output = torch_haar_dwt1d(x)
            (grad,) = torch.autograd.grad(output, x, grad_outputs, create_graph=create_graph)
        return grad, None


def haar_dwt1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.dim() != 2:
        raise TypeError("haar_dwt1d requires a float32 [B,T] tensor")
    if x.size(0) < 1 or x.size(1) < 1 or not x.is_contiguous():
        raise ValueError("haar_dwt1d requires positive contiguous ND input")
    mode = os.environ.get("OIL_GAS_OPS_HAAR_DWT1D_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_HAAR_DWT1D_IMPL={mode!r}")
    if mode == "torch" or x.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_HAAR_DWT1D") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _HaarDwt1d.apply(x, False)
    return _HaarDwt1d.apply(x, True)
