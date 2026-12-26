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

"""Periodic three-dimensional full-weighting restriction."""

from __future__ import annotations
import importlib
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("full_weighting_restrict3d_npu")


def torch_full_weighting_restrict3d(fine: torch.Tensor) -> torch.Tensor:
    # Separable full weighting avoids reduced-precision Conv3d on NPUs.
    result = fine
    for axis in (3, 2, 1):
        adjacent = result.roll(1, axis) + result.roll(-1, axis)
        result = (result * 0.5 + adjacent * 0.25).movedim(axis, -1)
        result = result[..., ::2].movedim(-1, axis)
    return result.contiguous()


class _FullWeightingRestrict3d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fine, use_ascendc):
        if fine.requires_grad:
            ctx.save_for_backward(fine)
        if not use_ascendc:
            return torch_full_weighting_restrict3d(fine)
        return _ext().full_weighting_restrict3d_forward(fine)

    @staticmethod
    def backward(ctx, *grad_outputs):
        (fine,) = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            output = torch_full_weighting_restrict3d(fine)
            (grad,) = torch.autograd.grad(output, fine, grad_outputs, create_graph=create_graph)
        return grad, None


def full_weighting_restrict3d(fine: torch.Tensor) -> torch.Tensor:
    if not isinstance(fine, torch.Tensor) or fine.dtype != torch.float32 or fine.dim() != 4:
        raise TypeError("full_weighting_restrict3d requires float32 [B,2D,2H,2W]")
    if fine.size(0) < 1 or any(d < 1 or d % 2 for d in fine.shape[1:]) or not fine.is_contiguous():
        raise ValueError("full_weighting_restrict3d requires positive even spatial axes and contiguous ND")
    mode = os.environ.get("OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL={mode!r}")
    if mode == "torch" or fine.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_FULL_WEIGHTING_RESTRICT3D") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _FullWeightingRestrict3d.apply(fine, False)
    return _FullWeightingRestrict3d.apply(fine, True)
