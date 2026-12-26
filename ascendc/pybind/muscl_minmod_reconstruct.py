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

"""Periodic MUSCL minmod interface reconstruction."""

from __future__ import annotations
import importlib
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("muscl_minmod_reconstruct_npu")


def torch_muscl_minmod_reconstruct(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    prev, nxt = torch.roll(q, 1, 1), torch.roll(q, -1, 1)
    rising = (prev < q) & (q < nxt)
    falling = (prev > q) & (q > nxt)
    # Evaluate the limited interface values directly. Rounding a large
    # difference before subtracting half of it can erase a small interface
    # value. Near cancellation, 2*q and the neighbor differ by less than
    # a factor of two, so their subtraction is exact in FP32.
    left_mid, right_mid = (q + prev) * 0.5, (q + nxt) * 0.5
    twice = 2.0 * q
    left_ext, right_ext = ((twice - nxt) + q) * 0.5, ((twice - prev) + q) * 0.5
    left = torch.where(
        rising, torch.maximum(left_mid, left_ext), torch.where(falling, torch.minimum(left_mid, left_ext), q)
    )
    right = torch.where(
        rising, torch.minimum(right_mid, right_ext), torch.where(falling, torch.maximum(right_mid, right_ext), q)
    )
    return left, right


class _MusclMinmodReconstruct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, use_ascendc):
        if q.requires_grad:
            ctx.save_for_backward(q)
        if not use_ascendc:
            return torch_muscl_minmod_reconstruct(q)
        return tuple(_ext().muscl_minmod_reconstruct_forward(q))

    @staticmethod
    def backward(ctx, *grad_outputs):
        (q,) = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            output = torch_muscl_minmod_reconstruct(q)
            (grad,) = torch.autograd.grad(output, q, grad_outputs, create_graph=create_graph)
        return grad, None


def muscl_minmod_reconstruct(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(q, torch.Tensor) or q.dtype != torch.float32 or q.dim() != 2:
        raise TypeError("muscl_minmod_reconstruct requires float32 [B,N]")
    if q.size(0) < 1 or q.size(1) < 3 or not q.is_contiguous():
        raise ValueError("muscl_minmod_reconstruct requires B>=1,N>=3 and contiguous ND")
    if not q.abs().amax().item() <= 1e6:
        raise ValueError("q must be finite with absolute value <= 1e6")
    mode = os.environ.get("OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL={mode!r}")
    if mode == "torch" or q.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_MUSCL_MINMOD_RECONSTRUCT") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _MusclMinmodReconstruct.apply(q, False)
    return _MusclMinmodReconstruct.apply(q, True)
