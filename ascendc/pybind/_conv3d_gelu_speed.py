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
"""FP32 tanh-GELU backward and bias reduction for contiguous NCDHW."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gelu_grad_partials(Z, DY, DZ, SUMS, TOTAL: tl.constexpr, BLOCK: tl.constexpr, CORES: tl.constexpr):
    pid = tl.program_id(0)
    for tile in range(pid, TOTAL // BLOCK, CORES):
        idx = tile * BLOCK + tl.arange(0, BLOCK)
        z = tl.load(Z + idx)
        dy = tl.load(DY + idx)
        z2 = z * z
        sigma = 1.0 / (1.0 + tl.exp((z2 * 0.044715 * z + z) * -1.5957691216057308))
        factor = (z2 * 0.134145 + 1.0) * 1.5957691216057308
        grad = dy * (sigma + (1.0 - sigma) * sigma * factor * z)
        tl.store(DZ + idx, grad)
        tl.store(SUMS + tile, tl.sum(grad, 0))


class GeluWithBiasGrad(torch.autograd.Function):
    """The convolution already included the detached bias. Return its gradient once."""

    @staticmethod
    def forward(ctx, z, bias):
        ctx.save_for_backward(z)
        return F.gelu(z, approximate="tanh")

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        z, = ctx.saved_tensors
        n, channels, d, h, w = z.shape
        spatial = d * h * w
        # Each reduction tile must stay inside one channel of one sample.
        if (spatial % 2048 or not z.is_contiguous() or z.numel() >= 2**31
                or z.dtype != torch.float32):
            dz = torch.ops.aten.gelu_backward(dy, z, approximate="tanh")
            return dz, dz.sum((0, 2, 3, 4))
        block = 4096 if spatial % 4096 == 0 else 2048
        dz = torch.empty_like(z)
        partials = z.new_empty((n, channels, spatial // block))
        _gelu_grad_partials[(48,)](z, dy.contiguous(), dz, partials, z.numel(), block, 48)
        return dz, partials.sum((0, 2))
