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

"""Smooth spectral whitening for complex64 spectra."""

from __future__ import annotations
import importlib
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("spectral_whitening_smooth_npu")


def torch_spectral_whitening_smooth(z: torch.Tensor, window: int, epsilon: float = 1e-6) -> torch.Tensor:
    width = min(window, 2 * z.shape[1] - 1)
    components = torch.view_as_real(z)
    magnitude = torch.linalg.vector_norm(components, dim=-1)
    mean = torch.nn.functional.avg_pool1d(
        magnitude.unsqueeze(1), width, stride=1, padding=width // 2, count_include_pad=False
    )
    scale = mean.squeeze(1).clamp_min(epsilon).unsqueeze(-1)
    return torch.view_as_complex(components / scale)


class _SpectralWhiteningSmooth(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, window, epsilon, use_ascendc):
        if z.requires_grad:
            ctx.save_for_backward(z)
            ctx.attrs = (window, epsilon,)
        if not use_ascendc:
            return torch_spectral_whitening_smooth(z, window, epsilon)
        return _ext().spectral_whitening_smooth_forward(z, int(window), float(epsilon))

    @staticmethod
    def backward(ctx, *grad_outputs):
        (z,) = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            output = torch_spectral_whitening_smooth(z, *ctx.attrs)
            (grad,) = torch.autograd.grad(output, z, grad_outputs, create_graph=create_graph)
        return grad, None, None, None


def spectral_whitening_smooth(z: torch.Tensor, window: int, epsilon: float = 1e-6) -> torch.Tensor:
    if not isinstance(z, torch.Tensor) or z.dtype != torch.complex64 or z.dim() != 2:
        raise TypeError("spectral_whitening_smooth requires complex64 [B,F]")
    if not isinstance(window, int) or isinstance(window, bool):
        raise TypeError("window must be an integer")
    if (
        z.size(0) < 1
        or z.size(1) < 1
        or not z.is_contiguous()
        or window <= 0
        or window > 65535
        or window % 2 == 0
        or not 1e-6 <= epsilon <= 1e4
    ):
        raise ValueError("invalid spectral_whitening_smooth input or attributes")
    mode = os.environ.get("OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL={mode!r}")
    if mode == "torch" or z.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_SPECTRAL_WHITENING_SMOOTH") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _SpectralWhiteningSmooth.apply(z, window, epsilon, False)
    return _SpectralWhiteningSmooth.apply(z, window, epsilon, True)
