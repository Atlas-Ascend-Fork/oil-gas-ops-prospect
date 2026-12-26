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

"""Trace-wise seismic time power gain."""

from __future__ import annotations
import importlib
import math
import os
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("seismic_time_power_gain_npu")


def torch_seismic_time_power_gain(x: torch.Tensor, t0: float, dt: float, p: float) -> torch.Tensor:
    if p == 0:
        return x.clone()
    if dt == 0 or x.size(1) == 1:
        return x * math.pow(t0, p)
    # Only the scalar attributes define this shared axis. Round its gain once,
    # after exponentiation, so a time close to one survives a large power.
    device = "cpu" if x.device.type == "npu" else x.device
    time = float(t0) + torch.arange(x.size(1), dtype=torch.float64, device=device) * float(dt)
    gain = torch.pow(time, float(p))
    if x.device.type == "npu":
        gain = gain.float().to(x.device)
    return (x * gain).float()


class _SeismicTimePowerGain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, t0, dt, p, use_ascendc):
        if x.requires_grad:
            ctx.attrs = (t0, dt, p, use_ascendc)
        if not use_ascendc:
            return torch_seismic_time_power_gain(x, t0, dt, p)
        return _ext().seismic_time_power_gain_forward(x, float(t0), float(dt), float(p))

    @staticmethod
    def backward(ctx, grad_output):
        # This diagonal operator is self-adjoint. Reuse the forward backend,
        # including its binary64 time attributes, even for expanded gradients.
        grad = _SeismicTimePowerGain.apply(grad_output.contiguous(), *ctx.attrs)
        return grad, None, None, None, None


def seismic_time_power_gain(x: torch.Tensor, t0: float, dt: float, p: float) -> torch.Tensor:
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.dim() != 2:
        raise TypeError("seismic_time_power_gain requires float32 [B,T]")
    if x.size(0) < 1 or x.size(1) < 1 or not x.is_contiguous():
        raise ValueError("seismic_time_power_gain requires positive contiguous ND input")
    if not all(math.isfinite(v) for v in (t0, dt, p)) or t0 <= 0 or dt < 0:
        raise ValueError("t0 must be positive, dt nonnegative, and attributes finite")
    last = t0 + (x.shape[1] - 1) * dt
    if not math.isfinite(last) or last <= 0 or abs(p * math.log(t0)) > 40 or abs(p * math.log(last)) > 40:
        raise ValueError("time power gain lies outside [-40,40]")
    mode = os.environ.get("OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL={mode!r}")
    if mode == "torch" or x.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_SEISMIC_TIME_POWER_GAIN") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _SeismicTimePowerGain.apply(x, t0, dt, p, False)
    return _SeismicTimePowerGain.apply(x, t0, dt, p, True)
