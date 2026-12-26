# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.

"""One-dimensional phase unwrapping with an owned Ascend C implementation."""

from __future__ import annotations

import importlib
import math
import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("phase_unwrap_1d_npu")


def _corrections(phase: torch.Tensor) -> torch.Tensor:
    period = float(torch.tensor(2.0 * math.pi, dtype=torch.float32).item())
    half = period * 0.5
    delta = (phase[:, 1:] - phase[:, :-1]).float()
    if phase.device.type == "npu":
        # Form the residual with two exactly representable products. A single
        # rounded quotient/product can flip a decision next to half a period.
        shifted = delta + half
        high = 3217.0 / 512.0
        quotient = torch.round(shifted / period)
        residual = (shifted - quotient * high) - quotient * (period - high)
        reduced = torch.where(residual < 0, residual + period, residual) - half
    else:
        reduced = torch.remainder(delta + half, period) - half
    reduced = torch.where((reduced == -half) & (delta > 0), torch.full_like(reduced, half), reduced)
    return torch.where(delta.abs() < half, torch.zeros_like(delta), reduced - delta)


def torch_phase_unwrap_1d(phase: torch.Tensor) -> torch.Tensor:
    if phase.ndim != 2 or phase.shape[1] < 1:
        raise ValueError("phase_unwrap_1d requires a non-empty rank-2 tensor")
    if phase.shape[1] == 1:
        return phase.clone()
    correction = _corrections(phase)
    if phase.device.type == "npu":
        # FP32 corrections at and beyond half a period are multiples of 2^-22.
        # Accumulate integer units on devices without native FP64 arithmetic.
        scale = 1 << 22
        total = (correction * scale).long().cumsum(1)
        high = (total >> 22).int().float()
        low = (total & (scale - 1)).int().float() / scale
        raw = phase[:, 1:]
        value = raw + high
        part = value - raw
        error = (raw - (value - part)) + (high - part)
        tail = value + (error + low)
    else:
        tail = (phase[:, 1:] + correction.cumsum(1, dtype=torch.float64)).to(phase.dtype)
    return torch.cat((phase[:, :1], tail), dim=1)


class _PhaseUnwrap1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, phase, use_ascendc):
        if phase.requires_grad:
            ctx.save_for_backward(phase)
        if not use_ascendc:
            return torch_phase_unwrap_1d(phase)
        return _ext().phase_unwrap_1d_forward(phase)

    @staticmethod
    def backward(ctx, grad_output):
        (phase,) = ctx.saved_tensors
        if phase.shape[1] == 1:
            return grad_output, None
        # Follow the reference branch at the discontinuous half-period ties.
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            prefix = _corrections(phase).cumsum(1)
            output = phase + torch.nn.functional.pad(prefix, (1, 0))
            (grad,) = torch.autograd.grad(output, phase, grad_output, create_graph=create_graph)
        return grad, None


def phase_unwrap_1d(phase: torch.Tensor) -> torch.Tensor:
    if not isinstance(phase, torch.Tensor):
        raise TypeError("phase_unwrap_1d requires a torch.Tensor")
    if phase.dtype != torch.float32:
        raise TypeError("phase_unwrap_1d requires float32 input")
    if phase.dim() != 2 or phase.size(0) < 1 or phase.size(1) < 1 or phase.size(1) > 1048576:
        raise ValueError("phase_unwrap_1d requires shape [B,T] with B>=1 and 1<=T<=1048576")
    if not phase.is_contiguous():
        raise ValueError("phase_unwrap_1d requires a contiguous ND tensor")
    mode = os.environ.get("OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL={mode!r}")
    if mode == "torch" or phase.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_PHASE_UNWRAP_1D") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _PhaseUnwrap1d.apply(phase, False)
    return _PhaseUnwrap1d.apply(phase, True)
