# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.

"""Trace-wise RMS automatic gain control."""

from __future__ import annotations

import importlib
import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _ext():
    return importlib.import_module("trace_agc_rms_npu")


def torch_trace_agc_rms(x: torch.Tensor, window: int, epsilon: float = 1e-6) -> torch.Tensor:
    if window == 1:
        return x / x.abs().clamp_min(epsilon)
    width = min(window, 2 * x.shape[1] - 1)
    mean = torch.nn.functional.avg_pool1d(
        x.square().unsqueeze(1), width, stride=1, padding=width // 2, count_include_pad=False
    )
    # Clamp before sqrt to keep the derivative finite on all-zero windows.
    return x / mean.squeeze(1).clamp_min(epsilon * epsilon).sqrt()


class _TraceAgcRms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, window, epsilon, use_ascendc):
        if x.requires_grad:
            ctx.save_for_backward(x)
            ctx.attrs = (window, epsilon,)
        if not use_ascendc:
            return torch_trace_agc_rms(x, window, epsilon)
        return _ext().trace_agc_rms_forward(x, int(window), float(epsilon))

    @staticmethod
    def backward(ctx, *grad_outputs):
        (x,) = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            output = torch_trace_agc_rms(x, *ctx.attrs)
            (grad,) = torch.autograd.grad(output, x, grad_outputs, create_graph=create_graph)
        return grad, None, None, None


def trace_agc_rms(x: torch.Tensor, window: int, epsilon: float = 1e-6) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError("trace_agc_rms requires a torch.Tensor")
    if x.dtype != torch.float32 or x.dim() != 2 or x.size(0) < 1 or x.size(1) < 1 or not x.is_contiguous():
        raise ValueError("trace_agc_rms requires a contiguous float32 [B,T] tensor")
    if not isinstance(window, int) or isinstance(window, bool):
        raise TypeError("window must be an integer")
    if window <= 0 or window > 65535 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer <= 65535")
    if not 1e-6 <= epsilon <= 1e4:
        raise ValueError("epsilon must be in [1e-6, 1e4]")
    mode = os.environ.get("OIL_GAS_OPS_TRACE_AGC_RMS_IMPL", "torch").strip().lower()
    if mode not in ("torch", "ascendc", "auto"):
        raise ValueError(f"unknown OIL_GAS_OPS_TRACE_AGC_RMS_IMPL={mode!r}")
    if mode == "torch" or x.device.type != "npu":
        if os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_AGC_RMS") == "1":
            raise RuntimeError("an NPU tensor and the Ascend C implementation are required")
        return _TraceAgcRms.apply(x, window, epsilon, False)
    return _TraceAgcRms.apply(x, window, epsilon, True)
