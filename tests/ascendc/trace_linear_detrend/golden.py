# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""trace_linear_detrend: task-local PyTorch reference and test inputs."""

from dataclasses import dataclass
from typing import Callable
import torch
from functools import partial
from pathlib import Path
import numpy as np
TensorMap = dict[str, torch.Tensor]
Outputs = torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]

@dataclass
class Case:
    op_id: str
    operator: str
    case_id: int
    category: str
    inputs: TensorMap
    params: dict
    run: Callable[[TensorMap], Outputs]
    reference: Callable[[TensorMap], Outputs]
    check: Callable[[Outputs, Outputs, TensorMap], dict]
    method: str
    source: str
    notes: str = ''
    mutable_inputs: tuple[str, ...] = ()
    performance: bool = True
    contract_status: str = 'defined'

def as_tuple(value: Outputs) -> tuple[torch.Tensor, ...]:
    return (value,) if isinstance(value, torch.Tensor) else tuple(value)
BASE_SEED = 20261201
CASE_SOURCE = Path(__file__).resolve()
SIZE_SAMPLES = (1, 2, 7, 31, 127, 257, 1025, 4097, 17, 63, 255, 511, 2049, 8193, 16385, 32769, 65537, 131073, 262145, 1048576)

def _array(t: torch.Tensor, dtype=np.float64) -> np.ndarray:
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.detach().numpy().astype(dtype, copy=False)

def _tensor(a: np.ndarray, dtype: torch.dtype=torch.float32) -> torch.Tensor:
    return torch.from_numpy(np.array(a, copy=True)).to(dtype)

def _limits_check(actual: Outputs, expected: Outputs, limits: list[torch.Tensor]) -> dict:
    aa, ee = (as_tuple(actual), as_tuple(expected))
    if len(aa) != len(ee):
        return {'passed': False, 'reason': 'output_count'}
    results = []
    for a, e, limit in zip(aa, ee, limits):
        if a.shape != e.shape or a.dtype != e.dtype:
            return {'passed': False, 'reason': 'shape_or_dtype'}
        if not (e.is_floating_point() or e.is_complex()):
            results.append({'passed': bool(torch.equal(a, e)), 'exact': True})
            continue
        if e.is_complex():
            a, e = (torch.view_as_real(a), torch.view_as_real(e))
            if limit.ndim == e.ndim - 1:
                limit = limit.unsqueeze(-1)
        diff = (a.double() - e.double()).abs()
        finite = torch.isfinite(e)
        special = (torch.isnan(a) == torch.isnan(e)) & (torch.isposinf(a) == torch.isposinf(e)) & (torch.isneginf(a) == torch.isneginf(e))
        lim = torch.broadcast_to(limit.double(), e.shape)
        good = special.all() & (diff[finite] <= lim[finite]).all()
        results.append({'passed': bool(good), 'max_abs': float(diff[finite].max()) if finite.any() else 0.0, 'limit_min': float(lim.min()) if lim.numel() else 0.0, 'mismatches': int((diff[finite] > lim[finite]).sum())})
    return {'passed': all((r['passed'] for r in results)), 'outputs': results}

def compute(p: dict, v: TensorMap) -> Outputs:
    x = v['x']
    if x.shape[-1] == 1:
        return torch.zeros_like(x)
    u = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32) - (x.shape[-1] - 1) / 2
    xd = x
    slope = (xd * u).sum(-1, keepdim=True) / u.square().sum()
    return (xd - xd.mean(-1, keepdim=True) - slope * u).float()

def check(p: dict, actual: Outputs, expected: Outputs, v: TensorMap) -> dict:
    limit = 5e-05 * v['x'].double().abs().amax(-1, keepdim=True).clamp_min(1)
    return _limits_check(actual, expected, [limit])

def _generator(case: int) -> tuple[torch.Generator, int]:
    seed = BASE_SEED + int('O09'[1:]) * 100 + case
    return (torch.Generator().manual_seed(seed), seed)

def _rand(shape: tuple[int, ...], gen: torch.Generator, scale: float=1.0) -> torch.Tensor:
    return (2 * torch.rand(shape, generator=gen) - 1) * scale

def _make_o(case: int, gen: torch.Generator) -> tuple[TensorMap, dict]:
    length = SIZE_SAMPLES[case - 1]
    p = {}
    t = min(length, 262145)
    b = 1 if case < 9 else (1, 2, 4)[case % 3]
    x = _rand((b, t), gen)
    if case == 3:
        x = (2 * torch.arange(t) + 3).float().expand(b, t).clone()
    if case == 4:
        x.fill_(-7.0)
    if case == 5:
        x += 0.01 * torch.arange(t)
    if case == 7:
        x *= 1e-05
    if case == 8:
        x = x.flip(-1)
    return ({'x': x}, p)

def build_case(case_id: int) -> Case:
    if not 1 <= case_id <= 20:
        raise ValueError(f"unsupported descriptor: {'O09'}/{case_id}")
    gen, seed = _generator(case_id)
    inputs, params = _make_o(case_id, gen)
    params['seed'] = seed
    params['taskbook_family'] = ('singleton', 'two_points', 'exact_line', 'constant_trace', 'trend_plus_noise', 'tail', 'small_values', 'time_reversal')[case_id - 1] if case_id <= 8 else 'scale_dtype_mode_variant'
    params['source_mapping'] = 'Taskbook section 6: ' + params['taskbook_family']
    operator = 'trace_linear_detrend'
    source = str(CASE_SOURCE)
    descriptions = {}
    method = 'torch_composed_cuda:' + descriptions.get('O09', operator)
    mutable = ()
    notes = 'Input creation/H2D and mutable input reset are outside timing; all method transforms/allocations are inside run.'
    return Case('O09', operator, case_id, params['taskbook_family'], inputs, params, partial(compute, params), partial(reference, params), partial(check, params), method, source, notes, mutable, performance=True, contract_status='defined')

def reference(p: dict, v: TensorMap) -> Outputs:
    x = _array(v['x'])
    t = x.shape[-1]
    if t == 1:
        return torch.zeros_like(v['x'])
    design = np.stack([np.ones(t), np.arange(t) - (t - 1) / 2], axis=1)
    coefficients = np.linalg.lstsq(design, x.T, rcond=None)[0]
    return _tensor(x - (design @ coefficients).T)
