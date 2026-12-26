# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""phase_unwrap_1d: task-local PyTorch reference and test inputs."""

from dataclasses import dataclass
from typing import Callable
import torch
from functools import partial
import math
from pathlib import Path
import numpy as np
import torch.nn.functional as F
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
    x = v['phase']
    period = float(np.float32(2 * math.pi))
    half = period / 2
    delta = x[:, 1:] - x[:, :-1]
    reduced = torch.remainder(delta + half, period) - half
    reduced = torch.where((reduced == -half) & (delta > 0), half, reduced)
    correction = torch.where(delta.abs() < half, 0.0, reduced - delta)
    return x + F.pad(correction.cumsum(-1), (1, 0))

def check(p: dict, actual: Outputs, expected: Outputs, v: TensorMap) -> dict:
    x = _array(v['phase'], np.float32)
    period = np.float32(2 * np.pi)
    half = period / np.float32(2)
    d = np.diff(x, axis=-1)
    r = np.remainder(d + half, period) - half
    r[(r == -half) & (d > 0)] = half
    c = np.where(np.abs(d) < half, np.float32(0), r - d)
    scale = np.abs(x).astype(np.float64) + np.pad(np.cumsum(np.abs(c), axis=-1, dtype=np.float64), ((0, 0), (1, 0)))
    report = _limits_check(actual, expected, [torch.from_numpy(8e-06 * (1 + scale))])
    a, e = (as_tuple(actual)[0], as_tuple(expected)[0])
    winds_a = torch.round((a.double() - v['phase'].double()) / float(period))
    winds_e = torch.round((e.double() - v['phase'].double()) / float(period))
    report['winding_exact'] = bool(torch.equal(winds_a, winds_e))
    report['passed'] = report['passed'] and report['winding_exact']
    return report

def _generator(case: int) -> tuple[torch.Generator, int]:
    seed = BASE_SEED + int('O10'[1:]) * 100 + case
    return (torch.Generator().manual_seed(seed), seed)

def _rand(shape: tuple[int, ...], gen: torch.Generator, scale: float=1.0) -> torch.Tensor:
    return (2 * torch.rand(shape, generator=gen) - 1) * scale

def _make_o(case: int, gen: torch.Generator) -> tuple[TensorMap, dict]:
    length = SIZE_SAMPLES[case - 1]
    p = {}
    t = min(length, 262145)
    b = 1 if case < 9 else (1, 2, 4)[case % 3]
    x = _rand((b, t), gen)
    period = float(np.float32(2 * math.pi))
    half = period / 2
    if case == 2:
        x.fill_(1.0)
    elif case in (3, 4):
        slope = 0.4 if case == 3 else -0.4
        x = torch.remainder(torch.arange(t) * slope + half, period).sub(half).expand(b, t).clone()
    elif case == 5:
        h = torch.tensor(half)
        above = torch.nextafter(h, torch.tensor(float('inf')))
        below = torch.nextafter(h, torch.tensor(0.0))
        x = torch.stack([torch.zeros(6), torch.stack([h, -h, above, -above, below, -below])], 1)
    elif case == 6:
        x = torch.tensor([[0.0, 3 * half, 0.0, -5 * half, 0.0]])
    elif case == 7:
        x += 1000
    else:
        x *= 100
    return ({'phase': x}, p)

def build_case(case_id: int) -> Case:
    if not 1 <= case_id <= 20:
        raise ValueError(f"unsupported descriptor: {'O10'}/{case_id}")
    gen, seed = _generator(case_id)
    inputs, params = _make_o(case_id, gen)
    params['seed'] = seed
    params['taskbook_family'] = ('singleton', 'constant_phase', 'positive_wraps', 'negative_wraps', 'half_period_neighbours', 'multi_period_jump', 'large_offset', 'multi_trace_tail')[case_id - 1] if case_id <= 8 else 'scale_dtype_mode_variant'
    params['source_mapping'] = 'Taskbook section 6: ' + params['taskbook_family']
    operator = 'phase_unwrap_1d'
    source = str(CASE_SOURCE)
    descriptions = {}
    method = 'torch_composed_cuda:' + descriptions.get('O10', operator)
    mutable = ()
    notes = 'Input creation/H2D and mutable input reset are outside timing; all method transforms/allocations are inside run.'
    return Case('O10', operator, case_id, params['taskbook_family'], inputs, params, partial(compute, params), partial(reference, params), partial(check, params), method, source, notes, mutable, performance=True, contract_status='defined')

def reference(p: dict, v: TensorMap) -> Outputs:
    x = _array(v['phase'], np.float32)
    period = np.float32(2 * np.pi)
    half = np.float32(period / 2)
    delta = np.diff(x, axis=-1)
    reduced = np.remainder(delta + half, period) - half
    reduced[(reduced == -half) & (delta > 0)] = half
    corrections = np.where(np.abs(delta) < half, np.float32(0), reduced - delta)
    cumulative = np.pad(np.cumsum(corrections, axis=-1, dtype=np.float64), ((0, 0), (1, 0)))
    return _tensor(x.astype(np.float64) + cumulative)
