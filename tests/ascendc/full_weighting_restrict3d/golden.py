# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""full_weighting_restrict3d: task-local PyTorch reference and test inputs."""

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
    x = v['fine']
    result = torch.zeros_like(x[:, ::2, ::2, ::2])
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                weight = (2 if a == 0 else 1) * (2 if b == 0 else 1) * (2 if c == 0 else 1) / 64
                result = result + weight * torch.roll(x, shifts=(-a, -b, -c), dims=(1, 2, 3))[:, ::2, ::2, ::2]
    return result

def check(p: dict, actual: Outputs, expected: Outputs, v: TensorMap) -> dict:
    source = {'fine': v['fine'].abs()}
    scale = reference(p, source).double()
    return _limits_check(actual, expected, [2e-05 + 1e-05 * scale])

def _generator(case: int) -> tuple[torch.Generator, int]:
    seed = BASE_SEED + int('O14'[1:]) * 100 + case
    return (torch.Generator().manual_seed(seed), seed)

def _rand(shape: tuple[int, ...], gen: torch.Generator, scale: float=1.0) -> torch.Tensor:
    return (2 * torch.rand(shape, generator=gen) - 1) * scale

def _make_o(case: int, gen: torch.Generator) -> tuple[TensorMap, dict]:
    _length = SIZE_SAMPLES[case - 1]
    p = {}
    shapes = [(1, 2, 2, 2), (2, 16, 16, 16), (1, 16, 16, 16), (1, 16, 16, 16), (2, 6, 10, 14), (1, 32, 32, 32), (1, 6, 8, 10), (1, 4, 6, 8), (2, 10, 14, 18), (1, 16, 32, 48), (1, 32, 32, 64), (2, 32, 32, 32), (1, 48, 48, 48), (1, 64, 64, 64), (1, 80, 32, 32), (2, 48, 48, 48), (1, 64, 64, 128), (1, 96, 64, 64), (1, 80, 80, 80), (1, 100, 100, 100)]
    x = _rand(shapes[case - 1], gen)
    if case == 2:
        x.fill_(2.0)
    if case in (3, 4):
        x.zero_()
        x[(0, 8, 8, 8) if case == 3 else (0, 0, 0, 0)] = 1
    if case == 7:
        x = torch.where(torch.arange(x.numel()).reshape(x.shape) % 2 == 0, 1.0, -1.0)
    return ({'fine': x}, p)

def build_case(case_id: int) -> Case:
    if not 1 <= case_id <= 20:
        raise ValueError(f"unsupported descriptor: {'O14'}/{case_id}")
    gen, seed = _generator(case_id)
    inputs, params = _make_o(case_id, gen)
    params['seed'] = seed
    params['taskbook_family'] = ('minimum_grid', 'constant_grid', 'interior_impulse', 'periodic_corner_impulse', 'non_cubic', 'medium_grid', 'alternating_sign', 'legal_even_grid')[case_id - 1] if case_id <= 8 else 'scale_dtype_mode_variant'
    params['source_mapping'] = 'Taskbook section 6: ' + params['taskbook_family']
    operator = 'full_weighting_restrict3d'
    source = str(CASE_SOURCE)
    descriptions = {'O14': '27-neighbour periodic full weighting'}
    method = 'torch_composed_cuda:' + descriptions.get('O14', operator)
    mutable = ()
    notes = 'Input creation/H2D and mutable input reset are outside timing; all method transforms/allocations are inside run.'
    return Case('O14', operator, case_id, params['taskbook_family'], inputs, params, partial(compute, params), partial(reference, params), partial(check, params), method, source, notes, mutable, performance=True, contract_status='defined')

def reference(p: dict, v: TensorMap) -> Outputs:
    z = _array(v['fine'])
    for axis in (1, 2, 3):
        z = (np.roll(z, 1, axis) + 2 * z + np.roll(z, -1, axis)) / 4
    return _tensor(z[:, ::2, ::2, ::2])
