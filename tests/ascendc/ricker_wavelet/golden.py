# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""ricker_wavelet: task-local PyTorch reference and test inputs."""

from dataclasses import dataclass
from typing import Callable
import torch
from functools import partial
import math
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

def compare(actual: Outputs, expected: Outputs, inputs: TensorMap | None=None, *, rtol: float=1e-05, atol: float=1e-06, per_output: list[tuple[float, float]] | None=None) -> dict:
    """Elementwise inclusive tolerance, exact integral outputs, classified nonfinites."""
    aa, ee = (as_tuple(actual), as_tuple(expected))
    if len(aa) != len(ee):
        return {'passed': False, 'reason': 'output_count', 'outputs': []}
    results = []
    for index, (a, e) in enumerate(zip(aa, ee)):
        if a.shape != e.shape or a.dtype != e.dtype:
            results.append({'passed': False, 'reason': 'shape_or_dtype', 'actual': [list(a.shape), str(a.dtype)], 'expected': [list(e.shape), str(e.dtype)]})
            continue
        if not (a.is_floating_point() or a.is_complex()):
            results.append({'passed': bool(torch.equal(a, e)), 'exact': True, 'mismatches': int((a != e).sum())})
            continue
        if a.is_complex():
            a, e = (torch.view_as_real(a), torch.view_as_real(e))
        a, e = (a.double(), e.double())
        rr, ab = per_output[index] if per_output else (rtol, atol)
        finite = torch.isfinite(e)
        special = (torch.isnan(a) == torch.isnan(e)) & (torch.isposinf(a) == torch.isposinf(e)) & (torch.isneginf(a) == torch.isneginf(e))
        diff = (a[finite] - e[finite]).abs()
        valid = diff <= ab + rr * e[finite].abs()
        results.append({'passed': bool(special.all() and valid.all()), 'max_abs': float(diff.max()) if diff.numel() else 0.0, 'mismatches': int((~valid).sum()) + int((~special).sum()), 'rtol': rr, 'atol': ab})
    return {'passed': all((r['passed'] for r in results)), 'outputs': results}
BASE_SEED = 20261201
CASE_SOURCE = Path(__file__).resolve()
SIZE_SAMPLES = (1, 2, 7, 31, 127, 257, 1025, 4097, 17, 63, 255, 511, 2049, 8193, 16385, 32769, 65537, 131073, 262145, 1048576)

def _array(t: torch.Tensor, dtype=np.float64) -> np.ndarray:
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.detach().numpy().astype(dtype, copy=False)

def _tensor(a: np.ndarray, dtype: torch.dtype=torch.float32) -> torch.Tensor:
    return torch.from_numpy(np.array(a, copy=True)).to(dtype)

def compute(p: dict, v: TensorMap) -> Outputs:
    a = (math.pi * p['f'] * (v['t'] - p['tc'])).square()
    return (p['amplitude'] * (1 - 2 * a) * torch.exp(-a)).float()

def check(p: dict, actual: Outputs, expected: Outputs, v: TensorMap) -> dict:
    tolerances = {'O03': (2e-05, 1e-06 * max(1, abs(p.get('amplitude', 1))))}
    rtol, atol = tolerances['O03']
    return compare(actual, expected, rtol=rtol, atol=atol)

def _generator(case: int) -> tuple[torch.Generator, int]:
    seed = BASE_SEED + int('O03'[1:]) * 100 + case
    return (torch.Generator().manual_seed(seed), seed)

def _make_o(case: int, gen: torch.Generator) -> tuple[TensorMap, dict]:
    length = SIZE_SAMPLES[case - 1]
    p = {}
    p = dict(f=(10.0, 25.0, 50.0)[(case - 1) % 3], tc=0.1, amplitude=1.0)
    t = torch.linspace(p['tc'] - 0.04, p['tc'] + 0.04, length)
    if case == 1:
        t = torch.tensor([p['tc']])
    if case == 4:
        p['amplitude'] = -2.0
    if case == 5:
        p['amplitude'] = 0.0
    if case == 6:
        t = torch.tensor([p['tc'] + u / (math.pi * p['f']) for u in (8.0, 12.0, 16.0)])
    if case == 7:
        t = t[torch.randperm(t.numel(), generator=gen)]
    return ({'t': t}, p)

def build_case(case_id: int) -> Case:
    if not 1 <= case_id <= 20:
        raise ValueError(f"unsupported descriptor: {'O03'}/{case_id}")
    gen, seed = _generator(case_id)
    inputs, params = _make_o(case_id, gen)
    params['seed'] = seed
    params['taskbook_family'] = ('center_sample', 'symmetric_times', 'frequency_variant', 'negative_amplitude', 'zero_amplitude', 'remote_decay', 'shuffled_times', 'legal_frequency_variant')[case_id - 1] if case_id <= 8 else 'scale_dtype_mode_variant'
    params['source_mapping'] = 'Taskbook section 6: ' + params['taskbook_family']
    operator = 'ricker_wavelet'
    source = str(CASE_SOURCE)
    descriptions = {}
    method = 'torch_composed_cuda:' + descriptions.get('O03', operator)
    mutable = ()
    notes = 'Input creation/H2D and mutable input reset are outside timing; all method transforms/allocations are inside run.'
    return Case('O03', operator, case_id, params['taskbook_family'], inputs, params, partial(compute, params), partial(reference, params), partial(check, params), method, source, notes, mutable, performance=True, contract_status='defined')

def reference(p: dict, v: TensorMap) -> Outputs:
    u = np.pi * p['f'] * (_array(v['t']) - p['tc'])
    return _tensor(p['amplitude'] * (1 - 2 * u * u) * np.exp(-u * u))
