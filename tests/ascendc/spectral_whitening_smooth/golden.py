# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""spectral_whitening_smooth: task-local PyTorch reference and test inputs."""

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

def _window_torch(x: torch.Tensor, window: int) -> torch.Tensor:
    """Native clipped-window mean; padding never contributes to the count."""
    return F.avg_pool1d(x[:, None, :], window, stride=1, padding=window // 2, count_include_pad=False)[:, 0, :]

def _window_numpy(x: np.ndarray, window: int) -> np.ndarray:
    """Independent direct convolution plus valid-sample count."""
    length = x.shape[-1]
    width = min(window, 2 * length - 1)
    kernel = np.ones(width, dtype=np.float64)
    radius = width // 2
    return np.stack([np.convolve(row, kernel, mode='full')[radius:radius + length] for row in x]) / np.convolve(np.ones(length), kernel, mode='full')[radius:radius + length]

def compute(p: dict, v: TensorMap) -> Outputs:
    magnitude = torch.abs(v['z'])
    denominator = _window_torch(magnitude, p['window']).clamp_min(p['epsilon'])
    return (v['z'] / denominator).to(torch.complex64)

def check(p: dict, actual: Outputs, expected: Outputs, v: TensorMap) -> dict:
    tolerances = {'O11': (3e-05, 3e-05)}
    rtol, atol = tolerances['O11']
    return compare(actual, expected, rtol=rtol, atol=atol)

def _generator(case: int) -> tuple[torch.Generator, int]:
    seed = BASE_SEED + int('O11'[1:]) * 100 + case
    return (torch.Generator().manual_seed(seed), seed)

def _rand(shape: tuple[int, ...], gen: torch.Generator, scale: float=1.0) -> torch.Tensor:
    return (2 * torch.rand(shape, generator=gen) - 1) * scale

def _make_o(case: int, gen: torch.Generator) -> tuple[TensorMap, dict]:
    length = SIZE_SAMPLES[case - 1]
    p = {}
    t = min(length, 262145)
    b = 1 if case < 9 else (1, 2, 4)[case % 3]
    x = _rand((b, t), gen)
    z = torch.complex(x, _rand(x.shape, gen))
    p = dict(window=(9, 9, 63, 9, 1, 31, 63, 9)[(case - 1) % 8], epsilon=1e-06)
    if case == 2:
        z.zero_()
    if case == 3:
        z.zero_()
        z[:, t // 2] = 1 + 2j
    if case == 4:
        z = torch.polar(torch.ones_like(x), x * math.pi)
    if case == 6:
        z = z[:, :7].clone()
    if case == 7:
        z.zero_()
        z[:, 0] = 1j
        z[:, -1] = 1
    if case == 8:
        z *= 1e-09
    return ({'z': z}, p)

def build_case(case_id: int) -> Case:
    if not 1 <= case_id <= 20:
        raise ValueError(f"unsupported descriptor: {'O11'}/{case_id}")
    gen, seed = _generator(case_id)
    inputs, params = _make_o(case_id, gen)
    params['seed'] = seed
    params['taskbook_family'] = ('ordinary_spectrum', 'zero_spectrum', 'spectral_spike', 'random_unit_phase', 'window1', 'oversized_window', 'endpoint_spikes', 'epsilon_active')[case_id - 1] if case_id <= 8 else 'scale_dtype_mode_variant'
    params['source_mapping'] = 'Taskbook section 6: ' + params['taskbook_family']
    operator = 'spectral_whitening_smooth'
    source = str(CASE_SOURCE)
    descriptions = {}
    method = 'torch_composed_cuda:' + descriptions.get('O11', operator)
    mutable = ()
    notes = 'Input creation/H2D and mutable input reset are outside timing; all method transforms/allocations are inside run.'
    return Case('O11', operator, case_id, params['taskbook_family'], inputs, params, partial(compute, params), partial(reference, params), partial(check, params), method, source, notes, mutable, performance=True, contract_status='defined')

def reference(p: dict, v: TensorMap) -> Outputs:
    z = _array(v['z'], np.complex128)
    return _tensor(z / np.maximum(_window_numpy(np.abs(z), p['window']), p['epsilon']), torch.complex64)
