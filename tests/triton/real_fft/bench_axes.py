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

"""Compare split real FFT operators against same-device torch.fft."""
import argparse
import importlib
import itertools
import statistics
import time
from functools import partial

import _bootstrap  # noqa: F401
import torch
import torch_npu  # noqa: F401

from oil_gas_ops_prospect import real_fft as fft
from oil_gas_ops_prospect.real_fft.triton_fft_real import _has_triton


def compare(functions, rounds, repeats):
    samples = [[] for _ in functions]
    events = [[] for _ in functions]
    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    for fn in functions:
        for _ in range(5):
            fn()
    torch.npu.synchronize()
    for i in range(rounds):
        # Alternating the rotation direction balances which implementation
        # immediately precedes each other one in a three-way benchmark.
        step = 1 if (i // len(functions)) % 2 == 0 else -1
        for j in range(len(functions)):
            index = (i + step * j) % len(functions)
            fn = functions[index]
            begin.record()
            start = time.perf_counter()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            samples[index].append((time.perf_counter() - start) * 1000 / repeats)
            events[index].append(begin.elapsed_time(end) / repeats)
    return [(statistics.median(e), statistics.median(s)) for e, s in zip(events, samples)]


def check(x, axes, args):
    sizes = tuple(x.size(d) for d in axes)
    rank = len(axes)
    kw = dict(dim=axes[0] if rank == 1 else axes, norm="ortho")
    inv_kw = dict(kw, n=sizes[0]) if rank == 1 else dict(kw, s=sizes)
    ref_forward = partial((torch.fft.rfft, torch.fft.rfft2, torch.fft.rfftn)[rank - 1], x, **kw)
    forward = partial((fft.real_rfft, fft.real_rfft2, fft.real_rfft3)[rank - 1], x, **kw)
    ref = ref_forward()
    r, i = forward()
    inverse = partial((fft.real_irfft, fft.real_irfft2, fft.real_irfft3)[rank - 1], r, i, **inv_kw)
    # Compare the inverse on identical values in each API's native representation.
    z = torch.complex(r, i)
    ref_inverse = partial((torch.fft.irfft, torch.fft.irfft2, torch.fft.irfftn)[rank - 1], z, **inv_kw)
    for name, native, candidate in (("fwd", ref_forward, forward), ("inv", ref_inverse, inverse)):
        pairs = ((r, ref.real), (i, ref.imag)) if name == "fwd" else ((inverse(), native()),)
        for got, expected in pairs:
            torch.testing.assert_close(got, expected, atol=3e-3, rtol=3e-3)
        functions = [native, candidate]
        if args.baseline:
            old = getattr(args.baseline, candidate.func.__name__)
            functions.append(partial(old, *candidate.args, **candidate.keywords))
        times = compare(functions, args.rounds, args.repeats)
        (base, wall_base), (actual, wall_actual) = times[:2]
        # Verify the cached path as well, including reuse of intermediate storage.
        got = candidate()
        results = zip(got, (ref.real, ref.imag)) if name == "fwd" else ((got, native()),)
        for value, expected in results:
            torch.testing.assert_close(value, expected, atol=3e-3, rtol=3e-3)
        prior = ""
        if args.baseline:
            old_event, old_wall = times[2]
            prior = f" {old_event:.5f} {old_wall:.5f} {old_event / actual:.3f}x"
        print(tuple(x.shape), axes, name, f"{base:.5f} {actual:.5f} {base / actual:.2f}x",
              f"{wall_base:.5f} {wall_actual:.5f} {wall_base / wall_actual:.2f}x{prior}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs="+", action="append")
    parser.add_argument("--all-orders", action="store_true")
    parser.add_argument("--rank", type=int, choices=(1, 2, 3), nargs="+", default=[1, 2, 3])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--baseline", type=importlib.import_module, help="Importable previous real_fft package")
    args = parser.parse_args()
    if args.rounds < 1 or args.repeats < 1:
        parser.error("rounds and repeats must be positive")
    if not _has_triton():
        raise RuntimeError("Triton-Ascend required")
    torch.manual_seed(17)
    print(torch.npu.get_device_name(), "shape axes op event_torch_ms event_triton_ms speedup",
          "wall_torch_ms wall_triton_ms speedup",
          "previous_event_ms previous_wall_ms previous_over_new" if args.baseline else "")
    with torch.no_grad():
        for shape in args.shape or [(64, 128, 128), (128, 128, 128), (1, 35, 128, 128, 128)]:
            x = torch.randn(shape, device="npu")
            spatial = range(max(0, x.ndim - 3), x.ndim)
            orders = itertools.permutations if args.all_orders else itertools.combinations
            for rank in args.rank:
                for dims in orders(spatial, rank):
                    check(x, dims, args)
