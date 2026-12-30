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

"""Profile cached A3 forward FFT stages using NPU Events."""
import csv
import sys
from functools import partial

import _bootstrap  # noqa: F401
import torch
import torch_npu  # noqa: F401

from bench_axes import compare
from oil_gas_ops_prospect.real_fft import fft2d as fft


@torch.no_grad()
def profile(x, axes):
    sizes = tuple(x.size(d) for d in axes)
    forward = fft.real_rfft2 if len(axes) == 2 else fft.real_rfft3
    native = torch.fft.rfft2 if len(axes) == 2 else torch.fft.rfftn
    reference = partial(native, x, dim=axes, norm="ortho")
    candidate = partial(forward, x, dim=axes, norm="ortho")
    z = reference()
    torch.testing.assert_close(candidate(), (z.real, z.imag), atol=3e-3, rtol=3e-3)
    key = fft._plan_key((x,), axes, "sequence", sizes, 1.0, False)
    if key not in fft._sequences:
        raise RuntimeError("This profiler needs the A3 cached inference path.")
    stages = []
    inputs = (x,)
    for runner, basis, shape, pair, inplace, get_stream in fft._sequences[key]:
        assert pair
        outputs = inputs if inplace else (x.new_empty(shape), x.new_empty(shape))
        stream = get_stream(x.device.index) if get_stream else None
        # Time preallocated stage calls, including any endpoint kernel on the
        # same stream. In-place stages operate only on temporary spectra.
        call = partial(runner, *inputs, *basis, *outputs, stream=stream)
        stages.append(compare([call], 5, 25)[0][0])
        inputs = outputs
    (native_ms, _), (fft_ms, _) = compare([reference, candidate], 5, 25)
    shape = "x".join(map(str, x.shape))
    return [shape, axes, *[round(ms * 1000, 2) for ms in stages], *([""] * (3 - len(stages))),
            round(fft_ms * 1000, 2), round(native_ms * 1000, 2)]


if __name__ == "__main__":
    torch.manual_seed(17)
    writer = csv.writer(sys.stdout)
    writer.writerow(["shape", "axes", "stage1_us", "stage2_us", "stage3_us", "triton_us", "torch_npu_us"])
    adjacent = [(1, 2), (0, 1, 2), (1, 0, 2)]
    for n in (256, 128):
        data = torch.randn(128, n, n, device="npu")
        cases = adjacent if n == 128 else [
            (1, 0), (0, 1), (2, 0), (2, 1), *adjacent,
            (1, 2, 0), (2, 1, 0), (0, 2, 1), (2, 0, 1),
        ]
        for dims in cases:
            writer.writerow(profile(data, dims))
