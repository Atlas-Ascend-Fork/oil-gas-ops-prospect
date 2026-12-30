#!/usr/bin/env python3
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
"""A3-only check of packed depth windows, strided output stores and dispatch."""
import os
from unittest.mock import patch

from test_conv3d_gelu_npu import F, torch, torch_npu
import conv3d_gelu as op


def check_plan_addresses():
    # Keep the old allocations live while reusing the same plan with new
    # inputs. A stale output address must not overwrite the earlier result.
    def evaluate(depth):
        shapes = [(1, 16, depth, 256, 256), (32, 16, 3, 3, 3), (32,)]
        args = [torch.randn(*shape, device="npu:0", requires_grad=True) for shape in shapes]
        dy = torch.randn(1, 32, depth, 256, 256, device="npu:0")

        def gradients(y):
            return (y.detach(), *torch.autograd.grad(y, args, dy))

        result = gradients(op.conv3d_gelu(*args, padding=1, policy="memory"))
        ref = gradients(F.gelu(F.conv3d(*args, padding=1), approximate="tanh"))
        assert (result[0] - ref[0]).abs().max() < 1e-5 * ref[0].abs().max()
        assert (result[1] - ref[1]).abs().max() < 1e-4
        for got, expected in zip(result[2:], ref[2:]):
            assert (got - expected).norm() < 1e-4 * expected.norm()
        return result

    previous = evaluate(64)
    snapshot = [t.clone() for t in previous]
    evaluate(64)
    evaluate(32)
    with torch.npu.stream(torch.npu.Stream()):
        evaluate(64)
    evaluate(64)
    torch.npu.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(previous, snapshot))
    print("PASS repeatable plan addresses and stream changes")


def main():
    torch.npu.set_device(0)
    torch_npu.npu.conv.allow_hf32 = False
    torch.manual_seed(19)
    x = torch.randn(1, 16, 64, 256, 256, device="npu:0")
    weight = torch.randn(32, 16, 3, 3, 3, device=x.device)
    ones = (1, 1, 1)
    args = (x, weight, ones, ones, ones)
    module = op._window_store(*args, False)
    assert module is not None
    assert op._window_store(*args, True) is None
    for name in ("DEPTH_CHUNK", "BWD_MB"):
        with patch.dict(os.environ, {"OIL_GAS_OPS_CONV3D_GELU_" + name: "8"}):
            assert op._window_store(*args, False) is None
    print("input format", torch_npu.get_npu_format(x))
    for start in range(0, 64, 8):
        if start % 32 == 0:
            chunks = module.pack_four_windows(x, start)
        index = start % 32 // 8
        got = chunks[index:index + 1]
        expected = x[:, :, max(0, start - 1):start + 9]
        if start in (0, 56):
            expected = F.pad(expected, (0, 0, 0, 0, int(start == 0), int(start == 56)))
        assert torch.equal(got, expected), start
    print("PASS all eight input windows")
    for start, depth in ((-1, 12), (55, 10)):
        actual = module.pack_backward_edge(x, start, depth)
        data = x[:, :, max(0, start):start + depth]
        expected = F.pad(data, (0, 0, 0, 0, int(start < 0), int(start > 0)))
        assert torch.equal(actual, expected)
    print("PASS backward edge gather")
    y = torch.full((2, 32, 64, 256, 256), -99., device=x.device)
    z = torch.randn(1, 32, 8, 256, 256, device=x.device)
    print("output format", torch_npu.get_npu_format(z))
    for i in (0, 24, 56):
        module.store_window(z, y[1:, :, i:i+8])
        assert (y[1:, :, i:i+8] - F.gelu(z, approximate="tanh")).abs().max().item() < 1e-5
        y[1:, :, i:i+8].fill_(-99.)
    assert (y == -99.).all().item()
    print("PASS output offsets and guard regions")
    dx = torch.full_like(x, -99.)
    gx = torch.randn(1, 16, 14, 256, 256, device=x.device)
    for start, count, offset in ((0, 4, 1), (24, 10, 2), (54, 10, 2)):
        dest = dx[:, :, start:start + count]
        module.store_dx_window(gx, dest, offset)
        assert torch.equal(dest, gx[:, :, offset:offset + count])
        dest.fill_(-99.)
        assert (dx == -99.).all().item()
    print("PASS dx halo offsets and guard regions")
    ext = op._load_extension()
    if getattr(ext, "supports_interior_dx", False):
        # Compare the two ACLNN output contracts at both edges and inside.
        dy = torch.randn(1, 32, 12, 256, 256, device=x.device)
        for left, right in ((0, 1), (1, 1), (1, 0)):
            params = (dy, gx, weight, None, ones, (0, 1, 1), ones, 1,
                      True, False, False, False, False, left, right)
            full = ext.conv3d_gelu_backward(*params)[0]
            compact = ext.conv3d_gelu_backward(*params, trim_dx=True)[0]
            assert torch.equal(compact, full[:, :, 1 + left:13 - right])
        print("PASS compact dx vs full dx")
        # Inspect offsets in the final gradient, including the 31-plane
        # stream boundary. Compare against a full convolution without bias.
        data = x.detach().requires_grad_(True)
        upstream = torch.randn(1, 32, 64, 256, 256, device=x.device)
        native = F.gelu(F.conv3d(data, weight, padding=1), approximate="tanh")
        expected_dx, = torch.autograd.grad(native, data, upstream)
        calls = []
        store = module.store_dx_window

        def record(source, target, offset):
            calls.append((target.storage_offset() // (256 * 256), target.size(2), offset))
            store(source, target, offset)

        backward = ext.conv3d_gelu_backward
        spans = []

        def inspect_window(grad, *params):
            spans.append((grad.storage_offset() // (256 * 256), grad.size(2)))
            result = backward(grad, *params)
            direct = isinstance(params[-1], torch.Tensor)
            if getattr(ext, "supports_window_destination", False):
                assert direct == (grad.size(2) == 12)
            if direct:
                target = params[-1]
                assert result[0].data_ptr() == target.data_ptr()
                calls.append((target.storage_offset() // (256 * 256), target.size(2), 0))
            return result

        with patch.object(module, "store_dx_window", record), patch.object(
                ext, "conv3d_gelu_backward", inspect_window):
            actual = op.conv3d_gelu(data, weight, padding=1, policy="memory")
            actual_dx, = torch.autograd.grad(actual, data, upstream)
        if getattr(ext, "supports_dz_reuse", False):
            assert calls == [(21, 10, 0), (9, 12, 0), (0, 9, 0), (57, 7, 0),
                             (45, 12, 0), (31, 14, 0)], calls
            # These intervals partition dy exactly once across the two streams.
            assert spans == [(20, 12), (8, 12), (0, 8), (56, 8), (44, 12), (32, 12)], spans
        else:
            assert calls == [(21, 10, 0), (11, 10, 0), (0, 11, 0), (57, 7, 0),
                             (47, 10, 0), (37, 10, 0), (31, 6, 0)], calls
        assert (actual_dx - expected_dx).abs().max().item() < 1e-4
        print("PASS reverse depth windows and unbiased dx")
    else:
        print("Using legacy full-window dx")
    pair = torch.randn(2, 16, 112, 160, 160, device=x.device)
    for data in (pair, x, x.transpose(-1, -2)):
        ref = F.gelu(F.conv3d(data, weight, padding=1), approximate="tanh")
        got = op.conv3d_gelu(data, weight, padding=1)
        assert (got - ref).abs().max() < 1e-5 * ref.abs().max()
    print("PASS contiguous and strided inputs without bias")


if __name__ == "__main__":
    main()
    if hasattr(op._load_extension(), "conv_window64"):
        check_plan_addresses()
