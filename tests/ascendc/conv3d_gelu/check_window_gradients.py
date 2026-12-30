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
"""Regression checks for depth halos, tail windows and per-sample ACLNN launches."""
import os
from itertools import product
from unittest import TestCase

from test_conv3d_gelu_npu import _conv_ref, _sync, conv3d_gelu, torch, torch_npu
from conv3d_gelu import _load_extension


def check_binding_params():
    """Call pybind directly so Python validation cannot hide a missing native check."""
    ext = _load_extension()
    x = torch.randn(2, 16, 2, 4, 4, device="npu:0")
    w = torch.randn(16, 16, 3, 3, 3, device=x.device)
    ones = (1, 1, 1)
    bad = (1, 0, 1)
    check = TestCase()
    for stride, dilation, name in ((bad, ones, "stride"), (ones, bad, "dilation")):
        args = (x, w, None, stride, ones, dilation, 1)
        with check.assertRaisesRegex(RuntimeError, name + " must be > 0"):
            ext.conv3d_gelu_forward(*args, split_batch=True)
        with check.assertRaisesRegex(RuntimeError, name + " must be > 0"):
            ext.conv3d_gelu_backward(x, *args, True, True, False, split_batch=True)
    with check.assertRaisesRegex(RuntimeError, "invalid conv output size"):
        ext.conv3d_gelu_forward(x, w, None, (2, 1, 1), (0, 0, 0), ones, 1)
    print("PASS native parameter validation")


def check_case(split, planes, use_bias, policy="memory", depth=13, batch=2):
    torch.manual_seed(19)
    # Take a strided input and gradient so the contiguous copies are tested too.
    x = torch.randn(batch, 16, depth, 16, 32, device="npu:0")[..., ::2].requires_grad_()
    w = torch.randn(16, 16, 3, 3, 3, device=x.device, requires_grad=True)
    b = torch.randn(16, device=x.device, requires_grad=True) if use_bias else None
    dy = torch.randn(batch, 16, depth, 16, 32, device=x.device)[..., ::2]
    ref = _conv_ref(x, w, b, 1, 1, 1, "zeros")
    refs = torch.autograd.grad(ref, (x, w, b) if use_bias else (x, w), dy)
    _sync()
    ext = _load_extension()
    ones = (1, 1, 1)
    params = (ones, ones, ones, 1)
    os.environ["OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK"] = str(planes)
    for mask in product((False, True), repeat=3):
        if not any(mask) or (mask[2] and not use_bias):
            continue
        args = tuple(v.detach().requires_grad_(want) if v is not None else None
                     for v, want in zip((x, w, b), mask))
        if split:
            y = ext.conv3d_gelu_forward(*args, *params, False, True)
            grads = ext.conv3d_gelu_backward(dy, *args, *params, *mask, False, True)
            assert all((g is not None) == want for g, want in zip(grads, mask))
        else:
            y = conv3d_gelu(*args, padding=1, policy=policy)
            y.backward(dy)
            grads = tuple(v.grad if v is not None else None for v in args)
        _sync()
        assert (y - ref).abs().max() < 1e-5 * ref.abs().max()
        for i, (got, expected) in enumerate(zip(grads, refs)):
            if mask[i]:
                diff = got - expected
                error = diff.abs().max() if i == 0 else diff.norm() / expected.norm().clamp_min(1e-8)
                assert error.item() < 1e-4, (split, planes, mask, i, error.item())
    print("PASS", split, planes, use_bias, policy, depth, batch)


if __name__ == "__main__":
    os.environ.pop("OIL_GAS_OPS_CONV3D_GELU_BWD_MB", None)
    os.environ["OIL_GAS_OPS_CONV3D_GELU_IMPL"] = "ascendc"
    torch.npu.set_device(0)
    torch_npu.npu.conv.allow_hf32 = False
    check_binding_params()
    for bias in (False, True):
        for chunk in (1, 4, 6):
            check_case(False, chunk, bias)
            check_case(False, chunk, bias, batch=1)
        check_case(True, 0, bias)
        for depth in (8, 13, 16):
            check_case(False, 0, bias, "speed", depth)
