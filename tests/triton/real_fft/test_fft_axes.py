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

import os

import pytest
import torch

from oil_gas_ops_prospect.real_fft import real_irfft2, real_irfft3, real_rfft2, real_rfft3
from oil_gas_ops_prospect.real_fft.triton_fft_real import _has_triton


@pytest.fixture(params=["cpu", "npu"])
def device(request):
    if request.param == "npu" and not (
        hasattr(torch, "npu") and torch.npu.is_available() and _has_triton()
    ):
        pytest.skip("requires Triton-Ascend")
    return request.param


@pytest.mark.parametrize("dims,sizes", [
    ((1, 3), (9, 12)),
    ((3, 1), (12, 9)),
    ((-3, -2, -1), (9, 8, 11)),
    ((3, 0, 1), (10, 3, 8)),
    ((0, 2, 3), (2, 7, 12)),
])
@pytest.mark.parametrize("norm", ["ortho", "backward"])
def test_fft_axes(device, dims, sizes, norm):
    torch.manual_seed(41)
    forward, inverse = (real_rfft3, real_irfft3) if len(dims) == 3 else (real_rfft2, real_irfft2)
    kw = dict(dim=dims, s=sizes, norm=norm)
    x = torch.randn(2, 9, 12, 8).transpose(2, 3)
    ref = torch.fft.rfftn(x, **kw)
    data = x.to(device).requires_grad_()
    r, i = forward(data, **kw)
    torch.testing.assert_close(r.cpu(), ref.real, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(i.cpu(), ref.imag, atol=3e-5, rtol=3e-5)
    # Use an independent, non-Hermitian spectrum for the inverse.
    z = torch.randn_like(ref)
    a, b = z.real.to(device).requires_grad_(), z.imag.to(device).requires_grad_()
    y = inverse(a, b, **kw)
    z.requires_grad_()
    expected = torch.fft.irfftn(z, **kw)
    torch.testing.assert_close(y.cpu(), expected, atol=3e-5, rtol=3e-5)
    dy = torch.randn_like(expected)
    y.backward(dy.to(device))
    expected.backward(dy)
    torch.testing.assert_close(a.grad.cpu(), z.grad.real, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(b.grad.cpu(), z.grad.imag, atol=3e-5, rtol=3e-5)
    x.requires_grad_()
    torch.autograd.backward((r, i), (a.detach(), b.detach()))
    torch.fft.rfftn(x, **kw).backward(z.detach())
    torch.testing.assert_close(data.grad.cpu(), x.grad, atol=3e-5, rtol=3e-5)


def test_default_sizes_and_validation(device):
    x = torch.randn(3, 7, 10, device=device)
    parts = real_rfft3(x)
    torch.testing.assert_close(real_irfft3(*parts).cpu(), x.cpu(), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        real_rfft3(x, dim=(0, 1, -2))
    with pytest.raises(ValueError):
        real_rfft3(x, s=(3, 7))
    with pytest.raises(ValueError):
        real_irfft3(parts[0], parts[1][:1])


def test_long_axis_and_cached_calls(device):
    from oil_gas_ops_prospect.real_fft import real_irfft, real_rfft

    for _ in range(2):
        x = torch.randn(2, 352, 7)
        r, i = real_rfft(x.to(device), dim=1)
        ref = torch.fft.rfft(x, dim=1, norm="ortho")
        torch.testing.assert_close(r.cpu(), ref.real, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(i.cpu(), ref.imag, atol=3e-5, rtol=3e-5)
        y = real_irfft(r, i, 352, 1)
        torch.testing.assert_close(y.cpu(), x, atol=3e-5, rtol=3e-5)


def test_inverse_resize_and_reuse(device):
    kw = dict(s=(3, 7, 10), norm="ortho")
    for _ in range(2):
        z = torch.randn(5, 6, 8, dtype=torch.complex64)
        expected = torch.fft.irfftn(z, **kw)
        actual = real_irfft3(z.real.to(device), z.imag.to(device), **kw)
        torch.testing.assert_close(actual.cpu(), expected, atol=3e-5, rtol=3e-5)
        r, i = real_rfft3(actual, **kw)
        ref = torch.fft.rfftn(expected, **kw)
        torch.testing.assert_close(r.cpu(), ref.real, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(i.cpu(), ref.imag, atol=3e-5, rtol=3e-5)


def test_cached_plan_on_another_stream():
    if not (hasattr(torch, "npu") and torch.npu.is_available() and _has_triton()):
        pytest.skip("requires Triton-Ascend")
    x = torch.randn(3, 7, 10, device="npu")
    first = real_rfft3(x)
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        second = real_rfft3(2 * x)
        result = real_irfft3(*second)
    stream.synchronize()
    torch.testing.assert_close(result.cpu(), 2 * x.cpu(), atol=1e-5, rtol=1e-5)
    for old, new in zip(first, second):
        torch.testing.assert_close(new.cpu(), 2 * old.cpu(), atol=1e-5, rtol=1e-5)


@pytest.fixture
def _serial_mkl_fft(device):
    # Keep the repeated CPU round trips off the threaded MKL path in x86 LLT.
    # Restore the runner's thread count even if a numerical check fails.
    if device != "cpu" or not torch.backends.mkl.is_available():
        yield
        return
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.usefixtures("_serial_mkl_fft")
@pytest.mark.parametrize("shape,dims", [
    ((3, 128, 128), (1, 2)),
    ((4, 256, 256), (1, 0, 2)),
    ((4, 128, 256), (0, 2, 1)),
    ((4, 128, 128), (1, 2, 0)),
])
def test_repeated_a3_transforms(device, shape, dims):
    # Repeat with different data to catch accidental reuse of caller tensors.
    forward, inverse = (real_rfft3, real_irfft3) if len(dims) == 3 else (real_rfft2, real_irfft2)
    sizes = tuple(shape[d] for d in dims)
    for _ in range(3):
        x = torch.randn(shape)
        # Use a separable reference independent of the CPU fallback's rfftn.
        ref = torch.fft.rfft(x, dim=dims[-1], norm="ortho")
        for axis in dims[:-1]:
            ref = torch.fft.fft(ref, dim=axis, norm="ortho")
        r, i = forward(x.to(device), dim=dims, norm="ortho")
        torch.testing.assert_close(r.cpu(), ref.real, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(i.cpu(), ref.imag, atol=3e-5, rtol=3e-5)
        before = r.clone(), i.clone()
        actual = inverse(r, i, dim=dims, s=sizes, norm="ortho")
        torch.testing.assert_close(actual.cpu(), x, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close((r, i), before, atol=0, rtol=0)


def test_short_tail_does_not_cap_later_launch():
    from oil_gas_ops_prospect.real_fft.triton_fft_real import _launch_with_block_m_backoff

    launches = []
    for tile in (128, 192):
        _launch_with_block_m_backoff(launches.append, tile, cache_key=("short-tail-test",))
    assert launches == [128, 192]


@pytest.mark.parametrize("n", [128, 256])
def test_real_rows_mask(device, n):
    from oil_gas_ops_prospect.real_fft import real_irfft, real_rfft

    x = torch.randn(113, n)
    r, i = real_rfft(x.to(device), -1)
    y = real_irfft(r, i, n, -1)
    torch.testing.assert_close(y.cpu(), x, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(not _has_triton() or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend")
def test_irfft2_large_tail_npu():
    # On newer compilers a 192/256-column inverse tile can silently miscompute.
    kw = dict(dim=(1, 0), s=(128, 128), norm="ortho")
    for _ in range(2):  # fresh and cached launches with different inputs
        r, i = torch.randn(2, 65, 128, 128, device="npu").unbind()
        expected = torch.fft.irfft2(torch.complex(r, i), **kw)
        actual = real_irfft2(r, i.clone(), **kw)
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)


@pytest.mark.skipif(not _has_triton() or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend")
@pytest.mark.parametrize("n,dims", [
    (128, (1, 2)), (128, (0, 1, 2)), (128, (1, 0, 2)),
    (256, (1, 2)), (256, (1, 0)), (256, (2, 0)), (256, (1, 2, 0)),
    (256, (2, 1, 0)), (256, (0, 1, 2)), (256, (1, 0, 2)),
    (256, (0, 1)), (256, (0, 2, 1)), (256, (2, 0, 1)), (256, (2, 1)),
])
@pytest.mark.parametrize("norm", ["ortho", "backward"])
def test_fft_resident_npu(n, dims, norm):
    forward, inverse = (real_rfft3, real_irfft3) if len(dims) == 3 else (real_rfft2, real_irfft2)
    x = torch.randn(128, n, n, device="npu")
    kw = dict(dim=dims, s=tuple(x.size(d) for d in dims), norm=norm)
    atol = 3e-3 if norm == "ortho" else 1e-2
    ref = torch.fft.rfftn(x, **kw)
    r, i = forward(x, **kw)
    torch.testing.assert_close((r, i), (ref.real, ref.imag), atol=atol, rtol=3e-3)
    torch.testing.assert_close(inverse(r, i, **kw), x, atol=3e-5, rtol=3e-5)
    # Exercise cached launches with fresh input, including mirrored bins.
    y = torch.randn_like(x)
    rr, ii = forward(y, **kw)
    z = torch.fft.rfftn(y, **kw)
    torch.testing.assert_close((rr, ii), (z.real, z.imag), atol=atol, rtol=3e-3)
    torch.testing.assert_close((r, i), (ref.real, ref.imag), atol=atol, rtol=3e-3)


@pytest.mark.skipif(not _has_triton() or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend")
@pytest.mark.parametrize("shape,dims", [
    ((128, 128), (0, 1)),
    ((32, 64, 96), (0, 2)), ((16, 256, 256), (0, 2)), ((128, 128, 128), (0, 2)),
    ((32, 64, 96), (1, 2)), ((32, 64, 96), (1, 0, 2)),
    ((8, 144, 144), (1, 2)), ((8, 144, 144), (0, 1, 2)),
])
@pytest.mark.parametrize("norm", ["ortho", "backward"])
def test_fused_planes_npu(shape, dims, norm):
    forward, inverse = (real_rfft2, real_irfft2) if len(dims) == 2 else (real_rfft3, real_irfft3)
    kw = dict(dim=dims, s=tuple(shape[d] for d in dims), norm=norm)
    for _ in range(2):
        x = torch.randn(shape, device="npu")
        ref = torch.fft.rfftn(x, **kw)
        got = forward(x, **kw)
        torch.testing.assert_close(got, (ref.real, ref.imag), atol=3e-3, rtol=3e-3)
        # Include arbitrary imaginary DC and Nyquist components.
        r, i = (torch.randn_like(v) for v in got)
        expected = torch.fft.irfftn(torch.complex(r, i), **kw)
        torch.testing.assert_close(inverse(r, i, **kw), expected, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(not _has_triton() or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend")
@pytest.mark.parametrize("axis", [0, 1])
def test_packed_endpoints_npu(axis):
    from oil_gas_ops_prospect.real_fft import real_rfft
    from oil_gas_ops_prospect.real_fft.triton_fft_real import _is_a3, _legacy_compiler

    # Alternate DC and Nyquist amplitudes across cached calls. Both
    # imaginary endpoints must be zero even when the allocator reuses data.
    for dc, nyquist in ((1.0, -2.0), (-3.0, 0.5)):
        x = torch.full((128, 256, 256), dc + nyquist, device="npu")
        x.movedim(axis, 0)[1::2].fill_(dc - nyquist)
        r, i = real_rfft(x, dim=axis)
        n = x.size(axis)
        # The ordinary basis computes sin(pi) in floating point. Require
        # exact zero only when the restoration kernel writes the endpoints.
        packed = _is_a3(x.device) and (axis == 0 or not _legacy_compiler())
        for k, value in ((0, dc), (n // 2, nyquist)):
            re, im = r.select(axis, k), i.select(axis, k)
            torch.testing.assert_close(re, torch.full_like(re, value * n**0.5), atol=5e-5, rtol=1e-5)
            torch.testing.assert_close(im, torch.zeros_like(im), atol=0 if packed else 1e-6, rtol=0)


@pytest.mark.skipif(os.getenv("OIL_GAS_OPS_RUN_VOLUME_FFT_TEST") != "1" or not _has_triton()
                    or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend and memory for large volumes")
@pytest.mark.parametrize("n", [256, 512])
@pytest.mark.parametrize("dims", [(2, 0), (0, 2), (2, 1), (1, 2), (0, 1), (1, 0),
                                  (1, 2, 0), (2, 1, 0), (2, 0, 1), (0, 2, 1), (0, 1, 2), (1, 0, 2)])
def test_volume_fft_npu(n, dims):
    forward, inverse = (real_rfft2, real_irfft2) if len(dims) == 2 else (real_rfft3, real_irfft3)
    kw = dict(dim=dims, s=(n,) * len(dims))
    x = torch.randn(n, n, n, device="npu")
    # Check default normalization in units of the orthonormal transform.
    scale = n ** (-len(dims) / 2)
    ref = torch.fft.rfftn(x, norm="ortho", **kw)
    r, i = forward(x, **kw)
    torch.testing.assert_close((r * scale, i * scale), (ref.real, ref.imag), atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(inverse(r, i, **kw), x, atol=3e-4, rtol=3e-4)
    # Check arbitrary half spectra, including imaginary components at both endpoints.
    r.normal_()
    i.normal_()
    ref = torch.fft.irfftn(torch.complex(r, i), norm="ortho", **kw)
    torch.testing.assert_close(inverse(r, i, norm="ortho", **kw), ref, atol=3e-3, rtol=3e-3)


@pytest.mark.skipif(os.getenv("OIL_GAS_OPS_RUN_VOLUME_FFT_TEST") != "1" or not _has_triton()
                    or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend and memory for large volumes")
@pytest.mark.parametrize("n", [256, 512])
@pytest.mark.parametrize("dims", [(0, 2), (1, 2), (0, 1, 2), (1, 0, 2)])
def test_volume_folded_endpoints_npu(n, dims):
    # The two packed real sequences have different phases on the complex
    # axis. Both endpoints can be complex after that axis is transformed.
    t = torch.arange(n, device="npu")
    dc = (t[:, None] % 13 - 6).float() * (t[None, :] % 11 - 5).float()
    ny = (t[:, None] % 7 - 3).float() * (t[None, :] % 17 - 8).float()
    x = dc[..., None] + ny[..., None] * (1 - 2 * (t % 2)).float()
    forward = real_rfft2 if len(dims) == 2 else real_rfft3
    r, i = forward(x, dim=dims, norm="ortho")
    for signal, k in ((dc, 0), (ny, n // 2)):
        ref = torch.fft.fftn(signal.to(torch.complex64), dim=dims[:-1], norm="ortho") * n**0.5
        torch.testing.assert_close((r[..., k], i[..., k]), (ref.real, ref.imag), atol=3e-3, rtol=3e-3)
    for component in (r, i):
        assert component[..., 1:n // 2].abs().max().item() < 3e-3


@pytest.mark.parametrize("n,dims", [
    (256, (0, 1, 2)), (256, (2, 0)), (256, (1, 0)), (256, (1, 2)), (256, (1, 2, 0)),
    (512, (0, 1)), (512, (0, 1, 2)), (512, (0, 2, 1)), (512, (2, 0, 1)),
])
@pytest.mark.parametrize("inverse", [False, True])
def test_volume_dispatch_is_a3_only(monkeypatch, n, dims, inverse):
    from oil_gas_ops_prospect.real_fft import fft2d

    # Exercise the routing guard without allocating a full device volume.
    shape = [n] * 3
    if inverse:
        shape[dims[-1]] = n // 2 + 1
    r = torch.empty(shape, device="meta")
    i = torch.empty_like(r) if inverse else None
    monkeypatch.setattr(fft2d, "_plan_key", lambda *args: object())
    monkeypatch.setattr(fft2d, "_volume_compiler", lambda: True)
    monkeypatch.setattr(fft2d, "_stages", lambda *args: "common")
    monkeypatch.setattr(fft2d, "_volume_fft", lambda *args: "volume")
    for a3, expected in ((False, "common"), (True, "volume")):
        monkeypatch.setattr(fft2d, "_is_a3", lambda device, enabled=a3: enabled)
        assert fft2d._transform_axes(r, i, dims, (n, n, n), "ortho", {}) == expected


@pytest.mark.skipif(os.getenv("OIL_GAS_OPS_RUN_VOLUME_FFT_TEST") != "1" or not _has_triton()
                    or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend and memory for large volumes")
def test_volume_unpack_matches_general_kernel():
    from oil_gas_ops_prospect.real_fft import triton_fft_real as fft

    device = torch.device("npu", torch.npu.current_device())
    if not fft._volume_compiler() or not fft._is_a3(device) or fft._insert_slice is None:
        pytest.skip("requires the A3 volume kernel with insert_slice")
    # Independent packed values expose wrong partners at strip and panel
    # boundaries, even for spectra that a forward FFT would never produce.
    x = torch.randn(512, 516, 256, device=device)
    y = torch.randn_like(x)
    expected = tuple(x.new_empty((512, 512, 257)) for _ in range(2))
    actual = tuple(torch.empty_like(t) for t in expected)
    fft._unfold_512_kernel[(48,)](x, y, *expected, True, False)
    fft._unfold_volume_512_kernel[(48,)](x, y, *actual)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(os.getenv("OIL_GAS_OPS_RUN_VOLUME_FFT_TEST") != "1" or not _has_triton()
                    or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend and memory for large volumes")
def test_volume_striped_spectrum_npu():
    from oil_gas_ops_prospect.real_fft import triton_fft_real as fft

    device = torch.device("npu", torch.npu.current_device())
    if not fft._volume_compiler() or not fft._is_a3(device):
        pytest.skip("requires the A3 volume kernel")
    x = torch.randn(512, 512, 512, device=device)
    for _ in range(2):
        expected = fft._volume_real(x, None, 1)
        actual = fft._volume_real(x, None, 1, striped=True)
        for part, ref in zip(actual, expected):
            restored = part.view(4, 512, 257, 128).permute(1, 2, 0, 3)
            torch.testing.assert_close(restored, ref.view(512, 257, 4, 128), atol=0, rtol=0)
        x.neg_()


@pytest.mark.parametrize("buffers,supported", [(None, True), (1, False), (1, True), (2, True)])
def test_workspace_option_for_packed_launch(monkeypatch, buffers, supported):
    from oil_gas_ops_prospect.real_fft import triton_fft_real as fft

    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **options):
                calls.append((grid, options))
            return launch

    monkeypatch.setattr(fft, "_kernel_grid", lambda blocks: (24,))
    monkeypatch.setattr(fft, "_has_workspace_multibuffer", lambda: supported)
    monkeypatch.setattr(fft, "_complex_endpoints_kernel", Kernel(), raising=False)
    fft._dispatch(None, Kernel(), 1024, (), (), (), (256, False),
                  group=2, endpoint_batches=True, waves=4, buffers=buffers)
    expected = {"set_workspace_multibuffer": buffers} if supported and buffers else {}
    assert calls == [((96,), expected), ((96,), expected)]


@pytest.mark.skipif(os.getenv("OIL_GAS_OPS_RUN_VOLUME_FFT_TEST") != "1" or not _has_triton()
                    or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend and memory for large volumes")
@pytest.mark.parametrize("dims", [(2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1)])
def test_dual_volume_parity_npu(dims):
    from oil_gas_ops_prospect.real_fft import triton_fft_real as fft

    device = torch.device("npu", torch.npu.current_device())
    if not fft._volume_compiler() or not fft._is_a3(device):
        pytest.skip("requires the A3 volume kernel")
    # Off-centre impulses exercise all four signs and the DC/Nyquist rows.
    # Reuse the plan with different data while holding on to the first output.
    x = torch.zeros((256, 256, 256), device=device)
    x[3, 133, 21] = 4096
    x[193, 17, 139] = -2048
    saved = None
    for _ in range(2):
        ref = torch.fft.rfftn(x, dim=dims, norm="ortho")
        out = real_rfft3(x, dim=dims, norm="ortho")
        torch.testing.assert_close(out, (ref.real, ref.imag), atol=3e-3, rtol=3e-3)
        if saved is not None:
            torch.testing.assert_close(saved, (-ref.real, -ref.imag), atol=3e-3, rtol=3e-3)
        saved = out
        x.neg_()


@pytest.mark.skipif(os.getenv("OIL_GAS_OPS_RUN_VOLUME_FFT_TEST") != "1" or not _has_triton()
                    or not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires Triton-Ascend and memory for large volumes")
@pytest.mark.parametrize("volume", [False, True])
def test_packed_256_all_rows_npu(volume):
    from oil_gas_ops_prospect.real_fft import triton_fft_real as fft

    device = torch.device("npu", torch.npu.current_device())
    if not fft._volume_compiler() or not fft._is_a3(device):
        pytest.skip("requires the A3 volume kernel")
    r = torch.randn((256, 256, 129), device=device)
    i = torch.randn_like(r)
    out = tuple(torch.full((256, 256, 128), float("nan"), device=device) for _ in range(2))
    fft._pack_256_kernel[(48,)](r, i, *out, volume)
    axes = (0, 1) if volume else (1,)

    def mirror(x):
        return torch.roll(torch.flip(x, axes), (1,) * len(axes), axes)

    dc_r, dc_i = r[..., 0], i[..., 0]
    ny_r, ny_i = r[..., 128], i[..., 128]
    real = (dc_r + mirror(dc_r) - ny_i + mirror(ny_i)) * 0.5
    imag = (dc_i - mirror(dc_i) + ny_r + mirror(ny_r)) * 0.5
    for actual, src, first in zip(out, (r, i), (real, imag)):
        torch.testing.assert_close(actual[..., 0], first, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(actual[..., 1:], src[..., 1:128], atol=0, rtol=0)
