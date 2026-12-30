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

"""二维与三维实数 FFT，半谱轴为 dim[-1]，实部与虚部分开存储。

NPU 上的二维和三维路径使用一个实数变换，再对其余每个轴各调用一次复数
DFT kernel。逆变换按相反顺序进行。复数基包含归一化系数。相邻的
128/256 点轴走末轴特化和对齐布局。A3 另有平面融合、蝶形 packed 和
256³/512³ 体积路径；这些路径不在 A2 上启用。

分离式二维实现保留给代数自检，公开 NPU 接口不再走该路径。

非 NPU、Triton 不可用或输入不是 ``float32`` 时回退到 ``torch.fft``，便于在
CPU 上做精度自检。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from .triton_fft_real import (
    _AXIS_TRANSPOSE_MIN_N,
    _ComplexAxis,
    _real_rows,
    _plan_key,
    _recording,
    _complex_axis,
    _exchange_planes,
    _folded_volume_plane,
    _pad_spectrum,
    _inverse_packed_256,
    _pack_volume,
    _volume_compiler,
    _dual_volume_256,
    _volume_complex,
    _volume_real,
    _fused_plane,
    _fold_real,
    _split_last,
    _to_first,
    _has_triton,
    _is_a3,
    _legacy_compiler,
    _is_npu_tensor,
    real_irfft,
    real_rfft,
)

__all__ = ["real_rfft2", "real_irfft2", "real_rfft3", "real_irfft3"]

# ---------------------------------------------------------------------------------------------
# 参数校验与 shape 处理
# ---------------------------------------------------------------------------------------------

def _resolve_dims(dim, ndim: int, rank=2) -> tuple[int, ...]:
    """把 ``dim`` 归一化成非负、互不相同的轴下标。"""
    if isinstance(dim, int):
        raise TypeError(f"dim must be a {rank}-element sequence of ints, got {dim!r}")
    try:
        dims = tuple(dim)
    except TypeError:
        raise TypeError(f"dim must be a {rank}-element sequence of ints, got {dim!r}") from None
    if len(dims) != rank:
        raise ValueError(f"dim must have exactly {rank} elements, got {dims!r}")
    out: list[int] = []
    for d in dims:
        if not isinstance(d, int):
            raise TypeError(f"dim elements must be int, got {d!r}")
        if not -ndim <= d < ndim:
            raise IndexError(f"dim {d} is out of range for a {ndim}-D input")
        out.append(d % ndim)
    if len(set(out)) != rank:
        raise ValueError(f"transform dimensions must be distinct, got {dims!r}")
    return tuple(out)


def _resolve_sizes(s: Sequence[int] | None, rank=2) -> tuple[int, ...] | None:
    """校验 ``s``。``None`` 表示沿用输入尺寸。"""
    if s is None:
        return None
    sizes = tuple(int(v) for v in s)
    if len(sizes) != rank:
        raise ValueError(f"s must have exactly {rank} elements, got {sizes!r}")
    if any(v <= 0 for v in sizes):
        raise ValueError(f"s must be strictly positive, got {sizes!r}")
    return sizes


def _resize_dim(t: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """把 ``t`` 的 ``dim`` 轴裁到或零填充到 ``size``（与 ``torch.fft`` 的 ``s`` 语义一致）。"""
    cur = t.shape[dim]
    if cur == size:
        return t
    if cur > size:
        return t.narrow(dim, 0, size)
    pads = [0] * (2 * t.dim())
    pads[2 * (t.dim() - 1 - dim) + 1] = size - cur
    return F.pad(t, pads)


# ---------------------------------------------------------------------------------------------
# 1-D 原语：非末轴且长度较大时先搬轴
# ---------------------------------------------------------------------------------------------

def _rfft_1d(x: torch.Tensor, dim: int, norm: str, opts: dict, rfft=None):
    """``rfft`` 沿 ``dim``；非末轴且长度较大时先 ``movedim`` 到末轴再变换。"""
    rfft = rfft or real_rfft
    ax = dim % x.dim()
    n = x.shape[ax]
    if ax == x.dim() - 1 or n <= _AXIS_TRANSPOSE_MIN_N:
        return rfft(x, dim=ax, norm=norm, **opts)
    xt = x.movedim(ax, -1).contiguous()
    re, im = rfft(xt, dim=-1, norm=norm, **opts)
    return re.movedim(-1, ax), im.movedim(-1, ax)


def _irfft_1d(xr: torch.Tensor, xi: torch.Tensor, n: int, dim: int, norm: str, opts: dict,
              irfft=None):
    """``irfft`` 沿 ``dim``；与 :func:`_rfft_1d` 相同的搬轴兜底。"""
    irfft = irfft or real_irfft
    ax = dim % xr.dim()
    if ax == xr.dim() - 1 or n <= _AXIS_TRANSPOSE_MIN_N:
        return irfft(xr, xi, n=n, dim=ax, norm=norm, **opts)
    xrt = xr.movedim(ax, -1).contiguous()
    xit = xi.movedim(ax, -1).contiguous()
    out = irfft(xrt, xit, n=n, dim=-1, norm=norm, **opts)
    return out.movedim(-1, ax)


# ---------------------------------------------------------------------------------------------
# 全谱补全与复数 FFT（全部基于实序列的 1-D rFFT）
# ---------------------------------------------------------------------------------------------

def _fill_half_spectrum(xr: torch.Tensor, xi: torch.Tensor, n: int, dim: int):
    """在 ``dim`` 上把半谱补成全谱（不归一化、不改 dtype）。"""
    keep = xr.shape[dim]
    tail = n - keep
    if tail <= 0:
        return xr, xi
    return (
        torch.cat((xr, xr.narrow(dim, 1, tail).flip((dim,))), dim=dim),
        torch.cat((xi, (-xi.narrow(dim, 1, tail)).flip((dim,))), dim=dim),
    )


def _hermitian(xr: torch.Tensor, xi: torch.Tensor, n: int, dim: int):
    """半谱（长度 ``n//2+1``）补成全谱（长度 ``n``）：``X[n-k] = conj(X[k])``。

    沿末轴（stride 1 轴）``flip`` 在 910B 上会退化成一个很慢的 kernel（同形状下比
    沿非末轴慢两个数量级），而 ``movedim`` 本身很便宜。所以末轴的情形先把该轴搬到
    0 再做镜像，最后搬回。形状与数值完全一致。
    """
    if xr.dim() == 1 or dim != xr.dim() - 1:
        return _fill_half_spectrum(xr, xi, n, dim)
    r0, i0 = xr.movedim(dim, 0), xi.movedim(dim, 0)
    out_r, out_i = _fill_half_spectrum(r0, i0, n, 0)
    return out_r.movedim(0, dim), out_i.movedim(0, dim)


def _cfft(a: torch.Tensor, b: torch.Tensor, n: int, dim: int, opts: dict, rfft=None):
    """``a + i b``（两者均为实序列，长度 ``n``）的完整复数 FFT，``ortho`` 归一化。"""
    ar, ai = _hermitian(*_rfft_1d(a, dim, "ortho", opts, rfft), n, dim)
    br, bi = _hermitian(*_rfft_1d(b, dim, "ortho", opts, rfft), n, dim)
    return ar - bi, ai + br


def _cifft(zr: torch.Tensor, zi: torch.Tensor, n: int, dim: int, opts: dict, rfft=None):
    """``zr + i zi``（长度 ``n`` 的完整谱）的复数逆，``ortho`` 归一化。"""
    # IFFT_ortho(z) = conj(FFT_ortho(conj(z)))，ortho 下不需要除以 n。
    fr, fi = _cfft(zr, -zi, n, dim, opts, rfft)
    return fr, -fi


# ---------------------------------------------------------------------------------------------
# 分离式二维核心（rfft / irfft 可替换，便于在 CPU 上验证同一套代数）
# ---------------------------------------------------------------------------------------------

def _rfft2_separable(x: torch.Tensor, dim1: int, dim2: int, norm: str, opts: dict, rfft=None):
    """``torch.fft.rfft2`` 的分离式实现，输出半谱落在 ``dim2``。"""
    h, w = x.shape[dim1], x.shape[dim2]
    fr, fi = _rfft_1d(x, dim2, "ortho", opts, rfft)   # 实输入 -> 半谱
    xr, xi = _cfft(fr, fi, h, dim1, opts, rfft)       # 复数 -> 全谱
    if norm == "backward":
        scale = math.sqrt(h * w)
        xr, xi = xr * scale, xi * scale
    return xr, xi


def _irfft2_separable(xr: torch.Tensor, xi: torch.Tensor, h: int, w: int, dim1: int, dim2: int,
                      norm: str, opts: dict, irfft=None, rfft=None):  # noqa: PLR0913
    """``torch.fft.irfft2`` 的分离式实现，输入半谱落在 ``dim2``。"""
    ar, ai = _cifft(xr, xi, h, dim1, opts, rfft)       # 全谱复数逆
    out = _irfft_1d(ar, ai, w, dim2, "ortho", opts, irfft)   # 半谱 -> 实数
    if norm == "backward":
        out = out / math.sqrt(h * w)
    return out


# ---------------------------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------------------------

class _Rfft2CpuFunction(torch.autograd.Function):
    """``torch.fft.rfft2`` on CPU with a materialised gradient.

    ``rfft2``'s own backward is an ``irfft2``, which plans an MKL DFTI transform. oneMKL rejects
    the layout a ``.sum()`` produces upstream (stride-0 grad_output), so the differentiable case is
    routed here and the grad_output is made dense before the adjoint runs.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, h: int, w: int, dim1: int, dim2: int, norm: str):
        ctx.h, ctx.w, ctx.dim1, ctx.dim2, ctx.norm = h, w, dim1, dim2, norm
        ref = torch.fft.rfft2(x, s=(h, w), dim=(dim1, dim2), norm=norm)
        return ref.real, ref.imag

    @staticmethod
    def backward(ctx, grad_r, grad_i):
        h, w, d1, d2, norm = ctx.h, ctx.w, ctx.dim1, ctx.dim2, ctx.norm
        grad_r, grad_i = grad_r.contiguous(), grad_i.contiguous()
        # ad_rfft2(g) = irfft2(g * w) * h*w for "backward", with w = 1 at DC/Nyquist and 0.5
        # elsewhere (the inverse of irfft's mirror-bin weights).
        weights = grad_r.new_full((w // 2 + 1,), 0.5)
        weights[0] = 1.0
        if w % 2 == 0:
            weights[-1] = 1.0
        shape = [1] * grad_r.dim()
        shape[d2] = w // 2 + 1
        spec = torch.complex(grad_r, grad_i) * weights.view(shape)
        out = torch.fft.irfft2(spec, s=(h, w), dim=(d1, d2), norm=norm)
        if norm == "backward":
            out = out * (h * w)
        return out, None, None, None, None, None


def _use_npu_path(t: torch.Tensor) -> bool:
    return _is_npu_tensor(t) and _has_triton() and t.dtype == torch.float32


class _Irfft2CpuFunction(torch.autograd.Function):
    """``torch.fft.irfft2`` on CPU with a materialised gradient.

    The CPU fallback runs ``torch.fft.irfft2`` directly, so its backward is PyTorch's own and
    uses an MKL DFTI plan. oneMKL rejects some layouts that reach it: ``.sum()`` hands the
    transform a stride-0 grad_output, and the transform's own output gradient inherits that
    layout, which is what raises "Inconsistent configuration parameters". ``.contiguous()``
    here makes both the forward input and the backward result dense, so the DFTI plan always
    sees the same shape/strides in both directions.
    """

    @staticmethod
    def forward(ctx, spectrum: torch.Tensor, h: int, w: int, dim1: int, dim2: int, norm: str):
        ctx.h, ctx.w, ctx.dim1, ctx.dim2, ctx.norm = h, w, dim1, dim2, norm
        return torch.fft.irfft2(spectrum.contiguous(), s=(h, w), dim=(dim1, dim2), norm=norm)

    @staticmethod
    def backward(ctx, grad_y):
        h, w, d1, d2, norm = ctx.h, ctx.w, ctx.dim1, ctx.dim2, ctx.norm
        # The adjoint of irfft2 is a full fft2 of grad_output, restricted to the half spectrum and
        # weighted by irfft's sum weights (1 at DC and Nyquist, 2 elsewhere for the mirrored bins).
        grad_y = grad_y.contiguous()
        full = torch.fft.fft2(grad_y, dim=(d1, d2), norm=norm)
        spec = full.narrow(d2, 0, w // 2 + 1)
        # fft2 with the same ``norm`` already matches irfft2's scaling for "ortho"; "backward"
        # additionally leaves the h*w factor to undo.
        if norm == "backward":
            spec = spec / (h * w)
        weights = spec.new_full((w // 2 + 1,), 2.0)
        weights[0] = 1.0
        if w % 2 == 0:
            weights[-1] = 1.0
        shape = [1] * spec.dim()
        shape[d2] = w // 2 + 1
        return spec * weights.view(shape), None, None, None, None, None


def _check_norm(norm: str) -> None:
    if norm not in ("backward", "ortho"):
        raise ValueError(f"norm must be 'backward' or 'ortho', got {norm!r}")


def _rfft_opts(block_n: int | None, block_m: int | None, block_k: int | None) -> dict:
    return {"block_n": block_n, "block_m": block_m, "block_k": block_k}


def real_rfft2(
    x: torch.Tensor,
    s: Sequence[int] | None = None,
    dim: tuple[int, int] | Sequence[int] = (-2, -1),
    norm: str = "backward",
    block_n: int | None = None,
    block_m: int | None = None,
    block_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """二维实数正向 FFT，返回半谱的 ``(real, imag)``。

    语义与 ``torch.fft.rfft2(x, s=s, dim=dim, norm=norm)`` 一致：``dim[1]`` 轴的
    长度变为 ``n // 2 + 1``，``dim[0]`` 轴保持全谱长度。支持 autograd。

    | 参数 | 说明 |
    |------|------|
    | ``x`` | 实数张量；NPU 路径要求 ``float32`` |
    | ``s`` | 两个变换轴的信号长度，``None`` 表示沿用输入尺寸；长度不符时按 ``torch.fft`` 语义裁断或零填充 |
    | ``dim`` | 两个变换轴，必须互不相同 |
    | ``norm`` | ``"backward"``（默认，与 torch 一致）或 ``"ortho"`` |
    | ``block_n`` / ``block_m`` / ``block_k`` | 透传给一维 kernel 的分块参数 |

    非 NPU、Triton 不可用或输入不是 ``float32`` 时回退 ``torch.fft.rfft2``。
    """
    _check_norm(norm)
    if x.is_complex():
        raise TypeError(f"real_rfft2 expects a real input, got dtype {x.dtype}")
    dim1, dim2 = _resolve_dims(dim, x.dim())
    sizes = _resolve_sizes(s)
    if sizes is not None:
        x = _resize_dim(_resize_dim(x, dim1, sizes[0]), dim2, sizes[1])
    h, w = x.shape[dim1], x.shape[dim2]

    if not _use_npu_path(x):
        if not x.requires_grad:
            ref = torch.fft.rfft2(x, s=(h, w), dim=(dim1, dim2), norm=norm)
            return ref.real, ref.imag
        # Same MKL DFTI pitfall as real_irfft2's backward (rfft2's own backward is an irfft2,
        # which chokes on the stride-0 grad a ``.sum()`` produces), so go through a Function
        # that keeps the gradient dense in both directions.
        return _Rfft2CpuFunction.apply(x.contiguous(), h, w, dim1, dim2, norm)

    return _transform_axes(x, None, (dim1, dim2), (h, w), norm, _rfft_opts(block_n, block_m, block_k))


def real_irfft2(
    xr: torch.Tensor,
    xi: torch.Tensor,
    s: Sequence[int] | None = None,
    dim: tuple[int, int] | Sequence[int] = (-2, -1),
    norm: str = "backward",
    block_k: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
) -> torch.Tensor:
    """二维实数逆 FFT：半谱 ``(xr, xi)`` -> 实数张量。

    语义与 ``torch.fft.irfft2(complex(xr, xi), s=s, dim=dim, norm=norm)`` 一致，
    包括 ``s`` 对半谱轴的裁断/零填充。支持 autograd。

    | 参数 | 说明 |
    |------|------|
    | ``xr`` / ``xi`` | 半谱实部、虚部，shape 必须相同 |
    | ``s`` | 重建后的两个轴长度，``None`` 时 ``s = (xr.shape[dim0], (xr.shape[dim1] - 1) * 2)`` |
    | ``dim`` | 两个变换轴，必须互不相同；半谱在 ``dim[1]`` 上 |
    | ``norm`` | ``"backward"``（默认，与 torch 一致）或 ``"ortho"`` |
    | ``block_k`` / ``block_m`` / ``block_n`` | 透传给一维 kernel 的分块参数 |

    非 NPU、Triton 不可用或输入不是 ``float32`` 时回退 ``torch.fft.irfft2``。
    """
    _check_norm(norm)
    if xr.shape != xi.shape:
        raise ValueError(f"xr and xi must have the same shape, got {xr.shape} and {xi.shape}")
    if xr.is_complex():
        raise TypeError(f"real_irfft2 expects real tensors, got dtype {xr.dtype}")
    dim1, dim2 = _resolve_dims(dim, xr.dim())
    sizes = _resolve_sizes(s)
    if sizes is None:
        h = xr.shape[dim1]
        w = (xr.shape[dim2] - 1) * 2
        if w <= 0:
            raise ValueError(
                f"cannot infer the output length from a half-spectrum of length "
                f"{xr.shape[dim2]} on dim[1]; pass s explicitly"
            )
    else:
        h, w = sizes
    # ``s`` 与 torch 一致地裁断/零填充两条谱轴。
    xr = _resize_dim(xr, dim1, h)
    xi = _resize_dim(xi, dim1, h)
    half = w // 2 + 1
    xr = _resize_dim(xr, dim2, half)
    xi = _resize_dim(xi, dim2, half)

    if not _use_npu_path(xr):
        # The CPU fallback is a plain ``torch.fft.irfft2``, so its backward is PyTorch's own and
        # plans an MKL DFTI transform. oneMKL rejects some layouts that reach that backward: a
        # ``.sum()`` upstream hands it a stride-0 grad_output, which then disagrees with the
        # forward plan's configuration. Route the differentiable case through a Function that
        # materialises the gradient, so the DFTI plan always sees dense, matching strides.
        if not (xr.requires_grad or xi.requires_grad):
            return torch.fft.irfft2(
                torch.complex(xr.contiguous(), xi.contiguous()), s=(h, w),
                dim=(dim1, dim2), norm=norm,
            )
        return _Irfft2CpuFunction.apply(
            torch.complex(xr, xi), h, w, dim1, dim2, norm
        )

    if xi.device != xr.device or xi.dtype != xr.dtype:
        raise ValueError("xr and xi must have the same device and dtype")
    return _transform_axes(xr, xi, (dim1, dim2), (h, w), norm, _rfft_opts(block_n, block_m, block_k))


def _run_sequence(plans, r, i):
    # Adjacent stages run on the same stream. When shapes agree the last
    # forward stage can reuse the first stage's now-dead pair of tensors.
    get_stream = plans[0][-1]
    stream = get_stream(r.device.index) if get_stream else None
    scratch = None
    for j, (runner, basis, shape, pair, inplace, _) in enumerate(plans):
        if inplace:
            runner(r, i, *basis, r, i, stream=stream)
            continue
        if not pair:
            out = r.new_empty(shape)
            runner(r, i, *basis, out, stream=stream)
            return out
        if j == 2 and scratch is not None and scratch[0] is not r and scratch[0].shape == shape:
            a, b = scratch
        else:
            a = torch.empty_like(r) if r.shape == shape else r.new_empty(shape)
            b = torch.empty_like(a)
        if i is None:
            runner(r, *basis, a, b, stream=stream)
            scratch = a, b
        else:
            runner(r, i, *basis, a, b, stream=stream)
        r, i = a, b
    return r, i


_sequences = {}
_STRIDED_PLANES = {(32, 64, 96), (128, 128, 128)}
_PLANE_SHAPES = {(128, 128), (32, 64, 96), (8, 144, 144), (128, 128, 128)}


def _volume_fft(r, i, dims, n, scale, opts, key):
    inverse = i is not None
    if n == 256 and not inverse and len(dims) == 3 and dims[-1] != 2:
        plans = []
        token = _recording.set(plans)
        try:
            result = _dual_volume_256(r, dims[-1] == 0, scale)
        finally:
            _recording.reset(token)
        if len(plans) == 3:
            if len(_sequences) >= 64:
                _sequences.clear()
            _sequences[key] = plans
        return result
    # Avoid a power-of-two plane stride on the real axis. Keep the
    # swapped layout through the complex stages and restore it only once.
    swap = dims[-1] == 0
    if n == 256 and inverse and dims == (2, 0):
        # Exchange the first two axes while writing the complex inverse.
        r, i = _volume_complex(r, i, 2, True, scale, swap=True)
        return _volume_real(r, i, 1, swap=True)
    if swap and inverse and 1 in dims:
        r, i = _volume_complex(r, i, 0, True, scale if len(dims) == 2 else 1.0, swap=True)
        if len(dims) == 3:
            r, i = _volume_complex(r, i, 2, True, scale)
        if n == 256:
            return _volume_real(r, i, 1, swap=True)
        out = _volume_real(r, i, 1)
        return _exchange_planes(out)
    if swap:
        dims = tuple((1, 0, 2)[d] for d in dims)
        # The 256-point forward kernel reads axis 0 directly and emits
        # the same layout as a middle-axis transform on exchanged planes.
        if n != 256 or inverse:
            r = _exchange_planes(r)
        if inverse:
            i = _exchange_planes(i)
    axis = dims[-1]
    if inverse and n == 256 and axis == 2 and 1 in dims:
        return _inverse_packed_256(r, i, len(dims) == 3, scale)
    if inverse and n == 512 and axis == 2 and 1 in dims:
        # In 3D, keep the two radix-4 stages in
        # panel order until the final real transform restores natural order.
        if len(dims) == 3:
            r, i = _volume_complex(*_pack_volume(r, i), 1, True, 1.0, panels=True)
            r, i = _volume_complex(r, i, 0, True, scale, panels=True)
            return _volume_real(r, i, 2, panels=True)
        r, i = _pad_spectrum(r), _pad_spectrum(i)
    if inverse and n == 512 and dims == (0, 2):
        r, i = _volume_complex(*_pack_volume(r, i, cross=True), 0, True, scale, panels=True)
        return _volume_real(r, i, 2, panels=True)
    if not inverse and n == 512 and dims == (0, 2):
        return _folded_volume_plane(r, scale, cross=True)
    if not inverse and n == 256 and dims == (0, 2):
        # Fold planes 128 apart before the real row DFT. Both stages
        # keep the same parity split, so no plane transpose is needed.
        r, i = _real_rows(r, None, n, packed=True, cross=True)
        return _complex_axis(r, i, 0, False, scale, 129, cross=True)
    if not inverse and axis == 2 and 1 in dims:
        if n == 512:
            return _folded_volume_plane(r, scale, volume=len(dims) == 3)
        factor = scale if len(dims) == 2 else 1.0
        r, i = _real_rows(r, None, n, packed=True, volume=len(dims) == 3)
        r, i = _complex_axis(r, i, 1, False, factor, 129)
        return (r, i) if len(dims) == 2 else _volume_complex(r, i, 0, False, scale, folded=True, buffers=2)
    # The last-axis complex transform commutes with a plane butterfly.
    # Only fold planes when axis 0 will consume the two parity halves.
    fold = not inverse and n == 256 and axis == 1 and 0 in dims
    # The 256³ transforms that exchange planes or finish a complex row
    # pass can use a single workspace slot. Keep (0, 1) on its default.
    buffers = 1 if n == 256 and not inverse and (swap or 2 in dims) else None
    if not inverse and n == 512 and not swap and dims == (0, 1):
        # Keep the real and complex stages on the same 128-column strips.
        r, i = _volume_real(r, None, 1, striped=True)
        return _volume_complex(r, i, 0, False, scale, striped=True)
    if not inverse:
        if n == 512 or axis == 1:
            r, i = _volume_real(r, None, axis, fold=fold, swap=swap and n == 256, buffers=buffers)
        else:
            r, i = _rfft_1d(r, axis, "ortho", opts)
    # Full-spectrum axes commute. Finish on axis 0 to combine the
    # butterfly and the layout restoration for half spectra on axis 0.
    axes = dims[:-1] if len(dims) == 2 else (2 if axis == 1 else 1, 0)
    if n == 512 and len(dims) == 3 and axis == 1 and not swap:
        # Gather each group of 32 rows across planes and keep the half
        # spectrum outermost until the final Cube restores natural order.
        r, i = _volume_complex(r, i, 2, inverse, 1.0, swap=True)
        r, i = _volume_complex(r, i, 0, inverse, scale, from_planes=True)
        return _volume_real(r, i, 1) if inverse else (r, i)
    for d in axes:
        if swap and not inverse and (d == 0 or len(dims) == 2):
            return _volume_complex(r, i, d, False, scale, swap=True, folded=fold, buffers=buffers)
        r, i = _volume_complex(r, i, d, inverse, scale if d == axes[-1] else 1.0,
                               folded=fold and d == 0, buffers=buffers)
    if inverse:
        if n == 256 and swap:
            return _volume_real(r, i, axis, swap=True)
        out = _volume_real(r, i, axis) if n == 512 or axis == 1 else _irfft_1d(r, i, n, axis, "ortho", opts)
        return _exchange_planes(out) if swap else out
    if swap:
        return _exchange_planes(r), _exchange_planes(i)
    return r, i


def _transform_axes(r, i, dims, sizes, norm, opts):
    inverse = i is not None
    scale = 1.0 if norm == "ortho" else math.prod(sizes) ** (-0.5 if inverse else 0.5)
    grad = torch.is_grad_enabled() and (r.requires_grad or (inverse and i.requires_grad))
    if grad or any(opts.values()):
        return _stages(r, i, dims, sizes, scale, opts, False)
    inputs = (r, i) if inverse else (r,)
    key = _plan_key(inputs, dims, "sequence", sizes, scale, inverse)
    if key is None:
        return _stages(r, i, dims, sizes, scale, opts, False)
    plans = _sequences.get(key)
    if plans is not None:
        return _run_sequence(plans, r, i)

    # Keep volume eligibility checks off the cached path for other shapes.
    n = sizes[-1]
    if (r.ndim == 3 and n in (256, 512) and all(v == n for v in sizes)
            and all(r.size(d) == n for d in range(3) if d != dims[-1])
            and _volume_compiler() and _is_a3(r.device)):
        return _volume_fft(r, i, dims, n, scale, opts, key)
    if dims[-1] != r.ndim - 1 and n > _AXIS_TRANSPOSE_MIN_N:
        return _stages(r, i, dims, sizes, scale, opts, False)

    # Record only immutable launch descriptors. No user data or stream is
    # retained. The context-local list keeps concurrent first calls separate.
    plans = []
    token = _recording.set(plans)
    try:
        aligned = (dims[-1] == r.ndim - 1 and sizes[-1] in (128, 256)
                   and r.ndim - 2 in dims[:-1] and r.size(-2) in (128, 256))
        shape = (*r.shape[:-1], sizes[-1])
        # For 256 columns only the inverse benefits from fusing the two products.
        strided = dims == (0, 2) and (shape in _STRIDED_PLANES or (inverse and shape == (16, 256, 256)))
        adjacent = dims[-1] == r.ndim - 1 and r.ndim - 2 in dims[:-1] and shape in _PLANE_SHAPES
        # Plane fusion, first-axis folding and packed butterflies stay on A3.
        fused = (strided or adjacent) and not _legacy_compiler() and _is_a3(r.device)
        if fused:
            if inverse:
                if len(dims) == 3:
                    r, i = _complex_axis(r, i, 0, True, 1.0)
                result = _fused_plane(r, scale, sizes[-1], i, strided)
            else:
                result = _fused_plane(r, scale if len(dims) == 2 else 1.0, sizes[-1], strided=strided)
                if len(dims) == 3:
                    result = _complex_axis(*result, 0, False, scale, reuse=True)
        elif (not inverse and r.shape == (128, 256, 256)
              and dims[-1] in (0, 1) and not _legacy_compiler() and _is_a3(r.device)):
            # Fold before the real transform and keep the requested half spectrum.
            if dims == (2, 1):
                result = _complex_axis(*_fold_real(r, first=False), 2, False, scale)
            else:
                r, i = _fold_real(r, first=True) if 1 in dims else _split_last(r)
                result = _to_first(r, i, scale if len(dims) == 2 else 1.0, half_first=dims[-1] == 0)
                if len(dims) == 3:
                    result = _complex_axis(*result, 2, False, scale)
        else:
            result = _stages(r, i, dims, sizes, scale, opts, aligned)
    finally:
        _recording.reset(token)
    if len(plans) == len(dims) - int(fused):
        if len(_sequences) >= 64:
            _sequences.clear()
        _sequences[key] = plans
    return result


def _stages(r, i, dims, sizes, scale, opts, aligned):
    inverse = i is not None
    axes = dims[:-1]
    if aligned:
        # The full-spectrum axes commute. Put the penultimate dimension
        # next to the real transform so only one intermediate needs padding.
        adjacent = r.ndim - 2
        axes = tuple(d for d in axes if d != adjacent) + (adjacent,)
    if not inverse:
        if aligned:
            # Packed butterflies are A3-only. A2 keeps the padded aligned layout.
            packed = r.shape == (128, 256, 256) and not _legacy_compiler() and _is_a3(r.device)
            r, i = _real_rows(r, None, sizes[-1], padded=not packed, packed=packed)
        else:
            r, i = _rfft_1d(r, dims[-1], "ortho", opts)
        axes = axes[::-1]
    for axis in axes:
        factor = scale if axis == axes[-1] else 1.0
        if aligned and axis == adjacent:
            pitch = sizes[-1] // 2 + (16 if inverse else 1)
            r, i = _complex_axis(r, i, axis, inverse, factor, pitch)
        elif torch.is_grad_enabled() and (r.requires_grad or i.requires_grad):
            r, i = _ComplexAxis.apply(r, i, axis, inverse, factor)
        else:
            # Reuse only intermediates produced in this call. The first
            # complex stage of the inverse still reads caller-owned data.
            reuse = not inverse or axis != axes[0]
            r, i = _complex_axis(r, i, axis, inverse, factor, reuse=reuse)
    if inverse:
        if aligned:
            return _real_rows(r, i, sizes[-1], padded=True)
        return _irfft_1d(r, i, sizes[-1], dims[-1], "ortho", opts)
    return r, i


def _prepare3(x, s, dim, norm, inverse):
    _check_norm(norm)
    if x.is_complex():
        raise TypeError("expected real tensors")
    dims = _resolve_dims(dim, x.ndim, 3)
    sizes = _resolve_sizes(s, 3)
    if sizes is None:
        sizes = tuple(x.size(d) for d in dims)
        if inverse:
            sizes = (*sizes[:-1], 2 * (sizes[-1] - 1))
        if min(sizes) <= 0:
            raise ValueError("transform lengths must be positive, pass s explicitly")
    return dims, sizes


def real_rfft3(x: torch.Tensor, s=None, dim=(-3, -2, -1), norm="backward"):
    """Like torch.fft.rfftn over three axes, returning separate real and imaginary tensors."""
    dims, sizes = _prepare3(x, s, dim, norm, False)
    if not _use_npu_path(x):
        z = torch.fft.rfftn(x, s=sizes, dim=dims, norm=norm)
        return z.real, z.imag
    for axis, size in zip(dims, sizes):
        x = _resize_dim(x, axis, size)
    return _transform_axes(x, None, dims, sizes, norm, {})


def real_irfft3(xr: torch.Tensor, xi: torch.Tensor, s=None, dim=(-3, -2, -1), norm="backward"):
    """Inverse of real_rfft3. Specify s for odd lengths on the half-spectrum axis."""
    if xr.shape != xi.shape or xr.device != xi.device or xr.dtype != xi.dtype:
        raise ValueError("xr and xi must have the same shape, device and dtype")
    dims, sizes = _prepare3(xr, s, dim, norm, True)
    if not _use_npu_path(xr):
        return torch.fft.irfftn(torch.complex(xr, xi), s=sizes, dim=dims, norm=norm)
    for axis, size in zip(dims, (*sizes[:-1], sizes[-1] // 2 + 1)):
        xr = _resize_dim(xr, axis, size)
        xi = _resize_dim(xi, axis, size)
    return _transform_axes(xr, xi, dims, sizes, norm, {})
