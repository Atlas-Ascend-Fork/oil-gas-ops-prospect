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

import math
import os
from contextvars import ContextVar
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import Dict, Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments can still import this module.
    triton = None
    tl = None


try:
    from triton.language.extra.cann.extension import insert_slice as _insert_slice
except ImportError:  # Older Triton-Ascend releases use the general unpacker.
    _insert_slice = None


_BasisKey = Tuple[int, torch.device, str]
_basis_cache: Dict[_BasisKey, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
# (freq_len, n) transposes of the four make_basis matrices; last-axis irfft / rfft-bwd.
_basis_tn_cache: Dict[_BasisKey, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


# Above this length the full strided real basis may overflow L1.
_AXIS_TRANSPOSE_MIN_N = 320
_AICORE_NUM: int | None = None


def _get_aicore_num(default: int = 20) -> int:
    global _AICORE_NUM
    if _AICORE_NUM is not None:
        return _AICORE_NUM
    try:
        import torch_npu  # type: ignore[import-not-found]
        import triton.runtime.driver as driver
    except ImportError:
        _AICORE_NUM = default
        return default
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return default
    try:
        device = torch_npu.npu.current_device()
        properties = driver.active.utils.get_device_properties(device)
        _AICORE_NUM = int(properties.get("num_aicore", default))
    except Exception:
        return default
    return _AICORE_NUM


def _kernel_grid(num_blocks: int) -> tuple[int]:
    """Launch one program per logical block, capped by the physical AICore count."""
    return (max(1, min(_get_aicore_num(), int(num_blocks))),)


def _is_npu_tensor(x: torch.Tensor) -> bool:
    return x.device.type == "npu"


_HAS_TRITON = triton is not None and tl is not None


def _has_triton() -> bool:
    return _HAS_TRITON


def _round_up(x: int, mult: int = 16) -> int:
    """Round ``x`` up to a multiple of ``mult`` (>= mult); used to size tl.dot tiles."""
    return max(mult, (int(x) + mult - 1) // mult * mult)


# Row-tile (M) size for the DFT matmul kernels. These are tall-skinny GEMMs
# (rows ~= millions, n/freq_len tiny), so a big row-tile amortizes the per-block
# launch/index overhead and turns the work into a few large tl.dot calls per
# core. 512 was the fastest across a 128/256/512 sweep on 910B for the profiled
# n=41/freq_len=21 shape (rfft/irfft fwd ~24ms, fwd+bwd ~38ms) and fits on-chip
# (fp32 accumulators <=128KB in L0C). Override with OIL_GAS_OPS_FFT_BLOCK_M to re-sweep
# on other shapes/hardware (drop to 256/128 if a shape overflows UB/L0C).
_DEFAULT_FFT_BLOCK_M = 512


_CACHED_DEFAULT_BLOCK_M: int | None = None


def _default_block_m() -> int:
    global _CACHED_DEFAULT_BLOCK_M
    if _CACHED_DEFAULT_BLOCK_M is not None:
        return _CACHED_DEFAULT_BLOCK_M
    try:
        v = int(os.environ.get("OIL_GAS_OPS_FFT_BLOCK_M", ""))
        _CACHED_DEFAULT_BLOCK_M = v if v > 0 else _DEFAULT_FFT_BLOCK_M
    except (TypeError, ValueError):
        _CACHED_DEFAULT_BLOCK_M = _DEFAULT_FFT_BLOCK_M
    return _CACHED_DEFAULT_BLOCK_M


# Ascend 910B L0C (cube accumulator) capacity. The kernels keep their fp32
# ``tl.dot`` accumulators (``acc``/``acc_r``/``acc_i``) resident in L0C, so their
# total size must fit here or BiShengIR aborts with "cc overflow". The default
# BLOCK_M=512 was tuned for freq_len~21 (2 * 512 * 32 * 4B = 128KB, right at the
# limit); larger freq_len/n (e.g. size 64 -> freq_len 33 -> padded 48) would need
# 192KB and overflow. We therefore shrink BLOCK_M per shape so the accumulators
# always fit, independent of the (fixed) other tile dim.
_ASCEND_L0C_ACC_BYTES = 128 * 1024
# 910B L1/cbuf ≈ 512KB。tl.dot 操作数（含 double-buffer）按 2 份计。
_ASCEND_L1_CBUF_BYTES = 512 * 1024
_FP32_BYTES = 4


def _cap_block_m_for_l0c(block_m: int, tile_other: int, num_acc: int) -> int:
    """Shrink ``block_m`` so ``num_acc`` fp32 ``(block_m, tile_other)`` accumulators fit in L0C.

    ``tile_other`` is the accumulator's other (non-row) tile dim in elements
    (already 16-rounded), ``num_acc`` the number of simultaneously live fp32
    accumulators in the kernel. Keeps the result 16-aligned for ``tl.dot``.
    """
    if tile_other <= 0 or num_acc <= 0:
        return block_m
    max_m = _ASCEND_L0C_ACC_BYTES // (num_acc * int(tile_other) * _FP32_BYTES)
    max_m -= max_m % 16
    max_m = max(16, max_m)
    return max(16, min(int(block_m), max_m))


def _cap_block_m_for_cbuf(block_m: int, tile_k: int, tile_n: int, num_operands: int = 6) -> int:
    """Shrink ``block_m`` so ping-pong ``(M,K)`` + ``(K,N)`` tiles fit in 65% L1.

    ``(K,N)`` does not grow with M. The old ``num_operands * M * max(K,N)``
    treated B as scaling with M and forced last-axis n=128 ``BLOCK_M`` to 96.
    ``num_operands`` is unused; kept so existing call sites stay valid.
    Overflow still falls back through ``_launch_with_block_m_backoff``.
    """
    del num_operands
    tk, tn = int(tile_k), int(tile_n)
    if tk <= 0 or tn <= 0:
        return block_m
    budget = int(_ASCEND_L1_CBUF_BYTES * 0.65)
    rest = budget - 2 * tk * tn * _FP32_BYTES
    if rest <= 0:
        return 16
    max_m = rest // (2 * tk * _FP32_BYTES)
    max_m -= max_m % 16
    max_m = max(16, max_m)
    return max(16, min(int(block_m), max_m))


# (K,N) 单拍上限：n=128 已验证的 128×64。n=256 的 256×144 与 BLOCK_M 无关，
# 单拍就要 4980736 bits（L1 仅 4194304）。kernel 已按 tile_k 循环，缩小 K/N 即可。
_ASCEND_L1_MAX_KN = 128 * 64


def _align16(x: int) -> int:
    x = max(16, int(x))
    return x - (x % 16)


def _cap_block_kn_for_cbuf(tile_k: int, tile_n: int, max_kn: int = _ASCEND_L1_MAX_KN) -> tuple[int, int]:
    """Shrink K/N tiles so a (K,N) operand pair fits in 910B L1."""
    tk, tn = _align16(tile_k), _align16(tile_n)
    while tk * tn > max_kn and (tk > 16 or tn > 16):
        if tk >= tn and tk > 16:
            tk = _align16(tk // 2)
        elif tn > 16:
            tn = _align16(tn // 2)
        else:
            break
    return tk, tn


_TILE_CACHE: Dict[tuple, tuple] = {}


def _cap_fft_tiles(block_m: int, tile_k: int, tile_n: int, num_acc: int) -> tuple[int, int, int]:
    """Cap K/N first (L1), then M (L0C + remaining L1)."""
    key = (int(block_m), int(tile_k), int(tile_n), int(num_acc))
    hit = _TILE_CACHE.get(key)
    if hit is not None:
        return hit
    tile_k, tile_n = _cap_block_kn_for_cbuf(tile_k, tile_n)
    block_m = _cap_block_m_for_l0c(block_m, tile_n, num_acc=num_acc)
    block_m = _cap_block_m_for_cbuf(block_m, tile_k, tile_n)
    out = (block_m, tile_k, tile_n)
    _TILE_CACHE[key] = out
    return out


def _extent_tile(extent: int, block_m: int) -> int:
    """Do not pad the row tile past the real extent (small last-axis rfft)."""
    return min(int(block_m), _round_up(extent))


# Substrings identifying BiShengIR on-chip buffer overflows that scale with the
# row tile: "cc overflow" (L0C accumulators) and "cbuf overflow" (L1 tl.dot
# operands). Both are fixed by shrinking BLOCK_M.
_BLOCK_M_OVERFLOW_MARKERS = ("cbuf overflow", "cc overflow", "overflow")


def _exception_text(err: BaseException) -> str:
    parts: list[str] = []
    cur: BaseException | None = err
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(str(cur))
        parts.append(repr(cur))
        parts.extend(str(a) for a in getattr(cur, "args", ()))
        for attr in ("error_detail", "detail", "message", "stderr", "output", "stdout"):
            val = getattr(cur, attr, None)
            if val:
                parts.append(str(val) if not isinstance(val, bytes) else val.decode("utf-8", "replace"))
        cur = cur.__cause__ or cur.__context__
    return "\n".join(parts)


def _is_block_m_overflow(err: BaseException) -> bool:
    msg = _exception_text(err).lower()
    if any(marker in msg for marker in _BLOCK_M_OVERFLOW_MARKERS):
        return True
    # torch_npu 有时把 BiShengIR 失败包成 ERR99999，正文不含 overflow
    # 字样；缩小 BLOCK_M 不改变数值，对编译失败做一次回退是安全的。
    return any(tok in msg for tok in ("bisheng", "mlircompilation", "ccec", "ttadapter"))


# Maps a caller-supplied ``cache_key`` (kernel site + shape-dependent tile
# sizes + device) to the last ``BLOCK_M`` that actually compiled. Only the
# static L0C cap (see ``_cap_block_m_for_l0c``) is cheap to predict; the L1/cbuf
# footprint (tl.dot operands, multi-buffering) is not, so the *first* call for
# a given shape may still need to back off through one or more failing sizes
# before landing on a compilable one. Without this cache, every subsequent
# call would blindly retry from the capped default and re-pay for the failing
# ``bishengir-compile`` subprocess invocation(s) on *every single call* (Triton
# only caches successful compiles, never failed ones) -- this was measured to
# make some kernels ~30x slower than their (first-try-successful) counterparts
# in steady state. Caching the resolved value lets repeat calls jump straight
# to the known-good ``BLOCK_M``.
_BLOCK_M_RESOLVED_CACHE: Dict[tuple, int] = {}


def _launch_with_block_m_backoff(launch, block_m: int, min_block_m: int = 16, cache_key: tuple | None = None):
    """Call ``launch(block_m)``; on an NPU on-chip buffer overflow, halve the
    (16-aligned) row tile and retry until it compiles or reaches ``min_block_m``.

    The FFT kernels keep both their ``tl.dot`` operands (L1/cbuf) and fp32
    accumulators (L0C/cc) on-chip, and both scale with the row tile ``BLOCK_M``.
    The exact footprint (multi-buffering, compiler temporaries) is hard to
    predict per shape/hardware, so beyond the static L0C cap we also back off on
    the actual compile error. Kernel math is independent of ``BLOCK_M``, so
    retries never change results.

    If ``cache_key`` is given, the last successfully-compiled ``BLOCK_M`` for
    that key is reused as the starting point (capped at the caller's
    requested ``block_m``), so repeat calls with the same shape skip straight
    past sizes already known to overflow instead of re-attempting (and
    re-paying compile cost for) them every time.
    """
    bm = max(min_block_m, int(block_m))
    bm -= bm % 16
    bm = max(min_block_m, bm)
    if cache_key is not None:
        # A tile limited by a previous tensor's short tail says nothing
        # about which larger tiles fit. Only reuse a backoff for that request.
        cache_key = (*cache_key, bm)
        cached_bm = _BLOCK_M_RESOLVED_CACHE.get(cache_key)
        if cached_bm is not None and cached_bm < bm:
            bm = cached_bm
    while True:
        try:
            result = launch(bm)
            if cache_key is not None:
                _BLOCK_M_RESOLVED_CACHE[cache_key] = bm
            return result
        except Exception as err:  # noqa: BLE001 - re-raised unless it is a row-tile overflow
            if bm <= min_block_m or not _is_block_m_overflow(err):
                raise
            bm = max(min_block_m, (bm // 2) - ((bm // 2) % 16))


def _fold_phase(numer: torch.Tensor, period: int, unit: float) -> torch.Tensor:
    """Phase ``unit * numer``, folding the integer ``numer`` into one ``period`` first.

    Same reduction as the downstream Fourier matrices (``src.common.fourier._fold_phase``).
    Unreduced ``2*pi/n * k * t`` in float32 already has ~2e-4 rad error at n~320, which
    ``cos``/``sin`` pass through as an amplitude error and set the transform floor
    around 3e-5 relative. Folding then evaluating in float64 drops that to ~3e-7.
    """
    return unit * (numer % period).to(torch.float64)


def make_basis(n: int, device: torch.device, norm: str):
    if norm != "ortho":
        raise ValueError(f"only norm='ortho' is supported, got {norm!r}")

    key = (n, device, norm)
    cached = _basis_cache.get(key)
    if cached is not None:
        return cached

    freq_len = n // 2 + 1
    t = torch.arange(n)
    k = torch.arange(freq_len)
    # (freq, time) integer products; e^{2πi k t / n} is periodic in k*t with period n.
    phase = _fold_phase(k[:, None] * t[None, :], n, 2.0 * math.pi / float(n))
    scale = float(n) ** -0.5
    cos_kt = torch.cos(phase)
    sin_kt = torch.sin(phase)

    # rfft computes X @ basis where basis has shape (n, freq_len).
    rfft_cos = (cos_kt.transpose(0, 1) * scale).to(dtype=torch.float32, device=device).contiguous()
    rfft_sin = ((-sin_kt).transpose(0, 1) * scale).to(dtype=torch.float32, device=device).contiguous()

    # irfft reconstructs the omitted conjugate half exactly like torch.fft.irfft.
    # DC / Nyquist imag weights do not matter: sin is 0 there for integer t.
    weight = torch.ones(freq_len, dtype=torch.float64)
    weight[1:(n + 1) // 2] = 2.0
    w_phase = weight[:, None]
    irfft_cos = ((cos_kt * w_phase).transpose(0, 1) * scale).to(dtype=torch.float32, device=device).contiguous()
    irfft_sin = ((sin_kt * w_phase).transpose(0, 1) * scale).to(dtype=torch.float32, device=device).contiguous()

    cached = (rfft_cos, rfft_sin, irfft_cos, irfft_sin)
    _basis_cache[key] = cached
    return cached


def _make_basis_tn(n: int, device: torch.device, norm: str):
    """Cached ``(freq_len, n)`` transposes. Public ``make_basis`` stays ``(n, freq_len)``."""
    key = (n, device, norm)
    cached = _basis_tn_cache.get(key)
    if cached is not None:
        return cached
    rfft_cos, rfft_sin, irfft_cos, irfft_sin = make_basis(n, device, norm)
    cached = (
        rfft_cos.transpose(0, 1).contiguous(),
        rfft_sin.transpose(0, 1).contiguous(),
        irfft_cos.transpose(0, 1).contiguous(),
        irfft_sin.transpose(0, 1).contiguous(),
    )
    _basis_tn_cache[key] = cached
    return cached


if _has_triton():

    @triton.jit
    def _two_cube_rows_kernel(xr, xi, c32, s32, neg32, c16, s16, neg16, tw_r, tw_i, yr, yi,
                              blocks: tl.constexpr, swap: tl.constexpr):
        # Cooley-Tukey: time = 16*k + j, frequency = q + 32*l.
        # Process 32 independent rows together to fill the Cube tiles.
        k = tl.arange(0, 32)
        j = tl.arange(0, 16)
        a = tl.arange(0, 512)
        t = tl.arange(0, 1024)
        idx = k[:, None] * 32 + k[None, :]
        c = tl.load(c32 + idx)
        s = tl.load(s32 + idx)
        minus = tl.load(neg32 + idx)
        idx2 = j[None, :] * 16 + j[:, None]
        co = tl.load(c16 + idx2)
        si = tl.load(s16 + idx2)
        neg = tl.load(neg16 + idx2)
        f = k[:, None] * 16 + a[None, :] % 16
        wr = tl.load(tw_r + f)
        wi = tl.load(tw_i + f)
        for p in range(tl.program_id(0), blocks, tl.num_programs(0)):
            off = (p * 32 + a[None, :] // 16) * 512 + f
            if swap:
                # Gather 32 rows across planes. The [257, 512, 512] result
                # is final for (2, 0) and feeds the 3D plane transform.
                off = (((p % 16) * 32 + a[None, :] // 16) * 257 + p // 16) * 512 + f
            x = tl.load(xr + off)
            y = tl.load(xi + off)
            r = tl.dot(minus, y, tl.dot(c, x))
            i = tl.dot(c, y, tl.dot(s, x))
            # Rotate by W_512**(q*j), then combine q and the row index.
            # Both DFTs keep the small Fourier matrix on the left.
            u = tl.reshape(r * wr - i * wi, (1024, 16))
            v = tl.reshape(r * wi + i * wr, (1024, 16))
            out = (p * 32 + t[:, None] % 32) * 512 + j[None, :] * 32 + t[:, None] // 32
            tl.store(yr + out, tl.trans(tl.dot(neg, tl.trans(v), tl.dot(co, tl.trans(u)))))
            tl.store(yi + out, tl.trans(tl.dot(co, tl.trans(v), tl.dot(si, tl.trans(u)))))


    @triton.jit
    def _cube_complex_kernel(xr, xi, cos, sin, neg, yr, yi, n: tl.constexpr, width: tl.constexpr,
                             blocks: tl.constexpr, bm: tl.constexpr,
                             radix: tl.constexpr, inverse: tl.constexpr, swap: tl.constexpr,
                             panels: tl.constexpr, folded: tl.constexpr, from_planes: tl.constexpr,
                             striped: tl.constexpr):
        pid = tl.program_id(0)
        m: tl.constexpr = n // radix
        k = tl.arange(0, m)
        # For f = radix * j + q, each successive 128-point panel
        # contributes a power of exp(±2πi q/radix). Fold before the dot.
        q = pid % radix
        f = k * radix + q
        idx = f[:, None] * n + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        minus = tl.load(neg + idx)
        for block in range(pid, blocks, tl.num_programs(0)):
            lead = block // (radix * tl.cdiv(width, bm))
            b = block // radix % tl.cdiv(width, bm) * bm + tl.arange(0, bm)
            off = (lead * n + k[:, None]) * width + b[None, :]
            out = (lead * n + f[:, None]) * width + b[None, :]
            # The 3D transform reads [257, 512, 512] for both signs.
            # Only the input address changes. Keep q and the output order.
            if swap or from_planes:
                plane = block // (radix * (n // bm))
                column = block // radix % (n // bm) * bm + tl.arange(0, bm)
                if inverse or from_planes:
                    off = (plane * n + k[:, None]) * n + column[None, :]
                else:
                    out = (plane * n + f[:, None]) * n + column[None, :]
            step = m * (n if from_planes or (swap and inverse) else width)
            if striped:
                # (0, 1) reads [strip, plane, frequency, lane]. Two adjacent
                # 64-column tiles fill one strip. Keep the natural output.
                strip = block // radix % (n // bm) // 2
                lane = block // radix % 2 * bm + tl.arange(0, bm)
                freq = block // (radix * (n // bm))
                off = ((strip * n + k[:, None]) * (n // 2 + 1) + freq) * 128 + lane[None, :]
                step = m * (n // 2 + 1) * 128
            if panels:
                # Store axis 1 as [residue, tile, group, plane, 16 rows, 64 columns].
                tile = block // 4 % 4
                col = tl.arange(0, bm)[None, :]
                if width == 256:
                    out = ((((q * 4 + tile) * 8 + k[:, None] // 16) * n + lead) * 16 + k[:, None] % 16) * bm + col
                else:
                    row = block // 16
                    if width == 512 * 256 + 128:
                        # (0, 2) reads the folded rows directly. Skip the
                        # 128-float gap at the end of each input plane.
                        off = k[:, None] * width + row * 256 + tile * 64 + col
                        step = m * width
                    else:
                        # The 3D middle stage has already grouped 16 rows.
                        group = (row % 4 * 4 + tile) * 8 + row // 64
                        off = ((group * n + k[:, None]) * 16 + row // 4 % 16) * bm + col
                        step = m * 16 * bm
                    # Separate 64x256 panels by 128 floats to avoid a power-of-two store stride.
                    out = ((q * 8 + row // 64) * m + k[:, None]) * 16512 + row % 64 * 256 + tile * 64 + col
            # The real stage may have already formed x[t] +/- x[t+n/2].
            # q selects the half. For radix 4 the two remaining panels
            # differ by W_4**q, so only a sign or a quarter turn remains.
            if folded:
                off = off + (q % 2) * ((radix // 2) * step)
                ar = tl.load(xr + off)
                ai = tl.load(xi + off)
                if radix == 4:
                    br = tl.load(xr + off + step)
                    bi = tl.load(xi + off + step)
                    if q == 0:
                        a = ar + br
                        d = ai + bi
                    elif q == 2:
                        a = ar - br
                        d = ai - bi
                    elif q == 1:
                        a = ar + bi
                        d = ai - br
                    else:
                        a = ar - bi
                        d = ai + br
                else:
                    a = ar
                    d = ai
            else:
                ar = tl.load(xr + off, b[None, :] < width, 0.)
                ai = tl.load(xi + off, b[None, :] < width, 0.)
                br = tl.load(xr + off + step, b[None, :] < width, 0.)
                bi = tl.load(xi + off + step, b[None, :] < width, 0.)
                if radix == 4:
                    cr = tl.load(xr + off + 2 * step, b[None, :] < width, 0.)
                    ci = tl.load(xi + off + 2 * step, b[None, :] < width, 0.)
                    dr = tl.load(xr + off + 3 * step, b[None, :] < width, 0.)
                    di = tl.load(xi + off + 3 * step, b[None, :] < width, 0.)
                    if q == 0:
                        a = (ar + cr) + (br + dr)
                        d = (ai + ci) + (bi + di)
                    elif q == 2:
                        a = (ar + cr) - (br + dr)
                        d = (ai + ci) - (bi + di)
                    elif q == (3 if inverse else 1):
                        a = (ar - cr) + (bi - di)
                        d = (ai - ci) - (br - dr)
                    else:
                        a = (ar - cr) - (bi - di)
                        d = (ai - ci) + (br - dr)
                else:
                    if q == 0:
                        a = ar + br
                        d = ai + bi
                    else:
                        a = ar - br
                        d = ai - bi
            real = tl.dot(minus, d, tl.dot(c, a))
            imag = tl.dot(c, d, tl.dot(s, a))
            if swap or panels:
                tl.store(yr + out, real)
                tl.store(yi + out, imag)
            else:
                tl.store(yr + out, real, b[None, :] < width)
                tl.store(yi + out, imag, b[None, :] < width)



    @triton.jit
    def _dual_fold_256_kernel(x, cos, sin, yr, yi, lead: tl.constexpr, n: tl.constexpr,
                              half: tl.constexpr, width: tl.constexpr, swap: tl.constexpr):
        # Transform axis 0 or 1. Fold the other two axes while all four
        # input strips are still real. Consecutive programs visit four adjacent
        # rows before changing parity. A grid divisible by 8 keeps the
        # outer parity fixed for each program, even across loop iterations.
        pid = tl.program_id(0)
        k = tl.arange(0, n)
        f = tl.arange(0, half)
        idx = f[:, None] * 256 + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for block in range(pid, lead * 2, tl.num_programs(0)):
            row = block // 16 * 4 + block % 4
            col = block // 8 % 2 * 128 + tl.arange(0, half)
            if swap:
                src = (k[:, None] * 256 + row) * width + col[None, :]
            else:
                src = (row * 256 + k[:, None]) * width + col[None, :]
            step: tl.constexpr = 128 * 256 if swap else 128 * 256 * 256
            a = tl.load(x + src)
            b = tl.load(x + src + step)
            u = a + tl.where(pid // 4 % 2 == 0, 1.0, -1.0) * b
            # Start in the output half and load the opposite half next.
            # The odd branch starts on the right, so subtract in reverse.
            delta = half - width * (block // 8 % 2)
            d = tl.load(x + src + delta)
            e = tl.load(x + src + step + delta)
            v = d + tl.where(pid // 4 % 2 == 0, 1.0, -1.0) * e
            if block // 8 % 2 == 0:
                value = u + v
            else:
                value = v - u
            # [outer parity, row, half-spectrum, inner parity, column].
            plane = row + pid // 4 % 2 * 128
            dst = (plane * 129 + f[:, None]) * width + col[None, :]
            tl.store(yr + dst, tl.dot(c, value))
            tl.store(yi + dst, tl.dot(s, value))


    @triton.jit
    def _dual_complex_256_kernel(xr, xi, cos, sin, neg, yr, yi, last: tl.constexpr, swap: tl.constexpr):
        # Both stages reduce 128 samples. The first product writes
        # [half-spectrum, last-axis frequency, folded outer row], so the
        # second product sees the same 128-column butterfly layout.
        pid = tl.program_id(0)
        k = tl.arange(0, 128)
        parity = pid % 2
        f = k * 2 + parity
        idx = f[:, None] * 256 + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        minus = tl.load(neg + idx)
        for block in range(pid, 129 * 4, tl.num_programs(0)):
            plane = block // 4
            row = block // 2 % 2 * 128 + tl.arange(0, 128)
            if last:
                src = (plane * 256 + row[None, :]) * 256 + parity * 128 + k[:, None]
            else:
                src = (row[None, :] * 129 + plane) * 256 + parity * 128 + k[:, None]
            a = tl.load(xr + src)
            d = tl.load(xi + src)
            real = tl.dot(minus, d, tl.dot(c, a))
            imag = tl.dot(c, d, tl.dot(s, a))
            if last and not swap:
                dst = (f[:, None] * 129 + plane) * 256 + row[None, :]
            else:
                dst = (plane * 256 + f[:, None]) * 256 + row[None, :]
            tl.store(yr + dst, real)
            tl.store(yi + dst, imag)


    @triton.jit
    def _volume_fold_kernel(x, cos, sin, yr, yi, lead_count: tl.constexpr, n: tl.constexpr,
                             half: tl.constexpr, width: tl.constexpr, blocks: tl.constexpr, bm: tl.constexpr,
                             swap: tl.constexpr, fold: tl.constexpr):
        pid = tl.program_id(0)
        # width is the output pitch, including for the endpoint unpacker.
        # Input planes always have n columns.
        branches: tl.constexpr = n // 256
        k = tl.arange(0, 256)
        f = tl.arange(0, 128) * branches + pid % branches
        idx = f[:, None] * n + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for block in range(pid, blocks, tl.num_programs(0)):
            lead = block // (branches * (n // bm))
            b = block // branches % (n // bm) * bm + tl.arange(0, bm)
            if swap and fold:
                # Adjacent programs share two half-plane reads. Parity picks
                # the sum or difference for the subsequent complex DFT.
                stripes: tl.constexpr = width // bm
                lead = block // (2 * stripes)
                b = block // 2 % stripes * bm + tl.arange(0, bm)
            if swap:
                src = (k[:, None] * n + lead) * n + b[None, :]
            else:
                src = (lead * n + k[:, None]) * n + b[None, :]
            v = tl.load(x + src)
            if swap and fold:
                other = tl.load(x + src + half * n)
                v = v + tl.where(pid % 2 == 0, 1.0, -1.0) * other
                lead = lead + pid % 2 * half
            elif fold:
                pair = ((lead ^ half) * n + k[:, None]) * n + b[None, :]
                other = tl.load(x + pair)
                v = tl.where(lead < half, v + other, other - v)
            elif swap:
                # Stage the long-stride load through the vector unit on A3.
                # The opposite basis sign cancels this exact negation.
                v = -v
            else:
                d = tl.load(x + src + half * n)
                if pid % 2 == 0:
                    v = v + d
                else:
                    v = v - d
            if width < n:
                strip = block // branches % (n // bm)
                dst = ((strip * n + lead) * (half + 1) + f[:, None]) * width + tl.arange(0, bm)[None, :]
            else:
                dst = (lead * (half + 1) + f[:, None]) * width + b[None, :]
            tl.store(yr + dst, tl.dot(c, v))
            tl.store(yi + dst, tl.dot(s, v))


    @triton.jit
    def _cube_forward_kernel(x, cos, sin, yr, yi, n: tl.constexpr, width: tl.constexpr,
                             last: tl.constexpr, blocks: tl.constexpr, bm: tl.constexpr):
        pid = tl.program_id(0)
        k = tl.arange(0, n)
        f = tl.arange(0, 80) + pid % 4 * 80
        idx = f[:, None] * n + k[None, :]
        c = tl.load(cos + idx, f[:, None] <= n // 2, 0.)
        s = tl.load(sin + idx, f[:, None] <= n // 2, 0.)
        for block in range(pid, blocks, tl.num_programs(0)):
            lead = block // (4 * (width // bm))
            b = block // 4 % (width // bm) * bm + tl.arange(0, bm)
            if last:
                src = b[:, None] * n + k[None, :]
                dst = b[:, None] * (n // 2 + 1) + f[None, :]
            else:
                src = (lead * n + k[:, None]) * width + b[None, :]
                dst = (lead * (n // 2 + 1) + f[:, None]) * width + b[None, :]
            v = tl.load(x + src)
            if last:
                tl.store(yr + dst, tl.dot(v, tl.trans(c)), f[None, :] <= n // 2)
                tl.store(yi + dst, tl.dot(v, tl.trans(s)), f[None, :] <= n // 2)
            else:
                tl.store(yr + dst, tl.dot(c, v), f[:, None] <= n // 2)
                tl.store(yi + dst, tl.dot(s, v), f[:, None] <= n // 2)


    @triton.jit
    def _pad_spectrum_kernel(x, y):
        col = tl.arange(0, 320)
        for p in range(tl.program_id(0), 512 * 512 // 32, tl.num_programs(0)):
            row = p * 32 + tl.arange(0, 32)
            data = tl.load(x + row[:, None] * 257 + col[None, :], col[None, :] < 257, 0.)
            tl.store(y + row[:, None] * 320 + col[None, :], data)


    @triton.jit
    def _pack_ends_kernel(r, i, yr, yi, cross: tl.constexpr):
        # Project arbitrary endpoint spectra onto their Hermitian parts
        # H(z)[k] = (z[k] + conj(z[-k]))/2, then store H(DC) + i*H(Nyquist).
        # After both inverse complex axes these become two real samples.
        for p in range(tl.program_id(0), 4096, tl.num_programs(0)):
            a = p * 64 + tl.arange(0, 64)
            j = (512 - a // 512) % 512 * 512 + (512 - a % 512) % 512
            if cross:
                j = (512 - a // 512) % 512 * 512 + a % 512
            lane = tl.arange(0, 8)[None, :]
            off = a[:, None] * 257 + lane
            mirror = j[:, None] * 257 + lane
            ar = tl.load(r + off)
            ai = tl.load(i + off)
            br = tl.load(r + mirror)
            bi = tl.load(i + mirror)
            cr = tl.load(r + off + 256, lane == 0, 0.)
            ci = tl.load(i + off + 256, lane == 0, 0.)
            dr = tl.load(r + mirror + 256, lane == 0, 0.)
            di = tl.load(i + mirror + 256, lane == 0, 0.)
            dst = a[:, None] * 256 + lane
            if cross:
                dst = dst + p // 8 * 128
            tl.store(yr + dst, ((ar + br) - (ci - di)) * 0.5, lane == 0)
            tl.store(yi + dst, ((ai - bi) + (cr + dr)) * 0.5, lane == 0)


    @triton.jit
    def _pack_256_kernel(r, i, yr, yi, volume: tl.constexpr):
        # Load 32 entire 129-bin rows contiguously. Skip the last bin of
        # each row locally instead of issuing 32 unaligned 128-bin reads.
        lane = tl.arange(0, 8)[None, :]
        col = tl.arange(0, 128)[None, :]
        g = tl.arange(0, 4096)
        body = g + g // 128
        first = tl.arange(0, 32) * 8
        for p in range(tl.program_id(0), 2048, tl.num_programs(0)):
            a = p * 32 + tl.arange(0, 32)
            plane = (256 - a // 256) % 256 if volume else a // 256
            j = plane * 256 + (256 - a % 256) % 256
            off = a[:, None] * 129 + lane
            mirror = j[:, None] * 129 + lane
            flat = p * 4128 + tl.arange(0, 4128)
            ar = tl.reshape(tl.gather(tl.load(r + flat), body, axis=0), (32, 128))
            ai = tl.reshape(tl.gather(tl.load(i + flat), body, axis=0), (32, 128))
            # Pack H(DC) + i*H(Nyquist). Read bins 0..7 and 121..128 so
            # both endpoints are available without crossing a row boundary.
            br = tl.load(r + mirror)
            bi = tl.load(i + mirror)
            cr = tl.load(r + off + 121)
            ci = tl.load(i + off + 121)
            dr = tl.load(r + mirror + 121)
            di = tl.load(i + mirror + 121)
            rr = (tl.gather(tl.reshape(br, (256,)), first, axis=0)
                  + tl.gather(tl.reshape(di - ci, (256,)), first + 7, axis=0))
            ii = (tl.gather(tl.reshape(cr + dr, (256,)), first + 7, axis=0)
                  - tl.gather(tl.reshape(bi, (256,)), first, axis=0))
            out = a[:, None] * 128 + col
            tl.store(yr + out, tl.where(col == 0, (ar + rr[:, None]) * 0.5, ar))
            tl.store(yi + out, tl.where(col == 0, (ai + ii[:, None]) * 0.5, ai))


    @triton.jit
    def _compact_kernel(x, y, cross: tl.constexpr):
        col = tl.arange(0, 256)
        for p in range(tl.program_id(0), 8192, tl.num_programs(0)):
            row = p * 32 + tl.arange(0, 32)
            data = tl.load(x + row[:, None] * 257 + col[None, :])
            tl.store(y + row[:, None] * 256 + col[None, :] + (p // 16 * 128 if cross else 0), data)


    @triton.jit
    def _cube_inverse_kernel(xr, xi, cos, sin, y, n: tl.constexpr, width: tl.constexpr,
                             last: tl.constexpr, blocks: tl.constexpr, bm: tl.constexpr, bf: tl.constexpr,
                             pitch: tl.constexpr, panels: tl.constexpr, swap: tl.constexpr):
        pid = tl.program_id(0)
        k = tl.arange(0, n // 2 if pitch == n // 2 else n // 2 + 16)
        f = tl.arange(0, bf) + pid % (n // bf) * bf
        idx = k[None, :] * n + f[:, None]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for block in range(pid, blocks, tl.num_programs(0)):
            lead = block // ((n // bf) * (width // bm))
            b = block // (n // bf) % (width // bm) * bm + tl.arange(0, bm)
            if last:
                src = b[:, None] * pitch + k[None, :]
                if panels:
                    # Decode [residue, row group, frequency // 4] once per block.
                    panel = block // 4
                    src = src + panel * 128
                    row = ((panel % 128 * 4 + panel // 1024) * 8 + panel // 128 % 8) * 64 + tl.arange(0, bm)
                    dst = row[:, None] * n + f[None, :]
                else:
                    dst = b[:, None] * n + f[None, :]
            else:
                src = (lead * (n // 2 + 1) + k[:, None]) * width + b[None, :]
                # For a half spectrum on axis 0, restore the original
                # plane order directly on the final 256-point Cube store.
                row = f[:, None] * n + lead if swap else lead * n + f[:, None]
                dst = row * width + b[None, :]
            if last:
                a = tl.load(xr + src, k[None, :] < pitch, 0.)
                d = tl.load(xi + src, k[None, :] < pitch, 0.)
                tl.store(y + dst, tl.dot(d, tl.trans(s), tl.dot(a, tl.trans(c))))
            else:
                a = tl.load(xr + src, k[:, None] <= n // 2, 0.)
                d = tl.load(xi + src, k[:, None] <= n // 2, 0.)
                tl.store(y + dst, tl.dot(s, d, tl.dot(c, a)))


    @triton.jit
    def _exchange_planes_kernel(x, y, h: tl.constexpr, w: tl.constexpr, n: tl.constexpr,
                                tile: tl.constexpr, reverse: tl.constexpr):
        for pid in range(tl.program_id(0), h * w // tile, tl.num_programs(0)):
            if reverse:
                a = pid // (w // tile)
                b = pid % (w // tile) * tile + tl.arange(0, tile)
                v = tl.load(x + (a * w + b[:, None]) * n + tl.arange(0, n)[None, :])
                tl.store(y + (b[:, None] * h + a) * n + tl.arange(0, n)[None, :], v)
            else:
                b = pid // (h // tile)
                a = pid % (h // tile) * tile + tl.arange(0, tile)
                v = tl.load(x + (a[:, None] * w + b) * n + tl.arange(0, n)[None, :])
                tl.store(y + (b * h + a[:, None]) * n + tl.arange(0, n)[None, :], v)


    @triton.jit
    def _fold_volume_rows_kernel(x, cos, sin, yr, yi, bm: tl.constexpr, bf: tl.constexpr,
                                 cross: tl.constexpr, volume: tl.constexpr):
        # Keep parity halves contiguous until after the complex axis.
        pid = tl.program_id(0)
        k = tl.arange(0, 256)
        f = 2 * tl.arange(0, bf) + pid % 2
        idx = f[None, :] * 512 + k[:, None]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for block in range(pid, 512 * 512 // bm * 2, tl.num_programs(0)):
            b = block // 2 * bm + tl.arange(0, bm)
            if volume:
                # Four adjacent programs read the same 2 x 2 group of strips.
                # Bit 0 selects row-frequency parity, bit 1 middle-axis parity.
                strips: tl.constexpr = 256 // bm
                first = block // (4 * strips) * 512 + block // 4 % strips * bm
                b = first + tl.arange(0, bm)
            off = b[:, None] * 512 + k[None, :]
            a = tl.load(x + off)
            d = tl.load(x + off + 256)
            if volume:
                aa = tl.load(x + off + 256 * 512)
                dd = tl.load(x + off + 256 * 512 + 256)
                odd = pid // 2 % 2
                sign = tl.where(odd == 0, 1.0, -1.0)
                a = a + aa * sign
                d = d + dd * sign
                b = b + odd * 256
            if pid % 2 == 0:
                v = a + d
            else:
                v = a - d
            out = b[:, None] * 256 + pid % 2 * bf + tl.arange(0, bf)[None, :]
            if cross:
                # Eight 64-row blocks per plane, two parity branches per block.
                out = out + (block // 16) * 128
            tl.store(yr + out, tl.dot(v, c))
            tl.store(yi + out, tl.dot(v, s))


    @triton.jit
    def _panel_offset(a):
        # Invert the final Cube store for a natural-order flattened row.
        panel = (a % 2048 // 512 * 8 + a % 512 // 64) * 128 + a // 2048
        return panel * 16512 + a % 64 * 256


    @triton.jit
    def _unfold_volume_512_kernel(x, y, r, i):
        # Each strip lies inside a 64-row panel. In local memory append
        # eight DC values and eight Nyquist values after the packed rows.
        rows: tl.constexpr = 8
        q = tl.arange(0, rows)
        lane = tl.arange(0, 8)[None, :]
        a = tl.arange(0, rows * 256)
        b = tl.arange(0, rows * 257)
        col = b % 257
        # Even and odd frequencies occupy separate halves of each row.
        # Only columns 0 and 256 select values from the two appended strips.
        inner = b // 257 * 256 + col % 2 * 128 + col % 256 // 2
        ends = rows * 256 + b // 257 + col // 256 * rows
        order = tl.where(col % 256 == 0, ends, inner)
        for block in range(tl.program_id(0), 512 * 512 // rows, tl.num_programs(0)):
            k = block // 64
            j = block % 64 * rows
            src = _panel_offset(k * 512 + j)
            xr = tl.load(x + src + a)
            xi = tl.load(y + src + a)
            # Z = FFT(DC + i*Nyquist). The conjugate partner reverses
            # both complex axes, including at self-conjugate frequencies.
            mirror = _panel_offset((512 - k) % 512 * 512 + (512 - (j + q)) % 512)
            off = mirror[:, None] + lane
            ar = tl.gather(xr, q * 256, axis=0)
            ai = tl.gather(xi, q * 256, axis=0)
            br = tl.gather(tl.reshape(tl.load(x + off), (rows * 8,)), q * 8, axis=0)
            bi = tl.gather(tl.reshape(tl.load(y + off), (rows * 8,)), q * 8, axis=0)
            ur = _insert_slice(tl.full((rows * 258,), 0., tl.float32), xr, (0,), (rows * 256,), (1,))
            ui = _insert_slice(tl.full((rows * 258,), 0., tl.float32), xi, (0,), (rows * 256,), (1,))
            ur = _insert_slice(ur, (ar + br) * 0.5, (rows * 256,), (rows,), (1,))
            ui = _insert_slice(ui, (ai - bi) * 0.5, (rows * 256,), (rows,), (1,))
            ur = _insert_slice(ur, (ai + bi) * 0.5, (rows * 257,), (rows,), (1,))
            ui = _insert_slice(ui, (br - ar) * 0.5, (rows * 257,), (rows,), (1,))
            dst = block * (rows * 257) + b
            tl.store(r + dst, tl.gather(ur, order, axis=0))
            tl.store(i + dst, tl.gather(ui, order, axis=0))


    @triton.jit
    def _unfold_512_kernel(x, y, r, i, volume: tl.constexpr, cross: tl.constexpr):
        # A 3D tile consumes 16 consecutive rows of a 64-row panel.
        # Duplicate bin zero at 256 to restore both endpoints in one store.
        rows: tl.constexpr = 16 if volume else 8
        per_plane: tl.constexpr = 512 // rows
        per_panel: tl.constexpr = 64 // rows
        a = tl.arange(0, rows * 256)
        b = tl.arange(0, rows * 257)
        col = b % 257
        idx = b // 257 * 256 + col % 2 * 128 + col % 256 // 2
        lane = tl.arange(0, 8)[None, :]
        midx = b // 257 * 8
        blocks: tl.constexpr = (257 if cross else 512) * per_plane
        for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
            k = block // per_plane
            j = (512 - k) % 512
            base = block % per_plane // per_panel * 128 * 16512 + block % per_panel * rows * 256
            h = (k % 4 * 1024 + k // 4) * 16512 + base if volume or cross else block * rows * 256
            ar = tl.gather(tl.load(x + h + a), idx, axis=0)
            ai = tl.gather(tl.load(y + h + a), idx, axis=0)
            if cross:
                # (0, 2) leaves the eight rows in the same order at -k.
                # One program owns both planes and reads each only once.
                t = (j % 4 * 1024 + j // 4) * 16512 + base
                br = tl.gather(tl.load(x + t + a), idx, axis=0)
                bi = tl.gather(tl.load(y + t + a), idx, axis=0)
            else:
                # Axis 1 also changes sign. Gather only the packed DC
                # column from the mirrored rows, in aligned strips.
                u = (512 - (block % per_plane * rows + tl.arange(0, rows))) % 512
                mirror = _panel_offset(j * 512 + u) if volume else (k * 512 + u) * 256
                off = mirror[:, None] + lane
                br = tl.gather(tl.reshape(tl.load(x + off), (rows * 8,)), midx, axis=0)
                bi = tl.gather(tl.reshape(tl.load(y + off), (rows * 8,)), midx, axis=0)
            # Z = FFT(DC + i*Nyquist). Split Z[k] and conj(Z[-k]).
            dc = (ar + br) * 0.5
            ny = (ai + bi) * 0.5
            rr = tl.where(col == 0, dc, tl.where(col == 256, ny, ar))
            ii = tl.where(col == 0, (ai - bi) * 0.5, tl.where(col == 256, (br - ar) * 0.5, ai))
            tl.store(r + block * (rows * 257) + b, rr)
            tl.store(i + block * (rows * 257) + b, ii)
            if cross:
                if k != j:
                    dst = (j * per_plane + block % per_plane) * (rows * 257) + b
                    ro = tl.where(col == 0, dc, tl.where(col == 256, ny, br))
                    io = tl.where(col == 0, (bi - ai) * 0.5, tl.where(col == 256, (ar - br) * 0.5, bi))
                    tl.store(r + dst, ro)
                    tl.store(i + dst, io)


    @triton.jit
    def _real_rows_kernel(
        a, b, c, d, out,
        rows: tl.constexpr, n: tl.constexpr, h: tl.constexpr,
        blocks: tl.constexpr, bm: tl.constexpr, bf: tl.constexpr, inverse: tl.constexpr,
        reverse_dot: tl.constexpr,
    ):
        # Forward pointers: x, cos, -sin, real, imag. Inverse pointers:
        # real, imag, weighted cos, weighted -sin, x. Hoist both matrices
        # outside the persistent loop while the whole contraction fits L1.
        k = tl.arange(0, n)
        f = tl.arange(0, bf)
        if inverse:
            idx = f[:, None] * n + k[None, :]
            cr = tl.load(c + idx, f[:, None] < h, 0.0)
            ci = tl.load(d + idx, f[:, None] < h, 0.0)
        else:
            # Both directions keep each frequency's coefficients contiguous.
            idx = f[None, :] * n + k[:, None]
            cr = tl.load(b + idx, f[None, :] < h, 0.0)
            ci = tl.load(c + idx, f[None, :] < h, 0.0)
        for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
            m = block * bm + tl.arange(0, bm)
            time = m[:, None] * n + k[None, :]
            freq = m[:, None] * h + f[None, :]
            mask = (m[:, None] < rows) & (f[None, :] < h)
            if inverse:
                real = tl.load(a + freq, mask, 0.0)
                imag = tl.load(b + freq, mask, 0.0)
                val = tl.dot(imag, ci, tl.dot(real, cr))
                tl.store(out + time, val, m[:, None] < rows)
            else:
                x = tl.load(a + time, m[:, None] < rows, 0.0)
                if reverse_dot:
                    real = tl.trans(tl.dot(tl.trans(cr), tl.trans(x)))
                    imag = tl.trans(tl.dot(tl.trans(ci), tl.trans(x)))
                else:
                    real = tl.dot(x, cr)
                    imag = tl.dot(x, ci)
                tl.store(d + freq, real, mask)
                tl.store(out + freq, imag, mask)


    @triton.jit
    def _complex_resident_kernel(
        xr, xi, cos, sin, neg, yr, yi,
        n: tl.constexpr, width: tl.constexpr, out_width: tl.constexpr, last: tl.constexpr,
        blocks: tl.constexpr, bm: tl.constexpr, bf: tl.constexpr, inplace: tl.constexpr,
        reverse_dot: tl.constexpr,
    ):
        # The grid is a multiple of nf: each program always owns the same
        # frequency tile and can reuse its basis across the batch.
        nf = n // bf
        nb = tl.cdiv(out_width, bm)
        pid = tl.program_id(0)
        f = (pid % nf) * bf + tl.arange(0, bf)
        k = tl.arange(0, n)
        idx = f[:, None] * n + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        minus = tl.load(neg + idx)
        for block in range(pid, blocks, tl.num_programs(0)):
            lead = block // (nb * nf)
            b = block // nf % nb * bm + tl.arange(0, bm)
            if last:
                # Triton-Ascend 3.2.1 requires binary boolean expressions.
                if n == 256 and (width == n * n and out_width == (n // 2 + 1) * n):
                    # A3 (2, 0) inverse. Read contiguous rows from [129, 256, 256]
                    # and write [256, 129, 256]. Keep division outside the lanes
                    # so each 64-row strip has a single constant output stride.
                    plane = block // (nf * (n // bm))
                    row = block // nf % (n // bm) * bm + tl.arange(0, bm)
                    off = b[None, :] * n + k[:, None]
                    out = (row[None, :] * (n // 2 + 1) + plane) * n + f[:, None]
                elif width != out_width:
                    # Each output plane gathers a row from each input plane.
                    # This restores (half, n, n) without copying two spectra.
                    off = b[None, :] * width + lead * n + k[:, None]
                    out = (lead * out_width + b[None, :]) * n + f[:, None]
                else:
                    off = b[None, :] * n + k[:, None]
                    out = b[None, :] * n + f[:, None]
            else:
                off = (lead * n + k[:, None]) * width + b[None, :]
                out = (lead * n + f[:, None]) * out_width + b[None, :]
            a = tl.load(xr + off, b[None, :] < width, 0.0)
            d = tl.load(xi + off, b[None, :] < width, 0.0)
            # (C @ A).T = A.T @ C.T. Choose the Cube operand order
            # without any global-memory transpose of the input or output.
            if reverse_dot:
                real = tl.trans(tl.dot(tl.trans(d), tl.trans(minus), tl.dot(tl.trans(a), tl.trans(c))))
                imag = tl.trans(tl.dot(tl.trans(d), tl.trans(c), tl.dot(tl.trans(a), tl.trans(s))))
            else:
                real = tl.dot(minus, d, tl.dot(c, a))
                imag = tl.dot(c, d, tl.dot(s, a))
            if inplace:
                # Only legal when bf == n and pitches agree. Each program
                # has read every input for its own disjoint set of columns.
                tl.store(xr + out, real, b[None, :] < out_width)
                tl.store(xi + out, imag, b[None, :] < out_width)
            else:
                tl.store(yr + out, real, b[None, :] < out_width)
                tl.store(yi + out, imag, b[None, :] < out_width)


    @triton.jit
    def _fused_plane_kernel(x, row_cos, row_sin, cos, sin, neg, yr, yi,
                            planes: tl.constexpr, h: tl.constexpr, w: tl.constexpr, tile: tl.constexpr,
                            strided: tl.constexpr):
        # Keep the intermediate spectrum frequency-major across both products.
        k = tl.arange(0, h)
        t = tl.arange(0, w)
        j = tl.arange(0, tile)
        idx = k[:, None] * h + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        minus = tl.load(neg + idx)
        freq = t[:, None] + w * j[None, :]
        cr = tl.load(row_cos + freq)
        ci = tl.load(row_sin + freq)
        for p in range(tl.program_id(0), planes, tl.num_programs(0)):
            # For (0,2) the batch index lies between the two transformed axes.
            row = k[:, None] * planes + p if strided else p * h + k[:, None]
            a = tl.load(x + row * w + t[None, :])
            r = tl.dot(tl.trans(cr), tl.trans(a))
            i = tl.dot(tl.trans(ci), tl.trans(a))
            real = tl.dot(i, tl.trans(minus), tl.dot(r, tl.trans(c)))
            imag = tl.dot(i, tl.trans(c), tl.dot(r, tl.trans(s)))
            dst = row * (w // 2 + 1) + j[None, :]
            tl.store(yr + dst, tl.trans(real), j[None, :] < w // 2 + 1)
            tl.store(yi + dst, tl.trans(imag), j[None, :] < w // 2 + 1)


    @triton.jit
    def _inverse_plane_kernel(xr, xi, row_cos, row_sin, cos, sin, neg, y,
                              planes: tl.constexpr, h: tl.constexpr, w: tl.constexpr, tile: tl.constexpr,
                              strided: tl.constexpr):
        k = tl.arange(0, h)
        t = tl.arange(0, w)
        j = tl.arange(0, tile)
        idx = k[:, None] * h + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        minus = tl.load(neg + idx)
        # The row basis already includes the weights for conjugate partners.
        freq = j[:, None] * w + t[None, :]
        cr = tl.load(row_cos + freq)
        ci = tl.load(row_sin + freq)
        for p in range(tl.program_id(0), planes, tl.num_programs(0)):
            # For (0,2) the batch index lies between the two transformed axes.
            row = k[:, None] * planes + p if strided else p * h + k[:, None]
            src = row * (w // 2 + 1) + j[None, :]
            r = tl.load(xr + src, j[None, :] < w // 2 + 1, 0.0)
            i = tl.load(xi + src, j[None, :] < w // 2 + 1, 0.0)
            # Contract frequency-major to keep the intermediate local.
            real = tl.trans(tl.dot(tl.trans(i), tl.trans(minus), tl.dot(tl.trans(r), tl.trans(c))))
            imag = tl.trans(tl.dot(tl.trans(i), tl.trans(c), tl.dot(tl.trans(r), tl.trans(s))))
            value = tl.dot(imag, ci, tl.dot(real, cr))
            tl.store(y + row * w + t[None, :], value)


    @triton.jit
    def _split_last_kernel(x, cos, sin, yr, yi):
        # Store the full last-axis DFT as [2,128,256,128]. This halves
        # the next contraction's row stride from 65536 to 32768 floats.
        pid = tl.program_id(0)
        k = tl.arange(0, 256)
        b = tl.arange(0, 128)
        freq = pid % 2 * 128 + b
        idx = freq[None, :] * 256 + k[:, None]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for p in range(pid, 512, tl.num_programs(0)):
            row = p // 2 * 128 + b
            a = tl.load(x + row[:, None] * 256 + k[None, :])
            out = pid % 2 * (128 * 256 * 128) + row[:, None] * 128 + b[None, :]
            tl.store(yr + out, tl.dot(a, c))
            tl.store(yi + out, tl.dot(a, s))


    @triton.jit
    def _fold_real_kernel(x, cos, sin, yr, yi, lead: tl.constexpr, n: tl.constexpr,
                          pitch: tl.constexpr, width: tl.constexpr, first: tl.constexpr):
        # W_N**(N/2*q) = (-1)**q. Fold axis 0 when it is also transformed,
        # otherwise fold axis 1. Both butterflies only touch real data.
        pid = tl.program_id(0)
        if first:
            k = tl.arange(0, n)
            q = tl.arange(0, 128)
        else:
            k = tl.arange(0, 128)
            q = 2 * tl.arange(0, 64) + pid % 2
        idx = q[:, None] * n + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for p in range(pid, lead * 2, tl.num_programs(0)):
            row = p // 2
            if first:
                b = p % 2 * 128 + q
                src = (row % 64 * n + k[:, None]) * width + b[None, :]
                delta = 64 * n * width
                even = row < 64
            else:
                b = tl.arange(0, width)
                src = (row * n + k[:, None]) * width + b[None, :]
                delta = 128 * width
                even = pid % 2 == 0
            a = tl.load(x + src)
            d = tl.load(x + src + delta)
            if even:
                t = a + d
            else:
                t = a - d
            dst = (row * pitch + q[:, None]) * width + b[None, :]
            tl.store(yr + dst, tl.dot(c, t))
            tl.store(yi + dst, tl.dot(s, t))


    @triton.jit
    def _to_first_kernel(xr, xi, cos, sin, signed_cos, signed_sin, yr, yi,
                         split_last: tl.constexpr, half_first: tl.constexpr):
        pid = tl.program_id(0)
        mirror = pid % 2
        if split_last:
            q = tl.arange(0, 80)
            k = tl.arange(0, 128)
            valid = q < 65
        elif not half_first:
            parity = pid % 2
            k = tl.arange(0, 64)
            q = 2 * k + parity
            valid = k < 64
        else:
            # Four programs per middle bin cover both conjugate partners
            # and both parities. There are 33 even and 32 odd output bins.
            parity = pid // 2 % 2
            lane = tl.arange(0, 48)
            q = 2 * lane + parity
            k = tl.arange(0, 64)
            valid = lane < 33 - parity
        idx = q[:, None] * 128 + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        if split_last or not half_first:
            dc = c
            ds = tl.load(signed_sin + idx)
        else:
            dc = tl.load(signed_cos + mirror * 16384 + idx)
            ds = tl.load(signed_sin + mirror * 16384 + idx)
        blocks: tl.constexpr = 512 if half_first else 516
        for p in range(pid, blocks, tl.num_programs(0)):
            if split_last:
                b = mirror * (128 * 256 * 128) + p // 2 * 128 + k
                offset = k[:, None] * 32768 + b[None, :]
                col = p * 128 + k
                out = q[:, None] * 65536 + col[None, :]
            elif not half_first:
                # Keep all 129 middle bins and interleave 64 even/odd rows.
                b = p // 2 % 2 * 128 + tl.arange(0, 128)
                offset = ((k[:, None] + parity * 64) * 129 + p // 4) * 256 + b[None, :]
                out = (q[:, None] * 129 + p // 4) * 256 + b[None, :]
            else:
                t = p // 4
                b = tl.arange(0, 256)
                src = tl.where(mirror == 0, t, 128 - t)
                offset = ((k[:, None] + parity * 64) * 129 + src) * 256 + b[None, :]
                col = (t + mirror * 128) * 256 + b
                out = q[:, None] * 65536 + col[None, :]
            a = tl.load(xr + offset)
            d = tl.load(xi + offset)
            real = tl.dot(ds, d, tl.dot(c, a))
            imag = tl.dot(dc, d, tl.dot(s, a))
            tl.store(yr + out, real, valid[:, None])
            tl.store(yi + out, imag, valid[:, None])


    @triton.jit
    def _volume_butterfly_rows_kernel(x, cos, sin, yr, yi):
        # The first radix-2 steps on axes 0 and 1 commute with the
        # real row transform. Four adjacent programs read the same 2x2 group
        # of 64-row strips and produce its four frequency parities.
        k = tl.arange(0, 256)
        j = tl.arange(0, 128)
        idx = j[None, :] * 256 + k[:, None]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for block in range(tl.program_id(0), 1024, tl.num_programs(0)):
            plane = block // 8
            half = block // 4 % 2
            odd_plane = block % 2
            odd_row = block // 2 % 2
            row = half * 64 + tl.arange(0, 64)
            src = (plane * 256 + row[:, None]) * 256 + k[None, :]
            a = tl.load(x + src)
            b = tl.load(x + src + 128 * 256)
            c0 = tl.load(x + src + 128 * 256 * 256)
            d = tl.load(x + src + 128 * 256 * 256 + 128 * 256)
            u = tl.where(odd_plane == 0, a + c0, a - c0)
            v = tl.where(odd_plane == 0, b + d, b - d)
            if odd_row == 0:
                t = u + v
            else:
                t = u - v
            # Each following 128-point product reads its own parity.
            out_row = (plane + odd_plane * 128) * 256 + odd_row * 128 + row
            dst = out_row[:, None] * 128 + j[None, :]
            tl.store(yr + dst, tl.dot(t, c))
            tl.store(yi + dst, tl.dot(t, s))


    @triton.jit
    def _butterfly_rows_kernel(x, cos, sin, yr, yi, lead: tl.constexpr, cross: tl.constexpr):
        # W_256**(128*q) = (-1)**q. The row transform commutes with
        # addition, so form the even/odd branches while the input is real.
        k = tl.arange(0, 256)
        j = tl.arange(0, 128)
        idx = j[None, :] * 256 + k[:, None]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for p in range(tl.program_id(0), lead * 2, tl.num_programs(0)):
            # In (0, 2) a tile holds 128 adjacent rows in the same plane.
            # p enumerates [plane, row half, parity] for coalesced reads.
            row = p // 2 * (128 if cross else 256) + j
            delta = 128 * 256 if cross else 128
            a = tl.load(x + row[:, None] * 256 + k[None, :])
            b = tl.load(x + (row[:, None] + delta) * 256 + k[None, :])
            if p % 2 == 0:
                t = a + b
            else:
                t = a - b
            tile = p
            if cross:
                # Store [parity, row half, plane, row, bin].
                tile = (p % 2 * 2 + p // 2 % 2) * 128 + p // 4
            dst = (tile * 128 + j[:, None]) * 128 + j[None, :]
            tl.store(yr + dst, tl.dot(t, c))
            tl.store(yi + dst, tl.dot(t, s))


    @triton.jit
    def _butterfly_complex_kernel(xr, xi, cos, sin, neg, yr, yi, lead: tl.constexpr, cross: tl.constexpr):
        # An even grid keeps each program on a single parity. Select
        # alternating basis rows and only the first 128 coefficients.
        pid = tl.program_id(0)
        k = tl.arange(0, 128)
        q = pid % 2 + 2 * k
        idx = q[:, None] * 256 + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        minus = tl.load(neg + idx)
        for p in range(pid, lead * 4, tl.num_programs(0)):
            b = p // 2 % 2 * 64 + tl.arange(0, 64)
            batch = p // 4
            src = (batch * 256 + pid % 2 * 128 + k[:, None]) * 128 + b[None, :]
            if cross:
                tile = (pid % 2 * 2 + batch // 128) * 128 + k[:, None]
                src = (tile * 128 + batch % 128) * 128 + b[None, :]
            a = tl.load(xr + src)
            d = tl.load(xi + src)
            real = tl.dot(minus, d, tl.dot(c, a))
            imag = tl.dot(c, d, tl.dot(s, a))
            row = q[:, None] * 256 + batch if cross else batch * 256 + q[:, None]
            dst = row * 129 + b[None, :]
            tl.store(yr + dst, real)
            tl.store(yi + dst, imag)


    @triton.jit
    def _complex_endpoints_kernel(xr, xi, cos, sin, yr, yi, lead: tl.constexpr, cross: tl.constexpr):
        # Two real sequences occupy the first column of the packed spectrum.
        # Apply the full complex DFT to each separately, overwriting column
        # zero and filling Nyquist. The other 127 columns are already final.
        pid = tl.program_id(0)
        k = tl.arange(0, 128)
        f = pid % 2 + 2 * k
        # Only the packed column is needed. A one-column product avoids
        # loading 15 unrelated columns for each of the four contractions.
        b = tl.arange(0, 1)
        idx = f[:, None] * 256 + k[None, :]
        c = tl.load(cos + idx)
        s = tl.load(sin + idx)
        for block in range(pid, lead * 2, tl.num_programs(0)):
            batch = block // 2
            src = (block * 128 + k[:, None]) * 128 + b[None, :]
            if cross:
                tile = (pid % 2 * 2 + batch // 128) * 128 + k[:, None]
                src = (tile * 128 + batch % 128) * 128 + b[None, :]
            dc = tl.load(xr + src)
            nyquist = tl.load(xi + src)
            row = f[:, None] * 256 + batch if cross else batch * 256 + f[:, None]
            dst = row * 129 + b[None, :]
            tl.store(yr + dst, tl.dot(c, dc))
            tl.store(yi + dst, tl.dot(s, dc))
            tl.store(yr + dst + 128, tl.dot(c, nyquist))
            tl.store(yi + dst + 128, tl.dot(s, nyquist))


    @triton.jit
    def _complex_axis_kernel(
        xr, xi, cos, sin, neg, yr, yi,
        n: tl.constexpr, width: tl.constexpr, out_width: tl.constexpr, last: tl.constexpr,
        blocks: tl.constexpr, bm: tl.constexpr, bf: tl.constexpr, bk: tl.constexpr, signed: tl.constexpr,
    ):
        # For non-last axes multiply [F,K] @ [K,B] in (lead,n,width).
        # For the last axis use transposed addressing over contiguous [B,K] rows.
        nf = tl.cdiv(n, bf)
        nb = tl.cdiv(out_width, bm)
        for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
            lead = block // (nb * nf)
            f = block % nf * bf + tl.arange(0, bf)
            b = block // nf % nb * bm + tl.arange(0, bm)
            real = tl.zeros((bf, bm), tl.float32)
            imag = tl.zeros((bf, bm), tl.float32)
            for start in range(0, n, bk):
                k = start + tl.arange(0, bk)
                basis = f[:, None] * n + k[None, :]
                valid = (f[:, None] < n) & (k[None, :] < n)
                c = tl.load(cos + basis, valid, other=0.0)
                s = tl.load(sin + basis, valid, other=0.0)
                if last:
                    offset = k[:, None] + b[None, :] * n
                else:
                    offset = (lead * n + k[:, None]) * width + b[None, :]
                mask = (k[:, None] < n) & (b[None, :] < width)
                a = tl.load(xr + offset, mask, other=0.0)
                d = tl.load(xi + offset, mask, other=0.0)
                if signed:
                    # Accumulate signed products directly on Cube.
                    minus = tl.load(neg + basis, valid, other=0.0)
                    real = tl.dot(c, a, real)
                    real = tl.dot(minus, d, real)
                    imag = tl.dot(s, a, imag)
                    imag = tl.dot(c, d, imag)
                else:
                    real += tl.dot(c, a) - tl.dot(s, d)
                    imag += tl.dot(s, a) + tl.dot(c, d)
            if last:
                out = f[:, None] + b[None, :] * n
            else:
                out = (lead * n + f[:, None]) * out_width + b[None, :]
            active = (f[:, None] < n) & (b[None, :] < out_width)
            tl.store(yr + out, real, active)
            tl.store(yi + out, imag, active)


    @triton.jit
    def _rfft_matmul_kernel(
        x,
        cos_t,
        sin_t,
        out_r,
        out_i,
        rows: tl.constexpr,
        n: tl.constexpr,
        freq_len: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_m: tl.constexpr,
        tile_n: tl.constexpr,
        tile_k: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_blocks_n = tl.cdiv(freq_len, tile_n)

        offs_m = tl.arange(0, tile_m)
        offs_n = tl.arange(0, tile_n)
        offs_k = tl.arange(0, tile_k)

        for block_idx in range(pid, num_blocks, num_core):
            block_m = block_idx // num_blocks_n
            block_n = block_idx - block_m * num_blocks_n
            rows_idx = block_m * tile_m + offs_m
            freq_idx = block_n * tile_n + offs_n

            acc_r = tl.zeros((tile_m, tile_n), tl.float32)
            acc_i = tl.zeros((tile_m, tile_n), tl.float32)
            for k_start in range(0, n, tile_k):
                k_idx = k_start + offs_k
                a = tl.load(
                    x + rows_idx[:, None] * n + k_idx[None, :],
                    mask=(rows_idx[:, None] < rows) & (k_idx[None, :] < n),
                    other=0.0,
                )
                b_r = tl.load(
                    cos_t + k_idx[:, None] * freq_len + freq_idx[None, :],
                    mask=(k_idx[:, None] < n) & (freq_idx[None, :] < freq_len),
                    other=0.0,
                )
                b_i = tl.load(
                    sin_t + k_idx[:, None] * freq_len + freq_idx[None, :],
                    mask=(k_idx[:, None] < n) & (freq_idx[None, :] < freq_len),
                    other=0.0,
                )
                acc_r += tl.dot(a, b_r)
                acc_i += tl.dot(a, b_i)

            out_offsets = rows_idx[:, None] * freq_len + freq_idx[None, :]
            out_mask = (rows_idx[:, None] < rows) & (freq_idx[None, :] < freq_len)
            tl.store(out_r + out_offsets, acc_r, mask=out_mask)
            tl.store(out_i + out_offsets, acc_i, mask=out_mask)


    @triton.jit
    def _irfft_matmul_kernel(
        xr,
        xi,
        cos_t,
        sin_t,
        out,
        rows: tl.constexpr,
        n: tl.constexpr,
        freq_len: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_m: tl.constexpr,
        tile_n: tl.constexpr,
        tile_k: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_blocks_n = tl.cdiv(n, tile_n)

        offs_m = tl.arange(0, tile_m)
        offs_n = tl.arange(0, tile_n)
        offs_k = tl.arange(0, tile_k)

        for block_idx in range(pid, num_blocks, num_core):
            block_m = block_idx // num_blocks_n
            block_n = block_idx - block_m * num_blocks_n
            rows_idx = block_m * tile_m + offs_m
            time_idx = block_n * tile_n + offs_n

            acc = tl.zeros((tile_m, tile_n), tl.float32)
            for k_start in range(0, freq_len, tile_k):
                k_idx = k_start + offs_k
                a_r = tl.load(
                    xr + rows_idx[:, None] * freq_len + k_idx[None, :],
                    mask=(rows_idx[:, None] < rows) & (k_idx[None, :] < freq_len),
                    other=0.0,
                )
                a_i = tl.load(
                    xi + rows_idx[:, None] * freq_len + k_idx[None, :],
                    mask=(rows_idx[:, None] < rows) & (k_idx[None, :] < freq_len),
                    other=0.0,
                )
                b_r = tl.load(
                    cos_t + k_idx[:, None] * n + time_idx[None, :],
                    mask=(k_idx[:, None] < freq_len) & (time_idx[None, :] < n),
                    other=0.0,
                )
                b_i = tl.load(
                    sin_t + k_idx[:, None] * n + time_idx[None, :],
                    mask=(k_idx[:, None] < freq_len) & (time_idx[None, :] < n),
                    other=0.0,
                )
                acc += tl.dot(a_r, b_r) - tl.dot(a_i, b_i)

            out_offsets = rows_idx[:, None] * n + time_idx[None, :]
            out_mask = (rows_idx[:, None] < rows) & (time_idx[None, :] < n)
            tl.store(out + out_offsets, acc, mask=out_mask)


    @triton.jit
    def _rfft_backward_matmul_kernel(
        grad_r,
        grad_i,
        cos_f,
        sin_f,
        grad_x,
        rows: tl.constexpr,
        n: tl.constexpr,
        freq_len: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_m: tl.constexpr,
        tile_n: tl.constexpr,
        tile_k: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_blocks_n = tl.cdiv(n, tile_n)

        offs_m = tl.arange(0, tile_m)
        offs_n = tl.arange(0, tile_n)
        offs_k = tl.arange(0, tile_k)

        for block_idx in range(pid, num_blocks, num_core):
            block_m = block_idx // num_blocks_n
            block_n = block_idx - block_m * num_blocks_n
            rows_idx = block_m * tile_m + offs_m
            time_idx = block_n * tile_n + offs_n

            acc = tl.zeros((tile_m, tile_n), tl.float32)
            for k_start in range(0, freq_len, tile_k):
                k_idx = k_start + offs_k
                gr = tl.load(
                    grad_r + rows_idx[:, None] * freq_len + k_idx[None, :],
                    mask=(rows_idx[:, None] < rows) & (k_idx[None, :] < freq_len),
                    other=0.0,
                )
                gi = tl.load(
                    grad_i + rows_idx[:, None] * freq_len + k_idx[None, :],
                    mask=(rows_idx[:, None] < rows) & (k_idx[None, :] < freq_len),
                    other=0.0,
                )
                br = tl.load(
                    cos_f + k_idx[:, None] * n + time_idx[None, :],
                    mask=(k_idx[:, None] < freq_len) & (time_idx[None, :] < n),
                    other=0.0,
                )
                bi = tl.load(
                    sin_f + k_idx[:, None] * n + time_idx[None, :],
                    mask=(k_idx[:, None] < freq_len) & (time_idx[None, :] < n),
                    other=0.0,
                )
                acc += tl.dot(gr, br) + tl.dot(gi, bi)

            out_offsets = rows_idx[:, None] * n + time_idx[None, :]
            out_mask = (rows_idx[:, None] < rows) & (time_idx[None, :] < n)
            tl.store(grad_x + out_offsets, acc, mask=out_mask)


    @triton.jit
    def _irfft_backward_matmul_kernel(
        grad_y,
        cos_t,
        sin_t,
        grad_r,
        grad_i,
        rows: tl.constexpr,
        n: tl.constexpr,
        freq_len: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_m: tl.constexpr,
        tile_n: tl.constexpr,
        tile_k: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_blocks_n = tl.cdiv(freq_len, tile_n)

        offs_m = tl.arange(0, tile_m)
        offs_n = tl.arange(0, tile_n)
        offs_k = tl.arange(0, tile_k)

        for block_idx in range(pid, num_blocks, num_core):
            block_m = block_idx // num_blocks_n
            block_n = block_idx - block_m * num_blocks_n
            rows_idx = block_m * tile_m + offs_m
            freq_idx = block_n * tile_n + offs_n

            acc_r = tl.zeros((tile_m, tile_n), tl.float32)
            acc_i = tl.zeros((tile_m, tile_n), tl.float32)
            for k_start in range(0, n, tile_k):
                k_idx = k_start + offs_k
                gy = tl.load(
                    grad_y + rows_idx[:, None] * n + k_idx[None, :],
                    mask=(rows_idx[:, None] < rows) & (k_idx[None, :] < n),
                    other=0.0,
                )
                br = tl.load(
                    cos_t + k_idx[:, None] * freq_len + freq_idx[None, :],
                    mask=(k_idx[:, None] < n) & (freq_idx[None, :] < freq_len),
                    other=0.0,
                )
                bi = tl.load(
                    sin_t + k_idx[:, None] * freq_len + freq_idx[None, :],
                    mask=(k_idx[:, None] < n) & (freq_idx[None, :] < freq_len),
                    other=0.0,
                )
                acc_r += tl.dot(gy, br)
                acc_i -= tl.dot(gy, bi)

            out_offsets = rows_idx[:, None] * freq_len + freq_idx[None, :]
            out_mask = (rows_idx[:, None] < rows) & (freq_idx[None, :] < freq_len)
            tl.store(grad_r + out_offsets, acc_r, mask=out_mask)
            tl.store(grad_i + out_offsets, acc_i, mask=out_mask)

    # ------------------------------------------------------------------ #
    # Transpose-free "axis" kernels.
    #
    # When the FFT axis is not the last dim, the (rows, n) kernels above force two
    # movedim(...).contiguous() transposes of the whole tensor per call (once in,
    # once out) so the contracted axis is innermost. These kernels instead operate
    # directly on the natural ``(A, mid, B)`` view (A = product of dims before the
    # axis, B = product of the trailing, already-contiguous dims), contracting the
    # middle axis via a single tl.dot with the tiny Fourier basis and writing the
    # output in-place layout. No transpose / extra GM round-trip is needed. The
    # big contiguous ``B`` axis becomes the tl.dot N dimension (good cube/vector
    # utilization); the tiny basis is the M/K operand.
    # ------------------------------------------------------------------ #
    @triton.jit
    def _rfft_axis_matmul_kernel(
        x, cos_t, sin_t, out_r, out_i,
        n_lead: tl.constexpr, n: tl.constexpr, freq_len: tl.constexpr, n_tail: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_b: tl.constexpr, tile_f: tl.constexpr, tile_k: tl.constexpr, transposed: tl.constexpr,
    ):
        # out[a, f, b] = sum_k cos_t[k, f] * x[a, k, b] ; out_i uses sin_t.
        # cos_t/sin_t are the rfft basis in natural (n, freq_len) layout.
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_b_blocks = tl.cdiv(n_tail, tile_b)
        offs_f = tl.arange(0, tile_f)
        offs_k = tl.arange(0, tile_k)
        offs_b = tl.arange(0, tile_b)
        f_mask = offs_f < freq_len
        k_mask = offs_k < n
        # basis as [F, K]: element (f, k) lives at k * freq_len + f.
        if transposed:
            basis_off = offs_f[:, None] * n + offs_k[None, :]
        else:
            basis_off = offs_k[None, :] * freq_len + offs_f[:, None]
        basis_mask = k_mask[None, :] & f_mask[:, None]
        cos_fk = tl.load(cos_t + basis_off, mask=basis_mask, other=0.0)
        sin_fk = tl.load(sin_t + basis_off, mask=basis_mask, other=0.0)
        for block_idx in range(pid, num_blocks, num_core):
            a = block_idx // num_b_blocks
            bb = block_idx - a * num_b_blocks
            b_idx = bb * tile_b + offs_b
            b_mask = b_idx < n_tail
            x_kb = tl.load(
                x + a * n * n_tail + offs_k[:, None] * n_tail + b_idx[None, :],
                mask=k_mask[:, None] & b_mask[None, :], other=0.0,
            )  # [K, B]
            acc_r = tl.dot(cos_fk, x_kb)  # [F, B]
            acc_i = tl.dot(sin_fk, x_kb)
            out_off = a * freq_len * n_tail + offs_f[:, None] * n_tail + b_idx[None, :]
            out_mask = f_mask[:, None] & b_mask[None, :]
            tl.store(out_r + out_off, acc_r, mask=out_mask)
            tl.store(out_i + out_off, acc_i, mask=out_mask)

    @triton.jit
    def _unpack_endpoints_kernel(real, imag, half: tl.constexpr, width: tl.constexpr, tile: tl.constexpr):
        # Each batch temporarily stores Re X[n/2] in Im X[0].
        pid = tl.program_id(0)
        lead = pid // (width // tile)
        b = lead * half * width + pid * tile + tl.arange(0, tile)
        nyquist = tl.load(imag + b)
        tl.store(real + half * width + b, nyquist)
        tl.store(imag + b, 0.0)
        tl.store(imag + half * width + b, 0.0)

    @triton.jit
    def _rfft_axis_backward_kernel(
        grad_r, grad_i, cos_t, sin_t, grad_x,
        n_lead: tl.constexpr, n: tl.constexpr, freq_len: tl.constexpr, n_tail: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_b: tl.constexpr, tile_k: tl.constexpr, tile_f: tl.constexpr,
    ):
        # grad_x[a, k, b] = sum_f cos_t[k, f] * grad_r[a, f, b] + sin_t[k, f] * grad_i[a, f, b]
        # cos_t/sin_t are the rfft basis in natural (n, freq_len) layout.
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_b_blocks = tl.cdiv(n_tail, tile_b)
        offs_k = tl.arange(0, tile_k)
        offs_f = tl.arange(0, tile_f)
        offs_b = tl.arange(0, tile_b)
        k_mask = offs_k < n
        f_mask = offs_f < freq_len
        # basis as [K, F]: element (k, f) lives at k * freq_len + f.
        basis_off = offs_k[:, None] * freq_len + offs_f[None, :]
        basis_mask = k_mask[:, None] & f_mask[None, :]
        cos_kf = tl.load(cos_t + basis_off, mask=basis_mask, other=0.0)
        sin_kf = tl.load(sin_t + basis_off, mask=basis_mask, other=0.0)
        for block_idx in range(pid, num_blocks, num_core):
            a = block_idx // num_b_blocks
            bb = block_idx - a * num_b_blocks
            b_idx = bb * tile_b + offs_b
            b_mask = b_idx < n_tail
            fb_off = a * freq_len * n_tail + offs_f[:, None] * n_tail + b_idx[None, :]
            fb_mask = f_mask[:, None] & b_mask[None, :]
            gr_fb = tl.load(grad_r + fb_off, mask=fb_mask, other=0.0)  # [F, B]
            gi_fb = tl.load(grad_i + fb_off, mask=fb_mask, other=0.0)
            acc = tl.dot(cos_kf, gr_fb) + tl.dot(sin_kf, gi_fb)  # [K, B]
            out_off = a * n * n_tail + offs_k[:, None] * n_tail + b_idx[None, :]
            out_mask = k_mask[:, None] & b_mask[None, :]
            tl.store(grad_x + out_off, acc, mask=out_mask)

    @triton.jit
    def _irfft_axis_matmul_kernel(
        xr, xi, icos, isin, out,
        n_lead: tl.constexpr, n: tl.constexpr, freq_len: tl.constexpr, n_tail: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_b: tl.constexpr, tile_t: tl.constexpr, tile_f: tl.constexpr, signed: tl.constexpr,
    ):
        # out[a, t, b] = sum_f icos[t, f] * xr[a, f, b] - isin[t, f] * xi[a, f, b]
        # icos/isin are the irfft basis in natural (n, freq_len) layout.
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_b_blocks = tl.cdiv(n_tail, tile_b)
        offs_t = tl.arange(0, tile_t)
        offs_f = tl.arange(0, tile_f)
        offs_b = tl.arange(0, tile_b)
        t_mask = offs_t < n
        f_mask = offs_f < freq_len
        # basis as [T, F]: element (t, f) lives at t * freq_len + f.
        basis_off = offs_t[:, None] * freq_len + offs_f[None, :]
        basis_mask = t_mask[:, None] & f_mask[None, :]
        icos_tf = tl.load(icos + basis_off, mask=basis_mask, other=0.0)
        isin_tf = tl.load(isin + basis_off, mask=basis_mask, other=0.0)
        for block_idx in range(pid, num_blocks, num_core):
            a = block_idx // num_b_blocks
            bb = block_idx - a * num_b_blocks
            b_idx = bb * tile_b + offs_b
            b_mask = b_idx < n_tail
            fb_off = a * freq_len * n_tail + offs_f[:, None] * n_tail + b_idx[None, :]
            fb_mask = f_mask[:, None] & b_mask[None, :]
            xr_fb = tl.load(xr + fb_off, mask=fb_mask, other=0.0)  # [F, B]
            xi_fb = tl.load(xi + fb_off, mask=fb_mask, other=0.0)
            if signed:
                acc = tl.dot(isin_tf, xi_fb, tl.dot(icos_tf, xr_fb))
            else:
                acc = tl.dot(icos_tf, xr_fb) - tl.dot(isin_tf, xi_fb)
            out_off = a * n * n_tail + offs_t[:, None] * n_tail + b_idx[None, :]
            out_mask = t_mask[:, None] & b_mask[None, :]
            tl.store(out + out_off, acc, mask=out_mask)

    @triton.jit
    def _irfft_axis_backward_kernel(
        grad_y, icos, isin, grad_r, grad_i,
        n_lead: tl.constexpr, n: tl.constexpr, freq_len: tl.constexpr, n_tail: tl.constexpr,
        num_blocks: tl.constexpr,
        tile_b: tl.constexpr, tile_f: tl.constexpr, tile_t: tl.constexpr,
    ):
        # grad_r[a, f, b] =  sum_t icos[t, f] * grad_y[a, t, b]
        # grad_i[a, f, b] = -sum_t isin[t, f] * grad_y[a, t, b]
        # icos/isin are the irfft basis in natural (n, freq_len) layout.
        pid = tl.program_id(0)
        num_core = tl.num_programs(0)
        num_b_blocks = tl.cdiv(n_tail, tile_b)
        offs_f = tl.arange(0, tile_f)
        offs_t = tl.arange(0, tile_t)
        offs_b = tl.arange(0, tile_b)
        f_mask = offs_f < freq_len
        t_mask = offs_t < n
        # basis as [F, T]: element (f, t) lives at t * freq_len + f.
        basis_off = offs_t[None, :] * freq_len + offs_f[:, None]
        basis_mask = t_mask[None, :] & f_mask[:, None]
        icos_ft = tl.load(icos + basis_off, mask=basis_mask, other=0.0)
        isin_ft = tl.load(isin + basis_off, mask=basis_mask, other=0.0)
        for block_idx in range(pid, num_blocks, num_core):
            a = block_idx // num_b_blocks
            bb = block_idx - a * num_b_blocks
            b_idx = bb * tile_b + offs_b
            b_mask = b_idx < n_tail
            tb_off = a * n * n_tail + offs_t[:, None] * n_tail + b_idx[None, :]
            tb_mask = t_mask[:, None] & b_mask[None, :]
            gy_tb = tl.load(grad_y + tb_off, mask=tb_mask, other=0.0)  # [T, B]
            acc_r = tl.dot(icos_ft, gy_tb)   # [F, B]
            acc_i = -tl.dot(isin_ft, gy_tb)
            out_off = a * freq_len * n_tail + offs_f[:, None] * n_tail + b_idx[None, :]
            out_mask = f_mask[:, None] & b_mask[None, :]
            tl.store(grad_r + out_off, acc_r, mask=out_mask)
            tl.store(grad_i + out_off, acc_i, mask=out_mask)


@lru_cache(maxsize=1)
def _legacy_compiler():
    # Both Ascend 3.2.1 and 3.2.2 report upstream triton.__version__ 3.2.0.
    try:
        return version("triton-ascend") == "3.2.1"
    except PackageNotFoundError:
        return False


@lru_cache(maxsize=None)
def _is_a3(device):
    return torch.npu.get_device_name(device.index).startswith("Ascend910_93")


# The forward kernels take only pointers followed by constexpr integers.
# Cache the specialized runner and immutable Fourier coefficients. Always
# allocate fresh outputs and query the caller's current stream at launch.
_plans = {}
_recording = ContextVar("fft_recording", default=None)


def _plan_key(inputs, axis, *params):
    x = inputs[0]
    # A2 and A3 both reuse compiled launch plans for contiguous float32 inputs.
    # A3-only kernels remain gated by _is_a3 at their call sites.
    if not _is_npu_tensor(x):
        return None
    # Storage offsets can change pointer alignment and JIT specialization.
    if any(t.dtype != torch.float32 or not t.is_contiguous() or t.storage_offset() for t in inputs):
        return None
    return x.device, x.shape, axis, params


def _execute_plan(plan, inputs):
    recording = _recording.get()
    if recording is not None:
        recording.append(plan)
    runner, basis, shape, pair, inplace, get_stream = plan
    stream = get_stream(inputs[0].device.index) if get_stream else None
    if inplace:
        runner(*inputs, *basis, *inputs, stream=stream)
        return inputs
    out = inputs[0].new_empty(shape)
    if pair:
        imag = torch.empty_like(out)
        runner(*inputs, *basis, out, imag, stream=stream)
        return out, imag
    runner(*inputs, *basis, out, stream=stream)
    return out


def _bind_runner(compiled, grid, meta):
    """Resolve invariant Triton-Ascend launch arguments once per plan.

    Keep the normal compiled runner for profiling hooks and other ABIs.
    The caller supplies the current stream on every launch.
    """
    ordinary = compiled[grid]
    # 3.6 passes bound constexpr arguments to the launcher as well as
    # pointers. Its profiler hooks moved from CompiledKernel to knobs.
    if triton.__version__.startswith("3.6."):
        from triton import knobs

        hooks = knobs.runtime
        constants = meta
    else:
        hooks = type(compiled)
        constants = ()
    if not hasattr(hooks, "launch_enter_hook") or not hasattr(hooks, "launch_exit_hook"):
        return ordinary
    run = compiled.run
    function, metadata = compiled.function, compiled.packed_metadata

    def launch(*args, stream=None):
        if stream is None or hooks.launch_enter_hook is not None or hooks.launch_exit_hook is not None:
            return ordinary(*args, *constants, stream=stream)
        run(grid[0], 1, 1, stream, function, metadata, None, None, None, *args, *constants)

    return launch


@lru_cache(maxsize=1)
def _has_workspace_multibuffer():
    # This option belongs to the Ascend compiler, not the Triton language.
    try:
        from triton.backends.ascend.compiler import NPUOptions
    except ImportError:
        return False
    return "set_workspace_multibuffer" in getattr(NPUOptions, "__dataclass_fields__", {})


def _dispatch(key, kernel, blocks, inputs, basis, outputs, meta, group=1, inplace=False, unpack=False,
              endpoint_batches=False, waves=1, buffers=None):
    cores = _kernel_grid(blocks)[0]
    grid = (waves * max(group, cores - cores % group),)
    # Pass the option only at compilation. The cached runner keeps the
    # original pointer/constexpr ABI, including the separate endpoint pass.
    options = {"set_workspace_multibuffer": buffers} if buffers and _has_workspace_multibuffer() else {}
    compiled = kernel[grid](*inputs, *basis, *outputs, *meta, **options)
    if unpack:
        lead, n, _, width = meta[:4]
        tile = min(width, 2048)
        assert width % tile == 0
        tail_grid = (lead * (width // tile),)
        tail_meta = (n // 2, width, tile)
        tail = _unpack_endpoints_kernel[tail_grid](*outputs, *tail_meta)
    elif endpoint_batches:
        # Both resident kernels use two frequency tiles and the same even grid.
        tail_meta = meta
        tail = _complex_endpoints_kernel[grid](*inputs, *basis[:2], *outputs, *tail_meta, **options)
    if key is not None and triton.__version__.startswith(("3.2.", "3.6.")) and hasattr(compiled, "__getitem__"):
        if len(_plans) >= 128:
            _plans.clear()
        # Same nonblocking stream query used by Triton-Ascend. Older torch_npu
        # releases fall back to the compiled runner's own stream resolution.
        import torch_npu

        get_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
        runner = _bind_runner(compiled, grid + (1, 1), meta)
        if unpack:
            main = runner
            finish = _bind_runner(tail, tail_grid + (1, 1), tail_meta)

            def runner(x, c, s, real, imag, stream=None):
                main(x, c, s, real, imag, stream=stream)
                finish(real, imag, stream=stream)
        elif endpoint_batches:
            main = runner
            finish = _bind_runner(tail, grid + (1, 1), tail_meta)

            def runner(r, i, c, s, minus, real, imag, stream=None):
                main(r, i, c, s, minus, real, imag, stream=stream)
                finish(r, i, c, s, real, imag, stream=stream)

        plan = runner, basis, outputs[0].shape, len(outputs) == 2, inplace, get_stream
        _plans[key] = plan
        recording = _recording.get()
        if recording is not None:
            recording.append(plan)


@lru_cache(maxsize=8)
def _packed_basis(n, device):
    c, s = _make_basis_tn(n, device, "ortho")[:2]
    # Both endpoints are real. Use the otherwise zero DC sine row to
    # evaluate Nyquist, leaving two 64x256 or 128x128 tiles in L0C.
    half = n // 2
    return c[:half], torch.cat((c[half:half + 1], s[1:half]))


@lru_cache(maxsize=8)
def _negative_sine(n, device):
    return -make_basis(n, device, "ortho")[3]


@lru_cache(maxsize=16)
def _rows_basis(n, device, inverse, padded):
    basis = _make_basis_tn(n, device, "ortho")
    if inverse:
        c, s = basis[2:]
        basis = c, -s
    else:
        basis = basis[:2]
    if not padded:
        return basis
    return tuple(torch.nn.functional.pad(t, (0, 0, 0, 15)) for t in basis)


def _butterfly_buffers(lead, cross):
    # Only the packed 256³ A3 plan has 256 batches. A single slot works
    # best for cross-plane loads, two for contiguous middle-axis tiles.
    if lead == 256:
        return 1 if cross else 2
    return None


def _real_rows(r, i, n, padded=False, packed=False, cross=False, volume=False):
    """Last-axis transform. A3 volume mode folds both outer axes of a 256³ input."""
    inverse = i is not None
    inputs = (r, i) if inverse else (r,)
    key = _plan_key(inputs, r.ndim - 1, "rows", n, inverse, padded, packed, cross, volume)
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, inputs)
    inputs = tuple(t.contiguous() for t in inputs)
    width = n // 2 if packed else n // 2 + (16 if padded else 1)
    rows = math.prod(r.shape[:-1])
    basis = _packed_basis(n, r.device) if packed else _rows_basis(n, r.device, inverse, padded)
    # Compact 256-point rows benefit from reversed operands only for
    # larger batches. Small batches favor the normal row-major product.
    reverse_dot = not inverse and not packed and (
        (n == 256 and not padded and rows >= 32768) or (n == 128 and rows >= 131072)
    )
    bm = 64 if n == 256 and not packed else 128
    if (inverse and n == 256 and r.shape == (256, 256, 129) and key is not None
            and _volume_compiler() and _is_a3(r.device)):
        bm = 128
    out = r.new_empty((*r.shape[:-1], n if inverse else width))
    outputs = (out,) if inverse else (out, torch.empty_like(out))
    if volume:
        # Schedule shorter runs of the four plane/row parities. Eight waves
        # keep each quartet together while reducing the long strided loop.
        # Bound the scratch space of the eight waves without reducing the grid.
        _dispatch(key, _volume_butterfly_rows_kernel, 1024, inputs, basis, outputs, (), group=4, waves=8, buffers=2)
        return outputs
    if packed:
        lead = rows // 256
        _dispatch(key, _butterfly_rows_kernel, lead * 2, inputs, basis, outputs, (lead, cross),
                  group=2, buffers=_butterfly_buffers(lead, cross))
        return outputs

    def launch(tile):
        blocks = triton.cdiv(rows, tile)
        _dispatch(key, _real_rows_kernel, blocks, inputs, basis, outputs,
                  (rows, n, width, blocks, tile, _round_up(width), inverse, reverse_dot))

    _launch_with_block_m_backoff(launch, bm, cache_key=("rows", n, inverse, width, reverse_dot, bm, r.device))
    return outputs[0] if inverse else outputs


@lru_cache(maxsize=24)
def _complex_basis(n, device, inverse, scale):
    # Fold normalization into the cached coefficients, never scan the output.
    t = torch.arange(n, device="cpu")
    phase = _fold_phase(t[:, None] * t[None, :], n, 2 * math.pi / n)
    factor = scale / math.sqrt(n)
    c = (phase.cos() * factor).to(device, torch.float32)
    s = (phase.sin() * (factor if inverse else -factor)).to(device, torch.float32)
    return c, s, -s


@lru_cache(maxsize=8)
def _middle_to_first_basis(device, scale):
    c, s, minus = _complex_basis(128, device, False, scale)
    return c, s, torch.cat((c, -c)), torch.cat((minus, s))


def _fused_plane(x, scale, w, imag=None, strided=False):
    inverse = imag is not None
    inputs = (x, imag) if inverse else (x,)
    key = _plan_key(inputs, (-2, -1), "fused_plane", scale, w, inverse, strided)
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, inputs)
    h = x.size(0 if strided else -2)
    planes = x.size(1) if strided else math.prod(x.shape[:-2])
    basis = _rows_basis(w, x.device, inverse, True) + _complex_basis(h, x.device, inverse, scale)
    out = x.new_empty((*x.shape[:-1], w if inverse else w // 2 + 1))
    outputs = (out,) if inverse else (out, torch.empty_like(out))
    kernel = _inverse_plane_kernel if inverse else _fused_plane_kernel
    _dispatch(key, kernel, planes, inputs, basis, outputs, (planes, h, w, _round_up(w // 2 + 1), strided))
    return out if inverse else outputs


def _fold_real(x, first):
    key = _plan_key((x,), 1, "fold_real", first)
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, (x,))
    outputs = x.new_empty((128, 129, 256)), x.new_empty((128, 129, 256))
    _dispatch(key, _fold_real_kernel, 256, (x,), _packed_basis(256, x.device), outputs,
              (128, 256, 129, 256, first), group=2, unpack=True)
    return outputs


def _split_last(x):
    key = _plan_key((x,), 2, "split_last")
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, (x,))
    shape = (2, 128, 256, 128)
    outputs = x.new_empty(shape), x.new_empty(shape)
    _dispatch(key, _split_last_kernel, 512, (x,), _complex_basis(256, x.device, False, 1.0)[:2],
              outputs, (), group=2)
    return outputs


def _to_first(r, i, scale, half_first):
    split_last = r.ndim == 4
    key = _plan_key((r, i), 0, "to_first", scale, half_first)
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, (r, i))
    shape = (65, 256, 256) if half_first else (128, 129, 256)
    outputs = r.new_empty(shape), i.new_empty(shape)
    if split_last or not half_first:
        c, s, minus = _complex_basis(128, r.device, False, scale)
        basis = c, s, c, minus
    else:
        basis = _middle_to_first_basis(r.device, scale)
    _dispatch(key, _to_first_kernel, 512 if half_first else 516, (r, i), basis, outputs,
              (split_last, half_first), group=4 if half_first and not split_last else 2)
    return outputs


@lru_cache(maxsize=1)
def _volume_compiler():
    try:
        return version("triton-ascend").startswith("3.6.")
    except PackageNotFoundError:
        return False


def _pad_spectrum(x):
    # Align each 257-bin input to five 64-column tiles before the radix-4
    # stages. The real inverse reads only the first 272 columns.
    out = x.new_empty((512, 512, 320))
    _pad_spectrum_kernel[(48,)](x, out)
    return out


def _pack_volume(r, i, cross=False):
    shape = (512, 512 * 256 + 128) if cross else (512, 512, 256)
    a, b = r.new_empty(shape), i.new_empty(shape)
    _compact_kernel[(48,)](r, a, cross)
    _compact_kernel[(48,)](i, b, cross)
    _pack_ends_kernel[(48,)](r, i, a, b, cross)
    return a, b


@lru_cache(maxsize=4)
def _packed_inverse_basis(n, device):
    # Imaginary lane zero now holds Nyquist, so use its cosine coefficient.
    c, s = _rows_basis(n, device, True, False)
    half = n // 2
    return c[:half], torch.cat((c[half:], s[1:half]))


def _inverse_packed_256(r, i, volume, scale):
    shape = (256, 256, 128)
    a, b = r.new_empty(shape), i.new_empty(shape)
    _pack_256_kernel[(48,)](r, i, a, b, volume)
    a, b = _volume_complex(a, b, 1, True, 1.0 if volume else scale, buffers=1)
    if volume:
        a, b = _volume_complex(a, b, 0, True, scale, buffers=1)
    key = _plan_key((a, b), 2, "inverse_packed_256")
    if key in _plans:
        return _execute_plan(_plans[key], (a, b))
    out = a.new_empty((256, 256, 256))
    _dispatch(key, _cube_inverse_kernel, 512, (a, b), _packed_inverse_basis(256, a.device), (out,),
              (256, 65536, True, 512, 128, 256, 128, False, False), buffers=1)
    return out


def _dual_volume_256(x, swap, scale):
    # The private real-stage buffers have the final shape so _run_sequence
    # can reuse them after the first complex product. Only the final store
    # exposes the public layout. The first two stages use their own pitches.
    shape = (129, 256, 256) if swap else (256, 129, 256)
    basis = _packed_basis(256, x.device)
    r, i = x.new_empty(shape), x.new_empty(shape)
    key = _plan_key((x,), 1, "dual_fold_256", swap)
    _dispatch(key, _dual_fold_256_kernel, 512, (x,), basis, (r, i),
              (256, 256, 128, 256, swap), group=8, buffers=1, unpack=True)
    for last in (False, True):
        factor = scale if last else 1.0
        basis = _complex_basis(256, x.device, False, factor)
        outputs = x.new_empty(shape), x.new_empty(shape)
        key = _plan_key((r, i), 2, "dual_complex_256", swap, last, factor)
        _dispatch(key, _dual_complex_256_kernel, 516, (r, i), basis, outputs,
                  (last, swap), group=2, buffers=1)
        r, i = outputs
    return r, i


def _volume_real(r, i, axis, panels=False, swap=False, fold=False, striped=False, buffers=None):
    """Transform a 512-point axis or the middle axis of a 256³ real input."""
    inverse = i is not None
    inputs = (r, i) if inverse else (r,)
    key = _plan_key(inputs, axis, "volume_real", inverse, panels, swap, fold, striped, buffers)
    if key in _plans:
        return _execute_plan(_plans[key], inputs)
    shape = list(r.shape)
    n = shape[0]
    shape[axis] = n if inverse else n // 2 + 1
    if striped:
        # Flatten [4, 512, 257, 128] for the existing endpoint kernel.
        shape = [4 * n, n // 2 + 1, 128]
    if panels:
        shape[1] = 512
    out = r.new_empty(shape)
    outputs = (out,) if inverse else (out, torch.empty_like(out))
    if axis == 1 and not inverse:
        # DC and Nyquist are real. Pack both into the zero bin before
        # restoring separate endpoints on the same stream.
        basis = _packed_basis(n, r.device)
        if swap and not fold:
            basis = tuple(-matrix for matrix in basis)
        if n == 256 and not fold and not swap:
            blocks = n * n // 128
            _dispatch(key, _rfft_axis_matmul_kernel, blocks, inputs, basis, outputs,
                      (n, n, 129, n, blocks, 128, 128, n, True), unpack=True, buffers=buffers)
            return outputs
        bm = 128
        branches = n // 256
        blocks = n * n // bm * branches
        _dispatch(key, _volume_fold_kernel, blocks, inputs, basis, outputs,
                  (shape[0], n, n // 2, shape[2], blocks, bm, swap, fold),
                  group=2 if swap and fold else branches, unpack=True, buffers=buffers)
        return outputs
    if n == 256:
        # A single accumulator covers all 256 time samples for 128 columns.
        # The padded basis keeps the 129-bin reduction aligned on Cube.
        blocks = n * n // 128
        _dispatch(key, _cube_inverse_kernel, blocks, inputs, _rows_basis(n, r.device, True, True),
                  outputs, (n, n, False, blocks, 128, n, 129, False, swap))
        return out
    basis = _packed_inverse_basis(512, r.device) if panels else _rows_basis(512, r.device, inverse, True)
    kernel = _cube_inverse_kernel if inverse else _cube_forward_kernel
    blocks = 512 * 512 // 64 * 4
    meta = (512, 512 if axis == 1 else 512 * 512, axis == 2, blocks, 64)
    _dispatch(key, kernel, blocks, inputs, basis, outputs,
              meta + ((128, r.size(axis), panels, False) if inverse else ()), group=4)
    return out if inverse else outputs


@lru_cache(maxsize=8)
def _two_cube_basis(device, inverse, scale):
    q = torch.arange(32, dtype=torch.float64, device="cpu")
    j = torch.arange(16, device="cpu")
    phase = q[:, None] * j[None, :] * ((2 if inverse else -2) * math.pi / 512)
    twiddle = phase.cos().to(device, torch.float32), phase.sin().to(device, torch.float32)
    return _complex_basis(32, device, inverse, 1.0) + _complex_basis(16, device, inverse, scale) + twiddle


def _volume_complex(r, i, axis, inverse, scale, swap=False, panels=False, folded=False, striped=False,
                    from_planes=False, buffers=None):
    key = _plan_key((r, i), axis, "volume_complex", inverse, scale, swap, panels, folded, striped,
                    from_planes, buffers)
    if key in _plans:
        return _execute_plan(_plans[key], (r, i))
    if axis == 2 and swap and r.size(2) == 256:
        if inverse:
            half, n, _ = r.shape
            shape = (n, half, n)
            width, out_width = n * n, half * n
        else:
            n, half, _ = r.shape
            shape = (half, n, n)
            width, out_width = half * n, n
        outputs = r.new_empty(shape), i.new_empty(shape)
        blocks = half * (n // 64) * 2
        _dispatch(key, _complex_resident_kernel, blocks, (r, i), _complex_basis(n, r.device, inverse, scale),
                  outputs, (n, width, out_width, True, blocks, 64, 128, False, True), group=2, buffers=buffers)
        return outputs
    n = r.size(0) // 4 if striped else r.size(1 if from_planes or (axis == 0 and swap and inverse) else axis)
    if axis == 2 and n == 512:
        shape = (257, 512, 512) if swap else r.shape
        outputs = r.new_empty(shape), i.new_empty(shape)
        blocks = r.numel() // (32 * 512)
        _dispatch(key, _two_cube_rows_kernel, blocks, (r, i), _two_cube_basis(r.device, inverse, scale),
                  outputs, (blocks, swap))
        return outputs
    if axis == 2 or (axis == 1 and n == 256 and r.size(2) == 129):
        last = axis == 2
        width = n * (n // 2 + 1) if last else 129
        bm, bf = 64, 128
        blocks = (1 if last else n) * triton.cdiv(width, bm) * (n // bf)
        outputs = torch.empty_like(r), torch.empty_like(i)
        _dispatch(key, _complex_resident_kernel, blocks, (r, i), _complex_basis(n, r.device, inverse, scale),
                  outputs, (n, width, width, last, blocks, bm, bf, False, last), group=n // bf, buffers=buffers)
        return outputs
    width = n * (n // 2 + 1) if swap or from_planes or striped else math.prod(r.shape[axis + 1:])
    radix = n // 128
    tile = 64 if n == 512 or width % 128 else 128
    logical_width = 512 * 256 if panels and axis == 0 else width
    blocks = math.prod(r.shape[:axis]) * triton.cdiv(logical_width, tile) * radix
    if swap:
        shape = (n, n // 2 + 1, n) if inverse else (n // 2 + 1, n, n)
        outputs = r.new_empty(shape), r.new_empty(shape)
    elif from_planes or striped:
        shape = (512, 257, 512)
        outputs = r.new_empty(shape), i.new_empty(shape)
    elif panels and axis == 0:
        # 4096 physical panels of 64*256 + 128 floats. Preserve n and pitch
        # in the outer and inner dimensions for the real inverse dispatch.
        shape = (512, 516, 256)
        outputs = r.new_empty(shape), i.new_empty(shape)
    else:
        outputs = torch.empty_like(r), torch.empty_like(i)
    basis = _complex_basis(n, r.device, inverse, scale)
    programs = blocks
    if n == 512 and width == 512 * 257 and not (swap or inverse or from_planes or striped):
        programs = 20
    _dispatch(key, _cube_complex_kernel, programs, (r, i), basis, outputs,
              (n, width, blocks, tile, radix, inverse, swap, panels, folded, from_planes, striped),
              group=radix, buffers=buffers)
    return outputs


def _exchange_planes(x):
    h, w, n = x.shape
    out = x.new_empty((w, h, n))
    _exchange_planes_kernel[(48,)](x, out, h, w, n, 16, w == n)
    return out


def _folded_volume_plane(x, scale, volume=False, cross=False):
    """Keep DC and Nyquist in one column through the row transform, then separate them."""
    shape = (512, 512 * 256 + 128) if cross else (512, 512, 256)
    key = _plan_key((x,), 2, "folded_volume_plane", cross, volume)
    if key in _plans:
        r, i = _execute_plan(_plans[key], (x,))
    else:
        r, i = x.new_empty(shape), x.new_empty(shape)
        _dispatch(key, _fold_volume_rows_kernel, 8192, (x,), _packed_basis(512, x.device),
                  (r, i), (64, 128, cross, volume), group=4 if volume else 2)
    if volume:
        r, i = _volume_complex(r, i, 1, False, 1.0, panels=True, folded=True)
    if volume or cross:
        r, i = _volume_complex(r, i, 0, False, scale, panels=True)
    else:
        r, i = _volume_complex(r, i, 1, False, scale)
    outputs = x.new_empty((512, 512, 257)), x.new_empty((512, 512, 257))
    if volume and _insert_slice is not None:
        _unfold_volume_512_kernel[(48,)](r, i, *outputs)
    else:
        _unfold_512_kernel[(48,)](r, i, *outputs, volume, cross)
    return outputs


def _complex_axis(r, i, axis, inverse, scale, pitch=None, reuse=False, cross=False):
    # Large contiguous batches benefit from a wider B tile. Keep the
    # previous two-matrix path for those to avoid loading a third basis.
    large_batch = r.numel() >= 16 * 1024 * 1024
    wide_tile = large_batch and pitch is None and axis != r.ndim - 1
    # Store to a separate buffer for large volumes. In-place stores on the
    # innermost axis reduced throughput for these batches.
    # A2 and A3 both reuse the 128-point inplace resident path.
    inplace = reuse and not large_batch and pitch is None and r.size(axis) == 128
    key = _plan_key((r, i), axis, "complex_axis", inverse, scale, pitch, inplace, cross)
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, (r, i))

    if r.numel() == 0:
        return torch.empty_like(r), torch.empty_like(i)
    n = r.size(axis)
    last = axis == r.ndim - 1
    lead = 1 if last else math.prod(r.shape[:axis])
    if cross:
        lead = r.size(1)
    width = r.numel() // (lead * n)
    out_width = pitch or width
    basis = _complex_basis(n, r.device, inverse, scale)
    r, i = r.contiguous(), i.contiguous()
    if inplace:
        yr, yi = r, i
    else:
        yr = torch.empty_like(r) if pitch is None else r.new_empty((*r.shape[:-1], pitch))
        yi = torch.empty_like(yr)
    bf = min(64, _round_up(n))
    bk = min(128, _round_up(n))
    bm = min(128, _round_up(out_width))
    a3 = not wide_tile and _is_a3(r.device)
    # A2 reuses the 128/256 resident kernels. Packed 256 butterflies stay on A3.
    spec256 = not wide_tile and n == 256
    resident = not wide_tile and n == 128
    packed = a3 and n == 256 and width == 128 and pitch == 129
    if packed:
        # The 256³ middle-axis butterfly and its endpoint pass benefit from
        # shorter loops. Cross-plane reads and smaller batches use one wave.
        waves = 4 if lead == 256 and not cross else 1
        _dispatch(key, _butterfly_complex_kernel, lead * 4, (r, i), basis, (yr, yi), (lead, cross),
                  group=2, endpoint_batches=True, waves=waves, buffers=_butterfly_buffers(lead, cross))
        return yr, yi
    if resident:
        bm, bf = (80 if out_width in (65, 80) else 64), 128
        if inplace and width == 256 * 129 and not _legacy_compiler():
            bm = 128
    elif n == 256:
        bm, bf = 64, 128
        # Two frequency tiles halve input reads compared with bf=64.
        # On 3.2.1 three 128x256 basis panels leave space for bm=32.
        padded = (width, pitch) in ((144, 129), (129, 144))
        strided = not last and width == 256 and pitch is None
        rows = last and width in (128 * 129, 65 * 256)
        if (a3 or spec256) and (padded or strided or (rows and not _legacy_compiler())):
            resident = True
            bm = 32 if _legacy_compiler() else (48 if padded else 64)

    reverse_dot = last or (large_batch and n == 128 and pitch is not None)

    def launch(tile):
        blocks = lead * triton.cdiv(out_width, tile) * triton.cdiv(n, bf)
        meta = (n, width, out_width, last, blocks, tile, bf)
        if resident:
            _dispatch(key, _complex_resident_kernel, blocks, (r, i), basis, (yr, yi),
                      (*meta, inplace, reverse_dot), group=n // bf, inplace=inplace)
        else:
            _dispatch(key, _complex_axis_kernel, blocks, (r, i), basis, (yr, yi), (*meta, bk, not wide_tile))

    tile_key = ("complex", n, width, out_width, last, bf, resident, inplace, reverse_dot, r.device)
    _launch_with_block_m_backoff(launch, bm, cache_key=tile_key)
    return yr, yi


class _ComplexAxis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, i, axis, inverse, scale):
        ctx.params = axis, not inverse, scale
        return _complex_axis(r, i, axis, inverse, scale)

    @staticmethod
    def backward(ctx, gr, gi):
        # The adjoint of a scaled unitary DFT reverses the sign only.
        dr, di = _ComplexAxis.apply(gr, gi, *ctx.params)
        return dr, di, None, None, None


def _torch_rfft_real(x: torch.Tensor, dim: int, norm: str):
    xk = torch.fft.rfft(x, dim=dim, norm=norm)
    return xk.real, xk.imag


def _torch_irfft_real(xr: torch.Tensor, xi: torch.Tensor, n: int, dim: int, norm: str):
    return torch.fft.irfft(torch.complex(xr, xi), n=n, dim=dim, norm=norm)


def _real_rfft_npu_forward(
    x: torch.Tensor,
    dim: int,
    norm: str,
    block_n: int | None,
    block_m: int,
    block_k: int,
):
    dim = dim % x.ndim
    n = x.shape[dim]
    freq_len = n // 2 + 1

    # A2 and A3 both use the 128/256 last-axis rows kernel.
    if (dim == x.ndim - 1 and n in (128, 256) and x.dtype == torch.float32
            and block_m is None and block_n is None and block_k is None):
        return _real_rows(x, None, n)
    out_shape = (*x.shape[:dim], freq_len, *x.shape[dim + 1:])
    key = _plan_key((x,), dim, "rfft", block_m, block_n, block_k)
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, (x,))

    # Transpose-free path when the FFT axis is not innermost: contract the middle
    # axis of the natural (A, n, B) view directly, no movedim/contiguous copies.
    if dim != x.ndim - 1:
        n_lead = math.prod(x.shape[:dim])
        n_tail = math.prod(x.shape[dim + 1:])
        x_contig = x.contiguous()
        out_r = torch.empty(out_shape, device=x.device, dtype=torch.float32)
        out_i = torch.empty_like(out_r)
        # For large batches a 128-column tile divides the spatial
        # extent without a partial block, unlike the L0C limit of 192.
        # A2 uses the same large-volume tile and the 128/256 transposed basis.
        large_volume = n == 128 and x.numel() >= 32 * 1024 * 1024
        transposed = large_volume or n == 256 or (n == 128 and n_tail >= 65536)
        basis_fn = _make_basis_tn if transposed else make_basis
        packed = (transposed and block_n is None and block_k is None and block_m is None
                  and _is_a3(x.device)
                  and ((n_lead, n, n_tail) == (1, 128, 65536)
                       or ((n_lead, n, n_tail) == (128, 256, 256) and not _legacy_compiler())))
        if packed:
            rfft_cos, rfft_sin = _packed_basis(n, x.device)
        else:
            rfft_cos, rfft_sin, _, _ = basis_fn(n, x.device, norm)
        block_b = block_m or _default_block_m()
        block_f = n // 2 if packed else block_n or _round_up(freq_len)
        block_k = block_k or _round_up(n)
        # 轴上 kernel 一次 tl.dot 覆盖整段 K/F，不能缩小 tile_k/tile_f。
        block_b = _cap_block_m_for_l0c(block_b, block_f, num_acc=2)
        # The basis is resident across the loop, not double buffered.
        if large_volume and n_tail % 128 == 0 and n_tail < 65536:
            block_b = min(block_b, 128)
        elif n == 256:
            block_b = min(block_b, 128 if packed else 64)
        else:
            block_b = _cap_block_m_for_cbuf(block_b, block_k, block_f)
        block_b = _extent_tile(n_tail, block_b)

        def _launch(bb):
            num_blocks = n_lead * triton.cdiv(n_tail, bb)
            _dispatch(
                key, _rfft_axis_matmul_kernel, num_blocks, (x_contig,), (rfft_cos, rfft_sin), (out_r, out_i),
                (n_lead, n, freq_len, n_tail, num_blocks, bb, block_f, block_k, transposed),
                unpack=packed,
            )

        _launch_with_block_m_backoff(
            _launch, block_b, cache_key=("rfft_axis_fwd", n, freq_len, block_f, block_k, str(x.device))
        )
        return out_r, out_i

    x_last = x if x.is_contiguous() else x.contiguous()
    rows = x_last.numel() // n

    out_r = torch.empty(out_shape, device=x.device, dtype=torch.float32)
    out_i = torch.empty_like(out_r)
    rfft_cos, rfft_sin, _, _ = make_basis(n, x.device, norm)
    # This is a tall-skinny GEMM (rows x n) @ (n x freq_len) with tiny n/freq_len.
    # Cover the whole freq (N) and time (K) axes in a single tl.dot per row-tile so
    # each core runs one large dot instead of hundreds of thousands of 16x16 dots.
    block_n = block_n or _round_up(freq_len)
    block_k = block_k or _round_up(n)
    block_m = block_m or _default_block_m()
    block_m, block_k, block_n = _cap_fft_tiles(block_m, block_k, block_n, num_acc=2)
    block_m = _extent_tile(rows, block_m)

    def _launch(bm):
        num_blocks = triton.cdiv(rows, bm) * triton.cdiv(freq_len, block_n)
        _dispatch(
            key, _rfft_matmul_kernel, num_blocks, (x_last,), (rfft_cos, rfft_sin), (out_r, out_i),
            (rows, n, freq_len, num_blocks, bm, block_n, block_k),
        )

    _launch_with_block_m_backoff(
        _launch, block_m, cache_key=("rfft_fwd", n, freq_len, block_n, block_k, str(x.device))
    )

    return out_r, out_i


def _real_rfft_npu_backward(
    grad_r: torch.Tensor,
    grad_i: torch.Tensor,
    n: int,
    dim: int,
    norm: str,
    block_n: int | None,
    block_m: int,
    block_k: int,
):
    dim = dim % grad_r.ndim
    freq_len = n // 2 + 1

    if dim != grad_r.ndim - 1:
        n_lead = math.prod(grad_r.shape[:dim])
        n_tail = math.prod(grad_r.shape[dim + 1:])
        gr_3d = grad_r.contiguous().reshape(n_lead, freq_len, n_tail)
        gi_3d = grad_i.contiguous().reshape(n_lead, freq_len, n_tail)
        grad_x = torch.empty((n_lead, n, n_tail), device=grad_r.device, dtype=torch.float32)
        rfft_cos, rfft_sin, _, _ = make_basis(n, grad_r.device, norm)
        block_b = block_m or _default_block_m()
        block_k = block_n or _round_up(n)
        block_f = _round_up(freq_len)
        block_b = _cap_block_m_for_l0c(block_b, block_k, num_acc=1)
        block_b = _cap_block_m_for_cbuf(block_b, block_f, block_k)
        block_b = _extent_tile(n_tail, block_b)

        def _launch(bb):
            num_blocks = n_lead * triton.cdiv(n_tail, bb)
            _rfft_axis_backward_kernel[_kernel_grid(num_blocks)](
                gr_3d, gi_3d, rfft_cos, rfft_sin, grad_x,
                n_lead, n, freq_len, n_tail, num_blocks,
                tile_b=bb, tile_k=block_k, tile_f=block_f,
            )

        _launch_with_block_m_backoff(
            _launch, block_b, cache_key=("rfft_axis_bwd", n, freq_len, block_k, block_f, str(grad_r.device))
        )
        out_shape = (*grad_r.shape[:dim], n, *grad_r.shape[dim + 1:])
        return grad_x.reshape(out_shape)

    grad_r_last = grad_r if grad_r.is_contiguous() else grad_r.contiguous()
    grad_i_last = grad_i if grad_i.is_contiguous() else grad_i.contiguous()
    rows = grad_r_last.numel() // freq_len
    grad_r_2d = grad_r_last.reshape(rows, freq_len)
    grad_i_2d = grad_i_last.reshape(rows, freq_len)

    grad_x = torch.empty((rows, n), device=grad_r.device, dtype=torch.float32)
    rfft_cos_t, rfft_sin_t, _, _ = _make_basis_tn(n, grad_r.device, norm)
    # (rows x freq_len) @ (freq_len x n): cover N=n and K=freq_len in one dot/tile.
    block_n = block_n or _round_up(n)
    block_k = block_k or _round_up(freq_len)
    block_m = block_m or _default_block_m()
    block_m, block_k, block_n = _cap_fft_tiles(block_m, block_k, block_n, num_acc=1)
    block_m = _extent_tile(rows, block_m)

    def _launch(bm):
        num_blocks = triton.cdiv(rows, bm) * triton.cdiv(n, block_n)
        _rfft_backward_matmul_kernel[_kernel_grid(num_blocks)](
            grad_r_2d,
            grad_i_2d,
            rfft_cos_t,
            rfft_sin_t,
            grad_x,
            rows,
            n,
            freq_len,
            num_blocks,
            tile_m=bm,
            tile_n=block_n,
            tile_k=block_k,
        )

    _launch_with_block_m_backoff(
        _launch, block_m, cache_key=("rfft_bwd", n, freq_len, block_n, block_k, str(grad_r.device))
    )

    out_shape = (*grad_r_last.shape[:-1], n)
    return grad_x.reshape(out_shape)


def _real_irfft_npu_forward(
    xr: torch.Tensor,
    xi: torch.Tensor,
    n: int,
    dim: int,
    norm: str,
    block_k: int | None,
    block_m: int,
    block_n: int,
):
    dim = dim % xr.ndim
    freq_len = n // 2 + 1
    if xr.shape[dim] != freq_len:
        raise ValueError(f"frequency dimension must be n//2+1={freq_len}, got {xr.shape[dim]}")

    if (dim == xr.ndim - 1 and n in (128, 256) and xr.dtype == xi.dtype == torch.float32
            and block_m is None and block_n is None and block_k is None):
        return _real_rows(xr, xi, n)
    out_shape = (*xr.shape[:dim], n, *xr.shape[dim + 1:])
    key = _plan_key((xr, xi), dim, "irfft", n, block_m or _default_block_m(), block_n, block_k)
    plan = _plans.get(key)
    if plan is not None:
        return _execute_plan(plan, (xr, xi))

    if dim != xr.ndim - 1:
        n_lead = math.prod(xr.shape[:dim])
        n_tail = math.prod(xr.shape[dim + 1:])
        xr_contig = xr.contiguous()
        xi_contig = xi.contiguous()
        out = torch.empty(out_shape, device=xr.device, dtype=xr.dtype)
        _, _, irfft_cos, irfft_sin = make_basis(n, xr.device, norm)
        # Fold the minus sign into the cached sine basis so both products
        # share one accumulator and a 128x256 output tile fits in L0C.
        signed = n == 128
        if signed:
            irfft_sin = _negative_sine(n, xr.device)
        block_b = block_m or _default_block_m()
        block_t = block_n or _round_up(n)
        block_f = block_k or _round_up(freq_len)
        block_b = _cap_block_m_for_l0c(block_b, block_t, num_acc=1)
        # The basis is resident across the loop, not double buffered.
        if n == 256:
            block_b = min(block_b, 64)
        else:
            block_b = _cap_block_m_for_cbuf(block_b, block_f, block_t)
        # The two-dot difference needs two live accumulator tiles on
        # 3.2.2/3.6. Larger tiles compiled but produced incorrect results.
        if not signed and not _legacy_compiler():
            block_b = _cap_block_m_for_l0c(block_b, block_t, num_acc=2)
        block_b = _extent_tile(n_tail, block_b)

        def _launch(bb):
            num_blocks = n_lead * triton.cdiv(n_tail, bb)
            _dispatch(
                key, _irfft_axis_matmul_kernel, num_blocks, (xr_contig, xi_contig), (irfft_cos, irfft_sin), (out,),
                (n_lead, n, freq_len, n_tail, num_blocks, bb, block_t, block_f, signed),
            )

        _launch_with_block_m_backoff(
            _launch, block_b, cache_key=("irfft_axis_fwd", n, freq_len, block_t, block_f, str(xr.device))
        )
        return out

    xr_last = xr if xr.is_contiguous() else xr.contiguous()
    xi_last = xi if xi.is_contiguous() else xi.contiguous()
    rows = xr_last.numel() // freq_len

    out = torch.empty(out_shape, device=xr.device, dtype=xr.dtype)
    _, _, irfft_cos_t, irfft_sin_t = _make_basis_tn(n, xr.device, norm)
    # (rows x freq_len) @ (freq_len x n): cover N=n and K=freq_len in one dot/tile.
    block_n = block_n or _round_up(n)
    block_k = block_k or _round_up(freq_len)
    block_m = block_m or _default_block_m()
    block_m, block_k, block_n = _cap_fft_tiles(block_m, block_k, block_n, num_acc=1)
    block_m = _extent_tile(rows, block_m)

    def _launch(bm):
        num_blocks = triton.cdiv(rows, bm) * triton.cdiv(n, block_n)
        _dispatch(
            key, _irfft_matmul_kernel, num_blocks, (xr_last, xi_last), (irfft_cos_t, irfft_sin_t), (out,),
            (rows, n, freq_len, num_blocks, bm, block_n, block_k),
        )

    _launch_with_block_m_backoff(
        _launch, block_m, cache_key=("irfft_fwd", n, freq_len, block_n, block_k, str(xr.device))
    )

    return out


def _real_irfft_npu_backward(
    grad_y: torch.Tensor,
    n: int,
    dim: int,
    norm: str,
    block_k: int | None,
    block_m: int,
    block_n: int,
):
    dim = dim % grad_y.ndim
    freq_len = n // 2 + 1

    if dim != grad_y.ndim - 1:
        n_lead = math.prod(grad_y.shape[:dim])
        n_tail = math.prod(grad_y.shape[dim + 1:])
        gy_3d = grad_y.contiguous().reshape(n_lead, n, n_tail)
        grad_r = torch.empty((n_lead, freq_len, n_tail), device=grad_y.device, dtype=torch.float32)
        grad_i = torch.empty_like(grad_r)
        _, _, irfft_cos, irfft_sin = make_basis(n, grad_y.device, norm)
        block_b = block_m or _default_block_m()
        block_f = block_n or _round_up(freq_len)
        block_t = block_k or _round_up(n)
        block_b = _cap_block_m_for_l0c(block_b, block_f, num_acc=2)
        block_b = _cap_block_m_for_cbuf(block_b, block_t, block_f)
        block_b = _extent_tile(n_tail, block_b)

        def _launch(bb):
            num_blocks = n_lead * triton.cdiv(n_tail, bb)
            _irfft_axis_backward_kernel[_kernel_grid(num_blocks)](
                gy_3d, irfft_cos, irfft_sin, grad_r, grad_i,
                n_lead, n, freq_len, n_tail, num_blocks,
                tile_b=bb, tile_f=block_f, tile_t=block_t,
            )

        _launch_with_block_m_backoff(
            _launch, block_b, cache_key=("irfft_axis_bwd", n, freq_len, block_f, block_t, str(grad_y.device))
        )
        out_shape = (*grad_y.shape[:dim], freq_len, *grad_y.shape[dim + 1:])
        return grad_r.reshape(out_shape), grad_i.reshape(out_shape)

    grad_y_last = grad_y if grad_y.is_contiguous() else grad_y.contiguous()
    rows = grad_y_last.numel() // n
    grad_y_2d = grad_y_last.reshape(rows, n)

    grad_r = torch.empty((rows, freq_len), device=grad_y.device, dtype=torch.float32)
    grad_i = torch.empty_like(grad_r)
    _, _, irfft_cos, irfft_sin = make_basis(n, grad_y.device, norm)
    # (rows x n) @ (n x freq_len): cover N=freq_len and K=n in one dot/tile.
    block_n = block_n or _round_up(freq_len)
    block_k = block_k or _round_up(n)
    block_m = block_m or _default_block_m()
    block_m, block_k, block_n = _cap_fft_tiles(block_m, block_k, block_n, num_acc=2)
    block_m = _extent_tile(rows, block_m)

    def _launch(bm):
        num_blocks = triton.cdiv(rows, bm) * triton.cdiv(freq_len, block_n)
        _irfft_backward_matmul_kernel[_kernel_grid(num_blocks)](
            grad_y_2d,
            irfft_cos,
            irfft_sin,
            grad_r,
            grad_i,
            rows,
            n,
            freq_len,
            num_blocks,
            tile_m=bm,
            tile_n=block_n,
            tile_k=block_k,
        )

    _launch_with_block_m_backoff(
        _launch, block_m, cache_key=("irfft_bwd", n, freq_len, block_n, block_k, str(grad_y.device))
    )

    out_shape = (*grad_y_last.shape[:-1], freq_len)
    return grad_r.reshape(out_shape), grad_i.reshape(out_shape)


if _has_triton():

    class _RealRFFTFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, dim, norm, block_n, block_m, block_k):
            dim = dim % x.ndim
            ctx.dim = dim
            ctx.n = x.shape[dim]
            ctx.norm = norm
            ctx.block_n = block_n
            ctx.block_m = block_m
            ctx.block_k = block_k
            return _real_rfft_npu_forward(x, dim, norm, block_n, block_m, block_k)

        @staticmethod
        def backward(ctx, grad_r, grad_i):
            grad_x = _real_rfft_npu_backward(
                grad_r,
                grad_i,
                ctx.n,
                ctx.dim,
                ctx.norm,
                ctx.block_n,
                ctx.block_m,
                ctx.block_k,
            )
            # trailing None: dim / norm / block_* are non-tensor arguments
            input_grads = (grad_x, None, None, None, None, None)
            return input_grads


    class _RealIRFFTFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, xr, xi, n, dim, norm, block_k, block_m, block_n):
            dim = dim % xr.ndim
            ctx.n = n
            ctx.dim = dim
            ctx.norm = norm
            ctx.block_k = block_k
            ctx.block_m = block_m
            ctx.block_n = block_n
            return _real_irfft_npu_forward(xr, xi, n, dim, norm, block_k, block_m, block_n)

        @staticmethod
        def backward(ctx, grad_y):
            grad_r, grad_i = _real_irfft_npu_backward(
                grad_y,
                ctx.n,
                ctx.dim,
                ctx.norm,
                ctx.block_k,
                ctx.block_m,
                ctx.block_n,
            )
            # trailing None: n / dim / norm / block_* are non-tensor arguments
            input_grads = (grad_r, grad_i, None, None, None, None, None, None)
            return input_grads


def real_rfft(
    x: torch.Tensor,
    dim: int,
    norm: str = "ortho",
    block_n: int | None = None,
    block_m: int | None = None,
    block_k: int | None = None,
):
    """Real-input rFFT returning real tensors `(real, imag)`.

    On Ascend NPU this uses Triton kernels and dense Fourier basis matrices. On
    other devices it falls back to torch.fft so CPU tests can use the same API.
    """
    if norm != "ortho":
        raise ValueError(f"only norm='ortho' is supported, got {norm!r}")
    if not (_is_npu_tensor(x) and _has_triton()):
        return _torch_rfft_real(x, dim=dim, norm=norm)
    axis = dim % x.ndim
    if axis != x.ndim - 1 and x.size(axis) > _AXIS_TRANSPOSE_MIN_N:
        # The strided kernel needs the whole basis in L1. Use tiled K/F
        # instead for long axes, including the corresponding backward pass.
        r, i = real_rfft(x.movedim(axis, -1).contiguous(), -1, norm, block_n, block_m, block_k)
        return r.movedim(-1, axis), i.movedim(-1, axis)
    if not x.requires_grad:
        return _real_rfft_npu_forward(x, dim, norm, block_n, block_m, block_k)
    return _RealRFFTFunction.apply(x, dim, norm, block_n, block_m, block_k)


def real_irfft(
    xr: torch.Tensor,
    xi: torch.Tensor,
    n: int,
    dim: int,
    norm: str = "ortho",
    block_k: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
):
    """Inverse real FFT from real/imag tensors to a real tensor."""
    if norm != "ortho":
        raise ValueError(f"only norm='ortho' is supported, got {norm!r}")
    if xr.shape != xi.shape:
        raise ValueError(f"xr and xi must have the same shape, got {xr.shape} and {xi.shape}")
    if not (_is_npu_tensor(xr) and _has_triton()):
        return _torch_irfft_real(xr, xi, n=n, dim=dim, norm=norm)
    axis = dim % xr.ndim
    if axis != xr.ndim - 1 and n > _AXIS_TRANSPOSE_MIN_N:
        y = real_irfft(xr.movedim(axis, -1).contiguous(), xi.movedim(axis, -1).contiguous(),
                       n, -1, norm, block_k, block_m, block_n)
        return y.movedim(-1, axis)
    if not (xr.requires_grad or xi.requires_grad):
        return _real_irfft_npu_forward(xr, xi, n, dim, norm, block_k, block_m, block_n)
    return _RealIRFFTFunction.apply(xr, xi, n, dim, norm, block_k, block_m, block_n)
