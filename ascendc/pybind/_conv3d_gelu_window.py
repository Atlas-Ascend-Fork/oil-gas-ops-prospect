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
"""Write an FP32 convolution window into its final NCDHW slice."""
import torch.nn.functional as F
import torch_npu
import triton
import triton.language as tl


def plain_storage(tensor):
    # ACL_FORMAT_ND and ACL_FORMAT_NCDHW. Logical contiguity alone does
    # not ensure that a torch_npu tensor uses a plain physical layout.
    return torch_npu.get_npu_format(tensor) in (2, 30)


@triton.jit
def _gelu_store(Z, Y, SIZE: tl.constexpr, PITCH: tl.constexpr, BLOCK: tl.constexpr, CORES: tl.constexpr):
    # The profiled windows contain 32 channels and an integral number of
    # blocks per channel. Y points at the first plane of this window.
    pid = tl.program_id(0)
    for tile in range(pid, 32 * (SIZE // BLOCK), CORES):
        channel = tile // (SIZE // BLOCK)
        src = tile * BLOCK + tl.arange(0, BLOCK)
        z = tl.load(Z + src)
        value = z / (1.0 + tl.exp((z * z * 0.044715 * z + z) * -1.5957691216057308))
        tl.store(Y + src + channel * (PITCH - SIZE), value)


def store_window(z, dest):
    """One sample per launch. Only depth is sliced in dest."""
    if not z.is_contiguous() or not plain_storage(z):
        dest.copy_(F.gelu(z, approximate="tanh"))
        return
    size = z.numel() // 32
    block = 4096 if size % 4096 == 0 else 1024
    if size == 16 * 160 * 160 or (size == 8 * 65536 and dest.stride(1) == 64 * 65536):
        block = 8192
    if size % block or z.size(0) != 1 or z.size(1) != 32:
        raise ValueError("Expected a contiguous, block-aligned single-sample convolution window")
    _gelu_store[(48,)](z, dest, size, dest.stride(1), block, 48)


@triton.jit
def _pack_depth(X, C, START: tl.constexpr, DEPTH: tl.constexpr, BLOCK: tl.constexpr):
    # Backward boundary windows contain 16 channels.
    pid = tl.program_id(0)
    for tile in range(pid, 16 * DEPTH * (65536 // BLOCK), 48):
        channel = tile // (DEPTH * (65536 // BLOCK))
        dst = tile * BLOCK + tl.arange(0, BLOCK)
        src = dst + channel * (64 - DEPTH) * 65536 + START * 65536
        if START < 0 or START + DEPTH > 64:
            plane = (tile // (65536 // BLOCK)) % DEPTH + START
            value = tl.load(X + src, mask=(plane >= 0) & (plane < 64), other=0.0)
        else:
            value = tl.load(X + src)
        tl.store(C + dst, value)


@triton.jit
def _gather_four(X, C, START: tl.constexpr, BLOCK: tl.constexpr):
    # Each output window holds 8 input planes and one halo on each side.
    for tile in range(tl.program_id(0), 4 * 16 * 10 * (65536 // BLOCK), 48):
        plane = tile // (65536 // BLOCK)
        window = plane // 160
        channel = (plane // 10) % 16
        depth = START + window * 8 + plane % 10 - 1
        offset = (tile % (65536 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        src = (channel * 64 + depth) * 65536 + offset
        value = tl.load(X + src, mask=(depth >= 0) & (depth < 64), other=0.0)
        tl.store(C + tile * BLOCK + tl.arange(0, BLOCK), value)


def pack_four_windows(x, start):
    """Gather one half of a contiguous A3 volume in a single launch."""
    if start not in (0, 32) or tuple(x.shape) != (1, 16, 64, 256, 256) or not x.is_contiguous():
        raise ValueError("Unexpected forward window group")
    chunks = x.new_empty((4, 16, 10, 256, 256))
    _gather_four[(48,)](x, chunks, start, 16384)
    return chunks


def pack_backward_edge(x, start, depth):
    """Gather the leading or trailing padded input of the six-window schedule."""
    if (start, depth) not in ((-1, 12), (55, 10)) or tuple(x.shape) != (1, 16, 64, 256, 256):
        raise ValueError("Unexpected backward edge window")
    chunk = x.new_empty((1, 16, depth, 256, 256))
    _pack_depth[(48,)](x, chunk, start, depth, 4096)
    return chunk


@triton.jit
def _store_dx(X, Y, SIZE: tl.constexpr, CHANNELS: tl.constexpr, SRC: tl.constexpr,
              DST: tl.constexpr, BLOCK: tl.constexpr, CORES: tl.constexpr):
    # The pointers already include depth offsets. Skip each channel's halo.
    pid = tl.program_id(0)
    for tile in range(pid, CHANNELS * (SIZE // BLOCK), CORES):
        channel = tile // (SIZE // BLOCK)
        idx = tile * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + idx + channel * (SRC - SIZE))
        tl.store(Y + idx + channel * (DST - SIZE), value)


def store_dx_window(gx, dest, offset):
    """Copy the interior of one padded NCDHW sample to a depth slice."""
    src = gx[:, :, offset:offset + dest.size(2)]
    size = dest.size(2) * dest.size(3) * dest.size(4)
    block = 8192 if dest.size(4) == 192 else 4096
    if (not gx.is_contiguous() or not plain_storage(gx) or dest.size(0) != 1
            or src.shape != dest.shape or not dest[0, 0].is_contiguous() or size % block):
        dest.copy_(src)
        return
    _store_dx[(48,)](src, dest, size, src.size(1), src.stride(1), dest.stride(1), block, 48)
