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

"""Conv3DGelu：Conv3d + tanh-GELU 的 cube+vector 融合算子。

前向只写出 GELU 结果。GELU 对齐 NPU 上 `nn.GELU` / `F.gelu` 实际执行的 tanh 近似
（也就是 CPU `F.gelu(approximate="tanh")`），不是 CPU `nn.GELU()` 的 erf 默认公式。
默认 memory 反向不保存预激活。speed 保存 FP32 预激活，使用 Triton 合并 GELU 反向和偏置归约。
memory 在大体积时按输出深度或样本切分，限制私有格式缓冲和重算激活。

::

    y = gelu(conv3d(x, weight, bias), approximate="tanh")

环境变量：
- ``OIL_GAS_OPS_CONV3D_GELU_IMPL=torch|ascendc|auto``（默认 auto：NPU 上走融合算子）
- ``OIL_GAS_OPS_REQUIRE_ASCENDC_CONV3D_GELU=1`` 强制要求自定义算子
"""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from functools import lru_cache
from typing import Sequence

# CANN 9 的 aclnn 执行器缓存会在 shape 切换后复用错误的输出地址。
# 必须在首次 import torch / 初始化 ACL 之前设为 0；setdefault 补不了已经初始化的进程。
if "torch" in sys.modules and os.environ.get("ACLNN_CACHE_LIMIT") != "0":
    warnings.warn(
        "ACLNN_CACHE_LIMIT 必须在 import torch 之前设为 0。"
        "当前进程已经导入 torch，conv3d_gelu 无法关闭 CANN 9 的执行器缓存，"
        "换 shape 后可能得到错误结果。请在启动 Python 前执行 ACLNN_CACHE_LIMIT=0。",
        RuntimeWarning,
        stacklevel=2,
    )
os.environ.setdefault("ACLNN_CACHE_LIMIT", "0")

import torch
import torch.nn.functional as F


def _triple(value, name: str) -> tuple[int, int, int]:
    if isinstance(value, bool) or not isinstance(value, (int, Sequence)):
        raise ValueError(f"{name} must be an int or a sequence of length 1 or 3, got {value!r}")
    if isinstance(value, int):
        return (value, value, value)
    seq = tuple(int(v) for v in value)
    if len(seq) == 1:
        return (seq[0], seq[0], seq[0])
    if len(seq) == 3:
        return seq  # type: ignore[return-value]
    raise ValueError(f"{name} must be an int or a sequence of length 1 or 3, got {value!r}")


def _require_positive3(values: tuple[int, int, int], name: str) -> None:
    """拒绝非正的 stride / dilation。

    公开入口必须先挡住。否则 NPU 路径会在 ``_out_dim`` 里对 stride 做整除，
    stride=0 抛出 ZeroDivisionError，到不了 bindings 的正数检查。
    """
    for value in values:
        if value <= 0:
            raise ValueError(f"{name} must be > 0, got {values}")


def _pad6_from_conv3d(padding: Sequence[int]) -> tuple[int, int, int, int, int, int]:
    pd, ph, pw = _triple(padding, "padding")
    return (pw, pw, ph, ph, pd, pd)


@lru_cache(maxsize=1)
def _load_extension():
    return importlib.import_module("conv3d_gelu_npu")


# ACLNN_CACHE_LIMIT=0 只关掉 aclnn 的 executor / 二进制缓存，避免换 shape 后复用旧计划。
# 旧 910B2 路径在首次 launch 前丢弃若干次结果。当前 bindings 在每次直接 ACLNN 调用前
# 用 stream(true) 提交 host 队列，A2 / A3 不再依赖这层丢弃。未识别平台仍保留。
_WARMED_KEYS: set[tuple] = set()
_PRIMED_CHUNKS: set[tuple] = set()


@lru_cache(maxsize=None)
def _device_name(device: torch.device) -> str:
    index = 0 if device.index is None else int(device.index)
    return torch.npu.get_device_name(index)


def _is_a3(device: torch.device) -> bool:
    return _device_name(device).startswith("Ascend910_93")


def _is_a2(device: torch.device) -> bool:
    return _device_name(device).startswith("Ascend910B")


@lru_cache(maxsize=None)
def _needs_priming(device: torch.device) -> bool:
    # A2 and A3 drain queued copies before the direct ACLNN call.
    return not (_is_a2(device) or _is_a3(device))


def _use_fast_schedule(device: torch.device) -> bool:
    # Dual-stream, halo and profiled depth planes.
    # A3 keeps the original schedule. A2 uses the same host schedule on N=1.
    # A2 N=2 depth split stays serial; (2,32,160,160,160) backward splits samples.
    return _is_a2(device) or _is_a3(device)


def _use_a3_window_path(device: torch.device) -> bool:
    # Native window store and whole-sample split were profiled on A3.
    # A2 keeps whole-sample split off: it raises N=2 peaks.
    return _is_a3(device)


def _use_window_store(x: torch.Tensor) -> bool:
    # A3 keeps the profiled window-store shapes. On A2, 96x192 was faster
    # in both forward and train. 160^3 N=2 kept the same peak and train
    # time, and the dedicated forward pass was faster. Other A2 shapes
    # slowed forward, including N=2 112x160.
    if _use_a3_window_path(x.device):
        return True
    return _is_a2(x.device) and tuple(x.shape) in (
        (1, 32, 96, 192, 192),
        (2, 32, 160, 160, 160),
    )


def _launch_key(x, weight, stride, padding, dilation, groups, bias, enable_hf32) -> tuple:
    return (
        tuple(int(v) for v in x.shape),
        tuple(int(v) for v in weight.shape),
        stride,
        padding,
        dilation,
        int(groups),
        bias is not None,
        bool(enable_hf32),
        str(x.dtype),
        str(x.device),
    )


def _forward_once(ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32):
    if not _needs_priming(x.device):
        return ext.conv3d_gelu_forward(x, weight, bias, stride, padding, dilation, groups, enable_hf32)
    key = _launch_key(x, weight, stride, padding, dilation, groups, bias, enable_hf32)
    # 见模块上方说明：丢掉前三次，返回第四次。次数绑在 CANN 9.0.0 的实测上。
    if key not in _WARMED_KEYS:
        for _ in range(3):
            y = ext.conv3d_gelu_forward(x, weight, bias, stride, padding, dilation, groups, enable_hf32)
            torch.npu.synchronize(x.device)
            del y
        _WARMED_KEYS.add(key)
    return ext.conv3d_gelu_forward(x, weight, bias, stride, padding, dilation, groups, enable_hf32)


def _out_dim(size: int, pad: int, kernel: int, dilation: int, stride: int) -> int:
    return (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1


def _use_direct_1x1(x, weight, stride, padding, dilation, groups) -> bool:
    """与 Conv3dGeluUseDirect1x1 一致：这条路径没有整幅私有格式缓冲。"""
    if groups != 1 or tuple(int(v) for v in weight.shape[2:]) != (1, 1, 1):
        return False
    if stride != (1, 1, 1) or dilation != (1, 1, 1) or padding != (0, 0, 0):
        return False
    cin = int(x.shape[1])
    cout = int(weight.shape[0])
    return cin > 0 and cout > 0


# 输出不超过这个字节数时一次 launch。再切只会多付启动开销，省不下多少显存。
_ONE_LAUNCH_BYTES = 256 * 1024 * 1024
# 未调优的形状以单样本 48 MiB 输出作为基础分块大小。
_CHUNK_BYTES = 48 * 1024 * 1024


def _auto_depth_planes(depth: int, plane_bytes: int, *, a3_shape=None) -> int:
    # Profiled FP32 3x3x3 output shapes (N,C,D,H,W) used on A2 and A3.
    if a3_shape == (2, 32, 112, 160, 160):
        return 8
    if a3_shape == (1, 32, 128, 160, 160):
        return 12
    depth = max(depth, 1)
    output_bytes = depth * max(plane_bytes, 1)
    if output_bytes <= _ONE_LAUNCH_BYTES:
        return depth
    planes = max(8, _CHUNK_BYTES // max(plane_bytes, 1))
    # Fewer window boundaries reduce rounding in dx accumulation and avoid
    # repeated layout conversions. Keep a hard cap on extra tile storage.
    target = min((depth + 7) // 8, (128 << 20) // max(plane_bytes, 1))
    planes = max(planes, target)
    return min(depth, planes)


def _depth_planes(depth: int, plane_bytes: int, *, a3_shape=None) -> int:
    """沿输出深度切块。小体积一次算完；大体积每块大约 48MB。

    ``OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK<=0`` 恢复整幅，正数则固定平面数。
    若设置了 ``OIL_GAS_OPS_CONV3D_GELU_BWD_MB``，按该字节预算换算平面数。
    """
    if os.environ.get("OIL_GAS_OPS_CONV3D_GELU_BWD_MB"):
        return _output_depth_chunk(depth, plane_bytes, _bwd_budget_bytes())
    raw = os.environ.get("OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK")
    if raw is None:
        return _auto_depth_planes(depth, plane_bytes, a3_shape=a3_shape)
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        return max(depth, 1)
    return max(1, min(depth, value))


def _npu_depth_planes(x, weight, depth, height, width):
    channels = int(weight.shape[0])
    plane_bytes = channels * height * width * x.element_size()
    shape = None
    if _use_fast_schedule(x.device) and tuple(weight.shape[2:]) == (3, 3, 3):
        shape = (int(x.shape[0]), channels, depth, height, width)
    return _depth_planes(depth, plane_bytes, a3_shape=shape)


def _iter_depth_windows(x, depth_out: int, kernel_d: int, stride, padding, dilation, planes: int, start=0, stop=None, *, halo=False, short_first=False, pack_edge=None):
    """产出与整幅 conv3d 等价的输出深度窗，以及对应的输入切片（D 维 pad 已补上）。"""
    sd = stride[0]
    pd = padding[0]
    dd = dilation[0]
    depth_in = int(x.shape[2])
    step = max(1, planes)
    stop = depth_out if stop is None else stop
    offset = (start - stop) % step if short_first else 0
    for base in range(start - offset, stop, step):
        do0 = max(base, start)
        do1 = min(stop, base + step)
        d0 = (max(0, do0 - 1) if halo else do0) * sd - pd
        end = min(depth_out, do1 + 1) if halo else do1
        d1 = (end - 1) * sd + (kernel_d - 1) * dd + 1 - pd
        src0 = max(d0, 0)
        src1 = min(d1, depth_in)
        pad_before = int(src0 - d0)
        pad_after = int(d1 - src1)
        x_slice = x[:, :, src0:src1]
        if pad_before or pad_after:
            if pack_edge is not None:
                x_slice = pack_edge(x, d0, d1 - d0)
            else:
                x_slice = F.pad(x_slice, (0, 0, 0, 0, pad_before, pad_after))
        yield do0, do1, x_slice, pad_before, src0, src1


@lru_cache(maxsize=None)
def _depth_stream(device):
    return torch.npu.Stream(device=device)


def _window_ranges(x, depth, kd, stride, padding, dilation, planes):
    # The two streams either own disjoint samples or split D at a window
    # boundary. With kernel 3 and unit stride, exactly two dx planes overlap.
    all_samples = slice(None)
    if (x.shape[0] not in (1, 2) or kd != 3 or stride != padding or padding != dilation
            or stride != (1, 1, 1) or depth != x.size(2) or planes < 2
            or os.environ.get("OIL_GAS_OPS_CONV3D_GELU_BWD_MB") or not _use_fast_schedule(x.device)
            or (x.shape[0] == 2 and not _is_a3(x.device))):
        return (all_samples, 0, depth), None
    if tuple(x.shape) == (2, 32, 160, 160, 160) and _is_a3(x.device):
        return (slice(0, 1), 0, depth), (slice(1, 2), 0, depth)
    split = ((depth + planes - 1) // planes // 2) * planes
    return (all_samples, 0, split), (all_samples, split, depth)


def _run_ranges(device, compute, first, second):
    if second is None:
        return compute(*first), None
    main = torch.npu.current_stream(device)
    worker = _depth_stream(device)
    worker.wait_stream(main)
    try:
        with torch.npu.stream(worker):
            other = compute(*second)
        result = compute(*first)
    finally:
        main.wait_stream(worker)
    return result, other


@lru_cache(maxsize=1)
def _load_window_store():
    module = f"{__package__}._conv3d_gelu_window" if __package__ else "_conv3d_gelu_window"
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        return None


def _window_store(x, weight, stride, padding, dilation, enable_hf32):
    # Native Conv3d respects the process-wide HF32 and autocast settings.
    # Keep the explicit ACLNN precision path if these settings differ.
    if (tuple(x.shape) not in ((1, 16, 64, 256, 256), (1, 32, 96, 192, 192),
                               (1, 32, 128, 160, 160), (2, 16, 112, 160, 160), (2, 32, 160, 160, 160))
            or tuple(weight.shape) != (32, x.size(1), 3, 3, 3)
            or not (stride == padding == dilation == (1, 1, 1))
            or x.dtype != torch.float32 or weight.dtype != torch.float32
            or not _use_window_store(x) or enable_hf32 or torch.npu.conv.allow_hf32
            or torch.is_autocast_enabled("npu")
            or "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" in os.environ
            or os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB")):
        return None
    module = _load_window_store()
    if module is None or not module.plain_storage(x):
        return None
    return module


def _assemble_chunked_forward(ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32, planes):
    n = int(x.shape[0])
    cout = int(weight.shape[0])
    kd = int(weight.shape[2])
    pd, ph, pw = padding
    depth_out = _out_dim(int(x.shape[2]), pd, kd, dilation[0], stride[0])
    ho = int(_out_dim(int(x.shape[3]), ph, int(weight.shape[3]), dilation[1], stride[1]))
    wo = int(_out_dim(int(x.shape[4]), pw, int(weight.shape[4]), dilation[2], stride[2]))
    y = torch.empty((n, cout, depth_out, ho, wo), device=x.device, dtype=x.dtype)

    store = _window_store(x, weight, stride, padding, dilation, enable_hf32)

    pack = (store is not None and tuple(x.shape) == (1, 16, 64, 256, 256)
            and planes == 8 and x.is_contiguous())

    if store is not None and tuple(x.shape) == (2, 16, 112, 160, 160):
        # Six windows per sample (5 x 20 + 12). Assign each stream one
        # sample, so each launch gathers a single input halo.
        planes = 20
        ranges = (slice(0, 1), 0, depth_out), (slice(1, 2), 0, depth_out)
    else:
        ranges = _window_ranges(x, depth_out, kd, stride, padding, dilation, planes)

    def compute(batch, start, stop):
        if pack and stop - start == 32:
            # Gather once per stream, keeping the profiled convolution depth.
            cached_conv = (getattr(ext, "conv_window64", None) if bias is not None
                           and bias.dtype == x.dtype and bias.is_contiguous() and weight.is_contiguous()
                           and store.plain_storage(weight) and store.plain_storage(bias) else None)
            chunks = store.pack_four_windows(x, start)
            for j in range(4):
                i = start + j * planes
                chunk = chunks[j:j + 1]
                z = (cached_conv(chunk, weight, bias) if cached_conv is not None
                     else F.conv3d(chunk, weight, bias, padding=(0, ph, pw)))
                store.store_window(z, y[:, :, i:i + planes])
                del z, chunk
            return
        for do0, do1, x_slice, _pad_before, _src0, _src1 in _iter_depth_windows(
            x[batch], depth_out, kd, stride, padding, dilation, planes, start, stop
        ):
            if store is not None:
                z = F.conv3d(x_slice.contiguous(), weight, bias, padding=(0, ph, pw))
                dest = y[batch, :, do0:do1]
                if z.size(0) == 1:
                    store.store_window(z, dest)
                else:
                    for sample in range(z.size(0)):
                        store.store_window(z[sample:sample + 1], dest[sample:sample + 1])
                del z
                continue
            y_slice = _forward_once(
                ext, x_slice, weight, bias, stride, (0, ph, pw), dilation, groups, enable_hf32
            )
            y[batch, :, do0:do1].copy_(y_slice)
            del y_slice

    # A2 160^3 window-store forward can split depth across two streams.
    # The ACLNN N=2 path stays serial: dual-stream there broke 112x160 dx/dW.
    if (
        _is_a2(x.device)
        and tuple(x.shape) == (2, 32, 160, 160, 160)
        and tuple(weight.shape) == (32, 32, 3, 3, 3)
        and stride == padding == dilation == (1, 1, 1)
        and planes >= 2
        and "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" not in os.environ
        and not os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB")
    ):
        split = ((depth_out + planes - 1) // planes // 2) * planes
        ranges = ((slice(None), 0, split), (slice(None), split, depth_out))
    _run_ranges(x.device, compute, *ranges)
    return y


def _split_batch(x, weight, stride, padding, dilation, *, backward=False):
    # Recompute one whole sample at a time for the profiled N=2 backward.
    # This avoids rounding partial dx contributions at depth boundaries.
    if not backward and os.getenv("OIL_GAS_OPS_CONV3D_GELU_SPLIT_BATCH") != "1":
        return False
    if os.getenv("OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK") is not None or os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB"):
        return False
    return (
        tuple(x.shape) in ((2, 16, 112, 160, 160), (2, 32, 160, 160, 160))
        and tuple(weight.shape) == (32, x.size(1), 3, 3, 3)
        and stride == padding == dilation == (1, 1, 1)
        and _use_a3_window_path(x.device)
    )


def _forward_memory_bound(ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32):
    """1×1 直写一次 launch。大体积沿 D 分块，避免私有格式缓冲按整幅分配。"""
    if _split_batch(x, weight, stride, padding, dilation):
        return ext.conv3d_gelu_forward(x, weight, bias, stride, padding, dilation, groups, enable_hf32, True)
    if _use_direct_1x1(x, weight, stride, padding, dilation, groups):
        return _forward_once(ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32)
    kd = int(weight.shape[2])
    pd, ph, pw = padding
    depth_out = _out_dim(int(x.shape[2]), pd, kd, dilation[0], stride[0])
    ho = _out_dim(int(x.shape[3]), ph, int(weight.shape[3]), dilation[1], stride[1])
    wo = _out_dim(int(x.shape[4]), pw, int(weight.shape[4]), dilation[2], stride[2])
    planes = _npu_depth_planes(x, weight, depth_out, ho, wo)
    # Forward has no cross-window reduction and can use smaller windows.
    if (tuple(x.shape) == (2, 32, 160, 160, 160) and tuple(weight.shape) == (32, 32, 3, 3, 3)
            and stride == padding == dilation == (1, 1, 1) and _use_fast_schedule(x.device)
            and "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" not in os.environ
            and not os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB")):
        planes = 12
    # A2 112x160 N=2 was faster at 12 forward planes. A3 keeps the profiled 8.
    if (tuple(x.shape) == (2, 16, 112, 160, 160) and tuple(weight.shape) == (32, 16, 3, 3, 3)
            and stride == padding == dilation == (1, 1, 1) and _is_a2(x.device)
            and "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" not in os.environ
            and not os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB")):
        planes = 12
    # A2 96x192 was faster at 24 forward planes. Peak stays below the split path.
    if (tuple(x.shape) == (1, 32, 96, 192, 192) and tuple(weight.shape) == (32, 32, 3, 3, 3)
            and stride == padding == dilation == (1, 1, 1) and _is_a2(x.device)
            and "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" not in os.environ
            and not os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB")):
        planes = 24
    if planes >= depth_out:
        return _forward_once(ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32)
    key = ("chunk_fwd", planes) + _launch_key(
        x, weight, stride, padding, dilation, groups, bias, enable_hf32
    )
    if _needs_priming(x.device) and key not in _PRIMED_CHUNKS:
        primed = _assemble_chunked_forward(
            ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32, planes
        )
        del primed
        torch.npu.synchronize(x.device)
        _PRIMED_CHUNKS.add(key)
    return _assemble_chunked_forward(
        ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32, planes
    )


def _require_custom() -> bool:
    return os.environ.get("OIL_GAS_OPS_REQUIRE_ASCENDC_CONV3D_GELU", "0") == "1"


def _impl() -> str:
    return os.environ.get("OIL_GAS_OPS_CONV3D_GELU_IMPL", "auto").strip().lower()


def _is_npu_tensor(x: torch.Tensor) -> bool:
    return x.device.type == "npu"


def _bwd_budget_bytes() -> int:
    """反向重算的输出深度预算。越大越接近一次卷积，越小峰值越低。"""
    mb = os.environ.get("OIL_GAS_OPS_CONV3D_GELU_BWD_MB", "256")
    try:
        value = int(mb)
    except ValueError:
        value = 1024
    return max(1, value) * 1024 * 1024


def _output_depth_chunk(depth: int, plane_bytes: int, budget: int | None = None) -> int:
    """反向重算时沿 D 切块，避免整幅预激活和卷积 workspace 同时常驻。"""
    if budget is None:
        budget = _bwd_budget_bytes()
    if depth <= 1 or plane_bytes <= 0:
        return max(depth, 1)
    planes = max(1, budget // plane_bytes)
    return int(min(depth, planes))


def _call_backward(ext, ctx, grad_output, x, weight, bias, needs, padding):
    """一次调用 Conv3DGeluGrad。预激活和 dz 留在算子 workspace 里。未识别平台保留预热。"""
    key = ("bwd", tuple(needs)) + _launch_key(
        x, weight, ctx.stride, padding, ctx.dilation, ctx.groups, bias, ctx.enable_hf32
    )

    def launch():
        grad_x, grad_w, grad_b = ext.conv3d_gelu_backward(
            grad_output, x, weight, bias, ctx.stride, padding, ctx.dilation, int(ctx.groups),
            bool(needs[0]), bool(needs[1]), bool(needs[2]) and bias is not None, bool(ctx.enable_hf32),
        )
        return (
            grad_x if needs[0] else None,
            grad_w if needs[1] else None,
            grad_b if needs[2] and bias is not None else None,
        )

    if _needs_priming(x.device) and key not in _WARMED_KEYS:
        for _ in range(3):
            launch()
            torch.npu.synchronize(x.device)
        _WARMED_KEYS.add(key)
    return launch()


def _accumulate_chunked_backward(ext, ctx, grad_output, x, weight, bias, needs, planes, *, split_depth=False):
    kd = int(weight.shape[2])
    depth_out = int(grad_output.shape[2])
    ph, pw = ctx.padding[1], ctx.padding[2]
    # Each dx plane needs all three neighbouring dy planes. Read a one-plane
    # halo and discard the extra dx values. The ACLNN op trims x and dz for
    # dW/db, so no output gradient participates twice in those reductions.
    # Window ACLNN halos accept N=1 only. A3 reaches N=2 by splitting samples.
    # A2 does the same sample split for (2,32,160,160,160): train was faster
    # and the backward peak dropped. A2 112x160 N=2 stayed slower in that split.
    a2_n2_160 = (
        _is_a2(x.device)
        and tuple(x.shape) == (2, 32, 160, 160, 160)
        and tuple(weight.shape) == (32, 32, 3, 3, 3)
        and ctx.stride == ctx.padding == ctx.dilation == (1, 1, 1)
        and depth_out == x.size(2)
        and "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" not in os.environ
        and not os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB")
    )
    halo = (needs[0] and kd == 3 and ctx.stride[0] == ctx.dilation[0] == ctx.padding[0] == 1
            and depth_out == x.size(2) and _use_fast_schedule(x.device)
            and (x.size(0) == 1 or (x.size(0) == 2 and (_is_a3(x.device) or a2_n2_160))))
    # Run the short boundary window first on the main stream. This keeps
    # the worker busy with full windows while the first padding copy runs.
    short_first = (halo and planes == 10 and tuple(x.shape) == (1, 16, 64, 256, 256)
                   and tuple(weight.shape) == (32, 16, 3, 3, 3)
                   and ctx.stride == ctx.padding == ctx.dilation == (1, 1, 1)
                   and "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" not in os.environ
                   and not os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB"))
    grad_x = None
    if needs[0]:
        grad_x = torch.empty_like(x) if halo else torch.zeros_like(x)

    dx_store = None
    if halo and _is_a3(x.device) and (x.size(0) == 1 or split_depth) and grad_x.is_contiguous():
        module = _window_store(x, weight, ctx.stride, ctx.padding, ctx.dilation, ctx.enable_hf32)
        if module is not None and module.plain_storage(grad_x):
            dx_store = module

    # Old bindings and OPP libraries return the complete padded gradient.
    trim_dx = dx_store is not None and getattr(ext, "supports_interior_dx", False)
    extra = (True,) if trim_dx else ()
    balance_64 = trim_dx and short_first
    reuse = balance_64 and getattr(ext, "supports_dz_reuse", False)
    direct = (reuse and getattr(ext, "supports_window_destination", False)
              and grad_output.is_contiguous() and dx_store.plain_storage(grad_output))
    pack_edge = dx_store.pack_backward_edge if direct and x.is_contiguous() else None
    # Both streams move from higher to lower depth. The worker produces
    # planes 30:32 in its first window, the main stream needs them last.
    bridge = x.new_empty((2, 32, 256, 256)) if reuse else None
    ready = torch.npu.Event() if reuse else None

    def compute(batch, start, stop):
        nonlocal bridge
        grad_w = grad_b = None
        # Physical FP32 NDC1HWC0 planes. Only copy entire planes in Python.
        cache = x.new_empty((14 if start == 0 else 16, 32, 256, 256)) if reuse else None
        # 45 + 22 + 45 valid planes give 46, 24 and 46 recomputed
        # planes. Both streams cover a full sample with two boundaries.
        if split_depth:
            cuts = (0, 45, 67, 112)
        elif reuse:
            cuts = (0, 9, 21, 31) if start == 0 else (31, 45, 57, 64)
        elif balance_64:
            # Queue three equal recomputations on the worker first. Walk
            # backwards so its padded window runs last, while the main
            # stream starts with its own padded window (8+12+12+8).
            cuts = (0, 11, 21, 31) if start == 0 else (31, 37, 47, 57, 64)
        else:
            cuts = (start, stop)
        intervals = zip(cuts, cuts[1:])
        if balance_64:
            intervals = reversed(tuple(intervals))
        windows = (
            window for lo, hi in intervals
            for window in _iter_depth_windows(
                x[batch], depth_out, kd, ctx.stride, ctx.padding, ctx.dilation, hi - lo if balance_64 else planes, lo, hi,
                halo=halo, short_first=short_first, pack_edge=pack_edge
            )
        )
        for do0, do1, chunk, pad_before, src0, src1 in windows:
            if halo:
                left = int(do0 > 0)
                right = int(do1 < depth_out)
                lo, hi = do0 - left, do1 + right
                dest = grad_x[batch, :, do0:do1]
                # The padded edges produce only 7 or 9 dX planes. Keep
                # their compact writeback; large windows need direct output
                # to avoid raising the peak allocation.
                write_direct = direct and left and right
                opts = extra
                if reuse:
                    # The right overlap is the preceding window's first
                    # two planes. Preserve it before writing the new dZ.
                    depth = hi - lo
                    skip_right = 2 if do1 != stop else 0
                    skip_left = 2 if do0 == 31 else 0
                    if skip_right:
                        cache[depth - 2:depth].copy_(cache[:2])
                        hi -= 2
                    if skip_left:
                        torch.npu.current_stream(x.device).wait_event(ready)
                        cache[:2].copy_(bridge)
                        # Last use is on the allocating stream after the
                        # worker event. Recycle the buffer before ACLNN.
                        bridge = None
                        lo += 2
                    opts = (True, cache[:depth], skip_left, skip_right)
                    if write_direct:
                        opts += (dest,)
                gx, gw, gb = ext.conv3d_gelu_backward(
                    grad_output[batch, :, lo:hi], chunk, weight, bias, ctx.stride, (0, ph, pw),
                    ctx.dilation, ctx.groups, True, bool(needs[1]), bool(needs[2]) and bias is not None,
                    ctx.enable_hf32, False, left, right, *opts,
                )
                if reuse and do1 == 31:
                    bridge.copy_(cache[depth - 2:depth])
                    ready.record(torch.npu.current_stream(x.device))
                if not write_direct and dx_store is not None:
                    dx_store.store_dx_window(gx, dest, 0 if trim_dx else 1 + left)
                elif not write_direct:
                    dest.copy_(gx[:, :, 1 + left:1 + left + (do1 - do0)])
            else:
                gx, gw, gb = _call_backward(
                    ext, ctx, grad_output[batch, :, do0:do1], chunk, weight, bias, needs, (0, ph, pw)
                )
                if grad_x is not None:
                    grad_x[batch, :, src0:src1].add_(gx[:, :, pad_before:pad_before + (src1 - src0)])
            if gw is not None:
                grad_w = gw if grad_w is None else grad_w.add_(gw)
            if gb is not None:
                grad_b = gb if grad_b is None else grad_b.add_(gb)
            del gx, gw, gb, chunk
        return grad_w, grad_b

    first, second = _window_ranges(x, depth_out, kd, ctx.stride, ctx.padding, ctx.dilation, planes)
    # Dual-stream dx writes need halo ownership. Without it, keep the serial accumulate.
    if not halo and needs[0]:
        first, second = (slice(None), 0, depth_out), None
    if short_first and second is not None:
        split = 31 if balance_64 else depth_out - first[2]
        first, second = (first[0], 0, split), (second[0], split, depth_out)
    if balance_64:
        first, second = second, first
    if halo and x.size(0) == 2 and (_is_a3(x.device) or a2_n2_160):
        first = (slice(0, 1), 0, depth_out)
        second = (slice(1, 2), 0, depth_out)
    if halo and x.size(0) == 2 and os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB"):
        # Honor explicit budgets by processing the samples serially.
        grad_w, grad_b = compute(*first)
        other = compute(*second)
    else:
        (grad_w, grad_b), other = _run_ranges(x.device, compute, first, second)
    if other is not None:
        for total, part in zip((grad_w, grad_b), other):
            if part is not None:
                part.record_stream(torch.npu.current_stream(x.device))
                total.add_(part)
    return grad_x, grad_w, grad_b


def _backward_fused(ctx, grad_output, x, weight, bias, needs):
    """NPU 反向。小体积一次算完，大体积按反向窗口或样本分别处理。"""
    ext = _load_extension()
    if _split_batch(x, weight, ctx.stride, ctx.padding, ctx.dilation, backward=True):
        if (tuple(x.shape) == (2, 16, 112, 160, 160) and needs[0] and x.is_contiguous()
                and _window_store(x, weight, ctx.stride, ctx.padding, ctx.dilation, ctx.enable_hf32) is not None):
            return _accumulate_chunked_backward(
                ext, ctx, grad_output, x, weight, bias, needs, 45, split_depth=True
            )
        return ext.conv3d_gelu_backward(
            grad_output, x, weight, bias, ctx.stride, ctx.padding, ctx.dilation, int(ctx.groups),
            bool(needs[0]), bool(needs[1]), bool(needs[2]) and bias is not None, bool(ctx.enable_hf32), True,
        )
    depth_out = int(grad_output.shape[2])
    ho, wo = int(grad_output.shape[3]), int(grad_output.shape[4])
    planes = _npu_depth_planes(x, weight, depth_out, ho, wo)
    if (needs[0] and tuple(weight.shape[2:]) == (3, 3, 3)
            and ctx.stride == ctx.padding == ctx.dilation == (1, 1, 1)
            and "OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK" not in os.environ
            and not os.getenv("OIL_GAS_OPS_CONV3D_GELU_BWD_MB") and _use_fast_schedule(x.device)):
        # Account for the two extra input-gradient planes in each inner window.
        planes = {(1, 32, 96, 192, 192): 22, (1, 32, 128, 160, 160): 20,
                  (1, 32, 64, 256, 256): 10}.get(tuple(grad_output.shape), planes)
    if planes >= depth_out:
        return _call_backward(ext, ctx, grad_output, x, weight, bias, needs, ctx.padding)
    key = ("chunk_bwd", planes, tuple(needs)) + _launch_key(
        x, weight, ctx.stride, ctx.padding, ctx.dilation, ctx.groups, bias, ctx.enable_hf32
    )
    if _needs_priming(x.device) and key not in _PRIMED_CHUNKS:
        primed = _accumulate_chunked_backward(
            ext, ctx, grad_output, x, weight, bias, needs, planes
        )
        del primed
        torch.npu.synchronize(x.device)
        _PRIMED_CHUNKS.add(key)
    return _accumulate_chunked_backward(
        ext, ctx, grad_output, x, weight, bias, needs, planes
    )


def _backward_chunked(ctx, grad_output, x, weight, bias, needs):
    """按输出平面重算 conv+gelu。一块的预激活就是反向多出来的显存。"""
    stride = ctx.stride
    padding = ctx.padding
    dilation = ctx.dilation
    groups = ctx.groups
    ph, pw = padding[1], padding[2]
    kd = int(weight.shape[2])
    do = int(grad_output.shape[2])
    ho, wo = int(grad_output.shape[3]), int(grad_output.shape[4])
    plane_bytes = int(grad_output.shape[1]) * ho * wo * grad_output.element_size()
    planes = _depth_planes(do, plane_bytes)

    grad_x = torch.zeros_like(x) if needs[0] else None
    grad_w = torch.zeros_like(weight) if needs[1] else None
    grad_b = torch.zeros_like(bias) if (bias is not None and needs[2]) else None
    profile = os.environ.get("OIL_GAS_OPS_CONV3D_GELU_BWD_PROFILE", "0") == "1"
    if profile:
        import time as _time
        torch.npu.synchronize()
        _t0 = _time.perf_counter()

    for do0, do1, x_slice, pad_before, src0, src1 in _iter_depth_windows(
        x, do, kd, stride, padding, dilation, planes
    ):
        x_req = x_slice.detach().requires_grad_(bool(needs[0]))
        w_req = weight.detach().requires_grad_(bool(needs[1]))
        b_req = None if bias is None else bias.detach().requires_grad_(bool(needs[2]))
        with torch.enable_grad():
            y = torch_conv3d_gelu(
                x_req, w_req, b_req, stride, (0, ph, pw), dilation, groups,
            )
        go = grad_output[:, :, do0:do1]
        targets = []
        slots = []
        if needs[0]:
            targets.append(x_req)
            slots.append("x")
        if needs[1]:
            targets.append(w_req)
            slots.append("w")
        if b_req is not None and needs[2]:
            targets.append(b_req)
            slots.append("b")
        grads = torch.autograd.grad(y, targets, go, allow_unused=True)
        found = dict(zip(slots, grads))
        if grad_x is not None and found.get("x") is not None:
            gx = found["x"]
            valid = gx[:, :, pad_before:pad_before + (src1 - src0)]
            grad_x[:, :, src0:src1] += valid
        if grad_w is not None and found.get("w") is not None:
            grad_w += found["w"]
        if grad_b is not None and found.get("b") is not None:
            grad_b += found["b"]
        del y, x_slice, x_req, w_req, b_req, go, grads
    if profile:
        torch.npu.synchronize()
        nchunk = (do + planes - 1) // planes
        print(
            f"[bwd] x={tuple(x.shape)} w={tuple(weight.shape)} k={kd} "
            f"planes={planes} nchunk={nchunk} sec={_time.perf_counter()-_t0:.3f}",
            flush=True,
        )
    return grad_x, grad_w, grad_b


def torch_conv3d_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dilation: tuple[int, int, int],
    groups: int,
) -> torch.Tensor:
    return F.gelu(
        F.conv3d(x, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups),
        approximate="tanh",
    )


class _Conv3dGeluFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        stride: tuple[int, int, int],
        padding: tuple[int, int, int],
        dilation: tuple[int, int, int],
        groups: int,
        enable_hf32: bool,
    ) -> torch.Tensor:
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation
        ctx.groups = groups
        ctx.has_bias = bias is not None
        ctx.enable_hf32 = bool(enable_hf32)
        # 只保存卷积输入和参数。GELU 的预激活在反向重算，不占用二者之间的激活显存。
        ctx.save_for_backward(x, weight, *(tuple() if bias is None else (bias,)))

        ext = _load_extension()
        return _forward_memory_bound(
            ext, x, weight, bias, stride, padding, dilation, groups, enable_hf32
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        x = saved[0]
        weight = saved[1]
        bias = saved[2] if ctx.has_bias else None

        needs = ctx.needs_input_grad
        if _is_npu_tensor(x):
            grad_x, grad_w, grad_b = _backward_fused(ctx, grad_output, x, weight, bias, needs)
        else:
            grad_x, grad_w, grad_b = _backward_chunked(ctx, grad_output, x, weight, bias, needs)
        return grad_x, grad_w, grad_b, None, None, None, None, None


def _speed_forward(x, weight, bias, stride, padding, dilation):
    # Keep the convolution as a separate autograd node. Its backward only
    # runs after the activation node has released the saved FP32 tensor.
    z = F.conv3d(x, weight, None if bias is None else bias.detach(), stride, padding, dilation)
    if bias is None or not bias.requires_grad:
        return F.gelu(z, approximate="tanh")
    module = f"{__package__}._conv3d_gelu_speed" if __package__ else "_conv3d_gelu_speed"
    return importlib.import_module(module).GeluWithBiasGrad.apply(z, bias)


def conv3d_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride=1,
    padding=0,
    dilation=1,
    groups: int = 1,
    *,
    padding_mode: str = "zeros",
    enable_hf32: bool = False,
    policy: str = "memory",
) -> torch.Tensor:
    """FP32 Conv3d + tanh GELU.

    memory uses AscendC recomputation. speed keeps the preactivation for
    first-order training and fuses bias reduction into the Triton gradient.
    """
    if policy not in ("memory", "speed"):
        raise ValueError("policy must be memory or speed")
    if int(groups) != 1:
        raise ValueError(f"conv3d_gelu only supports groups=1, got {groups}")
    stride3 = _triple(stride, "stride")
    padding3 = _triple(padding, "padding")
    dilation3 = _triple(dilation, "dilation")
    _require_positive3(stride3, "stride")
    _require_positive3(dilation3, "dilation")

    if padding_mode != "zeros":
        x = F.pad(x, _pad6_from_conv3d(padding3), mode=padding_mode)
        padding3 = (0, 0, 0)

    if x.ndim == 5 and weight.ndim == 5:
        for size, pad, kernel, dil in zip(x.shape[2:], padding3, weight.shape[2:], dilation3):
            if size + 2 * pad < dil * (kernel - 1) + 1:
                raise ValueError("effective kernel exceeds padded input")
    impl = _impl()
    use_ascendc = impl in ("ascendc", "auto") and _is_npu_tensor(x)
    if impl == "ascendc" and not _is_npu_tensor(x) and _require_custom():
        raise RuntimeError("OIL_GAS_OPS_CONV3D_GELU_IMPL=ascendc requires an NPU tensor.")
    if not use_ascendc:
        return torch_conv3d_gelu(x, weight, bias, stride3, padding3, dilation3, groups)

    if policy == "speed":
        if enable_hf32 or torch.npu.conv.allow_hf32:
            raise ValueError("speed policy requires torch.npu.conv.allow_hf32=False and enable_hf32=False")
        if x.dtype != torch.float32 or weight.dtype != torch.float32 or (bias is not None and bias.dtype != torch.float32):
            raise ValueError("speed policy requires FP32 inputs")
        return _speed_forward(x, weight, bias, stride3, padding3, dilation3)

    try:
        _load_extension()
    except ImportError as exc:
        if _require_custom() or impl == "ascendc":
            raise RuntimeError("conv3d_gelu_npu extension is required but could not be imported.") from exc
        return torch_conv3d_gelu(x, weight, bias, stride3, padding3, dilation3, groups)

    return _Conv3dGeluFunction.apply(
        x, weight, bias, stride3, padding3, dilation3, int(groups), bool(enable_hf32)
    )
