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

"""无 NPU 设备下对 Triton-Ascend 算子做 AOT 编译验证（IR 分支 + 二进制）。

用途
----
本仓库的开发/CI 环境通常没有 NPU 卡，`kernel[grid](...)` 无法执行，因此 Triton
算子的编译期回归（tl 语义错误、constexpr 分支写坏、tl.dot 形状不合法、UB/L0C
超限）没有门禁。本脚本把每个 kernel 的每个关注分支跑完整编译链路：

    TTIR  ->  Linalg(ttadapter)  ->  bishengir  ->  npubin (Ascend ELF)

编译成功即证明该分支能生成合法 kernel 二进制；失败即为编译期回归。

原理（三个关键点）
------------------
1. triton-ascend 后端的 target 可由 ``TRITON_ASCEND_ARCH`` 提供，不必查卡
   （见 ``triton/backends/ascend/utils.py: get_ascend_arch_from_env``）。
2. 但 bishengir 阶段 ``linalg_to_bin_enable_npu_compile_A2_A3`` 里硬编码调用
   ``NPUUtils().get_arch()`` -> ``rtGetSocVersion()``，无卡会失败并报
   ``rtGetSocVersion failed, 0x7bc80``。这里把它打桩为返回 env arch。
3. 走 ``triton.compile(ASTSource(...))`` 而不是 ``kernel[grid](...)``，绕开
   driver 的 device / stream 查询。

用法
----
    # 容器内，仓库根目录
    python3 triton-ascend/tools/aot_compile_check.py
    python3 triton-ascend/tools/aot_compile_check.py --filter irfft
    python3 triton-ascend/tools/aot_compile_check.py --dump-dir /tmp/ir

退出码 0 表示全部分支编译通过；triton-ascend 后端缺失时先打印
``[FAIL]`` 定位与安装说明，再原样抛出（退出码非 0，安装方式见
``docs/zh/context/quick_install.md``）。
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRITON_ROOT = REPO_ROOT / "triton-ascend"
for _p in (
    TRITON_ROOT / "real_fft",
    TRITON_ROOT / "complex_reciprocal",
    TRITON_ROOT / "complex_exp",
    TRITON_ROOT / "interpolate",
    TRITON_ROOT / "spectral_mlp",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_ARCH = "Ascend910B1"
os.environ.setdefault("TRITON_ASCEND_ARCH", DEFAULT_ARCH)
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache_aot")
# 无卡镜像可能装有 torch_npu 但缺 CANN 运行环境，torch 后端自动加载会抛错
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
ARCH = os.environ["TRITON_ASCEND_ARCH"]


def import_triton():
    """延迟导入 triton。

    必须在上面的 ``TRITON_ASCEND_ARCH`` / ``TRITON_CACHE_DIR`` 落定之后再导入
    （后端与缓存目录在导入期就会读环境变量），所以这些 import 不能提到模块顶部。
    返回 ``(triton, GPUTarget, ASTSource)``。
    """
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource

    return triton, GPUTarget, ASTSource


def kernel_of(module, name: str):
    """按名字取模块内的 ``@triton.jit`` kernel。

    kernel 是各算子模块的实现细节（下划线前缀），本工具是它们的编译期门禁，
    需要逐个 kernel 编译。用 ``getattr`` 按名取，避免在模块外直接书写受保护成员。
    """
    kernel = getattr(module, name, None)
    if kernel is None:
        raise AttributeError(f"{module.__name__} 没有 kernel {name}")
    return kernel


def stub_soc_runtime_queries() -> None:
    """把依赖 NPU runtime 的 arch / 核数查询打桩，使无卡环境可编译。"""
    from triton.backends.ascend import driver

    driver.NPUUtils.get_arch = lambda self: ARCH  # type: ignore[method-assign]
    driver.NPUUtils.get_aicore_num = lambda self: 20  # type: ignore[method-assign]
    driver.NPUUtils.get_aivector_core_num = lambda self: 40  # type: ignore[method-assign]


def ensure_triton_ascend_available() -> None:
    """triton / 昇腾后端可用性预检，缺失时打印易读说明后原样抛出。

    PyPI 社区版 triton 没有 ``triton.backends.ascend`` 后端，不能替代
    Triton-Ascend（见 docs/zh/context/quick_install.md）。此时本脚本无法
    执行编译链路；先打印定位与修复说明，再重新抛出原始异常，保持
    与直接崩溃一致的失败语义（退出码非 0）。
    """
    try:
        import triton  # noqa: F401
    except ModuleNotFoundError:
        print("[FAIL] AOT 编译检查无法执行：未安装 triton。")
        print("       Triton 算子的编译期回归需在装有 Triton-Ascend 的环境执行，")
        print("       安装方式见 docs/zh/context/quick_install.md。")
        raise
    try:
        import triton.backends.ascend  # noqa: F401
    except ModuleNotFoundError as exc:
        print(
            f"[FAIL] AOT 编译检查无法执行：当前 triton {getattr(triton, '__version__', '?')}"
            f" 无昇腾后端（缺失模块: {exc.name}）。"
        )
        print("       PyPI 社区版 triton 不能替代 Triton-Ascend。安装方式：")
        print("       pip uninstall -y triton triton-ascend && \\")
        print(
            "       pip install triton-ascend==3.2.1 "
            "--extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi"
        )
        raise


def build_src(ast_source_cls, kernel, ptr_types: list[str], meta: dict):
    """按 kernel.arg_names 顺序拼 signature；meta 里的名字视为 constexpr。"""
    signature: dict[str, str] = {}
    constants: dict[str, object] = {}
    ptr_iter = iter(ptr_types)
    for name in kernel.arg_names:
        if name in meta:
            signature[name] = "constexpr"
            constants[name] = meta[name]
        else:
            signature[name] = next(ptr_iter)
    leftover = list(ptr_iter)
    if leftover:
        raise ValueError(f"{kernel.__name__}: 多余的指针类型 {leftover}")
    # Triton 3.6 renamed the ASTSource keyword to constexprs.
    if "constexprs" in inspect.signature(ast_source_cls).parameters:
        return ast_source_cls(fn=kernel, signature=signature, constexprs=constants)
    return ast_source_cls(fn=kernel, signature=signature, constants=constants)


def p(n: int, dtype: str = "*fp32") -> list[str]:
    return [dtype] * n


def _real_fft_cases(fft) -> list[tuple[str, object, list[str], dict]]:
    """real_fft 的两条降级路径：摊平 2D GEMM 与沿轴 strided GEMM。"""
    out: list[tuple[str, object, list[str], dict]] = []

    # ---- real_fft: flatten 2D GEMM 分支（先摊平成 rows x n，再与傅里叶基做双 GEMM）----
    flat = dict(
        rows=16384,
        n=128,
        freq_len=65,
        num_blocks=128,
        tile_m=128,
        tile_n=128,
        tile_k=128,
    )
    out += [
        (
            "real_fft/rfft.fwd  [flatten 2D GEMM]",
            kernel_of(fft, "_rfft_matmul_kernel"),
            p(5),
            flat,
        ),
        (
            "real_fft/irfft.fwd [flatten 2D GEMM]",
            kernel_of(fft, "_irfft_matmul_kernel"),
            p(5),
            flat,
        ),
        (
            "real_fft/rfft.bwd  [flatten 2D GEMM]",
            kernel_of(fft, "_rfft_backward_matmul_kernel"),
            p(5),
            flat,
        ),
        (
            "real_fft/irfft.bwd [flatten 2D GEMM]",
            kernel_of(fft, "_irfft_backward_matmul_kernel"),
            p(5),
            flat,
        ),
    ]

    # ---- real_fft: axis strided GEMM 分支（沿任意轴直算，免 permute）----
    ax_k = dict(
        n_lead=128,
        n=128,
        freq_len=65,
        n_tail=128,
        num_blocks=128,
        tile_b=64,
        tile_f=64,
        tile_k=64,
    )
    ax_t = dict(
        n_lead=128,
        n=128,
        freq_len=65,
        n_tail=128,
        num_blocks=128,
        tile_b=64,
        tile_f=64,
        tile_t=64,
    )
    out += [
        (
            "real_fft/rfft.fwd  [axis strided GEMM]",
            kernel_of(fft, "_rfft_axis_matmul_kernel"),
            p(5),
            dict(ax_k, transposed=False),
        ),
        (
            "real_fft/rfft.bwd  [axis strided GEMM]",
            kernel_of(fft, "_rfft_axis_backward_kernel"),
            p(5),
            ax_k,
        ),
        (
            "real_fft/irfft.fwd [axis strided GEMM]",
            kernel_of(fft, "_irfft_axis_matmul_kernel"),
            p(5),
            dict(ax_t, signed=False),
        ),
        (
            "real_fft/irfft.bwd [axis strided GEMM]",
            kernel_of(fft, "_irfft_axis_backward_kernel"),
            p(5),
            ax_t,
        ),
    ]

    out.append((
        "real_fft/irfft.fwd [signed basis]",
        kernel_of(fft, "_irfft_axis_matmul_kernel"), p(5),
        dict(n_lead=4480, n=128, freq_len=65, n_tail=128, num_blocks=4480,
             tile_b=128, tile_t=128, tile_f=80, signed=True),
    ))
    out.append((
        "real_fft/irfft.fwd [wide signed basis]",
        kernel_of(fft, "_irfft_axis_matmul_kernel"), p(5),
        dict(n_lead=1, n=128, freq_len=65, n_tail=65536, num_blocks=256,
             tile_b=256, tile_t=128, tile_f=80, signed=True),
    ))
    out.append((
        "real_fft/rfft.fwd [wide transposed basis]",
        kernel_of(fft, "_rfft_axis_matmul_kernel"), p(5),
        dict(n_lead=1, n=128, freq_len=65, n_tail=65536, num_blocks=342,
             tile_b=192, tile_f=80, tile_k=128, transposed=True),
    ))
    out.append((
        "real_fft/rfft.fwd [packed endpoints]",
        kernel_of(fft, "_rfft_axis_matmul_kernel"), p(5),
        dict(n_lead=1, n=128, freq_len=65, n_tail=65536, num_blocks=256,
             tile_b=256, tile_f=64, tile_k=128, transposed=True),
    ))
    out.append((
        "real_fft/rfft.fwd [restore endpoints]",
        kernel_of(fft, "_unpack_endpoints_kernel"), p(2),
        dict(half=64, width=65536, tile=2048),
    ))
    if not fft._legacy_compiler():
        out.append((
            "real_fft/rfft.fwd [packed middle axis]",
            kernel_of(fft, "_rfft_axis_matmul_kernel"), p(5),
            dict(n_lead=128, n=256, freq_len=129, n_tail=256, num_blocks=256,
                 tile_b=128, tile_f=128, tile_k=256, transposed=True),
        ))
        out.append((
            "real_fft/fold_middle",
            kernel_of(fft, "_fold_real_kernel"), p(5),
            dict(lead=128, n=256, pitch=129, width=256, first=False),
        ))
        out.append((
            "real_fft/rfft.fwd [restore batched endpoints]",
            kernel_of(fft, "_unpack_endpoints_kernel"), p(2),
            dict(half=128, width=256, tile=256),
        ))
    out.append((
        "real_fft/complex_axis [256, padded inverse]",
        kernel_of(fft, "_complex_axis_kernel"), p(7),
        dict(n=256, width=129, out_width=144, last=False, blocks=768,
             bm=64, bf=128, bk=128, signed=True),
    ))
    for last, width, bm in [(False, 65, 80), (True, 16384, 128)]:
        out.append((
            f"real_fft/complex_axis [last={last}]",
            kernel_of(fft, "_complex_axis_kernel"),
            p(7),
            dict(n=128, width=width, out_width=width, last=last, blocks=256, bm=bm, bf=64, bk=128, signed=last),
        ))

    if fft._volume_compiler():
        for n in (256, 512):
            width = n * (n // 2 + 1)
            bm = 128 if n == 256 else 64
            for inverse in (False, True):
                out.append((f"real_fft/cube_complex [{n},inverse={inverse}]", kernel_of(fft, "_cube_complex_kernel"),
                            p(7), dict(n=n, width=width, blocks=width // bm * (n // 128), bm=bm,
                                       radix=n // 128, inverse=inverse, swap=True, panels=False, folded=False,
                                       from_planes=False, striped=False)))
            out.append((f"real_fft/exchange_planes [{n}]", kernel_of(fft, "_exchange_planes_kernel"),
                        p(2), dict(h=n, w=n // 2 + 1, n=n, tile=16, reverse=False)))
        out.extend([
            ("real_fft/two_cube_rows", kernel_of(fft, "_two_cube_rows_kernel"), p(12),
             dict(blocks=512 * 257 // 32, swap=False)),
            ("real_fft/two_cube_rows_swap", kernel_of(fft, "_two_cube_rows_kernel"), p(12),
             dict(blocks=512 * 257 // 32, swap=True)),
            ("real_fft/volume_real_inverse", kernel_of(fft, "_real_rows_kernel"), p(5),
             dict(rows=65536, n=256, h=129, blocks=512, bm=128, bf=144, inverse=True, reverse_dot=False)),
            ("real_fft/volume_middle", kernel_of(fft, "_complex_resident_kernel"), p(7),
             dict(n=256, width=129, out_width=129, last=False, blocks=1536, bm=64, bf=128,
                  inplace=False, reverse_dot=False)),
            ("real_fft/volume_last_inverse_swap", kernel_of(fft, "_complex_resident_kernel"), p(7),
             dict(n=256, width=65536, out_width=33024, last=True, blocks=1032, bm=64, bf=128,
                  inplace=False, reverse_dot=True)),
            ("real_fft/volume_last_swap", kernel_of(fft, "_complex_resident_kernel"), p(7),
             dict(n=256, width=33024, out_width=256, last=True, blocks=1032, bm=64, bf=128,
                  inplace=False, reverse_dot=True)),
            ("real_fft/volume_fold_striped", kernel_of(fft, "_volume_fold_kernel"), p(5),
             dict(lead_count=2048, n=512, half=256, width=128, blocks=4096, bm=128, swap=False, fold=False)),
            ("real_fft/volume_complex_striped", kernel_of(fft, "_cube_complex_kernel"), p(7),
             dict(n=512, width=512 * 257, blocks=257 * 32, bm=64, radix=4, inverse=False, swap=False,
                  panels=False, folded=False, from_planes=False, striped=True)),
            ("real_fft/volume_fold", kernel_of(fft, "_volume_fold_kernel"), p(5),
             dict(lead_count=512, n=512, half=256, width=512, blocks=4096, bm=128, swap=False, fold=False)),
            ("real_fft/cube_forward", kernel_of(fft, "_cube_forward_kernel"), p(5),
             dict(n=512, width=512 * 512, last=True, blocks=16384, bm=64)),
            ("real_fft/cube_inverse_middle_256", kernel_of(fft, "_cube_inverse_kernel"), p(5),
             dict(n=256, width=256, last=False, blocks=512, bm=128, bf=256, pitch=129, panels=False, swap=False)),
            ("real_fft/cube_inverse", kernel_of(fft, "_cube_inverse_kernel"), p(5),
             dict(n=512, width=512, last=False, blocks=16384, bm=64, bf=128, pitch=257, panels=False, swap=False)),
            ("real_fft/pad_spectrum", kernel_of(fft, "_pad_spectrum_kernel"), p(2), {}),
            ("real_fft/cube_middle_320", kernel_of(fft, "_cube_complex_kernel"), p(7),
             dict(n=512, width=320, blocks=10240, bm=64, radix=4, inverse=True, swap=False,
                  panels=False, folded=False, from_planes=False, striped=False)),
            ("real_fft/cube_inverse_320", kernel_of(fft, "_cube_inverse_kernel"), p(5),
             dict(n=512, width=512 * 512, last=True, blocks=16384, bm=64, bf=128, pitch=320, panels=False, swap=False)),
            ("real_fft/cube_inverse_compact", kernel_of(fft, "_cube_inverse_kernel"), p(5),
             dict(n=512, width=512 * 512, last=True, blocks=16384, bm=64, bf=128, pitch=257, panels=False, swap=False)),
            ("real_fft/cube_inverse_panels", kernel_of(fft, "_cube_inverse_kernel"), p(5),
             dict(n=512, width=512 * 512, last=True, blocks=16384, bm=64, bf=128, pitch=256, panels=True, swap=False)),
            ("real_fft/cube_inverse_packed_256", kernel_of(fft, "_cube_inverse_kernel"), p(5),
             dict(n=256, width=65536, last=True, blocks=512, bm=128, bf=256, pitch=128, panels=False, swap=False)),
            ("real_fft/cube_folded", kernel_of(fft, "_cube_complex_kernel"), p(7),
             dict(n=512, width=256, blocks=8192, bm=64, radix=4, inverse=False, swap=False,
                  panels=False, folded=False, from_planes=False, striped=False)),
        ])
        for volume in (False, True):
            out.extend([
                (f"real_fft/unfold_512_{volume}", kernel_of(fft, "_unfold_512_kernel"), p(4),
                 dict(volume=volume, cross=False)),
                (f"real_fft/pack_256_{volume}", kernel_of(fft, "_pack_256_kernel"), p(4), dict(volume=volume)),
            ])
        for cross in (False, True):
            out.extend([
                (f"real_fft/compact_{cross}", kernel_of(fft, "_compact_kernel"), p(2), dict(cross=cross)),
                (f"real_fft/pack_ends_{cross}", kernel_of(fft, "_pack_ends_kernel"), p(4), dict(cross=cross)),
                (f"real_fft/fold_volume_rows_{cross}", kernel_of(fft, "_fold_volume_rows_kernel"), p(5),
                 dict(bm=64, bf=128, cross=cross, volume=False)),
            ])
        if fft._insert_slice is not None:
            out.append(("real_fft/unfold_volume_512", kernel_of(fft, "_unfold_volume_512_kernel"), p(4), {}))
        out.append(("real_fft/unfold_512_cross", kernel_of(fft, "_unfold_512_kernel"), p(4),
                    dict(volume=False, cross=True)))
        out.append(("real_fft/inverse_swap_256", kernel_of(fft, "_cube_inverse_kernel"), p(5),
                    dict(n=256, width=256, last=False, blocks=512, bm=128, bf=256, pitch=129,
                         panels=False, swap=True)))
        out.append(("real_fft/volume_butterfly_rows", kernel_of(fft, "_volume_butterfly_rows_kernel"), p(5), {}))
        for swap, fold in ((False, True), (True, True), (True, False)):
            out.append((f"real_fft/plane_fold_256_{swap}_{fold}", kernel_of(fft, "_volume_fold_kernel"), p(5),
                        dict(lead_count=256, n=256, half=128, width=256, blocks=512, bm=128, swap=swap, fold=fold)))
        for swap in (False, True):
            out.append((f"real_fft/dual_fold_256_{swap}", kernel_of(fft, "_dual_fold_256_kernel"), p(5),
                        dict(lead=256, n=256, half=128, width=256, swap=swap)))
            for last in (False, True):
                out.append((f"real_fft/dual_complex_256_{last}_{swap}", kernel_of(fft, "_dual_complex_256_kernel"),
                            p(7), dict(last=last, swap=swap)))
            out.append((f"real_fft/folded_planes_256_{swap}", kernel_of(fft, "_cube_complex_kernel"), p(7),
                        dict(n=256, width=33024, blocks=516, bm=128, radix=2, inverse=False, swap=swap,
                             panels=False, folded=True, from_planes=False, striped=False)))
        out.extend([
            ("real_fft/fold_volume_rows_3d", kernel_of(fft, "_fold_volume_rows_kernel"), p(5),
             dict(bm=64, bf=128, cross=False, volume=True)),
            ("real_fft/folded_panels_3d", kernel_of(fft, "_cube_complex_kernel"), p(7),
             dict(n=512, width=256, blocks=8192, bm=64, radix=4, inverse=False, swap=False, panels=True, folded=True,
                  from_planes=False, striped=False)),
        ])
        for inverse in (False, True):
            out.append((f"real_fft/plane_input_512_{inverse}", kernel_of(fft, "_cube_complex_kernel"), p(7),
                        dict(n=512, width=512 * 257, blocks=257 * 32, bm=64, radix=4, inverse=inverse,
                             swap=False, panels=False, folded=False, from_planes=True, striped=False)))
        for width in (128, 256 * 128):
            out.append((f"real_fft/packed_256_{width}", kernel_of(fft, "_cube_complex_kernel"), p(7),
                        dict(n=256, width=width, blocks=512, bm=128, radix=2, inverse=True, swap=False,
                             panels=False, folded=False, from_planes=False, striped=False)))
        for inverse in (False, True):
            for width in (256, 512 * 256, 512 * 256 + 128):
                out.append((f"real_fft/cube_panels_{width}_{inverse}", kernel_of(fft, "_cube_complex_kernel"),
                              p(7), dict(n=512, width=width, blocks=8192, bm=64, radix=4,
                                         inverse=inverse, swap=False, panels=True, folded=False, from_planes=False, striped=False)))
    legacy = fft._legacy_compiler()
    if not legacy:
        for planes, h, w, strided in [
            (1, 128, 128, False), (32, 64, 96, False), (8, 144, 144, False), (128, 128, 128, False),
            (64, 32, 96, True), (256, 16, 256, True), (128, 128, 128, True),
        ]:
            for name in ("fused_plane", "inverse_plane"):
                if w == 256 and name == "fused_plane":
                    continue
                out.append((f"real_fft/{name} [{planes},{h},{w},strided={strided}]", kernel_of(fft, f"_{name}_kernel"),
                            p(8), dict(planes=planes, h=h, w=w, tile=fft._round_up(w // 2 + 1), strided=strided)))
        out.extend([
            ("real_fft/fold_first", kernel_of(fft, "_fold_real_kernel"), p(5),
             dict(lead=128, n=256, pitch=129, width=256, first=True)),
            ("real_fft/split_last", kernel_of(fft, "_split_last_kernel"), p(5), {}),
            ("real_fft/middle_to_first", kernel_of(fft, "_to_first_kernel"), p(8),
             dict(split_last=False, half_first=True)),
            ("real_fft/first_full", kernel_of(fft, "_to_first_kernel"), p(8),
             dict(split_last=False, half_first=False)),
            ("real_fft/last_to_first", kernel_of(fft, "_to_first_kernel"), p(8),
             dict(split_last=True, half_first=True)),
            *[(f"real_fft/{name}_{cross}", kernel_of(fft, "_" + name + "_kernel"), p(count),
               dict(lead=256 if cross else 128, cross=cross))
              for cross in (False, True)
              for name, count in (("butterfly_rows", 5), ("butterfly_complex", 7), ("complex_endpoints", 6))],
            ("real_fft/complex_resident [128 wide]", kernel_of(fft, "_complex_resident_kernel"), p(7),
             dict(n=128, width=33024, out_width=33024, last=False, blocks=258, bm=128, bf=128,
                  inplace=True, reverse_dot=False)),
        ])
    for n, width, out_width, last, bm, bf in (
        (128, 80, 65, False, 80, 128),
        (128, 65, 80, False, 80, 128),
        (128, 8320, 8320, True, 64, 128),
        (256, 144, 129, False, 32 if legacy else 48, 128),
        (256, 129, 144, False, 32 if legacy else 48, 128),
        (256, 256, 256, False, 32 if legacy else 64, 128),
        (256, 16640, 16640, True, 32 if legacy else 64, 128),
    ):
        out.append((
            f"real_fft/complex_resident [n={n}, width={width}, last={last}]",
            kernel_of(fft, "_complex_resident_kernel"), p(7),
            dict(n=n, width=width, out_width=out_width, last=last, blocks=256, bm=bm, bf=bf,
                 inplace=last and n == 128, reverse_dot=last or width == 65),
        ))
    for n, bm in ((128, 128), (256, 64)):
        for inverse in (False, True):
            for pitch in (1, 16):
                h = n // 2 + pitch
                rows = 32768 if n == 256 else 16384
                out.append((
                    f"real_fft/real_rows [n={n}, h={h}, inverse={inverse}]",
                    kernel_of(fft, "_real_rows_kernel"), p(5),
                    dict(rows=rows, n=n, h=h, blocks=rows // bm,
                         bm=bm, bf=n // 2 + 16, inverse=inverse,
                         reverse_dot=not inverse and n == 256 and pitch == 1),
                ))
    out.append((
        "real_fft/real_rows [large padded forward]",
        kernel_of(fft, "_real_rows_kernel"), p(5),
        dict(rows=573440, n=128, h=80, blocks=4480, bm=128, bf=80, inverse=False, reverse_dot=True),
    ))

    return out


def _complex_reciprocal_cases(cr) -> list[tuple[str, object, list[str], dict]]:
    """complex_reciprocal 的三条 kernel：交错前向、实虚分离前向、反向。"""
    out: list[tuple[str, object, list[str], dict]] = []

    fwd_ptrs = p(2) + ["i32"]
    out += [
        (
            "complex_reciprocal/recip.fwd [stable]",
            kernel_of(cr, "_complex_reciprocal_kernel"),
            fwd_ptrs,
            dict(block_size=2048, index64=False, stable=True),
        ),
        (
            "complex_reciprocal/recip.fwd [stable, index64]",
            kernel_of(cr, "_complex_reciprocal_kernel"),
            fwd_ptrs,
            dict(block_size=2048, index64=True, stable=True),
        ),
        (
            "complex_reciprocal/recip.fwd [naive]",
            kernel_of(cr, "_complex_reciprocal_kernel"),
            fwd_ptrs,
            dict(block_size=2048, index64=False, stable=False),
        ),
    ]

    of_ptrs = p(3) + ["i32", "fp32", "fp32"]
    for xr_t, xi_t in ((True, True), (True, False), (False, True)):
        tag = f"xr={'tensor' if xr_t else 'scalar'},xi={'tensor' if xi_t else 'scalar'}"
        out.append(
            (
                f"complex_reciprocal/of.fwd   [{tag}]",
                kernel_of(cr, "_complex_reciprocal_of_kernel"),
                of_ptrs,
                dict(
                    block_size=2048,
                    index64=False,
                    stable=True,
                    xr_is_tensor=xr_t,
                    xi_is_tensor=xi_t,
                ),
            )
        )
    out.append(
        (
            "complex_reciprocal/of.fwd   [tensor,tensor naive index64]",
            kernel_of(cr, "_complex_reciprocal_of_kernel"),
            of_ptrs,
            dict(
                block_size=2048,
                index64=True,
                stable=False,
                xr_is_tensor=True,
                xi_is_tensor=True,
            ),
        )
    )

    grad_ptrs = p(5) + ["i32"]
    out += [
        (
            "complex_reciprocal/grad    [interleaved]",
            kernel_of(cr, "_complex_reciprocal_grad_kernel"),
            grad_ptrs,
            dict(
                block_size=2048, index64=False, interleaved_output=True, write_gxi=False
            ),
        ),
        (
            "complex_reciprocal/grad    [planar gxr+gxi]",
            kernel_of(cr, "_complex_reciprocal_grad_kernel"),
            grad_ptrs,
            dict(
                block_size=2048, index64=False, interleaved_output=False, write_gxi=True
            ),
        ),
        (
            "complex_reciprocal/grad    [planar gxr, index64]",
            kernel_of(cr, "_complex_reciprocal_grad_kernel"),
            grad_ptrs,
            dict(
                block_size=2048, index64=True, interleaved_output=False, write_gxi=False
            ),
        ),
    ]

    return out


def _complex_exp_cases(ce) -> list[tuple[str, object, list[str], dict]]:
    """complex_exp 的两条 kernel：前向与反向（各含 int32 / int64 偏移分支）。"""
    fwd_ptrs = p(2) + ["i32"]
    bwd_ptrs = p(3) + ["i32"]
    return [
        (
            "complex_exp/exp.fwd  [index32]",
            kernel_of(ce, "_complex_exp_kernel"),
            fwd_ptrs,
            dict(block_size=2048, index64=False),
        ),
        (
            "complex_exp/exp.fwd  [index64]",
            kernel_of(ce, "_complex_exp_kernel"),
            fwd_ptrs,
            dict(block_size=2048, index64=True),
        ),
        (
            "complex_exp/exp.grad [index32]",
            kernel_of(ce, "_complex_exp_grad_kernel"),
            bwd_ptrs,
            dict(block_size=2048, index64=False),
        ),
        (
            "complex_exp/exp.grad [index64]",
            kernel_of(ce, "_complex_exp_grad_kernel"),
            bwd_ptrs,
            dict(block_size=2048, index64=True),
        ),
    ]


def _interpolate_cases(interp) -> list[tuple[str, object, list[str], dict]]:
    """interpolate 前向 W/H/D 与反向 W^T/H^T/D^T 的 index32 分支。"""
    # 3 data pointers + gsx/gsy/sm_in/kstride/msize/nin/nout/sm_out/sn_out.
    ptrs = p(3) + ["i32"] * 9
    out: list[tuple[str, object, list[str], dict]] = []
    for name, meta in (
        (
            "interpolate/fwd [last]",
            dict(NG=32, NM=16, NN=1, BLOCK_M=64, BLOCK_N=256, BLOCK_K=128),
        ),
        (
            "interpolate/fwd [mid]",
            dict(NG=64, NM=2, NN=2, BLOCK_M=256, BLOCK_N=128, BLOCK_K=64),
        ),
        (
            "interpolate/fwd [first]",
            dict(NG=32, NM=4, NN=1, BLOCK_M=256, BLOCK_N=128, BLOCK_K=64),
        ),
        (
            "interpolate/bwd [W^T]",
            dict(NG=64, NM=8, NN=1, BLOCK_M=512, BLOCK_N=64, BLOCK_K=64),
        ),
        (
            "interpolate/bwd [H^T]",
            dict(NG=64, NM=2, NN=2, BLOCK_M=64, BLOCK_N=64, BLOCK_K=256),
        ),
        (
            "interpolate/bwd [D^T]",
            dict(NG=64, NM=4, NN=1, BLOCK_M=512, BLOCK_N=64, BLOCK_K=64),
        ),
    ):
        out.append((name, kernel_of(interp, "_interp_axis_kernel"), ptrs, meta))
    return out



def _spectral_mlp_cases(sm) -> list[tuple[str, object, list[str], dict]]:
    """spectral_mlp 的前向（SAVE=0/1 两个分支）与反向 kernel。"""
    meta_common = dict(
        B=2, L=4, S=64, G=2, D=16, DM=16, R=8,
        D_PAD=16, DM_PAD=16, R_PAD=16, BLOCK_M=64,
    )
    # 16 个数据指针：xr/xi、两层的 (up, downᵀ, gate_r, gate_i, bias_r, bias_i)、
    # 输出 yr/yi。前向不保存中间量。
    fwd_ptrs = p(16)
    # 31 个数据指针：xr/xi、两层权重/门控/第 1 层偏置（含一份预转置副本）、
    # gyr/gyi、gxr/gxi、12 个参数梯度缓冲。
    bwd_ptrs = p(31)
    return [
        (
            "spectral_mlp/fwd",
            kernel_of(sm, "_spectral_mlp_fwd_kernel"),
            fwd_ptrs,
            meta_common,
        ),
        (
            "spectral_mlp/bwd",
            kernel_of(sm, "_spectral_mlp_bwd_kernel"),
            bwd_ptrs,
            {**meta_common, "NUM_SLOTS": 8},
        ),
    ]


def cases() -> list[tuple[str, object, list[str], dict]]:
    """(用例名, kernel, 指针类型列表, constexpr 字典)，覆盖各算子的主要 IR 分支。"""
    import triton_complex_exp as ce
    import triton_complex_reciprocal as cr
    import triton_fft_real as fft
    import triton_interpolate as interp
    import triton_spectral_mlp as sm

    return (
        _real_fft_cases(fft)
        + _complex_reciprocal_cases(cr)
        + _complex_exp_cases(ce)
        + _interpolate_cases(interp)
        + _spectral_mlp_cases(sm)
    )


def _slugify(name: str) -> str:
    return name.replace("/", ".").replace(" ", "").replace("[", "_").replace("]", "")


def _dump_stage(dump: Path | None, slug: str, stage: str, body) -> str | None:
    """记录一级 IR 的大小，并在需要时落盘。非 str/bytes 的产物跳过。"""
    if isinstance(body, str):
        if dump:
            (dump / f"{slug}.{stage}").write_text(body)
    elif isinstance(body, bytes):
        if dump:
            (dump / f"{slug}.{stage}").write_bytes(body)
    else:
        return None
    return f"{len(body)}B"


def _report_stages(compiled, name: str, dump: Path | None) -> None:
    slug = _slugify(name)
    stages = {}
    for stage, body in compiled.asm.items():
        size = _dump_stage(dump, slug, stage, body)
        if size is not None:
            stages[stage] = size
    meta = compiled.metadata
    info = " ".join(
        f"{k}={getattr(meta, k)}"
        for k in ("mix_mode", "parallel_mode")
        if hasattr(meta, k)
    )
    print(f"[ OK ] {name}")
    print(f"       {stages}  {info}")


def compile_cases(selected, dump: Path | None) -> list[str]:
    """逐个编译用例，返回失败用例名列表。"""
    triton_mod, gpu_target_cls, ast_source_cls = import_triton()
    target = gpu_target_cls("npu", ARCH, 0)
    stub_soc_runtime_queries()

    print(f"triton={triton_mod.__version__}  target={target}")
    if dump:
        print(f"IR dump -> {dump}")
    print()

    ok = 0
    failures: list[str] = []
    for name, kernel, ptrs, meta in selected:
        try:
            src = build_src(ast_source_cls, kernel, ptrs, meta)
            _report_stages(triton_mod.compile(src, target=target), name, dump)
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {name}: {type(exc).__name__}: {str(exc)[:400]}")
            traceback.print_exc(limit=2)
            failures.append(name)

    print(f"\n合计: OK={ok} FAIL={len(failures)}")
    for name in failures:
        print(f"  FAILED  {name}")
    return failures


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump-dir", default="", help="导出各级 IR 到该目录（默认不导出）")
    ap.add_argument("--filter", default="", help="只跑名字包含该子串的用例")
    ap.add_argument("--list", action="store_true", help="只列出用例，不编译")
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()

    ensure_triton_ascend_available()

    if args.filter.startswith("real_fft"):
        import triton_fft_real as fft
        available = _real_fft_cases(fft)
    else:
        available = cases()
    selected = [c for c in available if not args.filter or args.filter in c[0]]
    if args.list:
        for name, *_ in selected:
            print(name)
        return 0
    if not selected:
        print(f"没有用例匹配 --filter {args.filter!r}", file=sys.stderr)
        return 2

    dump = Path(args.dump_dir) if args.dump_dir else None
    if dump:
        dump.mkdir(parents=True, exist_ok=True)

    return 1 if compile_cases(selected, dump) else 0


if __name__ == "__main__":
    sys.exit(main())
