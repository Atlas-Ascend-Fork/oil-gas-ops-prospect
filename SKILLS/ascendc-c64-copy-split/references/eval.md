# 评测

精度对 CPU。性能和显存对同一张卡上的 PyTorch。报告模板见 `docs/zh/develop/precision_acceptance_template.md`。实测记在 `tests/reports/complex64_mul_precision_perf.md`。

910B 上不要 `torch.randn(..., dtype=complex64)`。用两路 float 再 `torch.complex`。比对前先 `.detach().cpu()`，再 `view_as_real`。

## 无卡

```bash
bash build.sh -u --ophost --gtest_filter="Complex64Mul*:ComplexMul*"
```

`Complex64Mul*` 覆盖本算子切分。`ComplexMul*` 确认四路 float 没被带偏。改 `kMinComplexPerCore`、因子或 tile 上限时，先改 `tests/ut/op_host/complex64_mul/` 里的手算期望。前向因子必须小于反向因子，前向 tile 上限必须大于反向。

## 设备

OPP 用 `--soc=Ascend910B1`。`--v` 不是合法参数。两个算子一起打包，只装前向会让反向符号从 `libcust_opapi` 里消失。

```bash
bash build.sh --pkg --soc=Ascend910B1 --ops=complex64_mul,complex64_mul_grad -j 16
```

安装到单独的 `--install-path`，不要覆盖系统里其他算子的 customize。运行前设置 `ASCEND_CUSTOM_OPP_PATH`，并把该路径下的 `op_api/lib` 加到 `LD_LIBRARY_PATH` 前面。不要在 `set -u` 之后直接 `source set_env.bash`。

```bash
python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --build-ext --mode precision
python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode perf
```

精度 shape：空、`(1,)`、`(7,)`、`(8,)`、`(63,)`、`(64,)`、`(65,)`、`(4,1024)`、`32³`、`96×160×160`、`192×320×320`，外加 `(65,)` / `(4,1024)` 的 autograd、非连续视图、同一进程交替 `(1,)` 与 `(7,)`、shape 不一致和 float32 拒绝。精度会设 `OIL_GAS_OPS_COMPLEX64_MUL_GUARD=1`。

性能 shape：`(4,1024)`、`32³`、`96×160×160`、`192×320×320`。预热 5 次，计时 20 次，循环外 `torch.npu.synchronize()`。加速比 = 标杆 / 本算子。不要设 `ACLNN_CACHE_LIMIT=0`，否则小 shape 的倍数不是默认进程里的结果。

## 2026-12-11 910B2 结果

CANN 9.0.0，torch 2.7.1+cpu，torch_npu 2.7.1.post4。默认 aclnn 缓存。精度全部 `< 1e-5`，最大绝对误差不超过 `2e-6`。

| shape | 前向 | 反向 |
|---|---|---|
| `(4,1024)` | 0.024 / 0.026 ms，0.93x | 0.227 / 0.051 ms，4.47x |
| `32³` | 0.024 / 0.026 ms，0.92x | 0.244 / 0.049 ms，5.02x |
| `96×160×160` | 0.030 / 0.026 ms，1.16x | 14.410 / 0.052 ms，277x |
| `192×320×320` | 0.440 / 0.393 ms，1.12x | 85.217 / 0.651 ms，131x |

`192×320×320` 反向峰值显存 934 MB → 782 MB。前向峰值与标杆相同。大 shape 前向两边都在搬 u、v、w 各一遍，1.12x 是带宽上限附近。2026-11-24 那张约 2 倍的小 shape 表是在 `ACLNN_CACHE_LIMIT=0` 下量的，不要再当成默认结果。
