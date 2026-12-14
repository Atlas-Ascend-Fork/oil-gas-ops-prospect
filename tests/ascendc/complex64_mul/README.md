# complex64_mul / complex64_mul_grad NPU 对比测试

`Complex64Mul` 与 `Complex64MulGrad` 的精度与性能对比，基准为 `torch.complex64` 逐点乘 / `conj` 反向。

## 算子语义

前向：`w = u * v`（交错 `[r,i,r,i,...]`）。

反向：`gu = gw * conj(v)`，`gv = gw * conj(u)`。

全部输入/输出为 `complex64`、`ND`、同 shape。两个算子都是 **AIV-only**，按复数个数切核，对齐 64 个复数。

## 目录

```
tests/ascendc/complex64_mul/
├── test_complex64_mul_npu.py # 精度 / 性能 / autograd 封装对比
├── run_test.sh               # 安装 OPP 包 → 编译扩展 → 跑测试
└── README.md
```

被测的 pybind 封装见 [`ascendc/pybind/complex64_mul.py`](../../../ascendc/pybind/complex64_mul.py)。

## 前置条件

1. 已构建出 OPP 包：`bash build.sh --pkg`
2. **测试需在带 NPU 的机器上运行**，且环境内有 `torch` 与 `torch_npu`。

## 运行

```bash
cd tests/ascendc/complex64_mul
bash run_test.sh
bash run_test.sh --shape 1 1 96 160 160
bash run_test.sh --mode precision
bash run_test.sh --mode perf

# 或经统一入口
bash build.sh -u --precision --perf --ops=complex64_mul
```

`run_tests.py` 会传 `--mode precision|perf`。`--min-vs-mul` 仅在需要与四路 float `complex_mul` 比快时使用（隔离 vendor 需同时装 `complex_mul`）。

910B 上不要 `torch.randn(..., dtype=complex64)`，用两路 float 再 `torch.complex`。

退出码：`0` 精度达标；`1` 超阈值 / 无 NPU / 扩展缺失。
