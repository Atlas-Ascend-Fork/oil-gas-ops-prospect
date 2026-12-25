# Triton-Ascend 实数快速傅里叶变换

简体中文 | [English](README_en.md)

本目录为地震成像和反演中的频域算子提供实数 FFT。内核将离散傅里叶变换的基矩阵乘法映射到 `tl.dot`，在 Cube 单元上执行。

## Python 接口

公开接口包括 `oil_gas_ops_prospect.real_fft` 下的 `real_rfft`、`real_irfft`、`real_rfft2` 和 `real_irfft2`。`make_basis` 为内部辅助函数。

| 算子 | 数学定义（`norm="ortho"`） | 输入 → 输出 | 关键约束 |
|------|---------------------------|-------------|----------|
| `real_rfft` | \(X[k]=n^{-1/2}\sum_t x[t]e^{-2\pi i k t/n}\)，\(k=0,\ldots,n//2\) | `x` → `(xr, xi)`，`dim` 维变为 `n//2+1` | 只支持 `ortho`；NPU kernel 为 `float32`；非 NPU 回退 `torch.fft` |
| `real_irfft` | 与 `torch.fft.irfft(..., norm="ortho")` 等价，负频按共轭补全 | `(xr, xi), n` → `y` | `xr.shape == xi.shape`；`xr.shape[dim] == n//2+1` |
| `real_rfft2` | 与 `torch.fft.rfft2` 等价；由两个恒等式在一维 `real_rfft` 上组合 | `x` → `(xr, xi)`，`dim[1]` 变为 `w//2+1` | `norm` 支持 `backward`（默认）/ `ortho`；组合接口，无新 kernel |
| `real_irfft2` | 与 `torch.fft.irfft2` 等价，是 `real_rfft2` 的逆 | `(xr, xi), s` → `y` | `xr.shape == xi.shape`；`dim[1]` 为半谱轴 |

`real_rfft2` / `real_irfft2` 是**组合接口**（`triton_fft_real.py` 之外的新文件 `fft2d.py`），
不引入新的 Triton kernel：

- 正向先在 `dim[1]` 做一维 `real_rfft`（实输入），再在 `dim[0]` 用
  `FFT(a+ib)=FFT(a)+i·FFT(b)` 拆两次实数 FFT 得到全谱；
- 反向用 `IFFT(z)=conj(FFT(conj(z)))` 做完整复数逆，再沿 `dim[1]` 做一维 `real_irfft`；
- 一维算子只给半谱，进恒等式前按 `X[n-k]=conj(X[k])` 补全，补全长度为 `n-(n//2+1)`；
  沿末轴补全时先将该轴移到第 0 维再做镜像。910B 上这一步的耗时从 11.1 ms 降到 0.54 ms。
- 内部按 `ortho` 计算，`norm="backward"` 通过整体乘/除 `sqrt(h*w)` 换算；
- 非末轴且长度超过内部阈值（320）时先把轴搬到末轴，避免 strided kernel 编译失败；
  这层兜底对正向、反向都内置；
- 非 NPU / Triton 不可用 / 非 `float32` 回退 `torch.fft.rfft2` / `irfft2`。

### 适用场景（910B2 实测）

判据是**行数** `rows = numel / (h*w)`，即两个变换轴之前的全部维度展平后的行数；
张量的维数本身不决定收益。`dim=(-2,-1)`、`s=(N,N)`、交替多轮取中位数：

| N \ rows | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 144 | 0.28× | 0.26× | 0.25× | 0.26× | 0.26× | **1.04×** |
| 288 | 0.30× | 0.25× | 0.26× | 0.25× | **1.30×** | **1.94×** |
| 576 | 0.20× | 0.22× | 0.22× | 0.59× | **1.17×** | **1.16×** |

行数较少时，16 行及以内的加速比为 0.20～0.30 倍，64 行时为 0.25～0.59 倍。N 为 288 和 576 时，从 256 行开始超过原生实现。N 为 144 时，表中只有 1024 行的测试超过原生实现。

行数不超过 16 时，原生 `torch.fft.rfft2` 快约 3～5 倍。随着行数增加，输出布局对后续逐元素运算的耗时影响更大。

| 项 | 原生 | 本接口 |
|---|---|---|
| 返回类型 | 一个 `complex64` 张量 | 两个 `float32` 实数张量 |
| 布局（910B 实测） | **非连续**，`stride=(…, 1, N)` | 连续，`stride=(…, w//2+1, 1)` |

910B 上「`complex64` × 非连续布局」的逐元素算子会退化，同 shape 下：

| 操作 | 耗时 |
|---|---|
| `complex64` 连续 × 连续 | 0.06 ms |
| `float32` 非连续 × 非连续 | 0.27 ms |
| **`complex64` 非连续 × 非连续** | **57.2 ms** |

原生 `rfft2` 返回非连续的复数张量，后续逐点乘加的耗时可能超过 FFT 本身。需要在频域做乘加时，也可保留原生 FFT，将复数乘法拆成实部和虚部的实数运算。本接口将实数表示、二维变换和非末轴处理整合到一次调用中。

行数落在收益区、且每步有多次二维变换时，相对仅用一维入口还有 1.6~1.8× 的额外收益
（二维入口一次调用取代正反向各两次一维调用，并省掉重复的搬轴）。

完整数学定义、输入输出与约束见 [`docs/zh/op_list.md`](../../docs/zh/op_list.md)；签名与环境变量见 [`docs/zh/api_list.md`](../../docs/zh/api_list.md)。

## 实现与测试

本目录存放实现，测试统一放在仓库根目录的 `tests/` 下。

- `triton_fft_real.py`：一维实数正变换和逆变换，包含 CPU 参考实现和 NPU Triton 内核。
- [`tests/triton/real_fft/verify_triton_fft_real_128_3d.py`](../../tests/triton/real_fft/verify_triton_fft_real_128_3d.py)：对比 CPU 上的 `torch.fft`、原生 `torch-npu` 和融合 Triton 内核的精度及性能。
- [`tests/triton/real_fft/test_triton_fft_real.py`](../../tests/triton/real_fft/test_triton_fft_real.py)：验证 CPU 回退、傅里叶基矩阵和按需启用的 NPU 用例。
- [`tests/triton/real_fft/test_triton_fft2d.py`](../../tests/triton/real_fft/test_triton_fft2d.py): 二维组合接口的代数正确性（可替换一维原语，因此无需 NPU）、`s` 语义、autograd 与搬轴兜底。
- [`tests/triton/real_fft/verify_real_fft2.py`](../../tests/triton/real_fft/verify_real_fft2.py): 真机精度（对拍 float64 CPU）与性能（对拍 `torch.fft.rfft2` / `irfft2`）。

## 测试命令

在仓库根目录运行以下命令，检查 CPU 回退和傅里叶基矩阵。没有 NPU 时自动跳过依赖真机的用例。

```bash
python3 -m pytest tests/triton/real_fft/test_triton_fft_real.py -q
python3 -m pytest tests/triton/real_fft/test_triton_fft2d.py -q     # 二维组合接口（CPU 可跑）
```

真机上验证二维接口：

```bash
python3 tests/triton/real_fft/verify_real_fft2.py --mode precision
python3 tests/triton/real_fft/verify_real_fft2.py --mode perf
```

另有两个用例与下游模型中被替换的实现交叉验证。仓库不包含模型代码，默认跳过这两个用例。如需启用，请配置下游项目路径。

```bash
export OIL_GAS_OPS_MODEL_REPO=/path/to/model-repo      # 启用交叉验证
export OIL_GAS_OPS_MODEL_CONFIG=/abs/path/config.yaml  # 用于推导输入形状
export OIL_GAS_OPS_FFT_BACKBONE=my_pkg.backbone:MyNet  # 可选，覆盖默认模型入口
```

启用 128³ 输入的 NPU 反向和显存测试。

```bash
OIL_GAS_OPS_RUN_128_FFT_TEST=1 \
python3 -m pytest tests/triton/real_fft/test_triton_fft_real.py -s -q
```

加上 `-s` 可实时查看精度、显存和时延。省略时 pytest 可能只显示最终结果。

用 `--shape` 和 `--axes` 指定并打印实际测试形状，无需模型配置。

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --shape 1 41 41 41 2048 --axes 1 \
  --print-shape-only
```

也可以使用以下两种预设形状。

```bash
# 三维频域隐张量 (2, 41, 41, 41, 2048)，沿轴 1 变换
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --run-latent-3d-profiled --print-shape-only

# 通道在前的 128³ 频域卷积冒烟测试 (1, 35, 128, 128, 128)，沿轴 4、3、2 变换
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --run-spectral-3d-smoke --print-shape-only
```

用预设形状对比 `torch_cpu`、`torch_npu` 和 `fused_npu` 上 `rfft` 与 `irfft` 的前向和反向精度、时延及峰值显存。

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --run-latent-3d-profiled \
  --device-id 0 \
  --rounds 3 \
  --output tmp/fft_latent_3d_profiled.json
```

每轮都会打印对比结果。

```text
axis=1 round=0
  torch_cpu: elapsed_ms=...
  torch_npu vs torch_cpu: rfft_fwd_max=(real,imag) rfft_bwd_max=... irfft_max=(fwd,bwd_real,bwd_imag) peak_mb=... elapsed_ms=...
  fused_npu vs torch_cpu: rfft_fwd_max=(real,imag) rfft_bwd_max=... irfft_max=(fwd,bwd_real,bwd_imag) peak_mb=... elapsed_ms=...
  fused_npu vs torch_npu: rfft_fwd_max=(real,imag) rfft_bwd_max=... irfft_max=(fwd,bwd_real,bwd_imag) speedup=...x memory_delta_mb=...
```

使用通道在后的 128³ 输入形状执行完整 NPU 验证。

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --shape 1 128 128 128 1 \
  --axes 1 2 3 \
  --device-id 0 \
  --rounds 3 \
  --output tmp/fft_128_3d.json
```

也可从下游模型的 YAML 配置推导输入形状。请使用绝对路径，或设置 `OIL_GAS_OPS_MODEL_REPO` 后传入相对该目录的路径。

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --from-model-config /abs/path/to/model-config.yaml \
  --device-id 0 \
  --rounds 3 \
  --output tmp/fft_from_model_config.json
```
