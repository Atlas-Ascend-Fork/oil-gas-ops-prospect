# 接口列表

简体中文 | [English](../en/api_list.md)

对外接口统一由 Python 包 `oil_gas_ops_prospect` 暴露。源码树里没有这个目录：`setup.py` 在打包时把 `ascendc/pybind/`、`triton-ascend/real_fft/`、`triton-ascend/complex_reciprocal/`、`triton-ascend/complex_exp/`、`triton-ascend/interpolate/`、`triton-ascend/spectral_mlp/` 与 `composite-torch/conv3d_custom/`、`composite-torch/complex_addcmul/`、`composite-torch/complex_index_select/` 显式映射到同一包名下；直接用仓内源码跑、没装 whl 时，由 `scripts/local_pkg.py` 自动发现并提供同一导入路径。

```text
oil_gas_ops_prospect
├── full_weighting_restrict3d # full_weighting_restrict3d, torch_full_weighting_restrict3d
├── complex_mul           # complex_mul, torch_complex_mul, torch_complex_mul_grad
├── haar_dwt1d            # haar_dwt1d, torch_haar_dwt1d
├── complex64_mul         # complex64_mul, torch_complex64_mul, torch_complex64_mul_grad
├── local_peak_mask1d     # local_peak_mask1d, torch_local_peak_mask1d
├── fused_bias_softmax    # fused_bias_softmax, fused_softmax_grad, attention_core, torch_*
├── muscl_minmod_reconstruct # muscl_minmod_reconstruct, torch_muscl_minmod_reconstruct
├── conv3d_gelu           # conv3d_gelu
├── phase_unwrap_1d       # phase_unwrap_1d, torch_phase_unwrap_1d
├── custom_gru_v2         # custom_gru_v2, CustomGRU
├── ricker_wavelet        # ricker_wavelet, torch_ricker_wavelet
├── roi_align_rotated     # roi_align_rotated, ROIAlignRotated, torch_roi_align_rotated
├── seismic_time_power_gain # seismic_time_power_gain, torch_seismic_time_power_gain
├── swap_align2nat        # swap_align2nat, SwapAlign2Nat, torch_swap_align2nat
├── spectral_whitening_smooth # spectral_whitening_smooth, torch_spectral_whitening_smooth
├── real_fft              # real_rfft, real_irfft, real_rfft2, real_irfft2, real_rfft3, real_irfft3, make_basis
├── trace_agc_rms         # trace_agc_rms, torch_trace_agc_rms
├── complex_reciprocal   # complex_reciprocal（z 或 xr, xi 两种形式）
├── trace_linear_detrend  # trace_linear_detrend, torch_trace_linear_detrend
├── complex_exp          # complex_exp
├── trace_zero_crossing_rate # trace_zero_crossing_rate, torch_trace_zero_crossing_rate
├── interpolate           # interpolate, bilinear, trilinear
├── spectral_mlp          # spectral_mlp
├── conv3d_custom         # Conv3d；functional 子模块： conv3d
├── complex_addcmul       # complex_addcmul
└── complex_index_select  # complex_index_select
```

数学定义、shape / dtype 约束与精度阈值见[算子列表](op_list.md)。

---

## `oil_gas_ops_prospect.full_weighting_restrict3d`

### `full_weighting_restrict3d`

`full_weighting_restrict3d(fine: torch.Tensor) -> torch.Tensor`

`fine` (`float32 [B, 2D, 2H, 2W]`) → `coarse` (`float32 [B, D, H, W]`)

以细网格的偶数坐标为中心，在三个空间轴上分别使用 `[1, 2, 1] / 4` 权重。27 个邻点按周期边界取值，因而常量场在粗化后保持不变。

输入为连续 ND 张量，各维均为正，元素须有限。三个空间维均为偶数，输入绝对值不超过 1e6。

`OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_FULL_WEIGHTING_RESTRICT3D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/full_weighting_restrict3d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.full_weighting_restrict3d import full_weighting_restrict3d

os.environ["OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL"] = "ascendc"
fine = torch.ones(1, 2, 4, 6).to("npu:0")
coarse = full_weighting_restrict3d(fine)
print(coarse.cpu())
```

[编译和验证](../../tests/ascendc/full_weighting_restrict3d/README.md) · [ACLNN](../../examples/aclnn/full_weighting_restrict3d/)

---

## `oil_gas_ops_prospect.complex_mul`

### `complex_mul`

```python
from oil_gas_ops_prospect.complex_mul import complex_mul

def complex_mul(
    ur: torch.Tensor,
    ui: torch.Tensor,
    vr: torch.Tensor,
    vi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]
```

复数逐点乘 \((u_r, u_i) \cdot (v_r, v_i) \rightarrow (w_r, w_i)\)。Python 通过 `torch.autograd.Function` 提供反向传播，没有单独的 `complex_mul_grad` 公开函数。

910B 全量包提供 `ComplexMulGrad`。910C 仅提供 AscendC 前向。Python 在缺少反向算子时默认使用 PyTorch 计算梯度。选择 AscendC 路径并设置 `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1` 时，反向调用会报错。

| 参数 | 类型 | 说明 |
|------|------|------|
| `ur`, `ui` | `torch.Tensor` | 第一个复数的实部、虚部。AscendC 路径要求 `float32`、同 shape、连续 |
| `vr`, `vi` | `torch.Tensor` | 第二个复数的实部、虚部，与 `ur` 同 shape |

返回 `(wr, wi)`，shape 与输入相同。

**实现选择**：默认走 PyTorch 参考实现。只有在张量位于 NPU 且 `OIL_GAS_OPS_COMPLEX_MUL_IMPL` 设为 `ascendc` 或 `auto` 时才调用 AscendC 融合算子。调用失败时默认静默回退到 PyTorch，除非设置了 `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1`。`IMPL=ascendc` 且张量不在 NPU、同时要求自定义算子时抛 `RuntimeError`。

### 参考实现

同模块另导出两个纯 PyTorch 函数，供对拍与 CPU 测试：

```python
def torch_complex_mul(
    ur: torch.Tensor, ui: torch.Tensor, vr: torch.Tensor, vi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]

def torch_complex_mul_grad(
    gwr: torch.Tensor, gwi: torch.Tensor,
    ur: torch.Tensor, ui: torch.Tensor, vr: torch.Tensor, vi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

公式与约束同[算子列表 · ComplexMul / ComplexMulGrad](op_list.md#complexmul)。二者都不走 NPU 自定义算子。

---

## `oil_gas_ops_prospect.haar_dwt1d`

### `haar_dwt1d`

`haar_dwt1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`

`x` (`float32 [B, T]`) → `a` (`float32 [B, ceil(T/2)]`), `d` (`float32 [B, ceil(T/2)]`)

每对样本的和、差分别除以 `√2`，差值按前点减后点计算。两组输出均为 `[B, ceil(T/2)]`。若道长为奇数，末点与自身配对，最后一个细节系数为零。

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e6。

`OIL_GAS_OPS_HAAR_DWT1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_HAAR_DWT1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/haar_dwt1d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.haar_dwt1d import haar_dwt1d

os.environ["OIL_GAS_OPS_HAAR_DWT1D_IMPL"] = "ascendc"
x = torch.tensor([[1., 3., 5.]]).to("npu:0")
a, d = haar_dwt1d(x)
print(a.cpu(), d.cpu())
```

[编译和验证](../../tests/ascendc/haar_dwt1d/README.md) · [ACLNN](../../examples/aclnn/haar_dwt1d/)

---

## `oil_gas_ops_prospect.complex64_mul`

### `complex64_mul`

```python
from oil_gas_ops_prospect.complex64_mul import complex64_mul

def complex64_mul(
    u: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor
```

交错 `complex64` 逐点乘 \(u \cdot v \rightarrow w\)。`torch.autograd.Function` 封装，反向由 OPP 算子 `Complex64MulGrad` 承担；Python **没有** 单独的 `complex64_mul_grad` 公开函数。

| 参数 | 类型 | 说明 |
|------|------|------|
| `u`, `v` | `torch.Tensor` | 两个复数张量。AscendC 路径要求 `complex64`、同 shape、连续 |

返回 `w`，shape / dtype 与输入相同。

**实现选择**：默认走 PyTorch 参考实现。只有在张量位于 NPU 且 `OIL_GAS_OPS_COMPLEX64_MUL_IMPL` 设为 `ascendc` 或 `auto` 时才调用 AscendC 融合算子。调用失败时默认静默回退到 PyTorch，除非设置了 `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL=1`。`IMPL=ascendc` 且张量不在 NPU、同时要求自定义算子时抛 `RuntimeError`。

910B 上不要直接 `torch.randn(..., dtype=torch.complex64)`（`aclnnInplaceNormal` 不支持）；拆成两路 float 再 `torch.complex`。

### 参考实现

同模块另导出两个纯 PyTorch 函数，供对拍与 CPU 测试：

```python
def torch_complex64_mul(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor

def torch_complex64_mul_grad(
    gw: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]
```

公式与约束同[算子列表 · Complex64Mul / Complex64MulGrad](op_list.md#complex64mul)。二者都不走 NPU 自定义算子。

---

## `oil_gas_ops_prospect.local_peak_mask1d`

### `local_peak_mask1d`

`local_peak_mask1d(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `mask` (`bool [B, T]`)

内部采样须严格大于两个邻点。负值也能形成峰值，平顶上的等高点均不标记。首尾恒为 `False`，道长不足 3 时整道为 `False`。

输入为连续 ND 张量，各维均为正，元素须有限。输出为布尔值。

`OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_LOCAL_PEAK_MASK1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。判定结果不可微，返回值不参与梯度计算。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/local_peak_mask1d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.local_peak_mask1d import local_peak_mask1d

os.environ["OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL"] = "ascendc"
x = torch.tensor([[-2., -1., -3., 0.]]).to("npu:0")
mask = local_peak_mask1d(x)
print(mask.cpu())
```

[编译和验证](../../tests/ascendc/local_peak_mask1d/README.md) · [ACLNN](../../examples/aclnn/local_peak_mask1d/)

---

## `oil_gas_ops_prospect.fused_bias_softmax`

### `fused_bias_softmax`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_bias_softmax

def fused_bias_softmax(
    x: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
) -> torch.Tensor
```

\(y = \mathrm{softmax}(x + \mathrm{bias1} + \mathrm{bias2},\, -1)\)。

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | logits，`[B, H, Q, S]`，`fp32` / `fp16` / `bf16` |
| `bias1` | `torch.Tensor` 或 `None` | `[B, H, 1, S]` 广播或 `[B, H, Q, S]` 全尺寸；`None` 表示不加 |
| `bias2` | `torch.Tensor` 或 `None` | `[B, H, Q, S]`；`None` 表示不加 |

返回与 `x` 同 shape / dtype 的 softmax 概率。该 API 始终非原地：连续与非连续输入均可用，输入 `x` 不会被修改。AscendC 路径为输出分配独立张量；非连续输入会先转为连续张量供 kernel 读取。

### `fused_bias_softmax_`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_bias_softmax_

def fused_bias_softmax_(x, bias1=None, bias2=None) -> torch.Tensor
```

与 `fused_bias_softmax` 计算相同结果，但原地写入并返回 `x`。`x` 必须连续；非连续输入会报错。

**实现选择**：默认走 PyTorch。张量在 NPU 且 `OIL_GAS_OPS_FUSED_BIAS_SOFTMAX_IMPL` 为 `ascendc` / `auto` 时走 AscendC。失败默认静默回退，除非 `OIL_GAS_OPS_REQUIRE_ASCENDC_FUSED_BIAS_SOFTMAX=1`。

### `fused_softmax_grad`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_softmax_grad

def fused_softmax_grad(
    probs: torch.Tensor,
    grad_output: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor
```

先算 \(g = \mathrm{grad\_output} \cdot V^{\top}\)，再做 softmax JVP，得到 \(\partial L / \partial \mathrm{logits}\)。

| 参数 | 类型 | 说明 |
|------|------|------|
| `probs` | `torch.Tensor` | 前向 softmax 概率，`[B, H, Q, S]`（`Q ≠ S` 合法） |
| `grad_output` | `torch.Tensor` | \(\partial L / \partial o\)，`[B, H, Q, D]` |
| `values` | `torch.Tensor` | \(V\)，`[B, H, S, D]` |

三输入同 dtype（`fp32` / `fp16` / `bf16`）。返回与 `probs` 同 shape。该 API 始终非原地，连续与非连续输入均可用，`probs` 不会被修改。实现开关与 `fused_bias_softmax` 共用。

### `fused_softmax_grad_`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_softmax_grad_

def fused_softmax_grad_(probs, grad_output, values) -> torch.Tensor
```

与 `fused_softmax_grad` 计算相同结果，但原地覆写并返回 `probs`。`probs` 必须连续；非连续输入会报错。

### `attention_core`

```python
from oil_gas_ops_prospect.fused_bias_softmax import attention_core

def attention_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
) -> torch.Tensor
```

openfold `AttentionCoreFunction.apply` 等价封装，**不是**独立 OPP 算子，而是前反向组合：

```text
forward:   logits = q @ k^T
           probs  = softmax(logits + bias1 + bias2, -1)   # fused_bias_softmax
           o      = probs @ v
backward:  grad_v = probs^T @ go                          # 先于 probs 覆写，与原版 CUDA 时序一致
           g_logits = softmax_jvp(probs, go, v)           # fused_softmax_grad_，原地覆写 probs
           grad_bias* = 按 bias 广播维对 g_logits 求和
           grad_q = g_logits @ k
           grad_k = (q^T @ g_logits)^T
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `q` | `torch.Tensor` | query，`[B, H, Q, D]` |
| `k` | `torch.Tensor` | key，`[B, H, S, D]` |
| `v` | `torch.Tensor` | value，`[B, H, S, D]` |
| `bias1` | `torch.Tensor` 或 `None` | 典型为 `[B, H, 1, S]`（mask bias） |
| `bias2` | `torch.Tensor` 或 `None` | 典型为 `[B, H, Q, S]`（triangle bias） |

返回 `o`，shape `[B, H, Q, D]`。支持 autograd；NPU + `ascendc`/`auto` 时前反向分别走两个融合算子。用法与 openfold 一致：`o = attention_core(q, k, v, mask_bias, triangle_bias)`。

对于 float32 输入的 CPU 参考路径，偏置按 PyTorch 的右对齐广播规则相加，梯度恢复为原始偏置 shape；例如 `[H, 1, S]` 的梯度仍为 `[H, 1, S]`。这不扩大 NPU 融合入口的输入约束，本修改未验证额外的 NPU 偏置形态。

### 参考实现

```python
def torch_fused_bias_softmax(
    x: torch.Tensor, bias1: torch.Tensor | None = None, bias2: torch.Tensor | None = None,
) -> torch.Tensor

def torch_fused_softmax_grad(
    probs: torch.Tensor, grad_output: torch.Tensor, values: torch.Tensor,
) -> torch.Tensor
```

均在 fp32 域计算、非原地，写回原 dtype。供对拍与 CPU 测试。

---

## `oil_gas_ops_prospect.muscl_minmod_reconstruct`

### `muscl_minmod_reconstruct`

`muscl_minmod_reconstruct(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`

`q` (`float32 [B, N]`) → `left` (`float32 [B, N]`), `right` (`float32 [B, N]`)

前后差分同号时，斜率 `s` 取绝对值较小的差分，否则取零。每个单元分别返回 `q − s/2` 和 `q + s/2`，首尾单元通过周期边界相邻。

输入为连续 ND 张量，各维均为正，元素须有限。`N ≥ 3`，输入绝对值不超过 1e6。

`OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_MUSCL_MINMOD_RECONSTRUCT=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/muscl_minmod_reconstruct_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.muscl_minmod_reconstruct import muscl_minmod_reconstruct

os.environ["OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL"] = "ascendc"
q = torch.tensor([[0., 1., 2., 4.]]).to("npu:0")
left, right = muscl_minmod_reconstruct(q)
print(left.cpu(), right.cpu())
```

[编译和验证](../../tests/ascendc/muscl_minmod_reconstruct/README.md) · [ACLNN](../../examples/aclnn/muscl_minmod_reconstruct/)

---

## `oil_gas_ops_prospect.custom_gru_v2`

910B 和 910C 均支持 AscendC 前向。反向由 PyTorch 重算，按方向一次计算全部输入投影。

### `custom_gru_v2`

```python
from oil_gas_ops_prospect.custom_gru_v2 import custom_gru_v2

def custom_gru_v2(
    x: torch.Tensor,
    weight_ih: torch.Tensor,
    weight_hh: torch.Tensor,
    bias_ih: torch.Tensor | None,
    bias_hh: torch.Tensor | None,
    hidden_size: int,
    bidirectional: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]
```

单层 GRU 前向，gate 行序 `[r; z; n]` 与 `torch.nn.GRU` 一致，tanh 用 `2·sigmoid(2x)−1` 稳定形式。返回 `(y, output_h)`：`y` shape `[num_dirs, B, T, H]`，`output_h` shape `[num_dirs, B, H]`；`bidirectional=True` 时 `num_dirs = 2`，反向方向沿时间轴逆序。

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | 输入序列 `[B, T, F]`，`float32` |
| `weight_ih` | `torch.Tensor` | 输入-隐层权重 `[3H, F]`；双向为 `[2, 3H, F]`。布局与 `nn.GRU.weight_ih_l0` 一致 |
| `weight_hh` | `torch.Tensor` | 隐-隐层权重 `[3H, H]`；双向为 `[2, 3H, H]` |
| `bias_ih` | `torch.Tensor \| None` | 输入侧偏置 `[3H]`（双向 `[2, 3H]`）；`None` 时由包装层补零 |
| `bias_hh` | `torch.Tensor \| None` | 隐状态侧偏置 `[3H]`（双向 `[2, 3H]`）；`None` 时由包装层补零 |
| `hidden_size` | `int` | 隐层维度 `H` |
| `bidirectional` | `bool` | 默认 `False`；`True` 时双向 |

**实现选择**：非 NPU 张量或 pybind 扩展 `custom_gru_v2_npu` 不可用时，回退纯 PyTorch 参考实现（逐时间步循环，含 autograd）；NPU 张量且扩展可用时走 `aclnnCustomGRUV2`。置环境变量 `OIL_GAS_OPS_REQUIRE_ASCENDC_CUSTOM_GRU_V2=1` 时禁止静默回退：输入不在 NPU 或扩展导入失败直接抛 `RuntimeError`。

数学定义、shape / dtype 约束与精度阈值见[算子列表](op_list.md#customgruv2)。

同模块另导出 nn.Module `CustomGRU(input_size, hidden_size, bidirectional=False, bias=True)`：`weight_ih` / `weight_hh` 为顶层参数，`forward(x)` 返回 `(y, output_h)`，语义与函数入口一致。

**hidden size 包络说明（D2 数值修复后的 UB 预算，v4 批准项）**：kernel 每 block 的常驻矢量化缓冲为 `(batchPerBlock + 8) * Ha` float（Ha = hidden 向上取 8 对齐；8 = gates r/z/n 3 段 + r/z/t1/t2 4 段 + Div 常量段 1，Div 常量段为数值精度修复新增），Host 以 176KiB（= 45056 个 float 槽）预算判定。单个 batchPerBlock 时，**UB 预算允许至 Ha=5000**（`(1+8)*5000*4 = 45000 B ≤ 176KiB`），`Ha=5008` 及以上被 tiling 拒绝；每核 batch 上限按 `floor(45056 / Ha) - 8` 计算（再受实际 batch 与核数约束）。真机已执行验证至 H=1500（memcheck 双向）与 H=5000（正向冒烟，插桩慢速下 memcheck 超时仅属工具开销）；此前基于 7 固定矢量的更大包络（如 H=5100）在数值精度修复后不再支持。

**双向（`bidirectional=True`）语义注意**：该模块只持有一份 `[3H, F_in]` 权重，双向时按 kernel host 契约把这份权重"同权重复用"（前向/反向两个方向使用同一组参数，方向差异仅体现在时间轴遍历顺序），这与 PyTorch `nn.GRU(bidirectional=True)` 的"两个方向各持独立参数 `[3H, F_in]` ×2"不同。需要标准双向独立参数语义时，请改用函数接口 `custom_gru_v2` 并显式传 `weight_ih/weight_hh` 为 `[2, 3H, F_in]`（或扁平 `[6H, F_in]`，前半 = 前向方向、后半 = 反向方向）。另请知悉：模块 `bidirectional=True` 时每次 `forward` 都会在进入 kernel 前对权重/偏置做一次复制（临时副本约 `6H×(F_in+H)+12H` 个 float），高频/大模型场景请优先直接使用函数接口并自行持久化扁平权重。

---

## `oil_gas_ops_prospect.phase_unwrap_1d`

### `phase_unwrap_1d`

`phase_unwrap_1d(phase: torch.Tensor) -> torch.Tensor`

`phase` (`float32 [B, T]`) → `unwrapped` (`float32 [B, T]`)

每道保留首个相位值，后续采样按 `2π` 的整数倍修正。相邻差值接近 `±π` 时，除相位值误差外还要核对修正周期数，避免将整周期偏差误判为通过。

输入为连续 ND 张量，各维均为正，元素须有限。`T ≤ 1048576`，相位以弧度计，绝对值不超过 1e4。`wrap` 将差值归约到 `[-π, π]`，半周期平局时保留原差值的符号。

`OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_PHASE_UNWRAP_1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。跨周期次数不变时，输入梯度等于上游梯度。跳变点处没有数学导数，反向采用 PyTorch 参考实现对半周期平局的分支约定。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/phase_unwrap_1d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.phase_unwrap_1d import phase_unwrap_1d

os.environ["OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL"] = "ascendc"
phase = torch.tensor([[3., -3., -2.8]]).to("npu:0")
unwrapped = phase_unwrap_1d(phase)
print(unwrapped.cpu())
```

[编译和验证](../../tests/ascendc/phase_unwrap_1d/README.md) · [ACLNN](../../examples/aclnn/phase_unwrap_1d/)

---

## `oil_gas_ops_prospect.real_fft`

### `real_rfft`

```python
from oil_gas_ops_prospect.real_fft import real_rfft

def real_rfft(
    x: torch.Tensor,
    dim: int,
    norm: str = "ortho",
    block_n: int | None = None,
    block_m: int | None = None,
    block_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]
```

沿 `dim` 执行实数正向 FFT，返回 `(real, imag)` 两个实数张量，`dim` 轴长度变为 `n // 2 + 1`。支持 autograd。

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | 输入实数张量，`dim` 维长度为 \(n\) |
| `dim` | `int` | 变换所沿的维度 |
| `norm` | `str` | **只支持 `"ortho"`**，其他值抛 `ValueError` |
| `block_n`、`block_m`、`block_k` | `int` 或 `None` | Triton kernel 分块；`None` 由实现选择。`block_m` 还可由 `OIL_GAS_OPS_FFT_BLOCK_M` 覆盖（默认 512） |

NPU + Triton 可用时走融合 kernel（计算/输出为 `float32`）；否则回退 `torch.fft.rfft`。

### `real_irfft`

```python
from oil_gas_ops_prospect.real_fft import real_irfft

def real_irfft(
    xr: torch.Tensor,
    xi: torch.Tensor,
    n: int,
    dim: int,
    norm: str = "ortho",
    block_k: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
) -> torch.Tensor
```

从半谱实部 `xr`、虚部 `xi` 重建长度为 `n` 的实数信号。支持 autograd。

| 参数 | 类型 | 说明 |
|------|------|------|
| `xr`, `xi` | `torch.Tensor` | 半谱实部、虚部，**shape 必须相同**，否则抛 `ValueError` |
| `n` | `int` | 重建后 `dim` 维长度 |
| `dim` | `int` | 变换所沿的维度；NPU 路径要求 `xr.shape[dim] == n // 2 + 1` |
| `norm` | `str` | **只支持 `"ortho"`** |
| `block_k`、`block_m`、`block_n` | `int` 或 `None` | Triton kernel 分块 |

非 NPU / Triton 不可用时回退 `torch.fft.irfft`。

### `real_rfft2`

```python
from oil_gas_ops_prospect.real_fft import real_rfft2

def real_rfft2(
    x: torch.Tensor,
    s: Sequence[int] | None = None,
    dim: tuple[int, int] | Sequence[int] = (-2, -1),
    norm: str = "backward",
    block_n: int | None = None,
    block_m: int | None = None,
    block_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]
```

二维实数正向 FFT，语义与 `torch.fft.rfft2(x, s=s, dim=dim, norm=norm)` 一致：`dim[1]` 轴长度变为 `n // 2 + 1`，`dim[0]` 轴保持全谱长度。返回半谱的 `(real, imag)` 两个**实数**张量，不构造 complex dtype。支持 autograd。

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | 输入实数张量；NPU 路径要求 `float32` |
| `s` | 2 元素序列或 `None` | 两个变换轴的信号长度；`None` 沿用输入尺寸。长度不符时按 `torch.fft` 语义裁断或零填充 |
| `dim` | 2 元素序列 | 两个变换轴，必须互不相同；半谱落在 `dim[1]` |
| `norm` | `str` | `"backward"`（默认，与 torch 默认一致）或 `"ortho"` |
| `block_n`、`block_m`、`block_k` | `int` 或 `None` | 透传给一维 kernel 的分块参数 |

A2 与 A3 都使用融合复数轴内核。A3 另有平面融合、packed 蝶形和体积路径，这些路径不在 A2 上启用。非 NPU、Triton 不可用或输入不是 `float32` 时回退 `torch.fft.rfft2`。

### `real_irfft2`

```python
from oil_gas_ops_prospect.real_fft import real_irfft2

def real_irfft2(
    xr: torch.Tensor,
    xi: torch.Tensor,
    s: Sequence[int] | None = None,
    dim: tuple[int, int] | Sequence[int] = (-2, -1),
    norm: str = "backward",
    block_k: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
) -> torch.Tensor
```

二维实数逆 FFT：半谱 `(xr, xi)` 重建实数张量。语义与 `torch.fft.irfft2(complex(xr, xi), s=s, dim=dim, norm=norm)` 一致，`s` 对两条谱轴的裁断/零填充行为也与 torch 相同。支持 autograd。

| 参数 | 类型 | 说明 |
|------|------|------|
| `xr`, `xi` | `torch.Tensor` | 半谱实部、虚部，**shape 必须相同**，否则抛 `ValueError` |
| `s` | 2 元素序列或 `None` | 重建后的两个轴长度；`None` 时 `s = (xr.shape[dim[0]], (xr.shape[dim[1]] - 1) * 2)` |
| `dim` | 2 元素序列 | 两个变换轴，必须互不相同；半谱在 `dim[1]` 上 |
| `norm` | `str` | `"backward"`（默认）或 `"ortho"` |
| `block_k`、`block_m`、`block_n` | `int` 或 `None` | 透传给一维 kernel 的分块参数 |

非末轴且变换长度较大时，`real_rfft2` / `real_irfft2` 内部会把轴搬到末轴（设备内 transpose），调用方不需要感知一维 kernel 的编译长度上限。

### `real_rfft3` / `real_irfft3`

```python
from oil_gas_ops_prospect.real_fft import real_rfft3, real_irfft3

xr, xi = real_rfft3(x, s=None, dim=(-3, -2, -1), norm="backward")
y = real_irfft3(xr, xi, s=x.shape[-3:], dim=(-3, -2, -1), norm="backward")
```

三维实数正向与逆向变换对应 `torch.fft.rfftn` 和 `torch.fft.irfftn`。`dim` 指定三个互异轴，`s` 按轴序指定长度，可裁剪或补零。仅 `dim[-1]` 保留半谱，正向返回分离的实部和虚部。奇数长度逆变换须提供 `s`。支持 `backward` 和 `ortho`。A3 上已验证 `float32` 输入的 128³ 与 128 × 256 × 256 全部六种轴序。910B2 上已验证 128³、128 × 256 × 256 的代表轴序，以及 `[1,35,128,128,128]`。

### `make_basis`

```python
from oil_gas_ops_prospect.real_fft import make_basis

def make_basis(
    n: int,
    device: torch.device,
    norm: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

构造并按 `(n, device, norm)` 缓存长度为 `n` 的稠密 Fourier 基。`norm` 必须为 `"ortho"`。

返回 `(rfft_cos, rfft_sin, irfft_cos, irfft_sin)`，均为 `float32`，shape 为 `(n, n // 2 + 1)`。一般无需直接调用，由 `real_rfft` / `real_irfft` 内部使用。

---

## `oil_gas_ops_prospect.ricker_wavelet`

### `ricker_wavelet`

`ricker_wavelet(t: torch.Tensor, f: float, tc: float, amplitude: float=1.0) -> torch.Tensor`

`t` (`float32 [N]`) → `wavelet` (`float32 [N]`)

时间单位为秒，主频以 Hz 计且须为正。中心采样值等于设定振幅，中心两侧等距采样对应相同的值。输出沿用输入采样顺序，振幅为零时输出全零。

输入为连续 ND 张量，各维均为正，元素须有限。`t` 和 `tc` 以秒计，`f > 0` 以 Hz 计。标量均须有限，`abs(amplitude) ≤ 1e6`。

`OIL_GAS_OPS_RICKER_WAVELET_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_RICKER_WAVELET=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/ricker_wavelet_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.ricker_wavelet import ricker_wavelet

os.environ["OIL_GAS_OPS_RICKER_WAVELET_IMPL"] = "ascendc"
t = torch.tensor([-0.01, 0., 0.01]).to("npu:0")
wavelet = ricker_wavelet(t, f=25.0, tc=0.0)
print(wavelet.cpu())
```

[编译和验证](../../tests/ascendc/ricker_wavelet/README.md) · [ACLNN](../../examples/aclnn/ricker_wavelet/)

---

## `oil_gas_ops_prospect.complex_reciprocal`

### `complex_reciprocal`

```python
from oil_gas_ops_prospect.complex_reciprocal import complex_reciprocal

def complex_reciprocal(
    z: torch.Tensor,
    xi: torch.Tensor | float | None = None,
    *,
    stable: bool = True,
    block_size: int | None = None,
) -> torch.Tensor
```

complex64 倒数，按输入形式自动分发：

- `complex_reciprocal(z)`：`1/z`，`z` 为 complex64 张量。NPU 上由单个 Triton kernel（Vector Core）完成；CPU 或无 triton 环境回退 `torch` 的 `1 / z`（含 autograd）。
- `complex_reciprocal(xr, xi)`：`1 / (xr + i*xi)`，实虚部分开给出，省去先构造 complex64 的 Ai_Cpu 算子；分母常见形态为「实张量 + 常数虚部」（如 `1/(a - i*c)`）。`xr` / `xi` 至少有一个为张量。两者都是多元素张量时，形状、设备和 dtype 必须相同。标量和单元素张量可按标量广播；float32 输入对应的输出为 complex64。

| 参数 | 类型 | 说明 |
|------|------|------|
| `z` | `torch.Tensor` | 单参形式：complex64 张量；双参形式：float32 实部张量/标量 |
| `xi` | `torch.Tensor` / `float` / `None` | 双参形式的虚部，须满足上述形状约束；单参形式不传 |
| `stable` | `bool` | `True`（默认）用 `t=\|a\|+\|b\|` 缩放避免 `a^2+b^2` 上下溢；`False` 朴素公式（带宽高约 10%，`\|z\|` 超出 ~[1e-19, 1.8e19] 会错） |
| `block_size` | `int` 或 `None` | 每 tile 复数元素数，向下取整到 2 的幂并钳制到 `[16, 2048]`；`None` 时取 `OIL_GAS_OPS_RECIP_BLOCK`，未设置则用默认值 `2048` |

---

## `oil_gas_ops_prospect.seismic_time_power_gain`

### `seismic_time_power_gain`

`seismic_time_power_gain(x: torch.Tensor, t0: float, dt: float, p: float) -> torch.Tensor`

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

采样下标 `i` 从 0 开始，增益为 `(t0 + i × dt)^p`。起始时间为正，采样间隔非负。支持负指数，`p=0` 时保留原值，`dt=0` 时整道使用固定增益。

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e6。`t0 > 0`、`dt ≥ 0`，单位为秒。标量均须有限，首末时间点 `t` 均须有限且满足 `abs(p × ln(t)) ≤ 40`。

`OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_SEISMIC_TIME_POWER_GAIN=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/seismic_time_power_gain_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.seismic_time_power_gain import seismic_time_power_gain

os.environ["OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL"] = "ascendc"
x = torch.ones(2, 4).to("npu:0")
y = seismic_time_power_gain(x, t0=1.0, dt=0.25, p=2.0)
print(y.cpu())
```

[编译和验证](../../tests/ascendc/seismic_time_power_gain/README.md) · [ACLNN](../../examples/aclnn/seismic_time_power_gain/)

---

## `oil_gas_ops_prospect.complex_exp`

### `complex_exp`

```python
from oil_gas_ops_prospect.complex_exp import complex_exp

def complex_exp(
    z: torch.Tensor,
    *,
    block_size: int | None = None,
) -> torch.Tensor
```

complex64 张量的指数 `e^z`。NPU 上由单个 Triton kernel（Vector Core）完成，替代走 Ai_Cpu 的 `aclnnExp`；CPU 或无 triton 环境回退 `torch.exp`（含 autograd）。

| 参数 | 类型 | 说明 |
|------|------|------|
| `z` | `torch.Tensor` | complex64 张量，任意形状（非连续会先转连续） |
| `block_size` | `int` 或 `None` | 每 tile 复数元素数（2 的幂，钳制 `[16, 2048]`）；`None` 由实现选择，可由 `OIL_GAS_OPS_EXP_BLOCK` 覆盖 |

数值语义对齐 `cexpf`（即 `torch.exp(complex64)`）：纯实数上溢返回 `inf+0j`（虚部不会是 `inf*0` 得到的 NaN），`a` 落在 `ln(FLT_MAX)` 以上时实部仍可能有限（如 `89+1j`），`b` 为 `±inf`/NaN 时按 `cexpf` 特判。反向 `grad_z = g·conj(e^z)` 由保存的前向输出直接计算；支持二阶及更高阶导（反向处于 grad 模式时改走等价的 torch 组合式）。

已知限制：triton-ascend 后端的 `tl.sin`/`tl.cos` 在 `|b| >= 2^25` 后没有参数归约，该量级起与 `torch.exp` 不一致；虚部数值极大时请改用 `torch.exp`。详见 [算子列表](op_list.md#complex_exp)。

验证记录见 [`tests/triton/complex_exp/report/`](../../tests/triton/complex_exp/report/)。

性能提示：Triton kernel 有约 0.26ms/次的固定 host 派发开销，元素数很少（约低于 `3×10^4`）时可能慢于 `torch.exp`；该算子面向大张量，极小输入建议直接调用 `torch.exp`。

---

## `oil_gas_ops_prospect.spectral_whitening_smooth`

### `spectral_whitening_smooth`

`spectral_whitening_smooth(z: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`

`z` (`complex64 [B, F]`) → `y` (`complex64 [B, F]`)

窗口在频谱两端截断，均值只计入有效频点。实部和虚部共用 `max(窗口幅值均值, epsilon)` 作为分母，非零频点的相位不变，全零频谱仍为零。

输入为连续 ND 张量，各维均为正，元素须有限。实部、虚部的绝对值分别不超过 1e4。调用方提供频谱。`W(i)` 为以 i 为中心、裁剪到行内的窗口。`window` 为 1 至 65535 的奇数，可大于行长。`epsilon` 在 `[1e-6, 1e4]` 内。

`OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_SPECTRAL_WHITENING_SMOOTH=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/spectral_whitening_smooth_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.spectral_whitening_smooth import spectral_whitening_smooth

os.environ["OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL"] = "ascendc"
z = torch.tensor([[1+1j, 0j, -2j]], dtype=torch.complex64).to("npu:0")
y = spectral_whitening_smooth(z, window=3)
print(y.cpu())
```

[编译和验证](../../tests/ascendc/spectral_whitening_smooth/README.md) · [ACLNN](../../examples/aclnn/spectral_whitening_smooth/)

---

## `oil_gas_ops_prospect.interpolate`

910B 和 910C 均支持 5D float32 三线性插值。首次使用新设备、空间尺寸或对齐方式时，先用单通道切片与 CPU 对照。仅缓存通过的组合。

### `interpolate`

```python
from oil_gas_ops_prospect.interpolate import interpolate

def interpolate(
    x: torch.Tensor,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
    mode: str = "trilinear",
    align_corners: bool = False,
    antialias: bool = False,
    recompute_scale_factor: bool | None = None,
) -> torch.Tensor
```

2D/3D 线性插值。NPU 上 5D `float32` `trilinear` 走 Cube GEMM 路径（每个空间轴一次批量矩阵乘，支持 autograd）；4D 与其余签名回退 `F.interpolate`。

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | 4D `[B,C,H,W]` 或 5D `[B,C,D,H,W]`；NPU 快路径要求 `float32` |
| `size` | `int` / 序列 / `None` | 目标空间尺寸；4D 给 2 元组，5D 给 3 元组 |
| `scale_factor` | `float` / 序列 / `None` | 传此参数时回退 `F.interpolate` |
| `mode` | `str` | 4D 用 `"bilinear"`，5D 用 `"trilinear"`；其它模式回退 |
| `align_corners` | `bool` | 两种取值都支持 |
| `antialias` | `bool` | 置 `True` 时回退原生 |
| `recompute_scale_factor` | `bool` / `None` | 仅在回退路径使用 |

便捷入口：

```python
from oil_gas_ops_prospect.interpolate import bilinear, trilinear

y2 = bilinear(x2, size=(256, 256))
y3 = trilinear(x3, size=(160, 160, 160))
```

#### 行为与约束

- NPU 快路径仅支持 5D `float32` `trilinear`；4D、fp16/bf16/fp64 回退 `F.interpolate`。
- 输出小于 128 MiB 时使用原生 kernel；该阈值和 1 GiB 单次 launch 分块预算为内部实现细节，不提供公开环境变量。
- 支持一阶 autograd；反向为转置权重的三次轴 GEMM。4D 使用原生 autograd。
- 验证记录见 [`tests/triton/interpolate/report/`](../../tests/triton/interpolate/report/)。

环境变量见[环境变量 · 算子行为](#算子行为)。

---

## `oil_gas_ops_prospect.trace_agc_rms`

### `trace_agc_rms`

`trace_agc_rms(x: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

对每个采样点计算居中窗口内的均方根，用它与 `epsilon` 的较大值作分母。窗口越界时按实际采样数求均值。例如长度为 7 的道使用长度 31 的窗口时，分母中的均值按 7 点计算。

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e4。`W(i)` 为以 i 为中心、裁剪到行内的窗口。`window` 为 1 至 65535 的奇数，可大于行长。`epsilon` 在 `[1e-6, 1e4]` 内。

`OIL_GAS_OPS_TRACE_AGC_RMS_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_AGC_RMS=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。 [上板结果 · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_agc_rms_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.trace_agc_rms import trace_agc_rms

os.environ["OIL_GAS_OPS_TRACE_AGC_RMS_IMPL"] = "ascendc"
x = torch.tensor([[0., 3., 4., 0.]]).to("npu:0")
y = trace_agc_rms(x, window=3)
print(y.cpu())
```

[编译和验证](../../tests/ascendc/trace_agc_rms/README.md) · [ACLNN](../../examples/aclnn/trace_agc_rms/)

---

## `oil_gas_ops_prospect.spectral_mlp`

### `spectral_mlp`

```python
from oil_gas_ops_prospect.spectral_mlp import spectral_mlp

def spectral_mlp(
    xr: torch.Tensor,
    xi: torch.Tensor,
    up1: torch.Tensor,
    down1: torch.Tensor,
    gate1_r: torch.Tensor,
    gate1_i: torch.Tensor,
    bias1_r: torch.Tensor,
    bias1_i: torch.Tensor,
    up2: torch.Tensor,
    down2: torch.Tensor,
    gate2_r: torch.Tensor,
    gate2_i: torch.Tensor,
    bias2_r: torch.Tensor,
    bias2_i: torch.Tensor,
    *,
    block_m: int = 512,
    block_m_bwd: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]
```

对 rFFT 之后的实虚分离频谱做两层低秩门控 MLP（第 1 层带 GELU，第 2 层无激活），
返回 `(yr, yi)`。NPU 上由单个融合 Triton kernel 完成，两层之间的激活不落 GM；
非 NPU、Triton 不可用或输入不是 `float32` 时回退等价的 PyTorch 实现（含 autograd）。

| 参数 | 类型 | 说明 |
|------|------|------|
| `xr` / `xi` | `torch.Tensor` | 频谱实部 / 虚部，`(B, L, *spatial, G, d)`，`float32` |
| `up1` / `down1` | `torch.Tensor` | 第 1 层上/下投影，`(G, d, rank)` / `(G, dm, rank)` |
| `up2` / `down2` | `torch.Tensor` | 第 2 层上/下投影，`(G, dm, rank)` / `(G, d, rank)` |
| `gate1_r` / `gate1_i` | `torch.Tensor` | 第 1 层门控，`(L, G, rank)` |
| `gate2_r` / `gate2_i` | `torch.Tensor` | 第 2 层门控，`(L, G, rank)` |
| `bias1_r` / `bias1_i` | `torch.Tensor` | 第 1 层偏置，`(G, dm)` |
| `bias2_r` / `bias2_i` | `torch.Tensor` | 第 2 层偏置，`(G, d)` |
| `block_m` | `int` | 前向 tile 的 `S` 方向大小，向下取到 2 的幂并按 UB 预算钳制，默认 512 |
| `block_m_bwd` | `int` | 反向 tile 大小，默认 256 |

返回 `(yr, yi)`，形状同 `xr`，`float32`；全部输入与参数支持一阶 autograd。
数学定义、约束与验证记录见[算子列表](op_list.md#spectral_mlp)与
[`tests/triton/spectral_mlp/report/`](../../tests/triton/spectral_mlp/report/)。

---

## `oil_gas_ops_prospect.trace_linear_detrend`

### `trace_linear_detrend`

`trace_linear_detrend(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `residual` (`float32 [B, T]`)

沿时间轴以中心化采样下标做最小二乘拟合。每道独立求均值和斜率，避免不同地震道之间相互影响。只有一个或两个采样点时残差为零。

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e4。

`OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_LINEAR_DETREND=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。NPU 端使用 C++ 的 `torch::autograd::Function::apply`。线性去趋势是正交投影，反向复用同一 Ascend C 算子。 [上板结果 · Ascend 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_linear_detrend_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.trace_linear_detrend import trace_linear_detrend

os.environ["OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL"] = "ascendc"
x = torch.tensor([[1., 3., 5., 7.]]).to("npu:0")
residual = trace_linear_detrend(x)
print(residual.cpu())
```

[编译和验证](../../tests/ascendc/trace_linear_detrend/README.md) · [ACLNN](../../examples/aclnn/trace_linear_detrend/)

---

## `oil_gas_ops_prospect.conv3d_custom`

### `Conv3d`

```python
from oil_gas_ops_prospect.conv3d_custom import Conv3d

class Conv3d(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dilation: int | tuple[int, int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
    ) -> None
    def forward(self, x: torch.Tensor) -> torch.Tensor
```

纯 PyTorch 组合实现，在下述支持参数域内与 `torch.nn.Conv3d` 数学一致；`forward(x)` 接受五维 \((N, C_{in}, D, H, W)\) 或无 batch 的四维 \((C_{in}, D, H, W)\) 输入，分别返回 \((N, C_{out}, D_{out}, H_{out}, W_{out})\) 或 \((C_{out}, D_{out}, H_{out}, W_{out})\)。当前构造器不提供 `nn.Conv3d` 的 `device` / `dtype` 关键字。

- **参数范围**：`kernel_size`、`stride`、数值 `padding`、`dilation` 支持 `int` 或 3 元素序列（元组或列表）；`groups` 为 `int`。字符串 `padding="same"` / `"valid"` 受支持，会在卷积前换算为显式补边；`"same"` 要求 stride 为 1，否则抛 `ValueError`。
- **state_dict 互通**：key 与 `nn.Conv3d` 一致，可双向 `load_state_dict`（strict）。
- **路径选择**：检测到 `torch.npu` 接口时 `use_custom` 默认开启，否则回退 `F.conv3d`；测试可强制 `module.use_custom = True` 在 CPU 上驱动自定义路径。
- **反向与 dtype**：前/反向由内部 `_Conv3dFunction` 组织；数学等价性仅针对上述支持参数域及仓内覆盖的组合。dtype 范围为底层 PyTorch 后端支持且经本仓测试的 dtype，含复数输入（CPU complex128/complex64 与 NPU complex64）——复数反向对 weight 取共轭，权重梯度由实数卷积梯度重组。
- **`padding_mode`**：模块支持 `zeros` / `reflect` / `replicate` / `circular`；非 `zeros` 模式先 `F.pad` 再卷积。

### `conv3d`

```python
from oil_gas_ops_prospect.conv3d_custom.functional import conv3d

def conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int | tuple[int, int, int] = 1,
    padding: int | tuple[int, int, int] = 0,
    dilation: int | tuple[int, int, int] = 1,
    groups: int = 1,
) -> torch.Tensor
```

纯 PyTorch 函数式兼容实现，始终经内部 `_Conv3dFunction`（`torch.autograd.Function`）组织前/反向。`stride`、数值 `padding`、`dilation` 支持 `int` 或 3 元素序列（元组或列表），`groups` 为 `int`；字符串 `padding="same"` / `"valid"` 会在卷积前换算为显式补边（`"same"` 要求 stride 为 1）。在这些受支持参数及底层 PyTorch 后端支持且经本仓测试的 dtype 范围内，与 `F.conv3d` 数学一致。nn.Module 形态与 NPU 回退逻辑见 `Conv3d`。

---

## `oil_gas_ops_prospect.trace_zero_crossing_rate`

### `trace_zero_crossing_rate`

`trace_zero_crossing_rate(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `rate` (`float32 [B]`)

以 `x < 0` 判断负值，正零和负零都归入非负侧。变号次数除以 `T − 1`，单点道返回零。例如 `[-1, 0, -1]` 发生两次变号，结果为 1。

输入为连续 ND 张量，各维均为正，元素须有限。Ascend C 路径要求 `T−1 ≤ 2147483647`。

`OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_ZERO_CROSSING_RATE=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。NPU 端使用 C++ 的 `torch::autograd::Function::apply`。过零率不可微，输出不参与梯度计算。 [上板结果 · Ascend 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_zero_crossing_rate_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.trace_zero_crossing_rate import trace_zero_crossing_rate

os.environ["OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL"] = "ascendc"
x = torch.tensor([[-1., 0., -1.], [1., 1., 1.]]).to("npu:0")
rate = trace_zero_crossing_rate(x)
print(rate.cpu())
```

[编译和验证](../../tests/ascendc/trace_zero_crossing_rate/README.md) · [ACLNN](../../examples/aclnn/trace_zero_crossing_rate/)

---

## `oil_gas_ops_prospect.conv3d_gelu`

### `conv3d_gelu`

```python
from oil_gas_ops_prospect.conv3d_gelu import conv3d_gelu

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
) -> torch.Tensor
```

`y = gelu_tanh(conv3d(x, weight, bias))`。NPU 上走 `Conv3DGelu`。GELU 对齐 NPU 的 `F.gelu` / `nn.GELU`（实际都是 tanh 近似），也对齐 CPU `F.gelu(approximate="tanh")`。不对齐 CPU `nn.GELU()` 的 erf 默认公式。

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | `NCDHW`，`float32` |
| `weight` | `torch.Tensor` | `(C_out, C_in/groups, Kd, Kh, Kw)` |
| `bias` | `torch.Tensor \| None` | `(C_out,)`，可省略 |
| `stride`, `padding`, `dilation` | `int` 或长度 1 或 3 的序列 | 与 `F.conv3d` 相同。长度不是 1 或 3 时抛 `ValueError` |
| `groups` | `int` | 只支持 `1`。其他值抛 `ValueError` |
| `padding_mode` | `str` | 非 `zeros` 时先 pad 再卷积 |
| `enable_hf32` | `bool` | 默认 `False`。精度对拍必须保持关闭 |
| `policy` | `str` | 默认 `"memory"`：不保存预激活，反向重算。`"speed"` 保存 FP32 预激活。其他值抛 `ValueError` |

默认 `memory` 路径在 NPU 上只为反向保存输入、权重和可选偏置。反向按整幅、样本或深度窗口调度。每次 ACLNN 调用在内部重算卷积、计算 GELU 导数并按需输出 `dx`、`dW`、`db`。A3 的 64×256² 六窗路径在同一次反向中临时缓存 `dZ`，供相邻窗口和两条流复用。`Z` 和 `dZ` 均不作为用户输出，也不跨训练步保留。

`speed` 保留 FP32 预激活，要求关闭 HF32。非 NPU 输入走 `F.conv3d` 和 `F.gelu(approximate="tanh")` 的自动求导。自动选择后端且允许回退时，`memory` 路径在扩展不可用时也使用该实现。

两段式生成接口是 `aclnnConv3DGelu`（`aclnn` + OpType）。`aclnnConv3dGeluCustom` 是额外的 L2：直接收 NCDHW，在同一个 executor 里做 TransData 再调 `Conv3DGelu`。加 `Custom` 是为了和生成接口、以及 CANN 里已有的 conv3d aclnn 分开，不是把 OpType 改名。

CANN 9 会缓存 aclnn 输出地址，换 shape 后可能读到错误结果。`ACLNN_CACHE_LIMIT=0` 必须在启动 Python、`import torch` 之前设置。包导入时的 `setdefault` 补不了已经初始化的进程。

---

## `oil_gas_ops_prospect.roi_align_rotated`

### `roi_align_rotated`

```python
from oil_gas_ops_prospect.roi_align_rotated import roi_align_rotated

def roi_align_rotated(
    input: torch.Tensor,
    rois: torch.Tensor,
    output_size,
    spatial_scale: float = 1.0,
    sampling_ratio: int = 0,
) -> torch.Tensor
```

旋转 ROIAlign。`input [N,C,H,W]`，`rois [K,6] = (batch_idx, x_ctr, y_ctr, width, height, angle_deg)`，
返回 `[K,C,PH,PW]`。`output_size` 支持 `int` 或 `(PH,PW)`。

| 参数 | 类型 | 说明 |
|------|------|------|
| `input` | `torch.Tensor` | 特征图，`float32`（fp16 输入内部转 fp32 后再转回） |
| `rois` | `torch.Tensor` | `[K,6]`，`float32`；`batch_idx` 必须在 `[0,N)` |
| `output_size` | `int` / `tuple` | 输出 bin 数 |
| `spatial_scale` | `float` | ROI 坐标缩放，必须 > 0 |
| `sampling_ratio` | `int` | `0` 自适应；`>0` 固定采样 |

**实现选择**：默认 `auto`，NPU + fp32 走 AscendC 融合算子，否则走纯 torch 参考。
`OIL_GAS_OPS_ROI_ALIGN_ROTATED_IMPL=torch|ascendc|auto`；`OIL_GAS_OPS_REQUIRE_ASCENDC_ROI_ALIGN_ROTATED=1`
时禁止回退。支持 autograd。

### `ROIAlignRotated`

`nn.Module` 形态：`ROIAlignRotated(output_size, spatial_scale, sampling_ratio)`，
`forward(input, rois)` 与函数入口语义一致。

### `torch_roi_align_rotated`

纯 torch 参考实现，签名同 `roi_align_rotated`，不走 NPU 自定义算子；用于 CPU/NPU 回退和对拍。

---

## `oil_gas_ops_prospect.swap_align2nat`

### `swap_align2nat`

```python
from oil_gas_ops_prospect.swap_align2nat import swap_align2nat

def swap_align2nat(
    x: torch.Tensor,
    lambda_val: int,
    pad_val: float = -6.0,
) -> torch.Tensor
```

TensorMask `SwapAlign2Nat`。`x [N,C,H,W]` 且 `C` 为完全平方数；返回
`[N, lambda^2*C, ceil(H/lambda), ceil(W/lambda)]`。

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | 输入特征，`float32`（fp16 输入内部转 fp32 后再转回） |
| `lambda_val` | `int` | 单位长度比，必须 >= 1 |
| `pad_val` | `float` | 越界像素填充值，默认 -6.0 |

**实现选择**：默认 `auto`，NPU + fp32 走 AscendC 融合算子，否则走纯 torch 参考。
`OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL=torch|ascendc|auto`；`OIL_GAS_OPS_REQUIRE_ASCENDC_SWAP_ALIGN2NAT=1`
时禁止回退。支持 autograd。

### `SwapAlign2Nat`

`nn.Module` 形态：`SwapAlign2Nat(lambda_val, pad_val=-6.0)`，`forward(x)`。

### `torch_swap_align2nat`

纯 torch 参考实现，签名同 `swap_align2nat`；用于 CPU/NPU 回退和对拍。

---

## aclnn 接口

安装 OPP `.run` 包后，CANN 侧走标准两段式入口（`GetWorkspaceSize` + 执行）。仓内 pybind 即按此直调：

| 接口 | OpType | 张量（顺序） | 说明 |
|------|--------|--------------|------|
| `aclnnFullWeightingRestrict3d` / `aclnnFullWeightingRestrict3dGetWorkspaceSize` | `FullWeightingRestrict3d` | `fine → coarse` | `float32` / `ND` |
| `aclnnComplexMul` / `aclnnComplexMulGetWorkspaceSize` | `ComplexMul` | `ur, ui, vr, vi → wr, wi` | 全部 `float32` / `ND`，同 shape |
| `aclnnHaarDwt1d` / `aclnnHaarDwt1dGetWorkspaceSize` | `HaarDwt1d` | `x → a, d` | `float32` / `ND` |
| `aclnnComplexMulGrad` / `aclnnComplexMulGradGetWorkspaceSize` | `ComplexMulGrad` | `gwr, gwi, ur, ui, vr, vi → gur, gui, gvr, gvi` | 全部 `float32` / `ND`，同 shape （仅 910B）|
| `aclnnLocalPeakMask1d` / `aclnnLocalPeakMask1dGetWorkspaceSize` | `LocalPeakMask1d` | `x → mask` | `float32 → bool` / `ND` |
| `aclnnComplex64Mul` / `aclnnComplex64MulGetWorkspaceSize` | `Complex64Mul` | `u, v → w` | 全部 `complex64` / `ND`，同 shape |
| `aclnnMusclMinmodReconstruct` / `aclnnMusclMinmodReconstructGetWorkspaceSize` | `MusclMinmodReconstruct` | `q → left, right` | `float32` / `ND` |
| `aclnnComplex64MulGrad` / `aclnnComplex64MulGradGetWorkspaceSize` | `Complex64MulGrad` | `gw, u, v → gu, gv` | 全部 `complex64` / `ND`，同 shape；`gu`、`gv` 为两个独立输出 |
| `aclnnPhaseUnwrap1d` / `aclnnPhaseUnwrap1dGetWorkspaceSize` | `PhaseUnwrap1d` | `phase → unwrapped` | `float32` / `ND` |
| `aclnnFusedBiasSoftmax` / `aclnnFusedBiasSoftmaxGetWorkspaceSize` | `FusedBiasSoftmax` | `x, bias1, bias2 → y` | `bias1`/`bias2` 可为 `nullptr`；`y` 可与 `x` 别名 |
| `aclnnRickerWavelet` / `aclnnRickerWaveletGetWorkspaceSize` | `RickerWavelet` | `t, f_bits, tc_bits, amplitude_bits → wavelet` | `float32` / `ND` 绑定将浮点属性的 double 位模式原样传入 int64。 |
| `aclnnFusedSoftmaxGrad` / `aclnnFusedSoftmaxGradGetWorkspaceSize` | `FusedSoftmaxGrad` | `probs, gradOutput, values → out` | `out` 可与 `probs` 别名 |
| `aclnnSeismicTimePowerGain` / `aclnnSeismicTimePowerGainGetWorkspaceSize` | `SeismicTimePowerGain` | `x, t0_bits, dt_bits, p_bits → y` | `float32` / `ND` 绑定将浮点属性的 double 位模式原样传入 int64。 |
| `aclnnConv3dGeluCustom` / `aclnnConv3dGeluCustomGetWorkspaceSize` | `Conv3DGelu` | `x, weight, bias, stride, padding, dilation, groups → y` | 输入输出为 `float32` / `NCDHW`；`bias` 可为空 |
| `aclnnSpectralWhiteningSmooth` / `aclnnSpectralWhiteningSmoothGetWorkspaceSize` | `SpectralWhiteningSmooth` | `z, window, epsilon → y` | `complex64` / `ND` |
| `aclnnConv3dGeluGrad` / `aclnnConv3dGeluGradGetWorkspaceSize` | `Conv3DGeluGrad` | `dy, x, weight, bias → dx, dW, db` | 一次调用内重算、GELU 反向并写出卷积梯度；`z`、`dz` 不暴露 |
| `aclnnTraceAgcRms` / `aclnnTraceAgcRmsGetWorkspaceSize` | `TraceAgcRms` | `x, window, epsilon → y` | `float32` / `ND` |
| `aclnnROIAlignRotated` / `aclnnROIAlignRotatedGetWorkspaceSize` | `ROIAlignRotated` | `input, rois, spatial_scale, pooled_height, pooled_width, sampling_ratio → out` | 输出 `[K,C,PH,PW]` |
| `aclnnTraceLinearDetrend` / `aclnnTraceLinearDetrendGetWorkspaceSize` | `TraceLinearDetrend` | `x → residual` | `float32` / `ND` |
| `aclnnROIAlignRotatedGrad` / `aclnnROIAlignRotatedGradGetWorkspaceSize` | `ROIAlignRotatedGrad` | `grad_output, rois, spatial_scale, pooled_height, pooled_width, sampling_ratio, N, C, H, W → grad_input` | 输出 `[N,C,H,W]` |
| `aclnnTraceZeroCrossingRate` / `aclnnTraceZeroCrossingRateGetWorkspaceSize` | `TraceZeroCrossingRate` | `x → rate` | `float32` / `ND` |
| `aclnnSwapAlign2Nat` / `aclnnSwapAlign2NatGetWorkspaceSize` | `SwapAlign2Nat` | `x, lambda_val, pad_val → y` | 输出 `[N,V'U',H',W']` |
| `aclnnSwapAlign2NatGrad` / `aclnnSwapAlign2NatGradGetWorkspaceSize` | `SwapAlign2NatGrad` | `grad_output, lambda_val, N, C, H, W → grad_input` | 输出 `[N,C,H,W]` |

自定义算子的 opapi 动态库位于 `${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib`，调用前需将其加入 `LD_LIBRARY_PATH`。绑定实现见 [`ascendc/pybind/csrc/`](../../ascendc/pybind/csrc/)。

Triton 算子没有 aclnn 入口。

---

## 环境变量

自定义环境变量统一使用 `OIL_GAS_OPS_` 前缀。

### 算子行为

| 环境变量 | 取值 | 默认 | 说明 |
|----------|------|------|------|
| `OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `full_weighting_restrict3d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_FULL_WEIGHTING_RESTRICT3D` | `0` / `1` | `0` | `full_weighting_restrict3d` 强制使用 Ascend C |
| `OIL_GAS_OPS_COMPLEX_MUL_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `complex_mul` 的实现选择 |
| `OIL_GAS_OPS_HAAR_DWT1D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `haar_dwt1d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_HAAR_DWT1D` | `0` / `1` | `0` | `haar_dwt1d` 强制使用 Ascend C |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL` | `0` / `1` | `0` | 置 `1` 时禁止回退到 PyTorch，AscendC 调用失败直接抛异常 |
| `OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `local_peak_mask1d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_LOCAL_PEAK_MASK1D` | `0` / `1` | `0` | `local_peak_mask1d` 强制使用 Ascend C |
| `OIL_GAS_OPS_COMPLEX64_MUL_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `complex64_mul` 的实现选择 |
| `OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `muscl_minmod_reconstruct` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_MUSCL_MINMOD_RECONSTRUCT` | `0` / `1` | `0` | `muscl_minmod_reconstruct` 强制使用 Ascend C |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL` | `0` / `1` | `0` | 置 `1` 时禁止回退到 PyTorch，AscendC 调用失败直接抛异常 |
| `OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `phase_unwrap_1d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_PHASE_UNWRAP_1D` | `0` / `1` | `0` | `phase_unwrap_1d` 强制使用 Ascend C |
| `OIL_GAS_OPS_FUSED_BIAS_SOFTMAX_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `fused_bias_softmax` / `fused_bias_softmax_` / `fused_softmax_grad` / `fused_softmax_grad_` / `attention_core` 的实现选择 |
| `OIL_GAS_OPS_RICKER_WAVELET_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `ricker_wavelet` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_RICKER_WAVELET` | `0` / `1` | `0` | `ricker_wavelet` 强制使用 Ascend C |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_FUSED_BIAS_SOFTMAX` | `0` / `1` | `0` | 置 `1` 时禁止回退到 PyTorch，AscendC 调用失败直接抛异常 |
| `OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `seismic_time_power_gain` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_SEISMIC_TIME_POWER_GAIN` | `0` / `1` | `0` | `seismic_time_power_gain` 强制使用 Ascend C |
| `OIL_GAS_OPS_CONV3D_GELU_IMPL` | `torch` / `ascendc` / `auto` | `auto` | `conv3d_gelu` 的实现选择。`auto` 在 NPU 上走融合算子 |
| `OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `spectral_whitening_smooth` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_SPECTRAL_WHITENING_SMOOTH` | `0` / `1` | `0` | `spectral_whitening_smooth` 强制使用 Ascend C |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_CONV3D_GELU` | `0` / `1` | `0` | 置 `1` 时禁止回退到 PyTorch |
| `OIL_GAS_OPS_TRACE_AGC_RMS_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `trace_agc_rms` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_AGC_RMS` | `0` / `1` | `0` | `trace_agc_rms` 强制使用 Ascend C |
| `OIL_GAS_OPS_ROI_ALIGN_ROTATED_IMPL` | `torch` / `ascendc` / `auto` | `auto` | `roi_align_rotated` 的实现选择 |
| `OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `trace_linear_detrend` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_LINEAR_DETREND` | `0` / `1` | `0` | `trace_linear_detrend` 强制使用 Ascend C |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_ROI_ALIGN_ROTATED` | `0` / `1` | `0` | 置 `1` 时禁止回退到 PyTorch |
| `OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `trace_zero_crossing_rate` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_ZERO_CROSSING_RATE` | `0` / `1` | `0` | `trace_zero_crossing_rate` 强制使用 Ascend C |
| `OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL` | `torch` / `ascendc` / `auto` | `auto` | `swap_align2nat` 的实现选择 |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_SWAP_ALIGN2NAT` | `0` / `1` | `0` | 置 `1` 时禁止回退到 PyTorch |
| `OIL_GAS_OPS_RECIP_BLOCK` | 正整数（2 的幂） | `2048` | `complex_reciprocal` 的 tile 大小（向下取整到 2 的幂，钳制 `[16, 2048]`）；显式传入的 `block_size` 参数优先 |
| `OIL_GAS_OPS_INTERPOLATE_IMPL` | `auto` / `triton` / `torch` | `auto` | `interpolate` 的实现选择；`auto` 对大 5D fp32 输出走 Cube，4D/小输出/非 fp32 回退原生 |
| `OIL_GAS_OPS_FFT_BLOCK_M` | 正整数 | `512` | `real_rfft` / `real_irfft`（以及在其上组合的 `real_rfft2` / `real_irfft2`）的 DFT-matmul 行分块大小，用于性能调优（可扫 128 / 256 / 512）。每进程首次使用时读取一次并缓存，需在启动 Python 前设置 |

### 构建与产物

| 环境变量 | 取值 | 默认 | 说明 |
|----------|------|------|------|
| `ASCEND_HOME_PATH` | 路径 | `/usr/local/Ascend/cann-9.0.0` | CANN 安装根目录 |
| `OIL_GAS_OPS_OUTPUT_DIR` | 路径 | `<repo>/output` | 覆盖构建产物目录 |
| `OIL_GAS_OPS_SKIP_EXT` | `0` / `1` | `0` | 置 `1` 时 `setup.py` 跳过 pybind 扩展编译 |

### 测试与验证

| 环境变量 | 取值 | 默认 | 说明 |
|----------|------|------|------|
| `OIL_GAS_OPS_RUN_PKG` | 路径 | 自动探测 | `tests/ascendc/*/run_test.sh` 指定要安装的 OPP `.run` 包 |
| `OIL_GAS_OPS_WHL_REQUIRE_NPU_EXT` | `0` / `1` | `0` | 置 `1` 时 whl 冒烟测试强制要求已编译的 NPU 扩展存在，否则该用例跳过 |
| `OIL_GAS_OPS_WHL_TEST` | `0` / `1` | `0` | 由 `tests/run_whl_tests.sh` / `bash build.sh --install` 置 `1`，声明本次确实在验证已安装的 whl；此时不把仓内源码挂到 `oil_gas_ops_prospect` 导入名下，若解析到仓内路径则硬失败 |
| `OIL_GAS_OPS_RUN_LATENT3D_FFT_TEST` | `0` / `1` | `0` | 置 `1` 时运行 `(2,41,41,41,2048)` 大 shape 的 NPU FFT 重型用例 |
| `OIL_GAS_OPS_RUN_128_FFT_TEST` | `0` / `1` | `0` | 置 `1` 时运行 `tests/triton/real_fft` 的 128³ NPU 反向与显存用例 |

### 与外部模型仓对拍（可选）

`triton-ascend/real_fft` 的部分测试支持与外部模型仓的实现交叉验证，默认全部跳过，需显式开启：

| 环境变量 | 取值 | 说明 |
|----------|------|------|
| `OIL_GAS_OPS_MODEL_REPO` | 路径 | 外部模型仓根目录，设置后启用交叉验证 |
| `OIL_GAS_OPS_MODEL_CONFIG` | 路径 | 用于 shape 推导的配置文件（绝对路径） |
| `OIL_GAS_OPS_FFT_BACKBONE` | `<module>:<class>` | 覆盖默认的 backbone 导入路径 |
| `OIL_GAS_OPS_SPECTRAL_CONV` | `<module>:<class>` | 指定被对拍的 spectral conv 实现 |

详见 [`triton-ascend/real_fft/README.md`](../../triton-ascend/real_fft/README.md)。

---

## `oil_gas_ops_prospect.complex_addcmul`

### `complex_addcmul`

```python
from oil_gas_ops_prospect.complex_addcmul import complex_addcmul

def complex_addcmul(
    input: torch.Tensor,
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    value: float = 1.0,
) -> torch.Tensor
```

复数三输入逐元素算子 `input + value * tensor1 * tensor2`，语义等价于 `torch.addcmul`。纯 PyTorch 组合实现，复数乘法委托 [`complex_mul`](#oil_gas_ops_prospectcomplex_mul)。

用于规避 NPU 上 `torch.addcmul` 不支持复数 dtype 的限制（`aclnnAddcmul` 报 `161002`，`DT_COMPLEX64` 不在支持列表）。

| 参数 | 类型 | 说明 |
|------|------|------|
| `input` | `torch.Tensor` | 被加项，`complex64` / `complex128` |
| `tensor1`, `tensor2` | `torch.Tensor` | 两个乘数，可与 `input` 不同 shape（按 PyTorch 广播规则） |
| `value` | 实数或复数标量 / 0 维 `torch.Tensor`（不支持 `requires_grad`） | 乘数，默认 `1.0`；本算子不返回 `value` 的梯度 |

返回值为三者广播后的复数张量，dtype 为三者按 `torch.promote_types` 提升的结果。

- **只接受复数**：实数 dtype 请直接用 `torch.addcmul`，本算子抛 `TypeError`；原生允许的「复数 × 实数」混合形态也不在支持范围内。三路 dtype 可不同，按 `torch.promote_types` 提升。
- **autograd**：反向遵循 PyTorch 复数约定 `dL/dt = conj(value) * grad_output * conj(t)`，广播维度按标准规则归约回各输入原 shape。
- **实现路径**：乘法委托 `complex_mul`。`ComplexMul` 只接受 `float32`，因此仅 `complex64` 在 NPU 且 `OIL_GAS_OPS_COMPLEX_MUL_IMPL=ascendc`（或 `auto`）时落到 AscendC 算子，`complex128` 与其余情况走等价 torch 表达式。
- **精度**：对拍 CPU 原生 `torch.addcmul`，前向/反向最大绝对误差 `complex64` ≤ 1e-5、`complex128` ≤ 2e-14（浮点舍入级，非逐位一致）。

上游补齐 `aclnnAddcmul` 的复数 dtype 后本算子可移除，相关需求见
[cann/oil-gas-ops-prospect#29](https://gitcode.com/cann/oil-gas-ops-prospect/issues/29)。

---

## `oil_gas_ops_prospect.complex_index_select`

### `complex_index_select`

```python
from oil_gas_ops_prospect.complex_index_select import complex_index_select

def complex_index_select(
    input: torch.Tensor,
    dim: int,
    index: torch.Tensor,
) -> torch.Tensor
```

复数版 `torch.index_select`：沿 `dim` 按一维 `index` 抽取行，语义等价于 `torch.index_select(input, dim, index)`。纯 PyTorch 组合实现。

用于补齐 NPU 上复数 `index_select` 的两处缺陷：原生反向（`aclnnIndexAdd`）不支持复数 dtype 直接报 `161002`；原生 complex64 前向派发到 AiCPU 标量核（`GatherV2`），大形状比 float32 路径慢两个数量级。

| 参数 | 类型 | 说明 |
|------|------|------|
| `input` | `torch.Tensor` | 被抽取的复数张量（`complex64` / `complex128`），任意 rank、任意布局（0 维除外） |
| `dim` | `int` | 抽取的轴，支持负数（与 torch 归一化规则一致） |
| `index` | `torch.Tensor` | 一维索引张量，`int32` / `int64`，可重复、可为空 |

返回值 shape 为 `input` 的 `dim` 轴替换为 `M = index.numel()`，dtype 与 `input` 相同。

- **只接受复数**：实数 gather 在任何后端都原生可用，请直接用 `torch.index_select`，本算子抛 `TypeError`。
- **实现路径**：连续输入且 `dim < input.dim() - 1` 走 flat 路径（`view(float)` 后 gather，带宽与 float32 基线一致）；末轴 `dim`（含 1-D）或非连续输入走 real/imag 路径。
- **autograd**：反向是实数视图上的 `zeros + index_add_`，与原生 `index_select` 反向同构；重复索引按出现次数累加。二阶导不可用，与原生一致。
- **精度**：对拍 CPU 原生 `torch.index_select`，前向逐位一致；反向最大绝对误差 `complex64` ≤ 1e-5、`complex128` ≤ 2e-14。

上游补齐 `aclnnIndexAdd` 的复数 dtype（并让 complex64 前向离开 AiCPU）后本算子可移除，相关需求见
[cann/oil-gas-ops-prospect#61](https://gitcode.com/cann/oil-gas-ops-prospect/issues/61)。
