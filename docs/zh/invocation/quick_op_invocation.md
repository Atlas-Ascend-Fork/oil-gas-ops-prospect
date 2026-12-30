# 算子调用

简体中文 | [English](../../en/invocation/quick_op_invocation.md)

本文给出各算子的端到端调用示例。可运行脚本见 [`examples/`](../../../examples/)。

## 前置条件

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib:${ASCEND_HOME_PATH}/lib64:$LD_LIBRARY_PATH
```

并已通过 `bash build.sh --install` 完成 OPP 包与 whl 的安装。

## AscendC：复数逐点乘

`complex_mul` **默认走 PyTorch 参考实现**，需显式切到 AscendC 融合算子：

```python
import os
os.environ["OIL_GAS_OPS_COMPLEX_MUL_IMPL"] = "ascendc"

import torch
import torch_npu  # noqa: F401
from oil_gas_ops_prospect.complex_mul import complex_mul

shape = (4, 1024)
ur = torch.randn(shape, device="npu")
ui = torch.randn(shape, device="npu")
vr = torch.randn(shape, device="npu")
vi = torch.randn(shape, device="npu")

wr, wi = complex_mul(ur, ui, vr, vi)
# wr = ur*vr - ui*vi
# wi = ur*vi + ui*vr
```

`OIL_GAS_OPS_COMPLEX_MUL_IMPL` 的三种取值：

| 取值 | 行为 |
|------|------|
| `torch`（默认） | 始终走 PyTorch 参考实现 |
| `ascendc` | 走 AscendC 算子；张量不在 NPU 上且设置了 `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1` 时抛错 |
| `auto` | 张量在 NPU 上时走 AscendC 算子，否则回退 |

**注意**：默认情况下 AscendC 调用失败会**静默回退**到 PyTorch 实现。验证算子确实被调用时，请设置：

```bash
export OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1
```

### 反向

910B 全量包提供 `ComplexMulGrad`。910C 仅提供 AscendC 前向。Python 在缺少反向算子时默认使用 PyTorch 计算梯度。选择 AscendC 路径并设置 `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1` 时，反向调用会报错。

以下示例使用 910B 全量包。

```python
ur.requires_grad_(True)
vr.requires_grad_(True)

wr, wi = complex_mul(ur, ui, vr, vi)
(wr.sum() + wi.sum()).backward()

print(ur.grad.shape, vr.grad.shape)
```

### 与参考实现对拍

```python
from oil_gas_ops_prospect.complex_mul import torch_complex_mul

ref_wr, ref_wi = torch_complex_mul(ur, ui, vr, vi)
rel = (wr - ref_wr).abs().max() / ref_wr.abs().max()
print(f"rel_err = {rel.item():.3e}")
```

## AscendC：交错 complex64 逐点乘

`complex64_mul` 默认同样走 PyTorch；NPU 上按 `[r,i,r,i,...]` 交错存放：

```python
import os
os.environ["OIL_GAS_OPS_COMPLEX64_MUL_IMPL"] = "ascendc"

import torch
import torch_npu  # noqa: F401
from oil_gas_ops_prospect.complex64_mul import complex64_mul

shape = (4, 1024)
# 910B 上不要 torch.randn(..., dtype=complex64)
u = torch.complex(torch.randn(shape, device="npu"), torch.randn(shape, device="npu"))
v = torch.complex(torch.randn(shape, device="npu"), torch.randn(shape, device="npu"))
w = complex64_mul(u, v)
```

`OIL_GAS_OPS_COMPLEX64_MUL_IMPL` 取值与 `complex_mul` 相同（`torch` / `ascendc` / `auto`）。验证算子确实被调用时设置 `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL=1`。

反向由 `complex64_mul` 的 `torch.autograd.Function` 自动调用 `Complex64MulGrad`。

## AscendC：融合注意力

`fused_bias_softmax` / `fused_softmax_grad` / `attention_core` 默认同样走 PyTorch 参考实现：

```python
import os
os.environ["OIL_GAS_OPS_FUSED_BIAS_SOFTMAX_IMPL"] = "ascendc"
os.environ["OIL_GAS_OPS_REQUIRE_ASCENDC_FUSED_BIAS_SOFTMAX"] = "1"

import torch
import torch_npu  # noqa: F401
from oil_gas_ops_prospect.fused_bias_softmax import (
    attention_core,
    fused_bias_softmax,
    fused_bias_softmax_,
    fused_softmax_grad,
    fused_softmax_grad_,
)

b, h, q, s, d = 2, 4, 64, 128, 32
logits = torch.randn(b, h, q, s, device="npu")
bias1 = torch.randn(b, h, 1, s, device="npu")   # 广播
bias2 = torch.randn(b, h, q, s, device="npu")   # 全尺寸
probs = fused_bias_softmax(logits, bias1, bias2)  # 始终非原地；允许非连续 logits
fused_bias_softmax_(logits, bias1, bias2)         # 原地；logits 必须连续

go = torch.randn(b, h, q, d, device="npu")
values = torch.randn(b, h, s, d, device="npu")
g_logits = fused_softmax_grad(probs, go, values)  # 始终非原地；允许非连续输入
fused_softmax_grad_(probs, go, values)             # 原地；probs 必须连续

q_t = torch.randn(b, h, q, d, device="npu", requires_grad=True)
k_t = torch.randn(b, h, s, d, device="npu", requires_grad=True)
v_t = torch.randn(b, h, s, d, device="npu", requires_grad=True)
out = attention_core(q_t, k_t, v_t, bias1, bias2)
out.sum().backward()
```

非连续输入会经 `contiguous()` 复制，输出只与该连续副本别名，不会覆写调用者的原始张量；PyTorch 参考回退同样非原地。

约束摘要：输入必须是 4D；`fused_bias_softmax` 的 `S ≤ 4096`；`fused_softmax_grad` 允许 `Q ≠ S`。完整约束见[算子列表](../op_list.md)。

## Triton-Ascend：实数 FFT

```python
import torch
import torch_npu  # noqa: F401
from oil_gas_ops_prospect.real_fft import real_irfft, real_rfft

n = 256
x = torch.randn(8, n, device="npu")

# 正向：实数 -> 半谱实部/虚部，频率轴长度 n // 2 + 1 = 129
xr, xi = real_rfft(x, dim=-1)
print(xr.shape)  # torch.Size([8, 129])

# 反向：半谱 -> 实数
y = real_irfft(xr, xi, n=n, dim=-1)
print(torch.allclose(x, y, atol=1e-4))
```

约束：

- **只支持 `norm="ortho"`**，其他值抛 `ValueError`。
- `real_irfft` 要求 `xr.shape == xi.shape`。
- 非 NPU 环境（或 Triton 不可用）自动回退到 `torch.fft`，因此同一段代码在 CPU 上也能跑，可用于精度自检。

### autograd

```python
x = torch.randn(8, 256, device="npu", requires_grad=True)
xr, xi = real_rfft(x, dim=-1)
(xr.pow(2).sum() + xi.pow(2).sum()).backward()
print(x.grad.shape)
```

### 性能调优

`OIL_GAS_OPS_FFT_BLOCK_M` 控制 DFT-matmul 的行分块大小，默认 512，可扫 128 / 256 / 512：

```bash
OIL_GAS_OPS_FFT_BLOCK_M=256 python3 your_script.py
```

### 二维实数 FFT

`real_rfft2` / `real_irfft2` 在 NPU 上走融合复数轴路径，语义对齐 `torch.fft.rfft2` / `irfft2`，返回值仍为实数 `(real, imag)` 对：

```python
from oil_gas_ops_prospect.real_fft import real_irfft2, real_rfft2

x = torch.randn(4, 128, 256, device="npu")

# 正向：dim[1] 轴变为 256 // 2 + 1 = 129
xr, xi = real_rfft2(x, dim=(-2, -1))                 # norm 默认 "backward"
print(xr.shape)  # torch.Size([4, 128, 129])

# 反向
y = real_irfft2(xr, xi, s=(128, 256), dim=(-2, -1))
print(torch.allclose(x, y, rtol=1e-4, atol=1e-4))
```

约束与说明：

- `norm` 支持 `"backward"`（默认，与 torch 默认一致）与 `"ortho"`；一维入口仍只支持 `"ortho"`。
- `dim` 必须恰有两个互不相同的轴；`s` 的裁断/零填充语义与 `torch.fft` 一致。
- NPU 上先做半谱轴实数变换，再对其余轴调用复数 DFT kernel。A3 另有平面融合、packed 蝶形和体积路径，这些路径不在 A2 上启用。非 NPU / 非 `float32` 时回退 `torch.fft`。
- 非末轴且长度较大时内部会先把轴搬到末轴，调用方不需要感知一维 kernel 的编译长度上限。

## Triton-Ascend：复数倒数

```python
import torch
import torch_npu  # noqa: F401
from oil_gas_ops_prospect.complex_reciprocal import complex_reciprocal

z = torch.randn(4, 1024, dtype=torch.complex64, device="npu")
w = complex_reciprocal(z)                       # 1/z，单个 Vector Core kernel

# 实虚分离入口：1/(a - i*c)，省去先构造复数分母
a = torch.randn(4, 1024, device="npu")
w_fused = complex_reciprocal(a, -0.5)           # xi 是标量，也可传单元素张量
```

约束：

- NPU kernel 仅接受 `complex64` / `float32`；CPU、其他 dtype 或 Triton 不可用时回退 torch 的 `1 / z`，因此同一段代码在 CPU 上也能跑，可用于精度自检。
- 双参形式下，两个多元素张量的形状、设备和 dtype 必须相同。
- `stable=True`（默认）避免 `a^2+b^2` 上下溢；`stable=False` 带宽快约 10%，但 `|z|` 超出约 `[1e-19, 1.8e19]` 时结果错误。
- 单个张量元素数超过 `2^31 - 1` 抛 `ValueError`。

### autograd

```python
z = torch.randn(4, 1024, dtype=torch.complex64, device="npu", requires_grad=True)
complex_reciprocal(z).abs().pow(2).sum().backward()   # d(1/z)/dz = -w^2
print(z.grad.shape)
```

### 性能调优

`OIL_GAS_OPS_RECIP_BLOCK` 控制每 tile 的复数元素数（默认 2048，钳制 `[16, 2048]`）：

```bash
OIL_GAS_OPS_RECIP_BLOCK=1024 python3 your_script.py
```

## Composite-Torch：Conv3d

```python
import torch
import torch_npu  # noqa: F401
from oil_gas_ops_prospect.conv3d_custom import Conv3d
from oil_gas_ops_prospect.conv3d_custom.functional import conv3d

x = torch.randn(2, 4, 8, 8, 8, device="npu")

# 模块形态：检测到 torch.npu 接口时 use_custom 默认开启
module = Conv3d(4, 8, kernel_size=3, padding=1).to("npu")
y = module(x)

# 函数式形态：始终走自定义前/反向，支持字符串 padding
weight = torch.randn(8, 4, 3, 3, 3, device="npu")
y_same = conv3d(x, weight, padding="same")
```

行为说明：

- 没有 `torch.npu` 接口时 `Conv3d` 回退 `F.conv3d`；测试可设 `module.use_custom = True` 在 CPU 上驱动自定义路径。
- weight/bias 的 state_dict key 与 `nn.Conv3d` 互通，可双向 `load_state_dict`：

  ```python
  native = torch.nn.Conv3d(4, 8, kernel_size=3, padding=1)
  module.load_state_dict(native.state_dict())
  ```

- `padding="same"` 要求 stride 为 1；构造器不接受 `nn.Conv3d` 的 `device` / `dtype` 关键字，按上例用 `.to(...)` 迁移。

## 与 aclnn 接口直连

以下列表适用于 910B 全量包。910C 的接口范围见[算子列表](../op_list.md)，其中 `ComplexMul` 仅支持前向。

安装 OPP 包后，C++ 侧可直接调用 `aclnnComplexMul` / `aclnnComplexMulGrad` /
`aclnnComplex64Mul` / `aclnnComplex64MulGrad` /
`aclnnFusedBiasSoftmax` / `aclnnFusedSoftmaxGrad`。仓内的 pybind 封装可作参考：

- [`ascendc/pybind/csrc/complex_mul/bindings.cpp`](../../../ascendc/pybind/csrc/complex_mul/bindings.cpp)
- [`ascendc/pybind/csrc/complex64_mul/bindings.cpp`](../../../ascendc/pybind/csrc/complex64_mul/bindings.cpp)
- [`ascendc/pybind/csrc/fused_bias_softmax/bindings.cpp`](../../../ascendc/pybind/csrc/fused_bias_softmax/bindings.cpp)

编译该扩展需要的 include / library 路径见 [`ascendc/pybind_extensions.py`](../../../ascendc/pybind_extensions.py) 的 `build_extensions()`。

## 相关文档

- [接口列表](../api_list.md)：完整签名、参数表与环境变量
- [算子列表](../op_list.md)：按算子的数学定义、输入输出与约束
- [调试与性能分析](../debug/op_debug_prof.md)：调用不生效、精度异常时的定位方法
