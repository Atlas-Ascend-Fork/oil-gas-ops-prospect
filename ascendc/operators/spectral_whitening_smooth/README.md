# SpectralWhiteningSmooth · 复数频谱平滑白化

`spectral_whitening_smooth(z, window, epsilon=1e-6)` 沿频率轴平滑幅值，在白化频谱时保留相位。输入和输出均为 `complex64 [B, F]`。

`spectral_whitening_smooth(z: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`

`z` (`complex64 [B, F]`) → `y` (`complex64 [B, F]`)

输入为连续 ND 张量，各维均为正，元素须有限。实部、虚部的绝对值分别不超过 1e4。调用方提供频谱。`W(i)` 为以 i 为中心、裁剪到行内的窗口。`window` 为 1 至 65535 的奇数，可大于行长。`epsilon` 在 `[1e-6, 1e4]` 内。

窗口在频谱两端截断，均值只计入有效频点。实部和虚部共用 `max(窗口幅值均值, epsilon)` 作为分母，非零频点的相位不变，全零频谱仍为零。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/spectral_whitening_smooth_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_SPECTRAL_WHITENING_SMOOTH=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

先按[测试说明](../../../tests/ascendc/spectral_whitening_smooth/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

三个频点的输出约为 `[1.4142+1.4142j, 0, -2j]`。

[设计文档](../../../docs/experiment/design/spectral_whitening_smooth/spectral_whitening_smooth算子设计文档.md) · [Python 接口](../../pybind/spectral_whitening_smooth.py) · [ACLNN 示例](../../../examples/aclnn/spectral_whitening_smooth/)
