# RickerWavelet · Ricker 震源子波生成

`ricker_wavelet(t, f, tc, amplitude=1.0)` 按给定采样时间、主频、中心时刻和振幅生成地震模拟所需的 Ricker 子波。输入为一维 `float32` 时间序列，输出与之同形。

`ricker_wavelet(t: torch.Tensor, f: float, tc: float, amplitude: float=1.0) -> torch.Tensor`

`t` (`float32 [N]`) → `wavelet` (`float32 [N]`)

输入为连续 ND 张量，各维均为正，元素须有限。`t` 和 `tc` 以秒计，`f > 0` 以 Hz 计。标量均须有限，`abs(amplitude) ≤ 1e6`。

时间单位为秒，主频以 Hz 计且须为正。中心采样值等于设定振幅，中心两侧等距采样对应相同的值。输出沿用输入采样顺序，振幅为零时输出全零。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/ricker_wavelet_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_RICKER_WAVELET_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_RICKER_WAVELET=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

先按[测试说明](../../../tests/ascendc/ricker_wavelet/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

结果约为 `[-0.1261, 1.0000, -0.1261]`，中心点达到峰值。

[设计文档](../../../docs/experiment/design/ricker_wavelet/ricker_wavelet算子设计文档.md) · [Python 接口](../../pybind/ricker_wavelet.py) · [ACLNN 示例](../../../examples/aclnn/ricker_wavelet/)
