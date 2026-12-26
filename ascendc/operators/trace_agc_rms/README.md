# TraceAgcRms · 地震道局部均方根自动增益控制

`trace_agc_rms(x, window, epsilon=1e-6)` 按每条地震道的局部均方根调整采样振幅，使同一道上不同时间段的信号更便于比较。输入和输出均为 `float32 [B, T]`。

`trace_agc_rms(x: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e4。`W(i)` 为以 i 为中心、裁剪到行内的窗口。`window` 为 1 至 65535 的奇数，可大于行长。`epsilon` 在 `[1e-6, 1e4]` 内。

对每个采样点计算居中窗口内的均方根，用它与 `epsilon` 的较大值作分母。窗口越界时按实际采样数求均值。例如长度为 7 的道使用长度 31 的窗口时，分母中的均值按 7 点计算。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/trace_agc_rms_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_TRACE_AGC_RMS_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_AGC_RMS=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

先按[测试说明](../../../tests/ascendc/trace_agc_rms/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

结果约为 `[[0, 1.0392, 1.3856, 0]]`。

[设计文档](../../../docs/experiment/design/trace_agc_rms/trace_agc_rms算子设计文档.md) · [Python 接口](../../pybind/trace_agc_rms.py) · [ACLNN 示例](../../../examples/aclnn/trace_agc_rms/)
