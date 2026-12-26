# TraceZeroCrossingRate · 地震道过零率计算

`trace_zero_crossing_rate(x)` 统计每条地震道相邻采样之间的符号变化频率。输入为 `float32 [B, T]`，返回 `float32 [B]`，每道对应一个过零率。

`trace_zero_crossing_rate(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `rate` (`float32 [B]`)

输入为连续 ND 张量，各维均为正，元素须有限。Ascend C 路径要求 `T−1 ≤ 2147483647`。

以 `x < 0` 判断负值，正零和负零都归入非负侧。变号次数除以 `T − 1`，单点道返回零。例如 `[-1, 0, -1]` 发生两次变号，结果为 1。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/trace_zero_crossing_rate_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_ZERO_CROSSING_RATE=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。NPU 端使用 C++ 的 `torch::autograd::Function::apply`。过零率不可微，输出不参与梯度计算。

先按[测试说明](../../../tests/ascendc/trace_zero_crossing_rate/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

返回 `[1, 0]`，第一道的两个相邻样本对都发生了变号。

[设计文档](../../../docs/experiment/design/trace_zero_crossing_rate/trace_zero_crossing_rate算子设计文档.md) · [Python 接口](../../pybind/trace_zero_crossing_rate.py) · [ACLNN 示例](../../../examples/aclnn/trace_zero_crossing_rate/)
