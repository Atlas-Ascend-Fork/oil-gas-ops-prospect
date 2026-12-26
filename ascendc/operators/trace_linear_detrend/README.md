# TraceLinearDetrend · 地震道线性去趋势

`trace_linear_detrend(x)` 对批量地震道逐道拟合并扣除线性趋势，保留叠加在趋势上的信号波动。输入和输出均为 `float32 [B, T]`。

`trace_linear_detrend(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `residual` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e4。

沿时间轴以中心化采样下标做最小二乘拟合。每道独立求均值和斜率，避免不同地震道之间相互影响。只有一个或两个采样点时残差为零。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/trace_linear_detrend_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_LINEAR_DETREND=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。NPU 端使用 C++ 的 `torch::autograd::Function::apply`。线性去趋势是正交投影，反向复用同一 Ascend C 算子。

先按[测试说明](../../../tests/ascendc/trace_linear_detrend/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

输入恰好在直线上，四个残差均应接近零。

[设计文档](../../../docs/experiment/design/trace_linear_detrend/trace_linear_detrend算子设计文档.md) · [Python 接口](../../pybind/trace_linear_detrend.py) · [ACLNN 示例](../../../examples/aclnn/trace_linear_detrend/)
