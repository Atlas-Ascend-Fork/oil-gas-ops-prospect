# SeismicTimePowerGain · 地震道时间幂增益

`seismic_time_power_gain(x, t0, dt, p)` 按采样时刻调整地震道的振幅。对共用时间轴的一批 `float32 [B, T]` 数据，同一采样位置使用相同的增益，输出保持输入形状。

`seismic_time_power_gain(x: torch.Tensor, t0: float, dt: float, p: float) -> torch.Tensor`

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e6。`t0 > 0`、`dt ≥ 0`，单位为秒。标量均须有限，首末时间点 `t` 均须有限且满足 `abs(p × ln(t)) ≤ 40`。

采样下标 `i` 从 0 开始，增益为 `(t0 + i × dt)^p`。起始时间为正，采样间隔非负。支持负指数，`p=0` 时保留原值，`dt=0` 时整道使用固定增益。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/seismic_time_power_gain_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_SEISMIC_TIME_POWER_GAIN=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向沿用前向后端，直接把相同的时间增益施加到上游梯度。Ascend C 路径保留双精度属性。默认 PyTorch 路径在采样时刻变化时，用主机双精度计算各道共用的一维增益，再在 NPU 上与输入相乘。

先按[测试说明](../../../tests/ascendc/seismic_time_power_gain/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

两行输出均为 `[1, 1.5625, 2.25, 3.0625]`。

[设计文档](../../../docs/experiment/design/seismic_time_power_gain/seismic_time_power_gain算子设计文档.md) · [Python 接口](../../pybind/seismic_time_power_gain.py) · [ACLNN 示例](../../../examples/aclnn/seismic_time_power_gain/)
