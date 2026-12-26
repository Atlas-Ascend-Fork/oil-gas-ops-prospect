# LocalPeakMask1d · 地震道局部峰值掩码

`local_peak_mask1d(x)` 在原时间轴上标记每道地震信号的局部峰值。输入为 `float32 [B, T]`，返回同形的布尔掩码，可直接用于筛选采样点。

`local_peak_mask1d(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `mask` (`bool [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输出为布尔值。

内部采样须严格大于两个邻点。负值也能形成峰值，平顶上的等高点均不标记。首尾恒为 `False`，道长不足 3 时整道为 `False`。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/local_peak_mask1d_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_LOCAL_PEAK_MASK1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。判定结果不可微，返回值不参与梯度计算。

先按[测试说明](../../../tests/ascendc/local_peak_mask1d/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

返回 `[[False, True, False, False]]`，第二个负值采样是局部峰值。

[设计文档](../../../docs/experiment/design/local_peak_mask1d/local_peak_mask1d算子设计文档.md) · [Python 接口](../../pybind/local_peak_mask1d.py) · [ACLNN 示例](../../../examples/aclnn/local_peak_mask1d/)
