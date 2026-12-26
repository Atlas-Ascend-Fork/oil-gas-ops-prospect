# PhaseUnwrap1d · 沿时间轴的一维相位解缠

`phase_unwrap_1d(phase)` 修正地震道相位跨越半周期边界时产生的跳变。输入和输出均为 `float32 [B, T]`，每道单独累计修正量。

`phase_unwrap_1d(phase: torch.Tensor) -> torch.Tensor`

`phase` (`float32 [B, T]`) → `unwrapped` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。`T ≤ 1048576`，相位以弧度计，绝对值不超过 1e4。`wrap` 将差值归约到 `[-π, π]`，半周期平局时保留原差值的符号。

每道保留首个相位值，后续采样按 `2π` 的整数倍修正。相邻差值接近 `±π` 时，除相位值误差外还要核对修正周期数，避免将整周期偏差误判为通过。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/phase_unwrap_1d_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_PHASE_UNWRAP_1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。跨周期次数不变时，输入梯度等于上游梯度。跳变点处没有数学导数，反向采用 PyTorch 参考实现对半周期平局的分支约定。

先按[测试说明](../../../tests/ascendc/phase_unwrap_1d/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

解缠结果约为 `[[3.0000, 3.2832, 3.4832]]`。

[设计文档](../../../docs/experiment/design/phase_unwrap_1d/phase_unwrap_1d算子设计文档.md) · [Python 接口](../../pybind/phase_unwrap_1d.py) · [ACLNN 示例](../../../examples/aclnn/phase_unwrap_1d/)
