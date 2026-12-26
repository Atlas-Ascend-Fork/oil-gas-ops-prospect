# FullWeightingRestrict3d · 三维网格全加权限制

全波形反演的多重网格计算需要把细网格上的量传到粗网格。`full_weighting_restrict3d(fine)` 将 `float32 [B, 2D, 2H, 2W]` 变为 `[B, D, H, W]`，批次维保持不变。

`full_weighting_restrict3d(fine: torch.Tensor) -> torch.Tensor`

`fine` (`float32 [B, 2D, 2H, 2W]`) → `coarse` (`float32 [B, D, H, W]`)

输入为连续 ND 张量，各维均为正，元素须有限。三个空间维均为偶数，输入绝对值不超过 1e6。

以细网格的偶数坐标为中心，在三个空间轴上分别使用 `[1, 2, 1] / 4` 权重。27 个邻点按周期边界取值，因而常量场在粗化后保持不变。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/full_weighting_restrict3d_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_FULL_WEIGHTING_RESTRICT3D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

先按[测试说明](../../../tests/ascendc/full_weighting_restrict3d/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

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

输出形状为 `[1, 1, 2, 3]`，所有元素均为 1。

[设计文档](../../../docs/experiment/design/full_weighting_restrict3d/full_weighting_restrict3d算子设计文档.md) · [Python 接口](../../pybind/full_weighting_restrict3d.py) · [ACLNN 示例](../../../examples/aclnn/full_weighting_restrict3d/)
