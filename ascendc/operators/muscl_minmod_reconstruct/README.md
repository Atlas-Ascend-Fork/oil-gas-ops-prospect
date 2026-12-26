# MusclMinmodReconstruct · MUSCL 一维 minmod 界面重构

`muscl_minmod_reconstruct(q)` 为一维有限体积计算重构每个单元的左右界面值。输入为周期网格上的 `float32 [B, N]`，要求 `N ≥ 3`。输出按 `(left, right)` 排列，两个张量均与输入同形。

`muscl_minmod_reconstruct(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`

`q` (`float32 [B, N]`) → `left` (`float32 [B, N]`), `right` (`float32 [B, N]`)

输入为连续 ND 张量，各维均为正，元素须有限。`N ≥ 3`，输入绝对值不超过 1e6。

前后差分同号时，斜率 `s` 取绝对值较小的差分，否则取零。每个单元分别返回 `q − s/2` 和 `q + s/2`，首尾单元通过周期边界相邻。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/muscl_minmod_reconstruct_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_MUSCL_MINMOD_RECONSTRUCT=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

先按[测试说明](../../../tests/ascendc/muscl_minmod_reconstruct/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.muscl_minmod_reconstruct import muscl_minmod_reconstruct

os.environ["OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL"] = "ascendc"
q = torch.tensor([[0., 1., 2., 4.]]).to("npu:0")
left, right = muscl_minmod_reconstruct(q)
print(left.cpu(), right.cpu())
```

左界面为 `[[0, 0.5, 1.5, 4]]`，右界面为 `[[0, 1.5, 2.5, 4]]`。

[设计文档](../../../docs/experiment/design/muscl_minmod_reconstruct/muscl_minmod_reconstruct算子设计文档.md) · [Python 接口](../../pybind/muscl_minmod_reconstruct.py) · [ACLNN 示例](../../../examples/aclnn/muscl_minmod_reconstruct/)
