# HaarDwt1d · 一维 Haar 小波分解

`haar_dwt1d(x)` 对每条地震道做单层 Haar 分解。输入为 `float32 [B, T]`，一次返回近似系数和细节系数，便于分别分析低频趋势和局部变化。

`haar_dwt1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`

`x` (`float32 [B, T]`) → `a` (`float32 [B, ceil(T/2)]`), `d` (`float32 [B, ceil(T/2)]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e6。

每对样本的和、差分别除以 `√2`，差值按前点减后点计算。两组输出均为 `[B, ceil(T/2)]`。若道长为奇数，末点与自身配对，最后一个细节系数为零。

## 在 Ascend 910B 和 910C 上调用

已验证 [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../../tests/reports/haar_dwt1d_precision_perf.md)，使用 CANN 9.0.0。

`OIL_GAS_OPS_HAAR_DWT1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_HAAR_DWT1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

先按[测试说明](../../../tests/ascendc/haar_dwt1d/README.md)编译并加载 OPP 和 Python 包，再运行下列示例。

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.haar_dwt1d import haar_dwt1d

os.environ["OIL_GAS_OPS_HAAR_DWT1D_IMPL"] = "ascendc"
x = torch.tensor([[1., 3., 5.]]).to("npu:0")
a, d = haar_dwt1d(x)
print(a.cpu(), d.cpu())
```

近似系数约为 `[[2.8284, 7.0711]]`，细节系数约为 `[[-1.4142, 0]]`。

[设计文档](../../../docs/experiment/design/haar_dwt1d/haar_dwt1d算子设计文档.md) · [Python 接口](../../pybind/haar_dwt1d.py) · [ACLNN 示例](../../../examples/aclnn/haar_dwt1d/)
