# HaarDwt1d 算子设计文档

## 需求背景

[社区任务 #123](https://gitcode.com/cann/oil-gas-ops-prospect/issues/123) · 一维 Haar 小波分解

`haar_dwt1d(x)` 对每条地震道做单层 Haar 分解。输入为 `float32 [B, T]`，一次返回近似系数和细节系数，便于分别分析低频趋势和局部变化。

## 需求分析

每对样本的和、差分别除以 `√2`，差值按前点减后点计算。两组输出均为 `[B, ceil(T/2)]`。若道长为奇数，末点与自身配对，最后一个细节系数为零。

[Python 接口](../../../../ascendc/pybind/haar_dwt1d.py) 为 `haar_dwt1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`。

`x` (`float32 [B, T]`) → `a` (`float32 [B, ceil(T/2)]`), `d` (`float32 [B, ceil(T/2)]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e6。

## 详细设计

### 数学定义

`u = x[2i], v = x[min(2i+1, T−1)], a[i] = (u+v)/√2, d[i] = (u−v)/√2`

### Host 分核与分块

按样本对拆分工作。单点行单独处理，奇数长度的末对使用复制的末样本。分核时按每核至少 512 对的目标控制并行度，整块容量为 2048 对。奇数长度的末点不能与下一道的首点配对。

[Host 注册代码](../../../../ascendc/operators/haar_dwt1d/op_host/haar_dwt1d.cpp) 连接[分块适配层](../../../../ascendc/operators/haar_dwt1d/op_host/haar_dwt1d_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/haar_dwt1d/op_host/haar_dwt1d_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

在片上按奇偶位置取得两个序列，分别计算归一化的和与差。两路输出分开写回，每行各写 ceil(T/2) 项。

[内核入口](../../../../ascendc/operators/haar_dwt1d/op_kernel/haar_dwt1d.cpp) · [内核实现](../../../../ascendc/operators/haar_dwt1d/op_kernel/haar_dwt1d_impl.h) · [分块参数](../../../../ascendc/operators/haar_dwt1d/op_kernel/haar_dwt1d_tiling.h)

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/haar_dwt1d/bindings.cpp) 调用 `aclnnHaarDwt1dGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnHaarDwt1d` 在当前流上执行。输入、属性和输出的顺序为 `x → a, d`。

`OIL_GAS_OPS_HAAR_DWT1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_HAAR_DWT1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/haar_dwt1d/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/haar_dwt1d_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/haar_dwt1d/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
