# MusclMinmodReconstruct 算子设计文档

## 需求背景

[社区任务 #125](https://gitcode.com/cann/oil-gas-ops-prospect/issues/125) · MUSCL 一维 minmod 界面重构

`muscl_minmod_reconstruct(q)` 为一维有限体积计算重构每个单元的左右界面值。输入为周期网格上的 `float32 [B, N]`，要求 `N ≥ 3`。输出按 `(left, right)` 排列，两个张量均与输入同形。

## 需求分析

前后差分同号时，斜率 `s` 取绝对值较小的差分，否则取零。每个单元分别返回 `q − s/2` 和 `q + s/2`，首尾单元通过周期边界相邻。

[Python 接口](../../../../ascendc/pybind/muscl_minmod_reconstruct.py) 为 `muscl_minmod_reconstruct(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`。

`q` (`float32 [B, N]`) → `left` (`float32 [B, N]`), `right` (`float32 [B, N]`)

输入为连续 ND 张量，各维均为正，元素须有限。`N ≥ 3`，输入绝对值不超过 1e6。

## 详细设计

### 数学定义

`s = minmod(q[i]−q[i−1], q[i+1]−q[i]), left[i] = q[i]−s/2, right[i] = q[i]+s/2`

### Host 分核与分块

行内向量块与周期边界分开处理。首尾通过本行另一端获取邻点。片上输入块容量为 4096 个元素，预留左侧邻点和对齐空间。差分为零或异号时两侧均保留单元值。

[Host 注册代码](../../../../ascendc/operators/muscl_minmod_reconstruct/op_host/muscl_minmod_reconstruct.cpp) 连接[分块适配层](../../../../ascendc/operators/muscl_minmod_reconstruct/op_host/muscl_minmod_reconstruct_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/muscl_minmod_reconstruct/op_host/muscl_minmod_reconstruct_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

对邻点差分限幅并计算左右重构值，使用补偿运算减少外推误差。两个独立缓冲区分别接收左右结果。

[内核入口](../../../../ascendc/operators/muscl_minmod_reconstruct/op_kernel/muscl_minmod_reconstruct.cpp) · [内核实现](../../../../ascendc/operators/muscl_minmod_reconstruct/op_kernel/muscl_minmod_reconstruct_impl.h) · [分块参数](../../../../ascendc/operators/muscl_minmod_reconstruct/op_kernel/muscl_minmod_reconstruct_tiling.h)

PyTorch 回退路径分别计算左右候选界面值，再按局部单调性取受限结果。当大幅值数据重构出接近零的界面值时，直接取相邻单元的中点可以避免先计算大差分带来的舍入损失。

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/muscl_minmod_reconstruct/bindings.cpp) 调用 `aclnnMusclMinmodReconstructGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnMusclMinmodReconstruct` 在当前流上执行。输入、属性和输出的顺序为 `q → left, right`。

`OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_MUSCL_MINMOD_RECONSTRUCT=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

接口在分派前检查 `q` 的绝对值上界，拒绝超出 `1e6` 的值和非有限数。Host 分块时只有张量元信息，无法据此判断元素值。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/muscl_minmod_reconstruct/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/muscl_minmod_reconstruct_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/muscl_minmod_reconstruct/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
