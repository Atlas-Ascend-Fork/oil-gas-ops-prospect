# FullWeightingRestrict3d 算子设计文档

## 需求背景

[社区任务 #122](https://gitcode.com/cann/oil-gas-ops-prospect/issues/122) · 三维网格全加权限制

全波形反演的多重网格计算需要把细网格上的量传到粗网格。`full_weighting_restrict3d(fine)` 将 `float32 [B, 2D, 2H, 2W]` 变为 `[B, D, H, W]`，批次维保持不变。

## 需求分析

以细网格的偶数坐标为中心，在三个空间轴上分别使用 `[1, 2, 1] / 4` 权重。27 个邻点按周期边界取值，因而常量场在粗化后保持不变。

[Python 接口](../../../../ascendc/pybind/full_weighting_restrict3d.py) 为 `full_weighting_restrict3d(fine: torch.Tensor) -> torch.Tensor`。

`fine` (`float32 [B, 2D, 2H, 2W]`) → `coarse` (`float32 [B, D, H, W]`)

输入为连续 ND 张量，各维均为正，元素须有限。三个空间维均为偶数，输入绝对值不超过 1e6。

## 详细设计

### 数学定义

`coarse[i,j,k] = Σ(u,v,w = −1…1) h[u] h[v] h[w] fine[2i+u, 2j+v, 2k+w], h = [1, 2, 1] / 4`

### Host 分核与分块

按粗网格的输出行和宽度分块，各核独立维护周期邻接坐标。每块最多覆盖 512 个粗网格列。边长为 2 时，左右邻点重合，两份权重都要保留。

[Host 注册代码](../../../../ascendc/operators/full_weighting_restrict3d/op_host/full_weighting_restrict3d.cpp) 连接[分块适配层](../../../../ascendc/operators/full_weighting_restrict3d/op_host/full_weighting_restrict3d_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/full_weighting_restrict3d/op_host/full_weighting_restrict3d_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

在片上准备宽度方向的采样偏移。逐邻行加载并汇集所需的细网格点，按轴权重累加，仅写有效的粗网格区间。

[内核入口](../../../../ascendc/operators/full_weighting_restrict3d/op_kernel/full_weighting_restrict3d.cpp) · [内核实现](../../../../ascendc/operators/full_weighting_restrict3d/op_kernel/full_weighting_restrict3d_impl.h) · [分块参数](../../../../ascendc/operators/full_weighting_restrict3d/op_kernel/full_weighting_restrict3d_tiling.h)

每次向量汇集和加权按 64 个 FP32 元素对齐，尾部多余位置读取片上行首，写回时只保留有效列。细网格按偶数中心采样，仅第一个中心的左邻点需要跨行尾回绕。末中心的右邻点仍在本行，直接从当前块读取。

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/full_weighting_restrict3d/bindings.cpp) 调用 `aclnnFullWeightingRestrict3dGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnFullWeightingRestrict3d` 在当前流上执行。输入、属性和输出的顺序为 `fine → coarse`。

`OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_FULL_WEIGHTING_RESTRICT3D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/full_weighting_restrict3d/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/full_weighting_restrict3d_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/full_weighting_restrict3d/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
