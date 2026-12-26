# LocalPeakMask1d 算子设计文档

## 需求背景

[社区任务 #124](https://gitcode.com/cann/oil-gas-ops-prospect/issues/124) · 地震道局部峰值掩码

`local_peak_mask1d(x)` 在原时间轴上标记每道地震信号的局部峰值。输入为 `float32 [B, T]`，返回同形的布尔掩码，可直接用于筛选采样点。

## 需求分析

内部采样须严格大于两个邻点。负值也能形成峰值，平顶上的等高点均不标记。首尾恒为 `False`，道长不足 3 时整道为 `False`。

[Python 接口](../../../../ascendc/pybind/local_peak_mask1d.py) 为 `local_peak_mask1d(x: torch.Tensor) -> torch.Tensor`。

`x` (`float32 [B, T]`) → `mask` (`bool [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输出为布尔值。

## 详细设计

### 数学定义

`mask[i] = (0 < i < T−1) and (x[i] > x[i−1]) and (x[i] > x[i+1])`

### Host 分核与分块

按行内区间并行。短于三个采样的行没有内部点。每块最多处理 2048 个候选点。块两侧的相邻样本只参与比较，写回时只覆盖块内的目标位置。

[Host 注册代码](../../../../ascendc/operators/local_peak_mask1d/op_host/local_peak_mask1d.cpp) 连接[分块适配层](../../../../ascendc/operators/local_peak_mask1d/op_host/local_peak_mask1d_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/local_peak_mask1d/op_host/local_peak_mask1d_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

加载相邻三列进行两次严格比较，合并掩码并按有效长度写回。内核显式写入两端的 False，无需调用方预清零。

[内核入口](../../../../ascendc/operators/local_peak_mask1d/op_kernel/local_peak_mask1d.cpp) · [内核实现](../../../../ascendc/operators/local_peak_mask1d/op_kernel/local_peak_mask1d_impl.h) · [分块参数](../../../../ascendc/operators/local_peak_mask1d/op_kernel/local_peak_mask1d_tiling.h)

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/local_peak_mask1d/bindings.cpp) 调用 `aclnnLocalPeakMask1dGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnLocalPeakMask1d` 在当前流上执行。输入、属性和输出的顺序为 `x → mask`。

`OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_LOCAL_PEAK_MASK1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。判定结果不可微，返回值不参与梯度计算。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/local_peak_mask1d/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/local_peak_mask1d_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/local_peak_mask1d/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
