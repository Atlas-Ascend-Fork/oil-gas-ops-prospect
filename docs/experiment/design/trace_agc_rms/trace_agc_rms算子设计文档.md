# TraceAgcRms 算子设计文档

## 需求背景

[社区任务 #130](https://gitcode.com/cann/oil-gas-ops-prospect/issues/130) · 地震道局部均方根自动增益控制

`trace_agc_rms(x, window, epsilon=1e-6)` 按每条地震道的局部均方根调整采样振幅，使同一道上不同时间段的信号更便于比较。输入和输出均为 `float32 [B, T]`。

## 需求分析

对每个采样点计算居中窗口内的均方根，用它与 `epsilon` 的较大值作分母。窗口越界时按实际采样数求均值。例如长度为 7 的道使用长度 31 的窗口时，分母中的均值按 7 点计算。

[Python 接口](../../../../ascendc/pybind/trace_agc_rms.py) 为 `trace_agc_rms(x: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`。

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e4。`W(i)` 为以 i 为中心、裁剪到行内的窗口。`window` 为 1 至 65535 的奇数，可大于行长。`epsilon` 在 `[1e-6, 1e4]` 内。

## 详细设计

### 数学定义

`y[i] = x[i] / max(sqrt(mean(x[j]² for j in W(i))), epsilon)`

### Host 分核与分块

窗口为 1 时逐点归一化。其余窗口采用成对求和，短窗口和需要分段处理的超大窗口使用最多 2048 点的输出块。常规窗口每块处理 1024 点，载入左右重叠区。超大窗口分段载入，分段结果累加到同一输出块。

[Host 注册代码](../../../../ascendc/operators/trace_agc_rms/op_host/trace_agc_rms.cpp) 连接[分块适配层](../../../../ascendc/operators/trace_agc_rms/op_host/trace_agc_rms_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/trace_agc_rms/op_host/trace_agc_rms_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

同一行内计算平方和，按截断窗口实际元素数求均值。以 epsilon 限制分母，输出块各自写回。

[内核入口](../../../../ascendc/operators/trace_agc_rms/op_kernel/trace_agc_rms.cpp) · [内核实现](../../../../ascendc/operators/trace_agc_rms/op_kernel/trace_agc_rms_impl.h) · [分块参数](../../../../ascendc/operators/trace_agc_rms/op_kernel/trace_agc_rms_tiling.h)

窗口内的平方按 1、2、4 等长度逐级合并。每个输出只累加覆盖自身窗口的互不重叠区间，避免强脉冲离开后前缀差丢失小量。输入双队列、两个求和区和一个索引区各保留一块对齐空间，另有四个输出块大小的工作区。

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/trace_agc_rms/bindings.cpp) 调用 `aclnnTraceAgcRmsGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnTraceAgcRms` 在当前流上执行。输入、属性和输出的顺序为 `x, window, epsilon → y`。

`OIL_GAS_OPS_TRACE_AGC_RMS_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_AGC_RMS=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

CANN 9.0.0 生成的 ACLNN 声明使用 `double epsilon`。算子注册为 `Float` 属性，Host 按 `float` 读取，内核使用 FP32。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/trace_agc_rms/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/trace_agc_rms_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/trace_agc_rms/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
