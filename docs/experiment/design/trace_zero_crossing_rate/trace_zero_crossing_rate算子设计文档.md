# TraceZeroCrossingRate 算子设计文档

## 需求背景

[社区任务 #132](https://gitcode.com/cann/oil-gas-ops-prospect/issues/132) · 地震道过零率计算

`trace_zero_crossing_rate(x)` 统计每条地震道相邻采样之间的符号变化频率。输入为 `float32 [B, T]`，返回 `float32 [B]`，每道对应一个过零率。

## 需求分析

以 `x < 0` 判断负值，正零和负零都归入非负侧。变号次数除以 `T − 1`，单点道返回零。例如 `[-1, 0, -1]` 发生两次变号，结果为 1。

[Python 接口](../../../../ascendc/pybind/trace_zero_crossing_rate.py) 为 `trace_zero_crossing_rate(x: torch.Tensor) -> torch.Tensor`。

`x` (`float32 [B, T]`) → `rate` (`float32 [B]`)

输入为连续 ND 张量，各维均为正，元素须有限。Ascend C 路径要求 `T−1 ≤ 2147483647`。

## 详细设计

### 数学定义

`rate = count((x[i−1] < 0) != (x[i] < 0), i = 1…T−1) / (T−1)  (T > 1)`

### Host 分核与分块

按行归约。单点行输出 0，其他行按相邻样本对分块。活跃核数不超过行数，每块容量为 2048。块边界也要统计相邻对，行与行之间不做比较。

[Host 注册代码](../../../../ascendc/operators/trace_zero_crossing_rate/op_host/trace_zero_crossing_rate.cpp) 连接[分块适配层](../../../../ascendc/operators/trace_zero_crossing_rate/op_host/trace_zero_crossing_rate_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/trace_zero_crossing_rate/op_host/trace_zero_crossing_rate_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

比较相邻样本是否小于 0，统计结果不同的样本对。包含跨块相邻对，每行只写一个比率。

[内核入口](../../../../ascendc/operators/trace_zero_crossing_rate/op_kernel/trace_zero_crossing_rate.cpp) · [内核实现](../../../../ascendc/operators/trace_zero_crossing_rate/op_kernel/trace_zero_crossing_rate_impl.h) · [分块参数](../../../../ascendc/operators/trace_zero_crossing_rate/op_kernel/trace_zero_crossing_rate_tiling.h)

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/trace_zero_crossing_rate/bindings.cpp) 调用 `aclnnTraceZeroCrossingRateGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnTraceZeroCrossingRate` 在当前流上执行。输入、属性和输出的顺序为 `x → rate`。

`OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_ZERO_CROSSING_RATE=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。NPU 端使用 C++ 的 `torch::autograd::Function::apply`。过零率不可微，输出不参与梯度计算。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/trace_zero_crossing_rate/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/trace_zero_crossing_rate_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/trace_zero_crossing_rate/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
