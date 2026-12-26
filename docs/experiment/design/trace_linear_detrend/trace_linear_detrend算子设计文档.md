# TraceLinearDetrend 算子设计文档

## 需求背景

[社区任务 #131](https://gitcode.com/cann/oil-gas-ops-prospect/issues/131) · 地震道线性去趋势

`trace_linear_detrend(x)` 对批量地震道逐道拟合并扣除线性趋势，保留叠加在趋势上的信号波动。输入和输出均为 `float32 [B, T]`。

## 需求分析

沿时间轴以中心化采样下标做最小二乘拟合。每道独立求均值和斜率，避免不同地震道之间相互影响。只有一个或两个采样点时残差为零。

[Python 接口](../../../../ascendc/pybind/trace_linear_detrend.py) 为 `trace_linear_detrend(x: torch.Tensor) -> torch.Tensor`。

`x` (`float32 [B, T]`) → `residual` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e4。

## 详细设计

### 数学定义

`c[i] = i − (T−1)/2, m = Σ(c[i] × x[i]) / Σ(c[i]²), residual[i] = x[i] − mean(x) − m × c[i]  (T > 2)`

### Host 分核与分块

按道并行。长度不超过 2 的直线拟合残差直接置零，其余行按块归约。每块最多处理 2048 个采样。中心化下标之和为零，斜率可由一阶矩和下标平方和求得。单点道直接写零可避免零分母。

[Host 注册代码](../../../../ascendc/operators/trace_linear_detrend/op_host/trace_linear_detrend.cpp) 连接[分块适配层](../../../../ascendc/operators/trace_linear_detrend/op_host/trace_linear_detrend_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/trace_linear_detrend/op_host/trace_linear_detrend_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

计算均值及相对中心坐标的一阶矩，再按坐标减去拟合值。尾块之外的元素不参与归约。

[内核入口](../../../../ascendc/operators/trace_linear_detrend/op_kernel/trace_linear_detrend.cpp) · [内核实现](../../../../ascendc/operators/trace_linear_detrend/op_kernel/trace_linear_detrend_impl.h) · [分块参数](../../../../ascendc/operators/trace_linear_detrend/op_kernel/trace_linear_detrend_tiling.h)

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/trace_linear_detrend/bindings.cpp) 调用 `aclnnTraceLinearDetrendGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnTraceLinearDetrend` 在当前流上执行。输入、属性和输出的顺序为 `x → residual`。

`OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_LINEAR_DETREND=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。NPU 端使用 C++ 的 `torch::autograd::Function::apply`。线性去趋势是正交投影，反向复用同一 Ascend C 算子。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/trace_linear_detrend/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/trace_linear_detrend_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/trace_linear_detrend/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
