# SeismicTimePowerGain 算子设计文档

## 需求背景

[社区任务 #128](https://gitcode.com/cann/oil-gas-ops-prospect/issues/128) · 地震道时间幂增益

`seismic_time_power_gain(x, t0, dt, p)` 按采样时刻调整地震道的振幅。对共用时间轴的一批 `float32 [B, T]` 数据，同一采样位置使用相同的增益，输出保持输入形状。

## 需求分析

采样下标 `i` 从 0 开始，增益为 `(t0 + i × dt)^p`。起始时间为正，采样间隔非负。支持负指数，`p=0` 时保留原值，`dt=0` 时整道使用固定增益。

[Python 接口](../../../../ascendc/pybind/seismic_time_power_gain.py) 为 `seismic_time_power_gain(x: torch.Tensor, t0: float, dt: float, p: float) -> torch.Tensor`。

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。输入绝对值不超过 1e6。`t0 > 0`、`dt ≥ 0`，单位为秒。标量均须有限，首末时间点 `t` 均须有限且满足 `abs(p × ln(t)) ≤ 40`。

## 详细设计

### 数学定义

`y[b,i] = x[b,i] × (t0 + i × dt)^p, i = 0…T−1`

### Host 分核与分块

按行内时间块分配向量核。属性以双精度位模式传入，用主机端的端点检查限制增益范围。每块最多处理 256 个采样。时间单调不减，主机检查首末时间的对数增益即可限定整行的增益范围。

[Host 注册代码](../../../../ascendc/operators/seismic_time_power_gain/op_host/seismic_time_power_gain.cpp) 连接[分块适配层](../../../../ascendc/operators/seismic_time_power_gain/op_host/seismic_time_power_gain_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/seismic_time_power_gain/op_host/seismic_time_power_gain_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

按幂和时间步长选择增益计算方式。核内按采样下标生成增益，与输入相乘，尾块仅写有效采样。

[内核入口](../../../../ascendc/operators/seismic_time_power_gain/op_kernel/seismic_time_power_gain.cpp) · [内核实现](../../../../ascendc/operators/seismic_time_power_gain/op_kernel/seismic_time_power_gain_impl.h) · [分块参数](../../../../ascendc/operators/seismic_time_power_gain/op_kernel/seismic_time_power_gain_tiling.h)

向量指令的计算长度向上对齐到 64 个 FP32 元素。输入在片上补零，标量计算生成的尾部也显式置零。全局内存只读写有效元素。

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/seismic_time_power_gain/bindings.cpp) 调用 `aclnnSeismicTimePowerGainGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnSeismicTimePowerGain` 在当前流上执行。输入、属性和输出的顺序为 `x, t0_bits, dt_bits, p_bits → y`。绑定将浮点属性的 double 位模式原样传入 int64。

`OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_SEISMIC_TIME_POWER_GAIN=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向沿用前向后端，直接把相同的时间增益施加到上游梯度。Ascend C 路径保留双精度属性。默认 PyTorch 路径在采样时刻变化时，用主机双精度计算各道共用的一维增益，再在 NPU 上与输入相乘。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/seismic_time_power_gain/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/seismic_time_power_gain_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/seismic_time_power_gain/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
