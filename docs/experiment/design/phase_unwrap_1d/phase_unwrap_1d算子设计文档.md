# PhaseUnwrap1d 算子设计文档

## 需求背景

[社区任务 #126](https://gitcode.com/cann/oil-gas-ops-prospect/issues/126) · 沿时间轴的一维相位解缠

`phase_unwrap_1d(phase)` 修正地震道相位跨越半周期边界时产生的跳变。输入和输出均为 `float32 [B, T]`，每道单独累计修正量。

## 需求分析

每道保留首个相位值，后续采样按 `2π` 的整数倍修正。相邻差值接近 `±π` 时，除相位值误差外还要核对修正周期数，避免将整周期偏差误判为通过。

[Python 接口](../../../../ascendc/pybind/phase_unwrap_1d.py) 为 `phase_unwrap_1d(phase: torch.Tensor) -> torch.Tensor`。

`phase` (`float32 [B, T]`) → `unwrapped` (`float32 [B, T]`)

输入为连续 ND 张量，各维均为正，元素须有限。`T ≤ 1048576`，相位以弧度计，绝对值不超过 1e4。`wrap` 将差值归约到 `[-π, π]`，半周期平局时保留原差值的符号。

## 详细设计

### 数学定义

`y[0] = phase[0], y[i] = phase[i] + Σ(j=1…i) (wrap(Δ[j]) − Δ[j]), Δ[j] = phase[j] − phase[j−1]`

### Host 分核与分块

短道或批量足够大时各核独立处理行。长道且核数允许时按行分段，采用批调度并同步所有分段。分段计算必须继承本行先前各段的周期偏移，换行时清零。半周期附近的舍入方向会影响后续整段的相位。

[Host 注册代码](../../../../ascendc/operators/phase_unwrap_1d/op_host/phase_unwrap_1d.cpp) 连接[分块适配层](../../../../ascendc/operators/phase_unwrap_1d/op_host/phase_unwrap_1d_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/phase_unwrap_1d/op_host/phase_unwrap_1d_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。分段模式的工作区大小由分块函数计算。

### Kernel 数据流

以 512 个采样为一块，按 FP32 半周期规则计算修正，分高低位累加。分段时先将各段总量写入工作区，同步后读取同一行在本段之前的总量，带入第二次扫描并写回。

[内核入口](../../../../ascendc/operators/phase_unwrap_1d/op_kernel/phase_unwrap_1d.cpp) · [内核实现](../../../../ascendc/operators/phase_unwrap_1d/op_kernel/phase_unwrap_1d_impl.h) · [分块参数](../../../../ascendc/operators/phase_unwrap_1d/op_kernel/phase_unwrap_1d_tiling.h)

分段累计使用 64 位定点数，输出时按高低位分别从有符号 32 位整数转换成 FP32，再加回原相位。这样避免了 CANN 9.0 上直接转换大定点整数时的高位丢失。为避免长道在整周数边界上出现二次舍入，先计算原相位与高位修正量的和，保留浮点转换及加法的舍入误差，与低位修正量合并后再写回。首个采样无需量化。内核读取类型明确的分块数据，无需单独的 `og_load_plan.h`。

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/phase_unwrap_1d/bindings.cpp) 调用 `aclnnPhaseUnwrap1dGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnPhaseUnwrap1d` 在当前流上执行。输入、属性和输出的顺序为 `phase → unwrapped`。

`OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_PHASE_UNWRAP_1D=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。跨周期次数不变时，输入梯度等于上游梯度。跳变点处没有数学导数，反向采用 PyTorch 参考实现对半周期平局的分支约定。

绑定层在调用方的 NPU 流上通过 `OpCommand::RunOpApiV2` 排队，按值捕获输入和输出。工作区由 `raw_alloc_with_stream` 在同一条流分配。提交内核后，`raw_delete` 将工作区交还该流的缓存分配器，后续同流工作按提交顺序执行。每次调用独立查询执行器，无跨形状的描述符缓存。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/phase_unwrap_1d/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/phase_unwrap_1d_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/phase_unwrap_1d/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
