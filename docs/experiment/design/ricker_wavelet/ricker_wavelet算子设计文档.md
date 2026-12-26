# RickerWavelet 算子设计文档

## 需求背景

[社区任务 #127](https://gitcode.com/cann/oil-gas-ops-prospect/issues/127) · Ricker 震源子波生成

`ricker_wavelet(t, f, tc, amplitude=1.0)` 按给定采样时间、主频、中心时刻和振幅生成地震模拟所需的 Ricker 子波。输入为一维 `float32` 时间序列，输出与之同形。

## 需求分析

时间单位为秒，主频以 Hz 计且须为正。中心采样值等于设定振幅，中心两侧等距采样对应相同的值。输出沿用输入采样顺序，振幅为零时输出全零。

[Python 接口](../../../../ascendc/pybind/ricker_wavelet.py) 为 `ricker_wavelet(t: torch.Tensor, f: float, tc: float, amplitude: float=1.0) -> torch.Tensor`。

`t` (`float32 [N]`) → `wavelet` (`float32 [N]`)

输入为连续 ND 张量，各维均为正，元素须有限。`t` 和 `tc` 以秒计，`f > 0` 以 Hz 计。标量均须有限，`abs(amplitude) ≤ 1e6`。

## 详细设计

### 数学定义

`u = π f (t[i] − tc), wavelet[i] = amplitude × (1 − 2u²) × exp(−u²)`

### Host 分核与分块

按连续时间块并行。主机检查频率、中心与振幅，按缩放参数能否安全转换决定相位路径。每块最多处理 2048 个时间点。多项式和指数项复用相位平方，采样点之间没有依赖。

[Host 注册代码](../../../../ascendc/operators/ricker_wavelet/op_host/ricker_wavelet.cpp) 连接[分块适配层](../../../../ascendc/operators/ricker_wavelet/op_host/ricker_wavelet_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/ricker_wavelet/op_host/ricker_wavelet_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

属性通过双精度位模式传入。核内计算缩放相位，向量计算多项式与指数乘积。非整块仅回写有效值。

[内核入口](../../../../ascendc/operators/ricker_wavelet/op_kernel/ricker_wavelet.cpp) · [内核实现](../../../../ascendc/operators/ricker_wavelet/op_kernel/ricker_wavelet_impl.h) · [分块参数](../../../../ascendc/operators/ricker_wavelet/op_kernel/ricker_wavelet_tiling.h)

向量指令的计算长度向上对齐到 64 个 FP32 元素。输入在片上补零，标量计算生成的尾部也显式置零。全局内存只读写有效元素。振幅绝对值上限 1e6 来自修订版任务书第 2 节的参数约束。

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/ricker_wavelet/bindings.cpp) 调用 `aclnnRickerWaveletGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnRickerWavelet` 在当前流上执行。输入、属性和输出的顺序为 `t, f_bits, tc_bits, amplitude_bits → wavelet`。绑定将浮点属性的 double 位模式原样传入 int64。

`OIL_GAS_OPS_RICKER_WAVELET_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_RICKER_WAVELET=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/ricker_wavelet/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/ricker_wavelet_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/ricker_wavelet/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
