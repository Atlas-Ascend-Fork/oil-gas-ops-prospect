# SpectralWhiteningSmooth 算子设计文档

## 需求背景

[社区任务 #129](https://gitcode.com/cann/oil-gas-ops-prospect/issues/129) · 复数频谱平滑白化

`spectral_whitening_smooth(z, window, epsilon=1e-6)` 沿频率轴平滑幅值，在白化频谱时保留相位。输入和输出均为 `complex64 [B, F]`。

## 需求分析

窗口在频谱两端截断，均值只计入有效频点。实部和虚部共用 `max(窗口幅值均值, epsilon)` 作为分母，非零频点的相位不变，全零频谱仍为零。

[Python 接口](../../../../ascendc/pybind/spectral_whitening_smooth.py) 为 `spectral_whitening_smooth(z: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`。

`z` (`complex64 [B, F]`) → `y` (`complex64 [B, F]`)

输入为连续 ND 张量，各维均为正，元素须有限。实部、虚部的绝对值分别不超过 1e4。调用方提供频谱。`W(i)` 为以 i 为中心、裁剪到行内的窗口。`window` 为 1 至 65535 的奇数，可大于行长。`epsilon` 在 `[1e-6, 1e4]` 内。

## 详细设计

### 数学定义

`y[i] = z[i] / max(mean(abs(z[j]) for j in W(i)), epsilon)`

### Host 分核与分块

实部和虚部以相邻 float32 存放。按窗口与频带长度选择单点、整行、直接窗口、带重叠区或流式计算。常规输出块以 1024 个频点为单位。复数分量共享归一化因子，可避免分别缩放引入相位偏差。

[Host 注册代码](../../../../ascendc/operators/spectral_whitening_smooth/op_host/spectral_whitening_smooth.cpp) 连接[分块适配层](../../../../ascendc/operators/spectral_whitening_smooth/op_host/spectral_whitening_smooth_tiling_impl.h)。适配层读取可用向量核数和片上缓冲区（UB）容量，调用[分块函数](../../../../ascendc/operators/spectral_whitening_smooth/op_host/spectral_whitening_smooth_tiling_core.h) 确定 `blockDim`。内核从分块数据中读取调度参数，Host 无需按输入形状设置不同的 `tilingKey`。Host 将自定义工作区大小设为零。

### Kernel 数据流

对 3 至 9 点的局部窗口，复用实部和虚部的暂存空间，给幅值序列两侧补零，再按窗口顺序向量累加。边界分母只统计有效点。中心数据对齐时直接复用已载入的复数，实部和虚部共用同一分母，尾块按有效频点写回。

[内核入口](../../../../ascendc/operators/spectral_whitening_smooth/op_kernel/spectral_whitening_smooth.cpp) · [内核实现](../../../../ascendc/operators/spectral_whitening_smooth/op_kernel/spectral_whitening_smooth_impl.h) · [分块参数](../../../../ascendc/operators/spectral_whitening_smooth/op_kernel/spectral_whitening_smooth_tiling.h)

较长的非整行窗口按 1、2、4 等长度逐级合并相邻幅值和。每个输出仅累加窗口内互不重叠的区间，强峰离窗后不会再影响弱信号。流式分块先与有效行求交，空交集跳过，其余位置补零。工作区同时容纳两侧补零和最多 7 个对齐元素。非对齐读取通过从有效基址开始的非负 Gather 偏移完成。

### 接口与兼容性

[绑定层](../../../../ascendc/pybind/csrc/spectral_whitening_smooth/bindings.cpp) 调用 `aclnnSpectralWhiteningSmoothGetWorkspaceSize` 获取工作区大小和执行器，再以 `aclnnSpectralWhiteningSmooth` 在当前流上执行。输入、属性和输出的顺序为 `z, window, epsilon → y`。

`OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL` 默认为 `torch`。设为 `ascendc` 或 `auto` 后，NPU 张量使用 Ascend C 扩展。再设 `OIL_GAS_OPS_REQUIRE_ASCENDC_SPECTRAL_WHITENING_SMOOTH=1` 会拒绝回退到 PyTorch。公开接口通过 `autograd.Function.apply` 调用。反向用 PyTorch 表达式计算输入梯度。

CANN 9.0.0 生成的 ACLNN 声明使用 `double epsilon`。算子注册为 `Float` 属性，Host 按 `float` 读取，内核使用 FP32。

## 可维可测分析

[验证步骤](../../../../tests/ascendc/spectral_whitening_smooth/README.md)覆盖 Host 分块、ACLNN ST、示例和 Python 调用。Host UT 包含零向量核输入。连续 20 例共用一个 Python 进程，每次重新查询 ACLNN 执行器，调用期间保留张量和工作区。

[精度与性能报告](../../../../tests/reports/spectral_whitening_smooth_precision_perf.md)列出 Ascend 910B3 / 910C (`Ascend910_9382`) 上的逐例误差、NPU Event 中位数和 P90、H100 倍数及峰值显存。使用[冻结基线](../../../../tests/ascendc/spectral_whitening_smooth/H100_BASELINE.csv)，每例预热 10 次，正式计时 30 次，要求精度通过且性能至少为 H100 的 0.3 倍。
