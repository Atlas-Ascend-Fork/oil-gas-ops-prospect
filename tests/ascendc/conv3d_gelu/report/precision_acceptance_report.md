# Conv3DGelu / Conv3DGeluGrad 精度与性能报告

简体中文 | [English](precision_acceptance_report_en.md)

按[精度验收报告模板](../../../../docs/zh/develop/precision_acceptance_template.md)填写。15 个 shape 同一次真机执行。前向相对误差全部 `< 1e-5`。输入梯度全部 `< 1e-4`。默认策略为 `memory`。

精度阈值与本仓已交付算子一致，见[算子开发指南](../../../../docs/zh/develop/operator_development_guide.md)。

---

## 1. 基本信息

| 项 | 内容 |
|----|------|
| 算子名 / OpType | `conv3d_gelu` / `Conv3DGelu`，反向 `Conv3DGeluGrad` |
| 后端 | AscendC（前向 MIX cube+vector；GELU 反向 AIV）。A2 上部分大形状使用窗口直写 |
| 关联 Issue | [#22](https://gitcode.com/cann/oil-gas-ops-prospect/issues/22)、[#53](https://gitcode.com/cann/oil-gas-ops-prospect/issues/53) |
| CANN 版本 | 9.0.0 |
| SoC 型号 | Ascend 910B2（OPP 按 `Ascend910B1` 编译） |
| 驱动 / 固件版本 | npu-smi 26.0.rc1 / 固件 9.0.0.0.205 |
| `torch` / `torch_npu` 版本 | 2.7.1+cpu / 2.7.1.post4 |
| 测试执行人 | 910B2 真机 |
| 测试日期 | 2026-12-30 |
| 提交 | 数字来自 `8b8e43a` 的 910B2 复测。其后只合入 master 报告脚本，未改本算子 |

命令：`python3 -u tests/ascendc/conv3d_gelu/test_conv3d_gelu_npu.py --mode all --policy memory`。

环境：`ACLNN_CACHE_LIMIT=0`（启动 Python 之前设置），`OIL_GAS_OPS_CONV3D_GELU_IMPL=ascendc`，`OIL_GAS_OPS_REQUIRE_ASCENDC_CONV3D_GELU=1`，`torch_npu.npu.conv.allow_hf32=False`。

默认 `policy="memory"` 不保存预激活。小体积一次算完。更大的体积沿 D 分窗。A2 仅对 `(1,32,96,192,192)` 和 `(2,32,160,160,160)` 打开窗口直写。反向在 Python 里调用 `aclnnConv3dGeluGrad`：这次调用内部做卷积重算、GELU 导数和卷积梯度，预激活留在 workspace，不回到用户张量。A2、A3 在直接调用 ACLNN 前会先提交当前流上排队的拷贝，不再丢弃首次切块结果。

## 2. 标杆实现

| 项 | 内容 |
|----|------|
| 标杆实现 | `F.gelu(F.conv3d(...), approximate="tanh")` |
| 标杆设备 | 精度的前向：CPU float32。反向、性能、显存：同一张 NPU 上拆开的 `F.conv3d` + `F.gelu` |
| 对比方式 | 相对误差 `max(\|y_op-y_cpu\|) / max(\|y_cpu\|)`，阈值 `< 1e-5`。输入梯度用最大绝对误差，权重和偏置梯度分别用相对 L2 误差，阈值均为 `< 1e-4` |

CPU `nn.GELU()` 默认是 erf，不是本算子的标杆。NPU 默认 HF32 会把 conv 误差抬到约 `1e-4`，对拍时关闭。全部用例都带 bias，除了 `k3_24`、`k_dilate`、`k_replicate`。

## 3. 精度结果

前向 **15/15**。dtype 为 `float32`，format 为 `NCDHW`，`groups=1`。策略为 `memory`。

### 正向

| # | shape | dtype | format | 相对误差 | 阈值 | 结论 |
|---|-------|-------|--------|----------|------|------|
| 1 | k3_16，x `(1,16,16,16,16)`，w `(32,16,3,3,3)`，pad 1 | float32 | NCDHW | 8.85e-07 | `< 1e-5` | PASS |
| 2 | k3_32，x `(2,32,32,32,32)`，w `(32,32,3,3,3)`，pad 1 | float32 | NCDHW | 1.13e-06 | `< 1e-5` | PASS |
| 3 | k3_24，x `(1,8,24,24,24)`，w `(16,8,3,3,3)`，pad 0，无 bias | float32 | NCDHW | 6.18e-07 | `< 1e-5` | PASS |
| 4 | k1_latent，x `(1,32,16,32,32)`，w `(64,32,1,1,1)`，pad 0 | float32 | NCDHW | 2.56e-07 | `< 1e-5` | PASS |
| 5 | k1_wide，x `(1,128,8,32,32)`，w `(64,128,1,1,1)`，pad 0 | float32 | NCDHW | 5.15e-07 | `< 1e-5` | PASS |
| 6 | k3_fullres_chunk，x `(1,32,80,128,128)`，w `(32,32,3,3,3)`，pad 1 | float32 | NCDHW | 1.18e-06 | `< 1e-5` | PASS |
| 7 | k3_96x192，x `(1,32,96,192,192)`，w `(32,32,3,3,3)`，pad 1 | float32 | NCDHW | 1.36e-06 | `< 1e-5` | PASS |
| 8 | k3_128x160，x `(1,32,128,160,160)`，w `(32,32,3,3,3)`，pad 1 | float32 | NCDHW | 1.26e-06 | `< 1e-5` | PASS |
| 9 | k3_64x256，x `(1,16,64,256,256)`，w `(32,16,3,3,3)`，pad 1 | float32 | NCDHW | 9.43e-07 | `< 1e-5` | PASS |
| 10 | k3_n2_112，x `(2,16,112,160,160)`，w `(32,16,3,3,3)`，pad 1 | float32 | NCDHW | 1.16e-06 | `< 1e-5` | PASS |
| 11 | k3_160，x `(2,32,160,160,160)`，w `(32,32,3,3,3)`，pad 1 | float32 | NCDHW | 1.31e-06 | `< 1e-5` | PASS |
| 12 | k_stride，x `(1,4,6,8,8)`，w `(4,4,3,3,3)`，stride `(2,1,1)`，pad `(1,1,0)` | float32 | NCDHW | 1.94e-07 | `< 1e-5` | PASS |
| 13 | k_dilate，x `(1,4,8,6,6)`，w `(4,4,3,1,1)`，dilation `(2,1,1)`，pad `(2,0,0)`，无 bias | float32 | NCDHW | 6.63e-08 | `< 1e-5` | PASS |
| 14 | k_asym，x `(1,4,5,7,6)`，w `(4,4,1,3,1)`，stride `(1,1,2)`，pad `(0,1,0)` | float32 | NCDHW | 1.09e-07 | `< 1e-5` | PASS |
| 15 | k_replicate，x `(1,4,4,6,6)`，w `(4,4,3,3,3)`，pad 1，`padding_mode=replicate`，无 bias | float32 | NCDHW | 3.27e-07 | `< 1e-5` | PASS |

### 反向

比较的是输入梯度。标杆是同一张 NPU 上拆开路径的 autograd。门槛是最大绝对误差 `< 1e-4`。`dW` 和有偏置时的 `db` 分别检查相对 L2 误差，门槛均为 `< 1e-4`。本次 `dW` 相对 L2 均小于 `1.2e-6`，`db` 相对 L2 均小于 `5.6e-7`。

| # | shape | dtype | 输出 | 最大绝对误差 | 阈值 | 结论 |
|---|-------|-------|------|--------------|------|------|
| 1 | k3_16 | float32 | `grad_x` | 3.05e-05 | `< 1e-4` | PASS |
| 2 | k3_32 | float32 | `grad_x` | 3.82e-05 | `< 1e-4` | PASS |
| 3 | k3_24 | float32 | `grad_x` | 3.05e-05 | `< 1e-4` | PASS |
| 4 | k1_latent | float32 | `grad_x` | 2.15e-05 | `< 1e-4` | PASS |
| 5 | k1_wide | float32 | `grad_x` | 2.48e-05 | `< 1e-4` | PASS |
| 6 | k3_fullres_chunk | float32 | `grad_x` | 4.58e-05 | `< 1e-4` | PASS |
| 7 | k3_96x192 | float32 | `grad_x` | 4.58e-05 | `< 1e-4` | PASS |
| 8 | k3_128x160 | float32 | `grad_x` | 4.58e-05 | `< 1e-4` | PASS |
| 9 | k3_64x256 | float32 | `grad_x` | 4.96e-05 | `< 1e-4` | PASS |
| 10 | k3_n2_112 | float32 | `grad_x` | 7.63e-05 | `< 1e-4` | PASS |
| 11 | k3_160 | float32 | `grad_x` | 4.96e-05 | `< 1e-4` | PASS |
| 12 | k_stride | float32 | `grad_x` | 1.34e-05 | `< 1e-4` | PASS |
| 13 | k_dilate | float32 | `grad_x` | 5.90e-06 | `< 1e-4` | PASS |
| 14 | k_asym | float32 | `grad_x` | 4.17e-06 | `< 1e-4` | PASS |
| 15 | k_replicate | float32 | `grad_x` | 9.30e-06 | `< 1e-4` | PASS |

### 边界与异常场景

`groups!=1` 和长度不是 1 或 3 的 `stride` / `padding` / `dilation` 抛 `ValueError`，不计入通过率。公开参数检查 3/3 通过。空张量、非连续输入和非法数据类型未纳入这 15 个官方 shape。约定仍是 `float32`、`NCDHW`、`groups=1`。

## 4. 性能结果

前向时延。标杆是同一张 NPU 上拆开的 `F.conv3d` + `F.gelu(approximate="tanh")`。官方入口交替测量原生和融合前向，分别取中位数再计算加速比。这组数字是前向，不含反向里的重计算。策略为 `memory`。

| # | shape | dtype | 标杆时延 (ms) | 本算子时延 (ms) | 加速比 | 备注 |
|---|-------|-------|---------------|-----------------|--------|------|
| 1 | k3_16 | float32 | 0.421 | 0.448 | 0.94 | 一次 launch |
| 2 | k3_32 | float32 | 0.442 | 0.466 | 0.95 | 一次 launch |
| 3 | k3_24 | float32 | 0.412 | 0.432 | 0.95 | 一次 launch |
| 4 | k1_latent | float32 | 0.389 | 0.308 | 1.26 | 1×1 直写，门槛 `> 1.05` |
| 5 | k1_wide | float32 | 0.390 | 0.308 | 1.26 | 1×1 直写，门槛 `> 1.05` |
| 6 | k3_fullres_chunk | float32 | 2.363 | 2.251 | 1.05 | 分窗 |
| 7 | k3_96x192 | float32 | 5.863 | 5.961 | 0.98 | 沿 D 切块 |
| 8 | k3_128x160 | float32 | 5.716 | 6.543 | 0.87 | 沿 D 切块 |
| 9 | k3_64x256 | float32 | 4.645 | 5.172 | 0.90 | 沿 D 切块 |
| 10 | k3_n2_112 | float32 | 6.107 | 6.778 | 0.90 | 沿 D 切块 |
| 11 | k3_160 | float32 | 13.679 | 14.127 | 0.97 | 沿 D 切块 |
| 12 | k_stride | float32 | 0.380 | 0.430 | 0.88 | stride `(2,1,1)` |
| 13 | k_dilate | float32 | 0.377 | 0.425 | 0.89 | dilation `(2,1,1)` |
| 14 | k_asym | float32 | 0.378 | 0.429 | 0.88 | 非对称核 |
| 15 | k_replicate | float32 | 0.464 | 0.539 | 0.86 | Python 先 pad |

两条 1×1 直写的加速比是 `1.26` 和 `1.26`，都大于 1.05。五组大切块 shape 的前向是标杆的 0.87～0.98 倍。验收不要求这五组更快。相对同卡 master，这五组前向都更快：`k3_96x192` `8.785→5.961 ms`，`k3_128x160` `7.969→6.543 ms`，`k3_64x256` `5.353→5.172 ms`，`k3_n2_112` `7.974→6.778 ms`，`k3_160` `19.624→14.127 ms`。

`policy="speed"` 在 A2 上精度通过，但 `k1_latent` / `k1_wide` 约为 `0.84x`，未过 `1.05` 门槛。默认路径仍是 `memory`。

## 5. 显存

前向峰值是调用期间 `max_memory_allocated`，含已经活着的输入。持有量是带梯度的前向返回后、反向开始前，相对调用前多出来的显存。融合路径不保留 conv 与 GELU 之间的预激活，所以持有量大约少一整份输出。

| shape | 激活 (MB) | 前向峰值标杆 | 前向峰值本算子 | 持有标杆 | 持有本算子 | 持有少掉 |
|-------|-----------|--------------|----------------|----------|------------|----------|
| k3_16 | 0.5 | 17.6 | 17.6 | 1.0 | 0.5 | 0.5 |
| k3_32 | 8.0 | 48.2 | 48.2 | 16.0 | 8.0 | 8.0 |
| k3_24 | 0.6 | 19.1 | 19.1 | 1.3 | 0.7 | 0.7 |
| k1_latent | 4.0 | 22.0 | 22.0 | 8.0 | 4.0 | 4.0 |
| k1_wide | 2.0 | 22.0 | 22.0 | 4.0 | 2.0 | 2.0 |
| k3_fullres_chunk | 160.0 | 656.2 | 656.2 | 320.0 | 160.0 | 160.0 |
| k3_96x192 | 432.0 | 1744.2 | 1332.1 | 864.0 | 432.0 | 432.0 |
| k3_128x160 | 400.0 | 1616.2 | 980.1 | 800.0 | 400.0 | 400.0 |
| k3_64x256 | 512.0 | 1552.1 | 992.1 | 1024.0 | 512.0 | 512.0 |
| k3_n2_112 | 700.0 | 2116.1 | 1304.6 | 1400.0 | 700.0 | 700.0 |
| k3_160 | 1000.0 | 4016.2 | 2342.7 | 2000.0 | 1000.0 | 1000.0 |
| k_stride | <0.1 | 16.0 | 16.0 | <0.1 | <0.1 | 0 |
| k_dilate | <0.1 | 16.0 | 16.0 | <0.1 | <0.1 | 0 |
| k_asym | <0.1 | 16.0 | 16.0 | <0.1 | <0.1 | 0 |
| k_replicate | <0.1 | 16.0 | 16.0 | <0.1 | <0.1 | 0 |

输出不超过一次算完的体积时，前向峰值与标杆相同，持有量少一份激活。五组切块 shape 的前向峰值也更低：`160³` 从 4016.2 MB 降到 2342.7 MB，持有量从 2000 MB 降到 1000 MB。Issue #53 写明的 `k3_160` 峰值目标是 2416 MB，本次达到。`k3_96x192` 峰值为 1332.1 MB，高于同卡 master 的 1079.1 MB，但仍低于拆开路径的 1744.2 MB。

## 6. 单元测试

| 测试项 | 命令 | 用例数 | 通过数 | 结论 |
|--------|------|--------|--------|------|
| 精度 / 性能 / 显存 | `python3 tests/ascendc/conv3d_gelu/test_conv3d_gelu_npu.py --mode all --policy memory` | 15 | 15 | PASS |
| 公开参数 | `python3 tests/ascendc/conv3d_gelu/test_conv3d_gelu_public_params.py` | 3 | 3 | PASS |
| ACLNN ST | `aclnnConv3dGeluCustom` | 6 | 6 | PASS |
| Triton CPU 回退精度 | — | — | — | 不适用，非 Triton |
| Composite-Torch CPU 精度 | — | — | — | 不适用 |

全量 `bash build.sh -u` 合计 108，通过 106。失败两项为官方 GRU runner 找不到 `conftest`，与基线相同。

## 7. 遗留问题

| # | 问题描述 | 严重程度 | 规避措施 | 计划闭环时间 |
|---|----------|----------|----------|--------------|
| 1 | 权重梯度存在 NPU 原子累加噪声 | 次要 | 按相对 L2 误差验收 dW | 未排期 |
| 2 | 空张量、非连续输入、非法数据类型未进官方 15 shape 套件 | 次要 | 调用方保持 `float32` / `NCDHW` / `groups=1` | 未排期 |
| 3 | A2 上 `policy="speed"` 的 1×1 加速比未过 `1.05` | 次要 | 默认使用 `memory`；`speed` 目前只作为 A3 可选路径 | 未排期 |
| 4 | 未识别平台仍保留首次 launch 预热 | 次要 | A2、A3 已关闭该预热；换 CANN 后需重测首次结果 | 未排期 |

没有严重或主要遗留。

## 8. 结论

- [x] 精度达标，前向 15/15，输入梯度 15/15
- [x] 1×1 直写加速比 `1.26` 和 `1.26`，都大于 1.05
- [x] 五组切块 shape 的前向峰值和前向持有量都低于拆开路径
- [x] `k3_160` 持有量 `2000→1000 MB`，峰值 `4016.2→2342.7 MB`

总体结论：**通过**。精度、默认 `memory` 策略的 1×1 加速比和切块显存达标。
