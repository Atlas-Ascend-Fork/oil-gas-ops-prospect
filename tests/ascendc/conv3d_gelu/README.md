# Conv3DGelu 测试（conv3d + GELU 融合）

对 `Conv3DGelu`（cube 做 conv3d，vector 做 tanh 近似 GELU）做 NPU 对比。
用例形状沿用原 `oil_gas_ops` 的 conv3d_gelu 测试，并加上 FDPOT 里常见的 1×1 和 128×256×256 整网一步。

真值是 **CPU float32** 的 `F.gelu(F.conv3d(...), approximate="tanh")`，并且把
`torch_npu.npu.conv.allow_hf32` 关掉。NPU 上 `nn.GELU` / `F.gelu` 实际执行的就是这条 tanh 近似，
和 CPU `F.gelu(approximate="tanh")` 一致。CPU `nn.GELU()` 默认是 erf，不是本算子的对照基准。

- **精度**：前向相对 CPU float32 的最大绝对误差除以参考最大幅值须小于 1e-5。反向与同卡关闭 HF32 的原生计算比较，输入梯度最大绝对误差、权重和偏置梯度各自的相对 L2 误差均须小于 1e-4。
- **性能**：k1_latent 和 k1_wide 两个用例的前向加速比均须大于 1.05。
- **显存**：前向返回后不再持有 conv 与 GELU 之间的预激活，持有量至少少掉该激活的 40%。`(2,32,160³)` 的前向峰值还要比拆开路径至少再低该激活的 40%，因为整幅私有格式缓冲不再分配。

## 默认显存策略

`y = gelu_tanh(conv3d(x, weight, bias))`，float32，groups=1。

1. **1×1、stride=1、padding=0、dilation=1、groups=1**：各通道宽度均走 NCDHW 直写，在输出上原地做 GELU。
2. **其余卷积**：每个样本的输出不超过 256 MiB 时一次计算。更大时按深度分块，基础块取约 48 MiB 且至少 8 层，再尝试增至总深度的八分之一（向上取整，增大部分受每样本 128 MiB 限制）。可用 `OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK` 指定层数，非正数表示整幅。
3. **反向**：不保存预激活。小体积一次重算 conv3d、做 GELU 反向再做 conv3d 反向。大体积按深度分块或逐样本计算，前向和反向独立选取窗口。A3 实测形状的例外及性能策略见下文。

GELU 公式与 `F.gelu(approximate="tanh")` 一致：

```text
gelu(x) = x / (1 + exp(-1.5957691216057308 * (x + 0.044715 * x^3)))
```

Python API：[`ascendc/pybind/conv3d_gelu.py`](../../../ascendc/pybind/conv3d_gelu.py)。
绑定：[`ascendc/pybind/csrc/conv3d_gelu/bindings.cpp`](../../../ascendc/pybind/csrc/conv3d_gelu/bindings.cpp)。
aclnn：`aclnnConv3dGeluCustom`（NCDHW 入口，内部 TransData）。

## 前置条件

1. OPP 包已构建，默认路径 `output/910b/cann9.0.0/cann-910b-oil-gas-ops_*.run`：

   ```bash
   bash ascendc/build.sh --pkg -v 910b --ops conv3d_gelu conv3d_gelu_grad
   ```

2. 测试需要真实 NPU，以及 `torch`、`torch_npu`。

## 运行

```bash
cd tests/ascendc/conv3d_gelu
bash run_test.sh
```

`run_test.sh`：安装 OPP（若产物存在）→ 必要时编译 `conv3d_gelu_npu` → 跑单算子测试和整网一步。

ophost 路径选择单测：`tests/ut/op_host/conv3d_gelu/test_conv3d_gelu_tiling.cpp`（`bash build.sh -u --ophost`）。
aclnn ST：`tests/st/aclnnConv3dGeluCustom/`（`bash build.sh -u --st --ops=conv3d_gelu`）。
aclnn 样例：`examples/aclnn/conv3d_gelu/`。

## 覆盖 shape

| 名称 | batch | in_c | D×H×W | out_c | kernel | pad | bias | 来源 |
|------|------|------|-------|-------|--------|-----|------|------|
| k3_16 | 1 | 16 | 16³ | 32 | 3 | 1 | 有 | 原仓 |
| k3_32 | 2 | 32 | 32³ | 32 | 3 | 1 | 有 | 原仓 |
| k3_24 | 1 | 8 | 24³ | 16 | 3 | 0 | 无 | 原仓 |
| k1_latent | 1 | 32 | 16×32×32 | 64 | 1 | 0 | 有 | FDPOT |
| k1_wide | 1 | 128 | 8×32×32 | 64 | 1 | 0 | 有 | FDPOT |
| k3_fullres_chunk | 1 | 32 | 80×128×128 | 32 | 3 | 1 | 有 | FDPOT 全分辨率块 |
| k3_96x192 | 1 | 32 | 96×192×192 | 32 | 3 | 1 | 有 | 切块 |
| k3_128x160 | 1 | 32 | 128×160×160 | 32 | 3 | 1 | 有 | 切块 |
| k3_64x256 | 1 | 16 | 64×256×256 | 32 | 3 | 1 | 有 | 切块 |
| k3_n2_112 | 2 | 16 | 112×160×160 | 32 | 3 | 1 | 有 | 切块 |
| k3_160 | 2 | 32 | 160³ | 32 | 3 | 1 | 有 | 原仓必测 |
| k_stride | 1 | 4 | 6×8×8 | 4 | 3 | `(1,1,0)`，stride `(2,1,1)` | 有 | 不等 stride / pad |
| k_dilate | 1 | 4 | 8×6×6 | 4 | `(3,1,1)` | `(2,0,0)`，dilation `(2,1,1)` | 无 | dilation |
| k_asym | 1 | 4 | 5×7×6 | 4 | `(1,3,1)` | `(0,1,0)`，stride `(1,1,2)` | 有 | 非对称核 |
| k_replicate | 1 | 4 | 4×6×6 | 4 | 3 | 1，`padding_mode=replicate` | 无 | Python 先 pad |

整网：`test_fdpot_train_128.py`，空间 `(128, 256, 256)`、pml=16，融合网络里 kernel 为 1 或 3 且 groups=1 的 Conv3d+GELU。要求 encoder 相对误差 `< 1e-5`，并且前向持有显存、前向峰值、整步峰值都低于未融合路径。

退出码跟 `--mode` 走。`--mode precision` 只看精度：达标 `0`，失败 `1`。`--mode perf` 检查两项 1×1 加速比，通过返回 `0`，未达标返回 `2`。默认 `--mode all` 同时看精度、1×1 加速比和显存：都达标为 `0`，否则 `2`。NPU 不可用为 `1`。`ACLNN_CACHE_LIMIT=0` 要在启动 Python 之前设置。

按[精度验收报告模板](../../../docs/zh/develop/precision_acceptance_template.md)填写的 2026-12-30 910B2 复测结果：

- [精度与性能报告](report/precision_acceptance_report.md)
- [Precision and performance report](report/precision_acceptance_report_en.md)

## A2 默认策略验收

在 910B2 上安装对应的 910B OPP 和 pybind 扩展，从仓库根目录执行。`--mode all` 会检查相对拆开路径的显存降幅。另须核对 `k3_160` 的 `cusPeak` 不超过 2416，`cusHeld` 从 2000 降至 1000。脚本的 MB 按 2²⁰ 字节计算。

```bash
export ACLNN_CACHE_LIMIT=0 OIL_GAS_OPS_SOC_VERSION=910b
unset OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK OIL_GAS_OPS_CONV3D_GELU_BWD_MB OIL_GAS_OPS_CONV3D_GELU_SPLIT_BATCH
python3 tests/ascendc/conv3d_gelu/test_conv3d_gelu_public_params.py
python3 tests/ascendc/conv3d_gelu/test_conv3d_gelu_npu.py --mode all --policy memory
```

## A3 分块扫描

在同一环境加载自定义算子和 pybind 扩展后运行以下命令。

```bash
python3 tests/ascendc/conv3d_gelu/bench_depth_windows.py --cases 96x192 128x160 64x256 n2_112 160 --windows 12 16 20 24 32 0
```

脚本自动加入默认窗口和原生基线（planes 为 null），0 表示整幅。每组复用同一输入和上游梯度，输出 JSON 行，分别记录前向和完整训练步的耗时、相对调用前的峰值显存增量及相对原生 NPU 的误差。任何窗口未达精度要求都会导致最终退出码非零。正式验收仍使用 test_conv3d_gelu_npu.py 的 CPU 前向对照。见 [A3 实测记录](../../reports/conv3d_gelu_a3.md)。

前向和反向都在直接调用 ACLNN 前提交当前流上等待派发的 PyTorch 任务，A2 与 A3 都不再为新形状重复启动算子。未识别平台仍保留预热。A2 的 N=1、3×3×3 形状保留深度双流和 halo。A3 新增的 64×256² 四窗收集、六窗 dZ 复用和 dX 直接写回未对 A2 启用。A2 的 `(1,32,96,192,192)` 前向窗口为 24 层，`(2,16,112,160,160)` 前向窗口为 12 层；`(2,32,160,160,160)` 前向按深度双流、反向按样本双流计算。A2 仅对 `(1,32,96,192,192)` 和 `(2,32,160,160,160)` 打开窗口直写；其余窗口直写和按样本整幅计算仍只在 A3 打开。性能验收交替测量原生和融合前向各五组，分别取中位数再计算加速比。

仅对比默认策略和整幅时使用 `--windows 0`。扫描脚本还会测试指定的非默认窗口。160³ 的 12、16、24 层实验中曾出现 dx 超限，避免直接把其他形状的最佳窗口用于 160³。

## A3 双策略实验

[双策略验收记录](../../reports/conv3d_gelu_a3_dual.md)

默认 `policy="memory"` 在反向重算卷积输出。A3 沿深度切分 dX 时，窗口从相邻层读取所需的 dZ，dW 和 db 仅归约本窗负责的位置，最后合并两条流的结果。下表按 3³ 卷积、32 输出通道、步长和膨胀及填充均为 1、未指定窗口或预算的 A3 默认配置列出双样本调度。

| A3 输入 (N,C,D,H,W) | 前向 | 反向 |
|---|---|---|
| `(2,16,112,160,160)` | 窗口直写可用时，每条流处理一个样本，按 5×20+12 分窗 | 直写可用、输入连续且需要 dX 时，每条流处理一个样本，按 45+22+45 分窗。否则逐样本整幅重算 |
| `(2,32,160,160,160)` | 每条流处理一个样本，每窗 12 层，末窗 4 层 | 逐样本整幅重算 |

设置 `OIL_GAS_OPS_CONV3D_GELU_BWD_MB` 可指定反向预算并关闭双流。对照双样本整幅前向时，可设置 `OIL_GAS_OPS_CONV3D_GELU_SPLIT_BATCH=1`。显式窗口和预算优先。

`policy="speed"` 使用 PyTorch NPU 卷积并保留 FP32 预激活。偏置需要梯度时使用 Triton-Ascend，一次读取计算 GELU 梯度和分块偏置和，再合并偏置梯度。卷积反向开始前释放预激活。通道内空间元素数无法整除 2048 等情况走原生 GELU 反向和归约。无偏置或偏置不求导时直接使用原生卷积和 GELU。A3 的性能对照使用 FP32 一阶训练，要求 `torch_npu.npu.conv.allow_hf32 = False`，建议使用 Triton-Ascend 3.2.1。性能版保留的显存与普通训练相当。A2 的 `speed` 通过精度检查，但两项 1×1 性能未达标，A2 默认验收使用 `memory`。

显存版使用新增的 aclnnConv3dGeluGradWindowGetWorkspaceSize，需同时更新 OPP 和 pybind 扩展。在已加载对应版本的环境中，从仓库根目录执行以下命令。不要同时设置窗口覆盖或分批直写开关。

```bash
export ACLNN_CACHE_LIMIT=0 OIL_GAS_OPS_SOC_VERSION=910c
unset OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK OIL_GAS_OPS_CONV3D_GELU_BWD_MB OIL_GAS_OPS_CONV3D_GELU_SPLIT_BATCH
python3 tests/ascendc/conv3d_gelu/test_conv3d_gelu_npu.py --mode all --policy memory
python3 tests/ascendc/conv3d_gelu/test_conv3d_gelu_npu.py --mode precision --policy speed
python3 tests/ascendc/conv3d_gelu/check_window_gradients.py
python3 tests/ascendc/conv3d_gelu/bench_policies.py --precision-seeds 0 1 2 3 4 5 6 7 8 9 10 19 20 21 22 23 24 25 26 27 28 29 30 31 32
python3 tests/ascendc/conv3d_gelu/bench_policies.py --seed 0 --rounds 5 --check-performance
python3 tests/ascendc/conv3d_gelu/bench_policies.py --seed 19 --rounds 5 --check-performance
```

`--check-performance` 分别用非重入 PyTorch checkpoint 与普通 PyTorch 训练作为基线。两种策略均检查训练步耗时、精度、前向持有量和前向及训练的峰值分配增量。显存版要求两个峰值更低，性能版要求不增加。单独的前向耗时及缓存分配器预留量另行输出，不计入训练步达标判定。此检查只判断是否追平基线，不能证明有大幅提速。

### A3 固定窗口执行计划

对于 (1,16,64,256,256) 的 FP32 显存策略，带偏置的连续输入可以复用 8 层输出的卷积计划。完整梯度的六个反向窗口按形状、halo、复用宽度和深度偏移区分。每个主机线程最多保留两个前向和六个反向计划，并区分设备和流。命中时重新绑定全部张量的地址，分配当次调用的工作区。非连续深度视图使用底层分配的首地址，描述符负责应用偏移。全局 ACLNN_CACHE_LIMIT 仍为 0。

使用此路径需重新编译 pybind。旧扩展回退到 PyTorch 前向卷积。A2 保留原来的调度。check_window_store.py 会保留旧结果，切换地址、形状和流后检查结果是否被改写。

### A3 前向窗口直写

在 [五个实测输入形状](../../reports/conv3d_gelu_a3_window.md) 上，默认显存策略使用原生分块 Conv3d 和 Triton-Ascend 的 GELU 直写。反向仍使用 ACLNN 重计算。输入为 (1,16,64,256,256) 且连续时，每条流一次收集四个窗口，每窗 8 层和两侧各 1 层，越界处补零。卷积仍逐窗执行。相对逐窗收集，每条流的输入暂存从 40 MiB 增至 160 MiB。GELU 内核按完整输出的通道跨度写入目标切片。不会保留预激活。

对输入 `(2,16,112,160,160)`，前向每条流负责一个样本，按 20 层分窗，末窗 12 层。GELU 写回从 28 次降为 12 次。连续输入需要 dX 时，反向两条流分别处理两个样本，各自按 45、22、45 层分窗。计入边界后每个样本重算 46、24、46 层。各窗的 dW 和 db 只归约有效层。

当 A3 扩展和 OPP 均支持 dZ 复用时，`(1,16,64,256,256)` 的默认显存策略把 dX 分成六个窗口。深度采用左闭右开区间。

| 流 | dX 写入区间 | 新算的 z、dZ | 复用的 dZ |
|---|---|---|---|
| 工作流 | [21,31) | [20,32) | 无 |
| 工作流 | [9,21) | [8,20) | [20,22) |
| 工作流 | [0,9) | [0,8) | [8,10) |
| 主流 | [57,64) | [56,64) | 无 |
| 主流 | [45,57) | [44,56) | [56,58) |
| 主流 | [31,45) | [32,44) | [30,32) 和 [44,46) |

同流逆序计算时，把上一窗口前两层 dZ 移至本窗口末尾。跨流只在工作流第一窗发出事件，主流最后一窗等该事件后使用 [30,32)。缓存是单次反向内的 FP32 私有格式缓冲，按整层复制，前向不保留 z。重算卷积只读新算区间及所需输入边界。dX 仍使用完整 dZ 窗口，dW 和 db 的归约仅覆盖本窗有效位置。手动指定窗口或反向预算时不使用该排布。

在支持窗口目标地址的新扩展中，连续、普通格式的上游梯度可以直接传入切片描述符。对于按深度切分的 NCDHW 张量，通道跨度仍为 64×256×256 个 FP32 元素，窗口偏移为起始深度×256×256。ACLNN 在工作区内按需整理 dY，格式转换后可回收临时空间。对于 64×256² 的六个反向窗口，中间四窗直接写入最终 dX 切片。首尾两窗分别只写 9 层和 7 层，先输出紧凑的 dX，再由 Triton 写回。连续输入的首尾窗用同一套 Triton 内核收集输入并补零，分别生成 12 层和 10 层输入。跨流共享的两层在主流等待事件并复制完毕后即可释放，无需保留至最后一次卷积结束。非连续的上游梯度或缺少目标地址参数的旧扩展沿用原有分窗写回。

若只有有效 dX 接口可用，先向工作流提交前 31 层的窗口（执行顺序为 10、10、11），主流处理余下 33 层（7、10、10、6）。两条流都沿深度逆序执行，工作流最后补前边界，主流最先补后边界。计入相邻层后，工作流依次重算 12、12、12 层，主流依次重算 8、12、12、8 层。各自直接写入不相交的 dX 区间。

上述双样本和三个单样本实测形状的反向计算保留相邻层以覆盖边界梯度。新版 OPP 与扩展对反向输入梯度卷积使用有效区间的形状，并将深度方向两端的填充设为 `1 + left` 和 `1 + right`，其中 left、right 为两侧相邻层数（0 或 1）。因此只计算有效 dX 并将其从 NDC1HWC0 转换到 NCDHW，无需计算再裁剪。旧扩展或旧 OPP 仍传回完整窗口。写回时跳过两侧多算的层，按源和目标各自的通道跨度直接写入最终 dX。只有连续、普通物理格式的梯度走该内核，其他布局保留切片复制。dW 和 db 的归约范围不变。

该路径要求 A3、FP32、卷积核 3³、32 个输出通道、步长/填充/膨胀均为 1、关闭 HF32 和自动混合精度，实测 Triton-Ascend 3.2.1。无 Triton 时显存版保留原 AscendC 路径。手动指定窗口或预算也会走原路径。性能策略的依赖不变。

以下命令仅用于安装了 Triton-Ascend 的 A3。A2 上 64×256² 未启用窗口直写，不运行 `check_window_store.py`。该脚本检查每个窗口与显式切片补零的逐元素一致性、非零偏移写入及未写区域、无偏置和非连续输入。

```bash
export ACLNN_CACHE_LIMIT=0 OIL_GAS_OPS_SOC_VERSION=910c
unset OIL_GAS_OPS_CONV3D_GELU_DEPTH_CHUNK OIL_GAS_OPS_CONV3D_GELU_BWD_MB OIL_GAS_OPS_CONV3D_GELU_SPLIT_BATCH
python3 tests/ascendc/conv3d_gelu/check_window_store.py
python3 tests/ascendc/conv3d_gelu/bench_policies.py --seed 0 --rounds 7 --check-performance
python3 tests/ascendc/conv3d_gelu/bench_policies.py --seed 19 --rounds 7 --check-performance
```
