# Complex64Mul / Complex64MulGrad 精度与性能报告

简体中文 | [English](complex64_mul_precision_perf_en.md)

按[精度验收报告模板](../../docs/zh/develop/precision_acceptance_template.md)填写。2026-12-11 在 Ascend 910B2 上重跑精度、性能、显存、全量 ophost 和 aclnn ST。精度通过率 100%。没有设置 `ACLNN_CACHE_LIMIT`。`(4, 1024)` 和 `32³` 的前向是 0.93 倍、0.92 倍，略慢于同卡 `u * v`；`96×160×160` 前向 1.16 倍，`192×320×320` 前向 1.12 倍。反向四个 shape 都更快。

本算子是新算子，不替换仓库里已有的四路 float `ComplexMul`。`complex_mul(ur, ui, vr, vi)` 仍是拆开的实部、虚部。本算子是 `complex64_mul(u, v) -> w`，输入输出都是交错 `complex64`，跑在 AIV 上，替换同设备的 `u * v`。

---

## 1. 基本信息

| 项 | 内容 |
|----|------|
| 算子名 / OpType | `Complex64Mul` / `Complex64MulGrad` |
| 后端 | AscendC，AIV |
| 关联 Issue | 无。对应社区 PR #22 |
| CANN 版本 | 9.0.0 |
| SoC 型号 | Ascend 910B2（OPP 按 `Ascend910B1` 编译） |
| 驱动 / 固件版本 | npu-smi 26.0.rc1 / 固件 9.0.0.0.205 |
| `torch` / `torch_npu` 版本 | 2.7.1+cpu / 2.7.1.post4 |
| 测试执行人 | 本机 QA 容器，`ASCEND_RT_VISIBLE_DEVICES=7` |
| 测试日期 | 2026-12-11 |

命令：

```bash
bash build.sh -u --ophost
bash build.sh -u --st --ops=complex64_mul,complex64_mul_grad
python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode precision
python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode perf
```

精度和性能都不设置 `ACLNN_CACHE_LIMIT`。精度脚本会设 `OIL_GAS_OPS_COMPLEX64_MUL_GUARD=1`，检查 `gu` 和 `gv` 中间 64 个复数的哨兵。

### 在算什么

```python
w = u * v
gu = gw * torch.conj(v)
gv = gw * torch.conj(u)
```

GM 上 `complex64` 是 `[r, i, r, i, ...]`。核内连续搬入后用 16×8 拆成实部、虚部平面，做 4 次乘、1 次减、1 次加，再从平面直接 16×8 合回。合回不走 DataCopy。

### 切分

按复数个数切，不对 float 个数切。

| 项 | 取值 |
|----|------|
| 对齐 | 64 个复数（一拍 SIMD / 一次 16×8） |
| 单核 UB | 192KB，留给 kernel 160KB |
| 槽位 | 队列 7 份 + u/v 平面 2 份，因子 18 |
| 单拍上限 | 2240 个复数 |
| 开核 | `min(平台 AIV 数, ceil(N / 65536))`，N 为 0 时仍给平台 AIV 数。910B2 宿主 UT 按 40 个 AIV 断言 |

不足 65536 个复数只开 1 个 AIV。`(4,1024)` 和 `32³` 都是 1 核；`96×160×160` 约 38 核；`192×320×320` 用满。

前向流水：MTE2 搬下一拍，V 算本拍（拆、乘、合回），MTE3 写上一拍。输出队列深度 2，计算缓冲只有一套。

正反向各自按线程缓存 `aclOpExecutor`，键是 device、stream、shape，命中后只改输入输出地址。已经复用的 executor 和 `aclTensor` 不销毁：析构会把 PyTorch 缓存分配器里的地址交出去。反向的 `gu`、`gv` 中间隔 64 个复数。

## 2. 标杆实现

| 项 | 内容 |
|----|------|
| 标杆实现 | 精度：`u * v`、`gw * conj(v)`、`gw * conj(u)`。性能和显存：同一张 NPU 上的 PyTorch 复数乘法 |
| 标杆设备 | 精度在 CPU `complex64`。性能、显存在 `npu:0`（物理卡 7） |
| 对比方式 | 先 `.detach().cpu()` 再 `view_as_real`。相对误差 `max(\|a-b\|) / max(\|b\|)`，阈值 `< 1e-5`。同时记录最大绝对误差 |

NPU 上直接对 complex 做 `view_as_real` 会读错布局，那种失败不是算子算错。

## 3. 精度结果

dtype 为 `complex64`，format 为 `ND`。阈值 `< 1e-5`。全部 PASS。

### 正向

| # | shape | dtype | format | 最大绝对误差 | 相对误差 | 阈值 | 结论 |
|---|-------|-------|--------|-------------:|---------:|------|------|
| 1 | `(0,)` | complex64 | ND | 0 | 0 | `< 1e-5` | PASS |
| 2 | `(2, 0, 4)` | complex64 | ND | 0 | 0 | `< 1e-5` | PASS |
| 3 | `(1,)` | complex64 | ND | 2.384e-07 | 7.222e-08 | `< 1e-5` | PASS |
| 4 | `(7,)` | complex64 | ND | 2.384e-07 | 7.621e-08 | `< 1e-5` | PASS |
| 5 | `(8,)` | complex64 | ND | 5.960e-08 | 2.121e-08 | `< 1e-5` | PASS |
| 6 | `(63,)` | complex64 | ND | 2.384e-07 | 4.762e-08 | `< 1e-5` | PASS |
| 7 | `(64,)` | complex64 | ND | 2.384e-07 | 3.243e-08 | `< 1e-5` | PASS |
| 8 | `(65,)` | complex64 | ND | 2.384e-07 | 3.654e-08 | `< 1e-5` | PASS |
| 9 | `(4, 1024)` | complex64 | ND | 4.768e-07 | 5.424e-08 | `< 1e-5` | PASS |
| 10 | `(1, 1, 32, 32, 32)` | complex64 | ND | 9.537e-07 | 9.113e-08 | `< 1e-5` | PASS |
| 11 | `(1, 1, 96, 160, 160)` | complex64 | ND | 9.537e-07 | 5.611e-08 | `< 1e-5` | PASS |
| 12 | `(1, 1, 192, 320, 320)` | complex64 | ND | 9.537e-07 | 5.506e-08 | `< 1e-5` | PASS |
| 13 | 非连续 `(8, 16)[:, ::2]` | complex64 | ND | 4.768e-07 | 7.975e-08 | `< 1e-5` | PASS |

### 反向

直接调用 `complex64_mul_backward`。`gu` 和 `gv` 中间隔 64 个复数，哨兵保持 `7-3j`。两路梯度都对 CPU `gw * conj(...)`。

| # | shape | dtype | 输出 | 最大绝对误差 | 相对误差 | 阈值 | 结论 |
|---|-------|-------|------|-------------:|---------:|------|------|
| 1 | `(0,)` | complex64 | `gu` / `gv` | 0 / 0 | 0 / 0 | `< 1e-5` | PASS |
| 2 | `(2, 0, 4)` | complex64 | `gu` / `gv` | 0 / 0 | 0 / 0 | `< 1e-5` | PASS |
| 3 | `(1,)` | complex64 | `gu` / `gv` | 2.384e-07 / 2.384e-07 | 9.525e-08 / 1.005e-07 | `< 1e-5` | PASS |
| 4 | `(7,)` | complex64 | `gu` / `gv` | 2.384e-07 / 1.192e-07 | 7.227e-08 / 6.209e-08 | `< 1e-5` | PASS |
| 5 | `(8,)` | complex64 | `gu` / `gv` | 1.192e-07 / 1.192e-07 | 5.676e-08 / 4.474e-08 | `< 1e-5` | PASS |
| 6 | `(63,)` | complex64 | `gu` / `gv` | 4.768e-07 / 2.384e-07 | 1.031e-07 / 4.807e-08 | `< 1e-5` | PASS |
| 7 | `(64,)` | complex64 | `gu` / `gv` | 4.768e-07 / 2.384e-07 | 1.080e-07 / 4.568e-08 | `< 1e-5` | PASS |
| 8 | `(65,)` | complex64 | `gu` / `gv` | 4.768e-07 / 2.384e-07 | 8.033e-08 / 3.720e-08 | `< 1e-5` | PASS |
| 9 | `(4, 1024)` | complex64 | `gu` / `gv` | 9.537e-07 / 4.768e-07 | 8.043e-08 / 5.965e-08 | `< 1e-5` | PASS |
| 10 | `(1, 1, 32, 32, 32)` | complex64 | `gu` / `gv` | 9.537e-07 / 9.537e-07 | 6.947e-08 / 7.546e-08 | `< 1e-5` | PASS |
| 11 | `(1, 1, 96, 160, 160)` | complex64 | `gu` / `gv` | 9.537e-07 / 9.537e-07 | 5.280e-08 / 6.432e-08 | `< 1e-5` | PASS |
| 12 | `(1, 1, 192, 320, 320)` | complex64 | `gu` / `gv` | 1.907e-06 / 9.537e-07 | 1.048e-07 / 5.452e-08 | `< 1e-5` | PASS |

autograd（`w.sum().backward()`）另测两组，同样低于阈值：

| # | shape | dtype | 输出 | 最大绝对误差 | 相对误差 | 阈值 | 结论 |
|---|-------|-------|------|-------------:|---------:|------|------|
| 1 | `(65,)` | complex64 | `gu` / `gv` | 2.384e-07 / 4.768e-07 | 6.296e-08 / 1.060e-07 | `< 1e-5` | PASS |
| 2 | `(4, 1024)` | complex64 | `gu` / `gv` | 4.768e-07 / 4.768e-07 | 5.435e-08 / 5.803e-08 | `< 1e-5` | PASS |

### 边界与异常场景

| 场景 | 预期行为 | 实际行为 | 结论 |
|------|----------|----------|------|
| 空张量 `(0,)`、`(2, 0, 4)` | 返回空结果，不启动核 | 误差为 0 | PASS |
| 最小 shape `(1,)` | 与 CPU 一致 | 相对误差 7.222e-08 | PASS |
| 非 64 对齐 `(7,)`、`(63,)`、`(65,)` | 尾块补齐后与 CPU 一致 | 相对误差 `< 1e-7` | PASS |
| 非连续张量 | Python 先 `contiguous()`，结果与 CPU 一致 | 相对误差 7.975e-08 | PASS |
| 同一进程交替 `(1,)` 与 `(7,)` 共 20 轮 | 不中断，相对误差 `< 1e-5` | 最大相对误差 1.128e-07 | PASS |
| shape 不一致 | 抛异常 | `RuntimeError` | PASS |
| `float32` 入参 | 抛异常 | `RuntimeError` | PASS |

## 4. 性能结果

以下数字在 `OIL_GAS_OPS_COMPLEX64_MUL_IMPL=ascendc` 下测得，调用的是扩展函数。公开入口 `complex64_mul()` 默认 `torch`（与 `complex_mul` 一致），不设 `ascendc` / `auto` 时不会走本算子。

没有设置 `ACLNN_CACHE_LIMIT`。标杆是同卡 PyTorch 在默认 aclnn 缓存下的 `u * v`。关掉这个缓存会让标杆每次重新计划，小 shape 的倍数会虚高。

同一 shape、同一张卡。预热 5 次，计时 20 次取均值，循环外 `torch.npu.synchronize()`。加速比 = 标杆耗时 / 本算子耗时。

| # | shape | dtype | 方向 | 标杆时延 (ms) | 本算子时延 (ms) | 加速比 | 备注 |
|---|-------|-------|------|---------------:|----------------:|-------:|------|
| 1 | `(4, 1024)` | complex64 | 前向 | 0.024 | 0.026 | 0.93 | 1 个 AIV，略慢于标杆 |
| 2 | `(4, 1024)` | complex64 | 反向 | 0.227 | 0.051 | 4.47 | |
| 3 | `(1, 1, 32, 32, 32)` | complex64 | 前向 | 0.024 | 0.026 | 0.92 | 1 个 AIV，略慢于标杆 |
| 4 | `(1, 1, 32, 32, 32)` | complex64 | 反向 | 0.244 | 0.049 | 5.02 | |
| 5 | `(1, 1, 96, 160, 160)` | complex64 | 前向 | 0.030 | 0.026 | 1.16 | |
| 6 | `(1, 1, 96, 160, 160)` | complex64 | 反向 | 14.410 | 0.052 | 277 | torch 复数反向本身约 14 ms |
| 7 | `(1, 1, 192, 320, 320)` | complex64 | 前向 | 0.440 | 0.393 | 1.12 | 约 1966 万复数，贴近 HBM |
| 8 | `(1, 1, 192, 320, 320)` | complex64 | 反向 | 85.217 | 0.651 | 131 | torch 复数反向本身约 85 ms |

## 5. 显存 / 内存

峰值是调用期间 `max_memory_allocated`，含已经活着的输入。

| shape | 方向 | 标杆 (MB) | 本算子 (MB) | 差异 |
|-------|------|----------:|------------:|------|
| `(4, 1024)` | 前向 | 32.1 | 32.1 | 0 |
| `(4, 1024)` | 反向 | 32.2 | 32.2 | 0 |
| `(1, 1, 192, 320, 320)` | 前向 | 632.0 | 632.0 | 0 |
| `(1, 1, 192, 320, 320)` | 反向 | 934.0 | 782.0 | 少 152 |

前向峰值与标杆相同：都要读 u、读 v、写 w。大 shape 反向少 152 MB。反向多出来的 64 个复数哨兵在 MB 这一档看不出来。

## 6. 单元测试

| 测试项 | 命令 | 用例数 | 通过数 | 结论 |
|--------|------|--------|--------|------|
| ophost tiling UT | `bash build.sh -u --ophost` | 88 | 88 | PASS。15 个 suite，日志无 ERROR。含 `ComplexMul*` |
| 精度 | `python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode precision` | 见第 3 节 | 全部 | PASS。含换 shape 20 轮和哨兵 |
| 性能 / 显存 | `python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode perf` | 4 个 shape，正反向 | 全部 | PASS。默认 aclnn 缓存 |
| ST | `bash build.sh -u --st --ops=complex64_mul,complex64_mul_grad` | 6 | 6 | PASS。前向 3，反向 3，`mismatch_ratio=0` |
| Triton / Composite | — | — | — | 不适用 |

## 7. 遗留问题

| # | 问题描述 | 严重程度 | 规避措施 | 计划闭环时间 |
|---|----------|----------|----------|--------------|
| 1 | 换 shape 时销毁 repeatable executor 会 `free(): invalid size` | 已关闭 | 按 device + stream + shape 留下 executor，不销毁。同一进程交替 `(1,)` / `(7,)` 20 轮，最大相对误差 1.128e-07 | 本 PR |
| 2 | `(4, 1024)` 与 `32³` 前向是 0.93 倍、0.92 倍。差约 0.002 ms | 次要 | 接受。默认 aclnn 缓存下标杆已经很快；大 shape 前向仍是 1.12 倍 | 未排期 |
| 3 | `(1, 1, 192, 320, 320)` 前向只有 1.12 倍。标杆已经在搬三遍 HBM | 次要 | 接受带宽上限 | 未排期 |
| 4 | 每个线程按见过的 device、stream、shape 留下 executor，进程结束才释放 | 次要 | 训练 shape 固定时只有一两只。不要在换 shape 时销毁来回收 | 未排期 |

没有严重或主要问题。第 1 条已在本 PR 关闭。全量 ophost、aclnn ST 和带哨兵的精度都已在 910B 上重跑。

## 8. 结论

- [x] 精度达标，通过率 100%
- [x] 性能满足预期：默认 aclnn 缓存下，两个大 shape 前向快于同卡 PyTorch，两个小 shape 前向约 0.92–0.93 倍；反向四个 shape 都更快。大 shape 反向约两个数量级，是 torch 复数反向本身要几十毫秒
- [x] 全量 UT 通过且日志无 ERROR。`bash build.sh -u --ophost` 为 88/88；aclnn ST 前向 3、反向 3 通过
- [x] 遗留问题均为次要

总体结论：**通过**
