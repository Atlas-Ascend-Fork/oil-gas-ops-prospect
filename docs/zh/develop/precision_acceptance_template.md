# 精度验收与性能验证报告模板

简体中文 | [English](../../en/develop/precision_acceptance_template.md)

新增或修改算子的 PR 需在描述中附上本报告。每个新增或修改的算子单独成节，按支持的卡型、后端和方向填写。说明不适用的原因。跳过的必测项计入应测数并标为未验证。

精度标准参见[生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。

---

## 1. 基本信息

| 项 | 内容 |
|----|------|
| 算子名 / OpType | |
| 后端 | AscendC / Triton-Ascend / Composite-Torch |
| 关联 Issue | #  |
| CANN 版本 | |
| SoC 型号 | |
| 驱动 / 固件版本 | |
| `torch` / `torch_npu` 版本 | |
| 测试执行人 | |
| 测试日期 | |

复现命令、提交号及日志链接：

## 2. 标杆实现

说明用什么作为精度基准，以及基准运行在什么设备上。

| 项 | 内容 |
|----|------|
| 标杆实现 | 例：等价的 PyTorch 表达式 |
| 标杆设备 | 例：CPU float64 / NPU float32 |
| 对比方式 | 例：相对误差 `max(\|a-b\|) / max(\|b\|)` |

## 3. 精度结果

按 dtype 与 shape 组合逐项填写。**通过率必须为 100%**。

### 正向

| # | shape | dtype | format | 相对误差 | 阈值 | 结论 |
|---|-------|-------|--------|----------|------|------|
| 1 | | | | | | PASS / FAIL |
| 2 | | | | | | |

### 反向（如算子支持 autograd）

| # | shape | dtype | 输出 | 相对误差 | 阈值 | 结论 |
|---|-------|-------|------|----------|------|------|
| 1 | | | | | | PASS / FAIL |

### 边界与异常场景

| 场景 | 预期行为 | 实际行为 | 结论 |
|------|----------|----------|------|
| 空张量 | | | |
| 最小 shape | | | |
| 非对齐 shape | | | |
| 非连续张量 | | | |
| 不支持的 dtype / `norm` 等非法入参 | 抛明确异常 | | |

精度结论（通过数 / 应测数、通过率、超差或未验证项）：

## 4. 性能结果

即使 Issue 未指定目标，也须实测。列出性能标杆、设备及适用的 Issue 或任务书要求。对齐 shape 和 dtype，按标杆时延除以算子时延计算性能比。若测吞吐量，改用算子吞吐量除以标杆吞吐量。优化类 PR 另附优化前后数据。

| # | shape | dtype | 标杆时延 (ms) | 本算子时延 (ms) | 加速比 | 备注 |
|---|-------|-------|---------------|-----------------|--------|------|
| 1 | | | | | | |

测量方式说明（预热次数、迭代次数、是否同步）：

性能结论（各场景差距、必达指标是否满足）：

若 Issue 未规定该场景的性能要求，低于标杆 50% 的用例须复测。若仍低于 50%，请说明原因、适用场景及优化安排。该比例仅用于提醒，不单独阻止合入。

## 5. 显存 / 内存

记录测量方法和单位，说明峰值是否包含输入及输出。

| 项 | 标杆 | 本算子 | 差异 |
|----|------|--------|------|
| 峰值显存 (MB) | | | |

## 6. 单元测试

| 测试项 | 命令 | 用例数 | 通过数 | 结论 |
|--------|------|--------|--------|------|
| ophost tiling UT | `bash build.sh -u --ophost` | | | |
| ST | `bash build.sh -u --st --ops=<op>` | | | |
| 精度 / 性能 | `bash build.sh -u --precision --perf --ops=<op>` | | | |
| Triton CPU 回退精度 | `python3 -m pytest tests/triton/real_fft -q` | | | |
| Triton AOT 编译检查 | `python3 triton-ascend/tools/aot_compile_check.py` | | | |
| Composite-Torch CPU 精度 | `bash build.sh -u --composite` | | | |
| Composite-Torch NPU 精度 / 性能 | `python3 tests/composite/conv3d_custom/bench_conv3d_custom_perf.py --mode all`<br>`python3 tests/composite/complex_addcmul/verify_complex_addcmul.py --mode all`<br>`python3 tests/composite/complex_index_select/verify_complex_index_select.py --mode all` | | | |

要求：全量 UT 通过且日志无 ERROR。

## 7. 遗留问题

| # | 问题描述 | 严重程度 | 规避措施 | 计划闭环时间 |
|---|----------|----------|----------|--------------|
| 1 | | 严重 / 主要 / 次要 | | |

> 严重与主要问题**必须闭环**后才能合入；次要问题需给出规避措施和 Roadmap。

## 8. 结论

- [ ] 精度达标，通过率 100%
- [ ] 已报告性能对比结果，满足所有适用的必达指标
- [ ] 全量 UT 通过且日志无 ERROR
- [ ] 遗留问题已闭环或有规避措施 + Roadmap

总体结论：**通过 / 不通过**
