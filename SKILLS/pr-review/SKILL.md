---
name: pr-review
description: >-
  Review oil-gas-ops-prospect pull requests for issue links, 910B precision,
  performance, memory, and existing-operator regressions. Use when the user
  asks to 检视 PR, review a pull request, decide whether it can merge, or
  check AscendC, Triton-Ascend, or Composite-Torch changes.
---

# PR 检视

检视 `cann/oil-gas-ops-prospect` 的开启 PR。结论用简体中文写到该 PR 评论下，并明确能否合入。不评论 `/lgtm` 或 `/approve`，除非用户明确要求。评论和提交说明不署名生成工具。

规范来源：`CONTRIBUTING.md`、`docs/zh/develop/operator_development_guide.md`、`docs/zh/develop/precision_acceptance_template.md`。

## 流程

1. 读 PR 标题、描述、改动文件和 `/pulls/{编号}/issues`。
2. 判断类型：新算子、缺陷修复、设计文档、CI 或构建。新算子再判断后端。
3. 会改运行时的 PR，在真实 910B 上全量安装后回归现有能力，并测本 PR 声称的精度、性能、显存。
4. 先记录当前 `community/master` 的基线。与基线相同的失败不记成该 PR 的回归。
5. 按文末模板发评论。同一算子有多份 PR 时，每份都写对照关系和唯一候选。

## 公共规则

- **Issue。** 以 `/pulls/{编号}/issues` 为准。章节号和其他仓库编号不算关联。新增算子、新增接口、修改调用约定、改动构建或 CI，没有本仓 Issue 就不能合入。简单缺陷修复也要核对；没有关联时不单独否决，评论里建议补上。缺陷用 `Bug-Report`，新算子和优化用 `Requirement`。
- **合入前提。** 能干净合入当前 master，不能是草稿。标题和描述说明改什么、为什么。已签署 CLA。新增源文件带 Apache 2.0 许可证头，C++ 符合仓内格式。
- **保住现有算子。** 文本能合并不够。PR head 落后于 master 时，不能只在旧树上回归。合入后的安装清单必须仍含 master 已有算子。
- **现有能力。** 全量 `bash build.sh --install` 后再跑 ST、example、精度、性能、Composite 和 Triton。部分 `--ops` 安装不能代替全量回归。现有算子多失败一项就不能合入。与基线相同的失败先复跑；复跑通过后不记回归。基线上没有的超差，复跑仍失败才算回归。
- **910B。** 声称的 NPU 精度、性能、显存必须在真实 910B 上验证。CPU 模拟和作者自述不算。精度报告按模板提交，通过率 100%，并写峰值显存。严重或主要问题未关闭不能合入。
- **官方入口。** `scripts/run_tests.py` 会传 `--mode precision|perf`。脚本不接受或忽略 `--mode`、收集到 0 个测试、或在未达门槛时仍返回 0，都不算通过。
- **性能门槛。** 社区任务书规定 H100 逐案不低于 0.3 倍时，使用仓内冻结的逐案 CSV，低于 0.3 必须非 0 退出。没有任务书的 Triton、Composite 不套用 0.3 倍，改为相对 PyTorch 给出 910B 精度和性能。
- **共享路径。** `setup.py`、`pybind_extensions.py`、`local_pkg.py`、`build.sh`、`config.py`、公共 `conftest.py`、`og_aclnn_decls.h` 会影响全部现有算子。新算子自身通过不能抵消这类改动。
- **对外接口。** 公开名用蛇形，不加 `npu_` 前缀。函数式 API 走 `autograd.Function.apply`。对外语义、约束或支持矩阵变更时，`docs/zh` 与 `docs/en` 的 `op_list`、`api_list` 成对更新。支持矩阵只写已验证范围。
- **数值与资源。** 覆盖 autograd、混合 dtype、高维、非连续、空输入和错误 device。启动前校验 dtype、device、shape。`.contiguous()` 的临时张量在调用期间不能析构。`aclTensor` 要释放。流同步返回值要检查。
- **一份实现。** 同一算子或同一 Issue 只合入一份 PR。
- **CI。** 编译、静态检查、UT 通过。门禁失败、合规失败或 AI 声明不合规，不建议合入。优化 PR 给出优化前后的性能对比。

当前基线里先复确认、不直接记回归的项：`example_conv3d_gelu`、`conv3d_gelu_precision` 的已知抖动，以及官方 GRU runner 因工作目录找不到 `conftest` 失败。基线提交变了就重跑，不沿用旧数字。

## 按改动类型

| 类型 | 额外要求 |
| --- | --- |
| 新算子 | 先选后端，套对应交付清单。没有本仓 Issue 不能合入 |
| 缺陷修复 | 核对 `Bug-Report`。写明 shape、dtype、调用方式、CANN、SOC、`torch` / `torch_npu` 版本、期望值和实际误差。回归该算子和相邻算子 |
| 设计文档 | 没有实现和 910B 证据不能单独合入。文档中的数字要能在真机复核，并关联本仓 Issue |
| CI 或构建 | 必须关联 Issue，并确认原有门禁仍然有效 |

## AscendC

交付 `ascendc/operators/<op>/`、`manifest.tsv` 一行、host、kernel、`tiling_core.h`、`tiling_impl.h`、pybind、aclnn 绑定、ophost UT、ST、example，并登记 `tests/suites.json`。

- 平台无关切分放在 `tiling_core.h`，UT 直接驱动。`GetCoreNumAiv()==0` 必须失败或有明确兜底，并由 UT 覆盖。每个元素恰好被一个 AIV 处理一次。
- 向量计算按 64 元素对齐，写出按原始长度，禁止越界。UB 按 32B 规划。
- 默认 `IMPL=torch`，并有独立 PyTorch 参考。`IMPL=auto` 或没有 torch 回退，不算完成交付。
- 任务书有 H100 0.3 倍要求时按公共规则判定。
- 新增 SOC 写入 `SUPPORTED_SOC_VERSIONS` 和 OpDef，并在该 SOC 上完成精度验收。

## Triton-Ascend

不要求 tiling、aclnn ST 和 example。

- 交付 `triton-ascend/<family>/` 的 kernel、autograd 和语义一致的 PyTorch 回退，以及 `tests/triton/<family>/` 的 CPU 回退测试。
- `setup.py` 登记为 `oil_gas_ops_prospect.<算子名>`，不再套 `triton` 或 `ascendc` 二级包。
- 新 kernel 分支被 `triton-ascend/tools/aot_compile_check.py` 覆盖。
- 910B 上相对 PyTorch 给出精度和性能。没有任务书时不套 H100 0.3 倍。

## Composite-Torch

只组合现有 torch 算子，不依赖自定义 kernel 或扩展。需要 kernel 时改走 AscendC 或 Triton。

- 交付 `composite-torch/<family>/`、`tests/composite/<family>/`，并在 `setup.py` 登记。
- CPU 语义用 `bash build.sh -u --composite`。
- NPU 只验收 `op_list` 写明的支持矩阵。重点看广播、高维、混合 dtype、反向和视图。

## 结论

- **建议合入**：公共规则通过，后端交付齐全，910B 通过，现有能力无新增失败。
- **建议作为该算子的唯一候选**：交付和 910B 通过，但还有竞争 PR。
- **有条件建议合入**：主路径通过，残留项不改变数值结果，并写明合入前要补什么。
- **暂不合入**：缺 Issue、缺交付件、官方测试假通过、性能未过对应门槛、共享路径未证明无影响，或现有能力出现新的失败。

UB 具体容量上限和流水是否双缓冲，留在 AscendC 实现审查里，不先写成所有 PR 的数字否决项。

## 评论模板

```markdown
## 检视结论：<建议合入 | 建议作为 `<op>` 的唯一候选 | 有条件建议合入 | 暂不合入>

<类型、后端、相对 master 是否冲突、关联的本仓 Issue。同一算子的其他 PR。>

### 910B 上板
- 全量安装与本 PR 受影响套件。
- 精度、性能、显存的实测数字。官方入口若未真正执行，写明直接复跑结果。
- 全量现有能力回归：合计、通过、失败。失败项对照 master 基线。

### 合入前必须处理
- <没有则写「无」。>

对照基线：community/master `<sha>`，910B。master 全量回归 `pass=<n> fail=<n>`。
```
