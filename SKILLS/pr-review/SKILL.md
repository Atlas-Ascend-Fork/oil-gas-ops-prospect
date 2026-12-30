---
name: pr-review
description: >-
  Review oil-gas-ops-prospect pull requests against linked issue acceptance criteria, Atlas A2/A3 package isolation, per-device precision,
  performance, memory, and existing-operator regressions. Also covers engineering
  compliance: registration wiring, test collection paths, bilingual docs and
  counts, changelog, and re-review after the author addresses feedback. Use when the user
  asks to 检视 PR, review a pull request, decide whether it can merge, or
  check AscendC, Triton-Ascend, or Composite-Torch changes.
---

# PR 检视

检视 `cann/oil-gas-ops-prospect` 的开启 PR。结论用简体中文写到该 PR 评论下，并明确能否合入。不评论 `/lgtm` 或 `/approve`，除非用户明确要求。评论和提交说明不署名生成工具。

规范来源：`CONTRIBUTING.md`、`docs/zh/develop/operator_development_guide.md`、`docs/zh/develop/precision_acceptance_template.md`。

## 流程

1. 读 PR 标题、描述、改动文件和 `/pulls/{编号}/issues`。逐个读取关联 Issue 正文、已确认的验收补充评论和引用的任务书，先提取适用于本 PR 的精度与性能要求。
2. 判断类型：新算子、缺陷修复、设计文档、CI 或构建。新算子再判断后端。
3. 按「获取 PR 代码与干净基线」拿到待审净增量，再按改动类型套对应清单。
4. 按下表确定受影响的卡型和能力。运行时变更在对应真机上全量安装，回归该卡已有能力，逐算子实测精度、性能和显存，核对仓库标准、Issue 要求和 PR 声明。
5. 每种卡在相同环境分别记录当前 `community/master` 和拟合入结果。与基线相同的失败不记成该 PR 的回归。
6. 按文末模板发评论。同一算子有多份 PR 时，每份都写对照关系和唯一候选。

## 获取 PR 代码与干净基线

- 无 `gh` CLI 时，用 merge-requests ref 拉取 PR head：`git fetch <upstream> refs/merge-requests/{编号}/head:refs/remotes/pr-{编号}`。merge ref（`.../merge`）可辅助判断可合并性。
- 在干净基线上验证，不用作者分支的本地漂移状态：`git fetch <upstream> master && git worktree add --detach <dir> <upstream>/master`，在该工作区合并 PR head。需要在容器内跑 NPU 时，worktree 放到容器可访问的路径下。
- **只审净增量，但区分「分支差异」与「最终合入增量」**：先用三点 diff `git diff <upstream>/master...pr-head`（对比 merge-base）做初审；两点 diff 会把 master 新增内容整体倒退，得出错误结论。PR 早期改动可能已被 squash 进 master——此时三点 diff 仍会同时列出早期改动 A 与新增 B，直接应用补丁会报文件已存在，而实际合入相对 master 只新增 B。终审用 `git merge-tree --write-tree <master> <pr-head>` 或干净 worktree 做实际合并，比较合并结果与最新 master 的差异，以该结果为准。
- 基线在检视期间可能前进：发结论前重新 `git fetch`，同时核对 master 与 PR head 两端的 SHA——只看 merge-base 是否变化会漏掉目标分支上的更新。

## 对照 Issue 验收要求

- 按 Issue 编号、卡型、算子、前向或反向、dtype 和 shape 拆分验收项，保留原文链接、比较符、单位、必达要求或建议目标。PR 未提及的适用要求也要核对。分期交付时注明本期范围的依据。
- 精度记录参考实现、误差指标、容差（如 rtol、atol）、统计方式及通过率。性能记录基准设备和实现、耗时或吞吐量、加速比方向、预热与计时方式、逐例或汇总口径。按相同条件给出实测值和日志依据。
- Issue 验收和 master 回归分别判定。如要求逐例达到 H100 的 0.3 倍，须逐例对照对应的 H100 数据。平均值、相对 PyTorch 的加速比或 master 无回归均不能替代该要求。
- 精度和性能分别判断。Issue 未提出要求的指标，按算子自身的测试用例、参考实现和适用的仓库规范执行，在逐算子报告中给出实测结果。无需补设验收阈值，也不因缺少该项要求影响合入判断。
- 对已有要求，缺少基准、无对应设备或无法读取来源时写「未验证」并说明缺口。要求冲突或口径不明时列出来源并标「待确认」。明确的必达项未达标或未验证时，暂不建议合入。建议目标单独报告。

## 逐算子精度与性能验证

无论 Issue 是否规定指标，每个新增或修改的算子都须在 PR 描述中按 `docs/zh/develop/precision_acceptance_template.md` 提供精度和性能验证报告。多个算子可共用一份文档，逐算子分节。检视者独立复测，每个受影响算子按卡型、后端和支持的方向分别给出两项结论。缺报告或缺其中一项时，列明需补交的算子和内容。

### 精度

- 查阅 `docs/zh/develop/operator_development_guide.md` 的精度条款、其引用的生态算子开源精度标准及对应算子测试，核对适用的误差公式、参考精度和阈值。Issue 有额外要求时两者均须满足。测试脚本放宽容差时按标准复核，不能仅凭退出码判定。
- 按 dtype、shape、format 和输出记录实测误差及限值，覆盖边界和异常用例。列出通过数、应测数、通过率和超差或漏测明细。适用用例全部通过且通过率为 100% 才判精度通过。跳过或未执行的必测项记为未验证，不能从应测数中剔除。无适用标准时说明待确认项，不自行套用其他算子的阈值。

### 性能

- 即使没有性能门槛，也要在目标真机上测试代表性输入，覆盖典型负载和主要规模，分别测支持的前向与反向。使用该算子指定的性能标杆。未指定时优先采用同卡等价 PyTorch 实现。记录设备、实现、shape、dtype、预热、迭代、同步方式及统计量，保证工作量和计时范围一致。
- 逐例计算性能比。时延用「标杆时延 ÷ 本算子时延」，吞吐量用「本算子吞吐量 ÷ 标杆吞吐量」。按 Issue 和任务书的明确要求判定。没有硬性门槛时报告相对标杆的快慢、差距和对应场景。
- 若 Issue 对该场景没有明确性能要求，任一可比用例低于标杆的 50%（性能比 < 0.50）时，先复测。确认后在评论中点名算子、卡型、方向、输入和双方实测值，请提交者补充差距原因、适用场景及优化计划或暂不优化的理由。不得用均值掩盖慢例。该提醒单独列出，不据此直接否决合入。缺少可比数据时写明未验证原因并要求补测。

## 分卡评审与独立打包

| 变更范围 | 验证范围 |
|---|---|
| 单卡专用实现 | 在目标卡验证新增和受影响能力。核对另一类卡的清单和构建路径未变。 |
| 共享构建、选卡、注册、绑定、运行时或测试入口 | A2（910B）与 A3（910_93）分别验证。按各自交付范围回归，检查原有测试没有被过滤。 |
| 新增卡型 | 验证新卡声明支持的能力和明确拒绝的能力。原卡保留已有交付和门禁。 |

运行前检查脚本的清理和安装范围。共享容器使用独立源码目录、临时 HOME 和安装目录，避免清理其他任务的日志或替换已有 vendor。

1. 从 PR、目标分支和中英文支持矩阵列出每类卡的后端、算子、前向、反向和 autograd 范围。核对实际清单，避免新增单卡算子被另一卡的默认全量自动收录。未声明的能力标为不适用，已声明却跳过的标为未验证。
2. 同一合并版本分别从干净目录运行 `bash build.sh --soc=910b` 和 `bash build.sh --soc=910c`。验证默认探测、显式目标优先、无卡行为和越界 `--ops`。交叉编译只计构建证据。
3. 在同一工作区不清理，按 A2 → A3 和 A3 → A2 连续打包。记录每次 .run 和 wheel 的路径、校验和、算子及扩展清单。确认先前产物仍可用，编译头文件和链接库来自显式目标，安装和测试不会按全局最新时间选错包。
4. 分别检查打包和测试时的就地编译（`--build-ext`），两者都要遵循同一目标清单。确认测试收集范围与各后端支持矩阵一致。
5. 在隔离环境仅安装该卡配套的 OPP 与 wheel，核实实际加载的库、扩展和执行后端。按卡检查全量、显式子集、重复调用和不支持路径。区分真实加速、回退、跳过和失败。缺少某卡时列出未验证项，不用另一卡结果替代。

## 公共规则

- **Issue。** 以 `/pulls/{编号}/issues` 为准。章节号和其他仓库编号不算关联。新增算子、算子优化、新增接口、修改调用约定、改动构建或 CI，须先关联本仓 Issue 并讨论方案。简单缺陷修复也要核对；没有关联时不单独否决，评论里建议补上。缺陷用 `Bug-Report`，新算子和优化用 `Requirement`。
- **合入前提。** 能干净合入当前 master，不能是草稿。标题和描述说明改什么、为什么。已签署 CLA。新增源文件带 Apache 2.0 许可证头，C++ 符合仓内格式。
- **保住现有算子。** 文本能合并不够。PR head 落后于 master 时，不能只在旧树上回归。合入后的各卡安装清单必须仍含 master 在该卡已有的算子。
- **现有能力。** 每卡全量 `bash build.sh --install` 后按支持范围跑 ST、example、精度、性能、Composite 和 Triton。部分 `--ops` 安装不能代替全量回归。现有算子多失败一项就不能合入。与基线相同的失败先复跑；复跑通过后不记回归。基线上没有的超差，复跑仍失败才算回归。
- **真机。** 声称的 NPU 精度、性能、显存必须在对应卡上验证。CPU 模拟和作者自述不算。核对逐算子精度和性能报告，列出标杆及本算子的峰值显存、测量口径和差异。严重或主要问题未关闭不能合入。次要问题须记录规避措施和解决计划。
- **官方入口。** `scripts/run_tests.py` 会传 `--mode precision|perf`。脚本不接受或忽略 `--mode`、收集到 0 个测试、或在未达明确的必达门槛时仍返回 0，都不算通过。
- **性能门槛。** 社区任务书规定 H100 逐案不低于 0.3 倍时，使用仓内冻结的逐案 CSV，低于 0.3 必须非 0 退出。未明确规定该门槛时，按上文逐算子规则选择标杆。50% 提醒不要求测试脚本返回非零。
- **共享路径。** `setup.py`、`pybind_extensions.py`、`local_pkg.py`、`build.sh`、`config.py`、公共 `conftest.py`、`og_aclnn_decls.h` 会影响全部现有算子。新算子自身通过不能抵消这类改动。
- **对外接口。** 公开名用蛇形，不加 `npu_` 前缀。自定义反向的函数式 API 走 `autograd.Function.apply`。对外语义、约束或支持矩阵变更时，`docs/zh` 与 `docs/en` 的 `op_list`、`api_list` 成对更新。支持矩阵只写已验证范围。同步检查对应 README，AscendC 还须核对 `ascendc/README.md`。
- **数值与资源。** 覆盖 autograd、混合 dtype、高维、非连续、空输入和错误 device。启动前校验 dtype、device、shape。`.contiguous()` 的临时张量在调用期间不能析构。`aclTensor` 要释放。流同步返回值要检查。
- **测试落点（按测试类型列实际入口）。** 死测试指没有任何入口的用例，判定前先按下表核对：
  - CI（LLT `llt_action.yml`）：`pytest tests/triton`、`pytest tests/composite`、`pytest tests/host`（`host_report_tools_ut` 步骤）。
  - 本地 `bash build.sh -u`（`scripts/run_tests.py`）：`tests/triton`、`tests/composite`（不含 `tests/host`）。
  - `bash build.sh --install` 安装冒烟（`run_whl_smoke`）：`tests/test_oil_gas_ops_prospect_whl.py`。
  - `tests/` 根级其余 `test_*.py`：未接入上述自动化入口（仍可单独运行）。
  新建测试目录或用例时，至少接入一个入口并在 `tests/README.md` 写明属于哪类；仅接 CI 而不进 `-u` 的目录（如 `tests/host`）属「仅 CI 执行」，不算死测试，但本地全量自检覆盖不到，评审时需注明。
- **文档一致性（计数先核对各表统计口径）。** README 接口表按「常用接口」口径列出（表前声明完整清单见 `op_list`），不必与 `op_list` 行数一致——总数相同也可能覆盖不同算子，按后端和名称逐项核对：AscendC 的 `ascendc/operators/` 目录名对照 `manifest.tsv` 目录名，manifest 的 OpType 对照 `op_list` 的 AscendC 子集；`op_list` 按 Triton / Composite 子集互相对照；`README.md` 与 `README_en.md` 互相核对，并确认所列常用接口均出现在 `op_list` 完整清单中；`docs/zh` 与 `docs/en` 成对。`tests/opensource_gates.py` 只校验文件与关键词，不含计数校验，不能作为计数依据。许可证头跑 `bash scripts/check_license_header.sh`。行为变更补 `CHANGELOG.md`（`### Fixed` / `### Added`）。
- **一份实现。** 同一算子或同一 Issue 只合入一份 PR。
- **CI。** 核对最新提交对应的编译、静态检查、UT 和日志，标明流水线链接与结果。单列全量 UT 是否全部通过、日志是否含 ERROR，区分基线问题和本次新增失败。门禁失败、合规失败或 AI 声明不合规，不建议合入。优化 PR 给出优化前后的性能对比。
- **合入审批。** 按 `CONTRIBUTING.md` 核对至少两名 Committer 的检视记录及分别给出的 `/lgtm` 和 `/approve`。技术结论和待办审批分开写，不能用检视建议代替正式审批。

A2 / 910B 历史基线中需先复跑的项：`example_conv3d_gelu`、`conv3d_gelu_precision` 的已知抖动，以及官方 GRU runner 因工作目录找不到 `conftest` 失败。基线提交变了就重跑，不沿用旧数字。

## 按改动类型

| 类型 | 额外要求 |
| --- | --- |
| 新算子 | 先选后端，套对应交付清单。没有本仓 Issue 不能合入 |
| 缺陷修复 | 核对 `Bug-Report`。写明 shape、dtype、调用方式、CANN、SOC、`torch` / `torch_npu` 版本、期望值和实际误差。回归该算子和相邻算子 |
| 设计文档 | 没有实现和对应卡型的真机证据不能单独合入。文档中的数字要能在真机复核，并关联本仓 Issue |
| CI 或构建 | 必须关联 Issue，并确认原有门禁仍然有效 |

## 登记闭环（各后端通用）

新算子或测试除后端交付清单外，还要逐项核对登记点，漏一处就会静默缺行或死测试：

| 登记点 | 何时需要 |
|---|---|
| `ascendc/operators/manifest.tsv`、`og_aclnn_decls.h`、`ascendc/pybind/csrc/<op>/` | AscendC |
| `ascendc/README.md`、`ascendc/pybind/README.md` | AscendC |
| `ascendc/pybind_extensions.py` 的 `_PYBIND_FAMILY_OPERATORS` | AscendC 多算子共用扩展 |
| `setup.py` 的 `packages` / `package_dir`（按需核对 `exclude_package_data`，后者只控制数据文件排除） | Triton / Composite |
| `scripts/local_pkg.py` | Triton / Composite（源码树导入；Composite 算子自动发现） |
| `tests/suites.json`（`st` / `npu_python` / `examples`） | 有对应测试 |
| `triton-ascend/tools/aot_compile_check.py` | Triton 每个 kernel 分支 |
| `scripts/opensource_report.py` | 要进开源测试报告的算子（隐藏漏项：报告会静默少一行） |
| `tests/opensource_gates.py`、`tests/README.md`、`tests/test_oil_gas_ops_prospect_whl.py` | 文档关键词、测试分类表、whl 导入冒烟 |
| `CHANGELOG.md` | 新增 / 行为变更 / 缺陷修复 |

核对方式分两层：先 `grep -rn "<算子名>" <上述文件>` 做定位；**grep 不命中不等于未登记**——`scripts/local_pkg.py` 的 Composite 自动发现不写算子名（`setup.py` 中 `packages` / `package_dir` / `exclude_package_data` 是可 grep 到的显式登记）。最终以实际导入（`from oil_gas_ops_prospect import <op>`）、构建（`build.sh --install` 出包，wheel 核对 `packages` 与 `package_dir` 源码映射）、套件收集（`-u` / CI 执行到）与报告输出（`--opensource-report` 含该行）四项结果判定。

## AscendC

交付 `ascendc/operators/<op>/`、`manifest.tsv` 一行、host、kernel、`tiling_core.h`、`tiling_impl.h`、pybind、aclnn 绑定、ophost UT、ST、example，并登记 `tests/suites.json`。

- 平台无关切分放在 `tiling_core.h`，UT 直接驱动。`GetCoreNumAiv()==0` 必须失败或有明确兜底，并由 UT 覆盖。每个元素恰好被一个 AIV 处理一次。
- 向量计算按 64 元素对齐，写出按原始长度，禁止越界。UB 按 32B 规划。
- 默认 `IMPL=torch`，并有独立 PyTorch 参考。`IMPL=auto` 或没有 torch 回退，不算完成交付。
- 任务书有 H100 0.3 倍要求时按公共规则判定。
- 新增 SOC 写入 `SOC_TARGETS` 和 OpDef，并在该 SOC 上完成精度验收。

## Triton-Ascend

不要求 tiling、aclnn ST 和 example。

- 交付 `triton-ascend/<family>/` 的 kernel、autograd 和语义一致的 PyTorch 回退，以及 `tests/triton/<family>/` 的 CPU 回退测试。
- `setup.py` 登记为 `oil_gas_ops_prospect.<算子名>`，不再套 `triton` 或 `ascendc` 二级包。
- 新 kernel 分支被 `triton-ascend/tools/aot_compile_check.py` 覆盖。
- 在各目标卡上按指定标杆验证精度和性能，未指定时优先使用等价 PyTorch 实现。

## Composite-Torch

只组合现有 torch 算子，不依赖自定义 kernel 或扩展。需要 kernel 时改走 AscendC 或 Triton。

- 交付 `composite-torch/<family>/`、`tests/composite/<family>/`，并在 `setup.py` 登记。
- CPU 语义用 `bash build.sh -u --composite`。
- NPU 只验收 `op_list` 写明的支持矩阵。重点看广播、高维、混合 dtype、反向和视图。

## 常见代码陷阱（检查点，非单独否决项）

- **autograd 断图**：`float(...)` / `.item()` / `torch.tensor(...)` 重建中间量会断图；空张量、标量分支也要保留 grad；dtype 不降级。
- **dtype view**：`tensor.view(torch.float32)` 要求 `dim>=1`，0-dim 先 `reshape(-1)`。
- **NPU 告警**：`torch.empty_like` 可能触发 internal-format 告警且行为不稳，优先 `torch.empty(shape, dtype, device)`。
- **回退**：按算子声明的支持范围逐个检查——各算子支持的 dtype 与规模不同（如 `Complex64Mul` 仅 `complex64`，`FusedBiasSoftmax` 支持 fp16/bf16）。结合 `op_list` 支持矩阵与 `REQUIRE_*` 强制开关，判断给定输入应走自定义实现、回退还是报错；宽泛 `except` 不得吞掉真实错误。
- **全局缓存**：自检、权重、预热缓存要按 device/dtype/shape/关键参数区分，不要用单一布尔缓存异构配置。
- **CANN 陷阱（按算子与版本限定）**：`ACLNN_CACHE_LIMIT=0` 仅适用于确有跨 shape 复用问题的算子与 CANN 版本组合——如 `Conv3DGelu` 在 CANN 9 上须在 import torch 前设 `ACLNN_CACHE_LIMIT=0`；其它算子（如 `Complex64Mul` 性能测试）明确保留默认缓存，统一关闭会改变小 shape 下 PyTorch 标杆的耗时。核对时记录标杆与自定义实现两侧各自的缓存设置。

## 再次检视（意见修复后）

1. 拉最新 diff，对比上一轮意见逐条标注：已修复 / 部分修复 / 未修复 / 明确不改（是否可接受）。
2. 只看增量：作者 rebase 后，直接 `git diff <上一版head>..<新head>` 会混入上游改动；应同时对照两版各自的基线与最新拟合入结果，把上游修改与 PR 夹带的改动区分开。
3. 缺陷修复类做「旧 vs 新」行为探针：把新测试放到未修复代码上跑，应复现旧错误（旧错/新对），不能只看新测试通过。
4. 确认新测试落在会被收集的路径，且用例数确实增加。
5. 不要因为「作者改了」就放行，仍按结论四档给出判定。

## 结论

- **建议合入**：公共规则通过，后端交付齐全，受影响卡型均通过，现有能力无新增失败。
- **建议作为该算子的唯一候选**：交付和受影响卡型验证通过，但还有竞争 PR。
- **有条件建议合入**：主路径通过，残留项不改变数值结果，并写明合入前要补什么。
- **暂不合入**：按规定须关联 Issue 却缺失、缺交付件或逐算子精度与性能报告、必测精度未全部通过、官方测试假通过、性能未过明确的必达门槛、共享路径未证明无影响，或现有能力出现新的失败。

UB 具体容量上限和流水是否双缓冲，留在 AscendC 实现审查里，不先写成所有 PR 的数字否决项。

## 评论模板

「Issue 验收对照」只保留 Issue 明确要求的指标行。两项均无适用要求时省略对照章节。新增或修改算子仍须逐项填报告。纯文档修订未改变算子行为或支持范围时，核对事实、链接及中英文一致性，省略不适用的真机测试和算子报告。无性能提醒时省略补充说明一节。

```markdown
## 检视结论：<建议合入 | 建议作为 `<op>` 的唯一候选 | 有条件建议合入 | 暂不合入>

<类型、后端、相对 master 是否冲突、关联的本仓 Issue。同一算子的其他 PR。>

<最新提交、CI 链接及状态、CLA、两名 Committer 的审批进度。>

### Issue 验收对照

| Issue 与要求来源 | 卡型、算子、方向、dtype、shape | 指标与基准 | 要求（必达或建议） | 实测值与证据 | 判定及差距 |
|---|---|---|---|---|---|
| <链接> | <适用用例> | 精度 · <参考实现和误差指标> | <阈值> | <结果和日志> | <判定> |
| <链接> | <适用用例> | 性能 · <基准和统计方式> | <阈值> | <结果和日志> | <判定> |

### 逐算子验证报告（按算子、卡型、后端和方向重复）

**<算子 / 卡型 / 后端 / 方向>**　<PR 描述中的报告链接及完整性、复测命令和日志>

| shape / dtype / format / 输出 | 精度标准来源、指标及阈值 | 实测误差和判定 | 性能标杆及实测值 | 本算子实测值（同单位） | 性能比 |
|---|---|---|---|---|---|
| <用例> | <标准> | <结果> | <实现、设备、值> | <值> | <倍数> |

- 精度结论：<通过数 / 应测数、通过率、通过或失败或未验证、超差与漏测项>。
- 性能结论：<计时方法、与标杆的差距、明确要求是否满足或未验证原因>。
- 峰值显存：<标杆、本算子、单位、测量口径和差异>。

### 请提交者补充说明

- <慢例及复测数据>。请说明性能差距原因、适用场景和后续优化安排。

### 分卡验证（每种受影响卡各填一份）
- 目标 SoC、实测设备型号、CANN、torch / torch_npu、合并版本。
- .run 与 wheel 清单、双向切换结果、实际加载路径。
- 支持范围、跳过原因、未验证项。
- 全量安装与本 PR 受影响套件。
- 精度、性能、显存的实测数字。官方入口若未真正执行，写明直接复跑结果。
- 全量现有能力回归：合计、通过、失败。失败项对照 master 基线。

### 合入前必须处理
- <没有则写「无」。>

对照基线：community/master `<sha>`，`<卡型 / SKU>`。master 全量回归 `pass=<n> fail=<n>`。
```
