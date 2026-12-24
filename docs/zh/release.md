# 版本发布规范

简体中文 | [English](../en/release.md)

本仓是 [oil-gas-engineering SIG](https://gitcode.com/cann/community/blob/master/CANN/sigs/oil-gas-engineering/README.md) 管理的行业算子仓。**本仓按需发布。** 发布原则、评审节奏和 Tag 命名按本 SIG 执行。版本号、软件包命名和质量要求按 [cann/community](https://gitcode.com/cann/community) 的对应文档执行。社区文档更新后，这三项以更新后的社区文档为准。

## 1. 发布原则与评审节奏

**本仓按需发布。** 有对外交付需求时发起发布，并提交本 SIG 例会评审。

- **何时发起**：新增算子、接口变更、环境适配、性能优化或缺陷修复需要对外交付时，发起发布。多项变更可合并为一次发布。
- **何时评审**：每月最后一个周五 10:00–11:00（北京时间），在 [oil-gas-engineering SIG 例会](https://etherpad-cann.meeting.osinfra.cn/p/sig-oil-gas-engineering)评审。发布负责人最迟在例会前 2 天提交发布 PR 和测试报告。
- **何时发布**：第 3 节质量要求完成，且本 SIG 例会评审通过后发布。评审未通过的版本，完成整改后在下一次例会申报。

## 2. 命名规范

### 2.1 版本号

版本号按社区[新增开源仓与软件包命名规范](https://gitcode.com/cann/community/blob/master/contributor/repository-naming-conventions.md)执行，该规范遵循[语义化版本 2.0.0](https://semver.org/lang/zh-CN/)。本仓版本号命名为 `X.Y.Z`，例如 `0.2.0`。

### 2.2 Tag 命名

本仓 Tag 命名为 `vX.Y.Z`，与本次发布版本号一致，例如版本号 `0.2.0` 对应 Tag `v0.2.0`。

### 2.3 软件包命名

软件包命名按社区[新增开源仓与软件包命名规范](https://gitcode.com/cann/community/blob/master/contributor/repository-naming-conventions.md)执行。本仓为行业算子仓，软件包中的算子名称简写为 `oil-gas-ops`。

`.run` 包：

```text
[cann-][soc-]<package>_<version>[_os][-arch].run
```

`.whl` 包：

```text
[cann_][soc_]<package>-<version>-<python>-<abi>-<platform>.whl
```

本仓取值如下：

- `package`：`.run` 包使用 `oil-gas-ops`，`.whl` 包使用 `oil_gas_ops`
- `version`：本次发布版本号
- `soc`、`os`、`arch`：需要区分产品形态、操作系统或 CPU 架构时，按社区规定填写

示例：

- `cann-910b-oil-gas-ops_0.2.0_linux-aarch64.run`
- `cann_910b_oil_gas_ops-0.2.0-cp311-cp311-manylinux2014_aarch64.whl`

## 3. 质量要求

发布质量按社区[仓库开源条件与目录结构指引](https://gitcode.com/cann/community/blob/master/contributor/repository/open-source-checklist.md)执行。发布前完成以下事项：

1. **门禁**：编译、LLT、代码检查由本仓 PR 门禁覆盖。发布提交的门禁须通过。
2. **测试**：全量 UT 通过，日志无 ERROR，用例通过率 100%。
3. **测试报告**：按社区[测试报告模板](https://gitcode.com/cann/community/blob/master/contributor/testing/test-templates/测试报告模板.md)编写，覆盖特性质量评估（功能、精度、性能、可靠性、兼容性）、DFX 专项（安全、可靠性、性能、兼容性）和测试覆盖。严重、主要问题须闭环；次要问题须有规避措施和 Roadmap。
4. **安全检查**：按社区开源条件完成 6 项安全检查，标准见[版本发布网络安全质量要求](https://gitcode.com/cann/community/blob/master/contributor/coding-standards/SecureRelease.md)。社区规定由 CI 流水线执行的检查，以门禁结果为准。
5. **README**：内容与代码实现一致，编译、安装、测试命令经实际验证可执行。

## 4. 发布流程

1. **确定范围**：Maintainer 指定一名发布负责人。负责人在发布 Issue 中列出交付需求、版本号、支持环境和目标评审日期。
2. **构建与验证**：负责人基于 `master` 准备待评审提交，按第 2 节命名准备软件包，完成第 3 节检查并编写测试报告。
3. **提交评审**：负责人最迟在例会前 2 天提交发布 PR，附待评审提交、软件包清单和测试报告，并在 SIG 例会议程中申报。Maintainer 或 Committer 检视材料，负责人在会前处理检视意见。
4. **评审放行**：SIG 例会核对发布范围和验证结果，在纪要中记录版本号、提交和是否放行。放行后若发布内容变化，须重新验证并再次评审。
5. **发布**：放行后由 Maintainer 合入发布 PR。负责人在获批提交上按第 2.2 节创建 Tag，在 GitCode 发布 Release，上传软件包和发布说明，并关闭发布 Issue。发布说明写明版本变更、支持环境、安装方法和已知限制。
