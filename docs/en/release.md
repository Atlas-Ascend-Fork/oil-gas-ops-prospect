# Release Policy

English | [简体中文](../zh/release.md)

This repository is an industry operator repository managed by the [oil-gas-engineering SIG](https://gitcode.com/cann/community/blob/master/CANN/sigs/oil-gas-engineering/README.md). **This repository releases on demand.** Release principles, review cadence and tag names follow this SIG. Version numbers, package names and quality requirements follow the corresponding documents in [cann/community](https://gitcode.com/cann/community). If those community documents change, the updated community documents prevail for these three items.

## 1. Release principles and review cadence

**This repository releases on demand.** Start a release when there is a delivery need, and submit it for review at this SIG meeting.

- **When to propose a release:** Start a release when users need new operators, interface changes, support for a new environment, performance improvements or bug fixes. Related changes may be combined into one release.
- **When to submit:** The [oil-gas-engineering SIG](https://etherpad-cann.meeting.osinfra.cn/p/sig-oil-gas-engineering) reviews proposals on the last Friday of each month, 10:00–11:00 Beijing time. The release owner must submit the release PR and test report at least 2 days before the meeting.
- **When to publish:** Publish after the quality requirements in Section 3 are met and this SIG approves the release. If a release is not approved, complete the corrections and submit it at the next meeting.

## 2. Naming conventions

### 2.1 Version numbers

Version numbers follow the community [repository and package naming conventions](https://gitcode.com/cann/community/blob/master/contributor/repository-naming-conventions.md), which follow [Semantic Versioning 2.0.0](https://semver.org/lang/zh-CN/). This repository names versions as `X.Y.Z`, for example `0.2.0`.

### 2.2 Tag names

This repository names tags as `vX.Y.Z`, matching the release version. For example, version `0.2.0` uses tag `v0.2.0`.

### 2.3 Package names

Package names follow the community [repository and package naming conventions](https://gitcode.com/cann/community/blob/master/contributor/repository-naming-conventions.md). This is an industry operator repository. The operator name in package names is abbreviated to `oil-gas-ops`.

`.run` packages:

```text
[cann-][soc-]<package>_<version>[_os][-arch].run
```

`.whl` packages:

```text
[cann_][soc_]<package>-<version>-<python>-<abi>-<platform>.whl
```

This repository uses the following values:

- `package`: `oil-gas-ops` in `.run` names, and `oil_gas_ops` in `.whl` names
- `version`: the release version
- `soc`, `os` and `arch`: fill these fields as the community document specifies when product form, operating system or CPU architecture must be distinguished

Examples:

- `cann-910b-oil-gas-ops_0.2.0_linux-aarch64.run`
- `cann_910b_oil_gas_ops-0.2.0-cp311-cp311-manylinux2014_aarch64.whl`

## 3. Quality requirements

Release quality follows the community [open-source checklist](https://gitcode.com/cann/community/blob/master/contributor/repository/open-source-checklist.md). Complete the following items before release:

1. **Gating:** Compile, LLT and code checks are covered by this repository's PR gates. The release commit must pass those gates.
2. **Testing:** All unit tests pass, logs contain no ERROR, and the pass rate is 100%.
3. **Test report:** Write the report with the community [test report template](https://gitcode.com/cann/community/blob/master/contributor/testing/test-templates/测试报告模板.md). Cover feature quality assessment (functionality, accuracy, performance, reliability and compatibility), DFX areas (security, reliability, performance and compatibility) and test coverage. Critical and major leftover issues must be closed. Minor issues need a workaround and a roadmap.
4. **Security checks:** Complete the six security checks required by the community checklist. Pass criteria are in the [release security requirements](https://gitcode.com/cann/community/blob/master/contributor/coding-standards/SecureRelease.md). Checks that the community assigns to CI are covered by the gates.
5. **README:** The description matches the implementation, and the build, install and test commands have been verified.

## 4. Release process

1. **Define scope.** A Maintainer appoints one release owner. The owner records the delivery needs, version, supported environments and target review date in the release issue.
2. **Build and verify.** The owner prepares a candidate commit based on `master`, names the packages according to Section 2, completes the checks in Section 3 and writes the test report.
3. **Submit for review.** At least 2 days before the meeting, the owner submits a release PR with the candidate commit, package list and test report, and adds the topic to the SIG agenda. A Maintainer or Committer reviews the materials. The owner addresses the review comments before the meeting.
4. **Obtain approval.** The SIG reviews the scope and results, and records the version, commit and decision in the minutes. If the release content changes after approval, repeat verification and review.
5. **Publish.** After approval, a Maintainer merges the release PR. The owner creates the tag on the approved commit according to Section 2.2, publishes a GitCode Release, uploads the packages and release notes, and closes the release issue. The release notes state the version changes, supported environments, installation method and known limitations.
