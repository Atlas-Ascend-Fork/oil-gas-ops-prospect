# Documentation Index

English | [简体中文](./README.md)

The complete documentation index for oil-gas-ops-prospect.

## Getting Started

| Document | Description |
|----------|-------------|
| [Quick Start](QUICKSTART_en.md) | the shortest path from environment setup to running your first operator |
| [Environment Setup](en/context/quick_install.md) | CANN Toolkit / Ops packages, Triton-Ascend installation and environment variables |
| [Directory Structure](en/context/dir_structure.md) | what each directory in the repository is responsible for |

## Usage

| Document | Description |
|----------|-------------|
| [Operator List](en/op_list.md) | per-operator mathematical definition, inputs/outputs, dtype/format and constraints (including Triton) |
| [API List](en/api_list.md) | every Python / aclnn signature, parameter and environment variable |
| [Operator Invocation](en/invocation/quick_op_invocation.md) | end-to-end invocation examples |

## Development

| Document | Description |
|----------|-------------|
| [Build Options](en/context/build.md) | building and test reporting with `build.sh` |
| [Operator Development Guide](en/develop/operator_development_guide.md) | steps, conventions and acceptance for adding an AscendC / Triton-Ascend / Composite-Torch operator |
| [Accuracy and Performance Report Template](en/develop/precision_acceptance_template.md) | per-operator accuracy, performance and peak device memory results for the PR description |
| [Debugging and Profiling](en/debug/op_debug_prof.md) | host / kernel debugging and msProf performance collection |
| [Release Policy](en/release.md) | on-demand industry releases and monthly SIG review; version numbers, tags, package names and quality requirements |

## Community

- [Contribution Guide](../CONTRIBUTING.md) (Chinese)
- [Security Statement](../SECURITY.md) (Chinese)
- [Changelog](../CHANGELOG.md) (Chinese)
- [License](../LICENSE) (Apache License 2.0)
- [SIG: oil-gas-engineering](https://gitcode.com/cann/community/tree/master/CANN/sigs/oil-gas-engineering)
