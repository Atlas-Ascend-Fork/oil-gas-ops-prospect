# oil-gas-ops-prospect

简体中文 | [English](./README_en.md)

## 🚀 概述

oil-gas-ops-prospect 是面向**油气勘探**（oil & gas exploration）领域的昇腾自定义算子库。仓名即 **oil-gas-ops**（油气算子）+ **prospect**（勘探目标），面向地震成像、全波形反演等勘探计算场景。

本仓按**交付物形态**分为三类算子后端；Python 对外接口按算子名暴露，不区分实现后端：

| 后端 | 目录 | 交付物 | 适用场景 |
|------|------|--------|----------|
| AscendC | [`ascendc/`](ascendc/) | CANN OPP `.run` 算子包，暴露 `aclnn` 接口 | 需要精细控制核间切分与流水、追求极致性能的算子 |
| Triton-Ascend | [`triton-ascend/`](triton-ascend/) | Python whl 内的 Triton kernel | 用 Python 快速表达、依赖 autograd、形态多变的算子 |
| Composite-Torch | [`composite-torch/`](composite-torch/) | Python whl 内的纯 PyTorch 组合模块 | 组合现有 torch 算子即可表达、无需自定义 kernel 的算子 |

## 📌 版本配套

当前仓库已验证通过的 CANN 版本如下：

| CANN 版本 | 发布时间 |
|-----------|----------|
| [9.0.0 官方版本](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.0.0) | 2026/04/30 |

本仓库需要安装 **Toolkit 包**、对应 SoC 的 **Ops 包**，以及与 CANN 配套的 **Triton-Ascend**（已验证 `triton-ascend==3.2.1`）。**Atlas A2 / 910B** 和 **Atlas A3 / 910C** 按[清单](ascendc/operators/manifest.tsv)第四列的 `a2`、`a3` 标记分别构建 AscendC 算子。完整的安装步骤、SoC 支持矩阵与环境变量配置见[环境部署](docs/zh/context/quick_install.md)。

## ⬇️ 源码下载

```bash
git clone https://gitcode.com/cann/oil-gas-ops-prospect.git
cd oil-gas-ops-prospect
```

## ⚡️ 快速入门

### 编译与安装

仅支持 `--soc=910b`（A2）和 `--soc=910c`（A3）。显式指定可交叉编译。省略时自动探测本机系列，未探测到设备时默认使用 `910b`，识别到未知系列则报错。CANN 按系列编译，无需指定具体型号。

```bash
bash build.sh --soc=910b
bash build.sh --soc=910c --pkg
bash build.sh --soc=910c --whl
```

`--whl` 仅构建 Python wheel，复用此前运行 `--pkg` 生成的 OPP 头文件和动态库。在同一工作区内，只要 CANN 版本和目标芯片系列保持不变，就可以切换到其他兼容的 Python、PyTorch 或 torch_npu 环境，分别构建 wheel，无需重新编译 AscendC 算子。若之前只编译了部分算子，请用 `--ops` 指定其中的算子。

**单独编译 OPP `.run` 包**

```bash
bash build.sh --pkg
```

只编译 AscendC OPP `.run`，写入 `output/<target>/cann<version>/`，不编 Python whl，也不安装。

**只编译不安装**

```bash
bash build.sh
```

同时编译 OPP `.run` 与 Python whl，产物写入 `output/`，不安装到 CANN / Python，也不跑冒烟测试。wheel 优先链接本次 OPP 构建工作区生成的 `libcust_opapi.so`，因此默认顶层流程无需先安装 OPP。

**编译并安装**

```bash
bash build.sh --install
```

编译 OPP 与 whl，安装到 CANN / Python，并跑 whl 冒烟测试。

产物统一落到仓库根目录 `output/`：

```text
output/
├── <target>/cann<version>/cann-<target>-oil-gas-ops_<version>_linux-<arch>.run   # OPP 算子包
└── <target>/cann<version>/wheels/torchnpu<version>/cann_<target>_oil_gas_ops-*.whl                # Python whl
```

安装完成后，后续 shell 中需要保留自定义 opapi 动态库路径：

```bash
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib:${ASCEND_HOME_PATH}/lib64:$LD_LIBRARY_PATH
```

常用参数：

```bash
bash build.sh --help                                # 查看全部选项
bash build.sh --pkg -h                              # Package Options
bash build.sh -u -h                                 # Test Options
bash build.sh --clean                               # 清理当前 CANN 和型号的缓存与产物再构建，不可与 --whl 组合
bash build.sh --ops=complex_mul,complex_mul_grad    # 只构建指定算子
bash build.sh --install --skip-tests                # 安装后跳过 whl 冒烟测试
bash build.sh --soc=910b -j16                # 指定 A2 SOC 与并行度
bash build.sh --soc=910c --ops=complex_mul  # 在 A3 上单独构建 ComplexMul
```

完整的构建入口与参数说明见[编译参数说明](docs/zh/context/build.md)。

### 接口使用

```python
import torch
import torch_npu  # noqa: F401
from oil_gas_ops_prospect.real_fft import real_irfft, real_rfft

x = torch.randn(8, 256, device="npu")
xr, xi = real_rfft(x, dim=-1)          # 实数正向 FFT，频率轴长度 256 // 2 + 1 = 129
y = real_irfft(xr, xi, n=256, dim=-1)  # 从半谱重建实信号
```

可直接运行的示例见 [`examples/`](examples/)，更多调用方式见[算子调用](docs/zh/invocation/quick_op_invocation.md)。

### 测试

分类见 [`tests/README.md`](tests/README.md)。

```bash
bash build.sh -u                                 # 全部套件（需 910B）
bash build.sh -u --ut                            # UT：切分 + 上板小 launch
bash build.sh -u --st                            # ST：多 shape aclnn
bash build.sh -u --precision                     # 精度
bash build.sh -u --perf                          # 性能

bash tests/run_whl_tests.sh                      # 用现有 OPP 缓存重建并安装 wheel，运行冒烟测试
```

精度、性能和显存须在各自声明支持的真机上分别验证。问题定位见[调试与性能分析](docs/zh/debug/op_debug_prof.md)。

## 📖 接口支持清单

下表列出常用接口，完整列表和各算子支持的机型见[算子列表](docs/zh/op_list.md)。

| 名称 / OpType | 后端 / 交付物 | 功能 | dtype / format |
|---------------|---------------|------|----------------|
| [`ComplexMul`](ascendc/operators/complex_mul/) | AscendC / OPP `.run`（AIV-only） | 复数逐点乘：`(ur, ui), (vr, vi) -> (wr, wi)` | `float32` / `ND`，全部张量同 shape。A2 和 A3 均支持前向 |
| [`ComplexMulGrad`](ascendc/operators/complex_mul_grad/) | AscendC / OPP `.run`（AIV-only） | `ComplexMul` 的反向 | `float32` / `ND`，全部张量同 shape |
| [`Complex64Mul`](ascendc/operators/complex64_mul/) | AscendC / OPP `.run`（AIV-only） | 交错 `complex64` 逐点乘：`u * v -> w`，替换同设备复数 `a * b` | `complex64` / `ND`，全部张量同 shape |
| [`Complex64MulGrad`](ascendc/operators/complex64_mul_grad/) | AscendC / OPP `.run`（AIV-only） | `Complex64Mul` 的反向 | `complex64` / `ND`，全部张量同 shape |
| [`CustomGRUV2`](ascendc/operators/custom_gru_v2/) | AscendC / OPP `.run` | 自研 GRU fused kernel（tanh=2·sigmoid(2x)−1 数值稳定形式），单向/双向 | `float32` / `ND` |
| [`FusedBiasSoftmax`](ascendc/operators/fused_bias_softmax/) | AscendC / OPP `.run` | `softmax(x + bias1 + bias2, -1)`；Python API 有独立输出和原地两种形式 | `fp32` / `fp16` / `bf16`，`ND` |
| [`FusedSoftmaxGrad`](ascendc/operators/fused_softmax_grad/) | AscendC / OPP `.run`（可走 MIX） | 注意力 softmax JVP；Python API 有独立输出和原地两种形式 | `fp32` / `fp16` / `bf16`，`ND` |
| [`Conv3DGelu`](ascendc/operators/conv3d_gelu/) | AscendC / OPP `.run`（MIX cube+vector） | `gelu_tanh(conv3d(x, weight, bias))`，不保存二者之间的预激活 | `float32` / `NCDHW` |
| [`Conv3DGeluGrad`](ascendc/operators/conv3d_gelu_grad/) | AscendC / OPP `.run`（AIV + 内置 conv3d 反向） | 重算 conv3d，再 GELU 反向，再 conv3d 反向 | `float32` / `NCDHW` |
| [`ROIAlignRotated`](ascendc/operators/roi_align_rotated/) | AscendC / OPP `.run`（AIV-only） | 旋转 ROIAlign：`input[N,C,H,W] + rois[K,6] -> out[K,C,PH,PW]`，双线性采样 | `float32` / `ND` |
| [`ROIAlignRotatedGrad`](ascendc/operators/roi_align_rotated_grad/) | AscendC / OPP `.run`（AIV-only） | `ROIAlignRotated` 的反向 | `float32` / `ND` |
| [`SwapAlign2Nat`](ascendc/operators/swap_align2nat/) | AscendC / OPP `.run`（AIV-only） | TensorMask SwapAlign2Nat：16 点四维线性插值 | `float32` / `ND` |
| [`SwapAlign2NatGrad`](ascendc/operators/swap_align2nat_grad/) | AscendC / OPP `.run`（AIV-only） | `SwapAlign2Nat` 的反向 | `float32` / `ND` |
| [`real_rfft`](triton-ascend/real_fft/) | Triton-Ascend / Python whl | 实数正向 FFT：`x -> (xr, xi)`，频率轴长度 `n // 2 + 1` | NPU kernel 为 `float32`，非 NPU 环境回退到 PyTorch |
| [`real_irfft`](triton-ascend/real_fft/) | Triton-Ascend / Python whl | 从实部、虚部半谱重建实数：`(xr, xi), n -> y` | NPU kernel 为 `float32`，非 NPU 环境回退到 PyTorch |
| [`real_rfft2`](triton-ascend/real_fft/) | Triton-Ascend / Python whl | 二维实数正向 FFT：`x -> (xr, xi)`，`dim[1]` 轴长度 `n // 2 + 1`；由 `real_rfft` 组合，无新 kernel | `float32`；非 NPU 环境回退到 PyTorch |
| [`real_irfft2`](triton-ascend/real_fft/) | Triton-Ascend / Python whl | 二维半谱重建实数：`(xr, xi), s -> y`；由 `real_irfft` 组合，无新 kernel | `float32`；非 NPU 环境回退到 PyTorch |
| [`complex_reciprocal`](triton-ascend/complex_reciprocal/) | Triton-Ascend / Python whl | 复数倒数 `1/z`（`z` 或 `xr, xi` 两种形式、自定义反向） | NPU kernel 为 `complex64`，非 NPU 环境回退到 PyTorch |
| [`complex_exp`](triton-ascend/complex_exp/) | Triton-Ascend / Python whl | 复数指数 `e^z`（自定义反向） | NPU kernel 为 `complex64`，非 NPU 环境回退到 PyTorch |
| [`interpolate`](triton-ascend/interpolate/) | Triton-Ascend / Python whl | 2D/3D 线性插值；5D fp32 走 Cube GEMM，4D 走原生 | 5D `float32`；4D 由原生实现支持 |
| [`spectral_mlp`](triton-ascend/spectral_mlp/) | Triton-Ascend / Python whl | 频域低秩门控两层 MLP（复数，实虚分离），两层融合单 kernel | NPU kernel 为 `float32`，非 NPU 环境回退到 PyTorch |
| [`Conv3d`](composite-torch/conv3d_custom/) | Composite-Torch / Python whl | 支持参数域内兼容 `nn.Conv3d`（自定义前/反向，state_dict key 互通） | 底层 PyTorch 后端支持且经本仓测试的 dtype |
| [`complex_addcmul`](composite-torch/complex_addcmul/) | Composite-Torch / Python whl | 复数三输入 `input + value*t1*t2`，规避 NPU 上 `torch.addcmul` 缺复数 dtype | `complex64` / `complex128` |
| [`complex_index_select`](composite-torch/complex_index_select/) | Composite-Torch / Python whl | 复数版 `torch.index_select`，补齐 NPU 反向报错并绕开前向 AiCPU 慢路径 | `complex64` / `complex128` |

Python 融合注意力封装提供两种明确语义：无下划线版本始终非原地并支持非连续输入；带下划线版本只接受连续输入并原地更新。

`Conv3d` / `conv3d` 的 `kernel_size`、`stride`、数值 `padding`、`dilation` 支持 `int` 或 3 元素序列，`groups` 为 `int`；模块支持 `zeros` / `reflect` / `replicate` / `circular`。字符串 `padding="same"` / `"valid"` 受支持（`"same"` 要求 stride 为 1），构造器不提供原生 `nn.Conv3d` 的 `device` / `dtype` 关键字。

数学定义、约束与支持范围见[算子列表](docs/zh/op_list.md)；完整接口签名、参数与环境变量见[接口列表](docs/zh/api_list.md)。

## 🔍 目录结构

```text
oil-gas-ops-prospect/
├── ascendc/                # AscendC 算子（交付物：CANN OPP .run 包）
│   ├── operators/          #   算子源码 + manifest.tsv 注册表
│   ├── pybind/             #   Python API（打包为 oil_gas_ops_prospect）+ C++ 绑定
│   ├── scripts/            #   msopgen 构建流程内部模块
│   └── build.sh            #   AscendC 侧入口（--pkg 打包 / -u --ophost 跑 UT）
├── triton-ascend/          # Triton-Ascend 算子（按算子名打包为 oil_gas_ops_prospect.<op>）
│   ├── real_fft/           #   real_rfft / real_irfft / real_rfft2 / real_irfft2
│   ├── complex_reciprocal/ #   complex_reciprocal（多态：z 或 xr,xi）
│   ├── complex_exp/        #   complex_exp
│   ├── interpolate/        #   interpolate（5D Cube GEMM，4D 原生）
│   ├── spectral_mlp/       #   频域低秩门控两层 MLP（单 kernel 融合）
│   └── tools/              #   AOT 编译检查
├── composite-torch/        # Composite-Torch 算子（纯 PyTorch 组合，打包为 oil_gas_ops_prospect.<op>）
│   ├── conv3d_custom/      #   Conv3d（支持参数域内兼容 nn.Conv3d）
│   ├── complex_addcmul/    #   complex_addcmul（复数三输入逐元素）
│   └── complex_index_select/ # complex_index_select（复数版 index_select）
├── tests/                   # UT / ST / Python 精度性能；operators/ 不再放测试
│   ├── ut/op_host/         #   tiling googletest
│   ├── st/aclnn<OpType>/   #   两段式 aclnn 系统测试
│   ├── ascendc/ophost/     #   汇总编译 ophost_ut（googletest）
│   ├── ascendc/complex_mul/#   NPU 精度/性能对比
│   ├── ascendc/complex64_mul/
│   ├── ascendc/fused_bias_softmax/
│   ├── ascendc/conv3d_gelu/ #   conv3d 与 tanh 近似 GELU 融合
│   ├── triton/real_fft/    #   rFFT / iRFFT 精度（含 CPU 回退路径）
│   ├── triton/complex_reciprocal/ # 复数倒数精度（CPU 回退 + NPU verify）
│   ├── triton/complex_exp/ # 复数指数精度（CPU 回退 + NPU verify）
│   ├── triton/interpolate/ #   2D/3D 插值验证（CPU 回退 + NPU verify + report）
│   ├── triton/spectral_mlp/ #  频域低秩门控两层 MLP 验证
│   ├── composite/conv3d_custom/   # Conv3d / conv3d 精度与性能基准
│   ├── composite/complex_addcmul/ # complex_addcmul 精度与反向
│   └── composite/complex_index_select/ # complex_index_select 精度与反向
├── examples/               # Python 示例 + examples/aclnn/<op>/ C++ 样例
├── scripts/                # 辅助脚本
├── SKILLS/                 # 可复用技能：后端优化 / 定位 / 修复，以及跨后端 PR 检视
├── docs/                   # 文档
├── cmake/                  # CMake 模块（三方件解析、安全编译选项）
├── .gitcode/workflows/     # GitCode Action 门禁流水线
├── build.sh                # 顶层构建入口（默认只编包；--install 安装；-u 跑测试）
├── CMakeLists.txt          # 顶层 CMake（ophost tiling UT）
└── version.cmake           # 版本与依赖定义
```

逐目录职责说明见[目录结构](docs/zh/context/dir_structure.md)。

## 🛠️ 开发指南

新增 AscendC / Triton-Ascend / Composite 算子的完整流程、目录约定、命名约定与自检方式见[算子开发指南](docs/zh/develop/operator_development_guide.md)。

提交前自检：

```bash
bash build.sh -u                        # 全部测试套件（需 910B）
bash scripts/check_license_header.sh    # 许可证头检查
```

## 💬 相关信息

- [快速入门](docs/QUICKSTART.md)
- [文档导航](docs/README.md)
- [目录结构](docs/zh/context/dir_structure.md)
- [算子列表](docs/zh/op_list.md)
- [接口列表](docs/zh/api_list.md)
- [编译参数说明](docs/zh/context/build.md)
- [算子开发指南](docs/zh/develop/operator_development_guide.md)
- [版本发布规范](docs/zh/release.md)
- [贡献指南](CONTRIBUTING.md)
- [安全声明](SECURITY.md)
- [变更记录](CHANGELOG.md)
- [许可证](LICENSE)（Apache License 2.0）
- [所属 SIG：oil-gas-engineering](https://gitcode.com/cann/community/tree/master/CANN/sigs/oil-gas-engineering)

---

PS：本项目功能和文档正在持续更新和完善中，欢迎您关注最新版本。

- **问题反馈**：通过 GitCode [Issues](https://gitcode.com/cann/oil-gas-ops-prospect/issues) 提交问题。
- **社区互动**：通过 GitCode [讨论](https://gitcode.com/cann/oil-gas-ops-prospect/discussions) 参与交流。
