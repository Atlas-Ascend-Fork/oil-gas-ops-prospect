# 算子开发指南

简体中文 | [English](../../en/develop/operator_development_guide.md)

本文说明如何新增 AscendC / Triton-Ascend / Composite 算子，以及必须遵守的目录、命名、封装与验收约定。路径以 [`dir_structure.md`](../context/dir_structure.md) 为准。Issue / PR 流程见[贡献指南](../../../CONTRIBUTING.md)。

本仓有三类算子后端，交付件与开发流程不同。请先判断新算子属于哪一类：

| 场景 | 选择 |
|------|------|
| 需要精细控制核间切分、UB 分配与流水，追求极致性能 | AscendC 算子 → `ascendc/` |
| 用 Python 快速表达、依赖 autograd、形态多变 | Triton-Ascend 算子 → `triton-ascend/` |
| 组合现有 torch 算子即可表达（含 `autograd.Function` 自定义前/反向），无需自定义 kernel | Composite-Torch 算子 → `composite-torch/` |

---

## 一、AscendC 算子

### 1. 目录结构

```text
ascendc/operators/${op_name}/
├── op_host/
│   ├── ${op_name}.cpp                  # 算子原型定义（OpDef）、InferShape、TilingFunc
│   ├── ${op_name}_tiling_data_def.h    # TilingData 结构体定义
│   ├── ${op_name}_tiling_core.h        # 平台无关的切分算法（header-only）
│   └── ${op_name}_tiling_impl.h        # 对接 gert::TilingContext 的实现
└── op_kernel/
    ├── ${op_name}.cpp                  # kernel 入口
    ├── ${op_name}_impl.h               # kernel 实现
    └── ${op_name}_tiling.h             # kernel 侧 TilingData 视图
```

`operators/` 只放实现。C++ 测试与样例放在仓库根 `tests/`、`examples/`。多算子共用的 host / kernel 头放在 `ascendc/operators/_common/`，合并进 msopgen 工程时会平铺到 `op_host/` 与 `op_kernel/`。

一对前反向可以共用一个 Python 模块，但 **manifest 与 `operators/` 各占一行 / 一个目录**。共享逻辑放 `_common/`。

### 2. 注册算子

在 `ascendc/operators/manifest.tsv` 追加一行（**tab 分隔**：目录名、OpType、kernel 入口文件名、支持的卡型 `a2` / `a3` / `a2,a3`）。可用如下命令确认注册成功：

```bash
cd ascendc && bash build.sh list-ops
```

### 3. 切分算法必须可测

`<Op>TilingFunc` / `InferShape` 的入口签名依赖 `gert::TilingContext`，`Compute<Op>Tiling` 依赖 `platform_ascendc::PlatformAscendC`；CANN 二进制包未提供 gert faker，两者都无法直接 UT。

因此约定：**把与平台无关的切分算法抽到 `op_host/<op>_tiling_core.h`**，UT 直接驱动核心函数，覆盖的是真实算法。

Host 侧用 `BEGIN_TILING_DATA_DEF`（opbuild 需要）；kernel 侧用 **plain struct** 镜像同一布局（`ccec` 不识别该宏）。`TilingFunc` 负责：形状 / dtype 校验 → 调 `*_tiling_core.h` → `SetBlockDim` / `SetTilingKey` → `SaveToBuffer`。`GetCoreNumAiv()` 为 0 必须失败或给出明确兜底，并在 ophost UT 覆盖该分支。

现有算子的切分策略可作参考：按元素总数在 AIV 核间均分（32B 对齐），核内再按 UB 预算分拍。

### 4. 命名约定

| 侧 | 规则 | 示例 |
|----|------|------|
| C++ OpType | PascalCase | `ComplexMul`、`FusedBiasSoftmax` |
| aclnn | `aclnn` + OpType | `aclnnComplexMul` |
| kernel 入口 / `opFile.value` | 蛇形，与源文件名一致 | `complex_mul` |
| Python 公开函数 | 蛇形，**不加** `npu_` 前缀 | `complex_mul`、`fused_bias_softmax` |
| 反向 OPP 算子 | `Grad` 后缀 | `ComplexMulGrad`、`FusedSoftmaxGrad` |
| 环境变量 | `OIL_GAS_OPS_` 前缀 | `OIL_GAS_OPS_COMPLEX_MUL_IMPL` |

OpType 改名不影响 kernel 源码（入口由 `opFile.value` / `opInterface.value` 固定），但 aclnn 符号随 OpType 变化。

### 5. OpDef 与 kernel 入口

使用 `ops::OpDef` + `OP_ADD`，不要用旧的 `REG_OP`。`opFile.value` / `opInterface.value` 必须等于 `op_kernel/` 下入口文件名（无扩展名）。需要 aclnn 时设 `aclnnSupport.value = support_aclnn`（或以该算子实测为准）。逐元素 float32/ND 算子优先复用 `_common/op_host/og_tiling_context.h` 的 `DeclareRequiredFloatNdIo` / `AddAscend910bElementwiseConfig`。

入口符号必须与 `opFile.value` 一致。Ascend 910B 向量指令以 **64 个元素**为粒度：`count` 不是 64 倍数时，尾部可能被跳过或写成 0。计算用 aligned 长度，`DataCopyPad` 写出用原始 `count`，禁止越界写。UB 按 32B 规划。

### 6. Python 封装

| 文件 | 作用 |
|------|------|
| `ascendc/pybind/<op_family>.py` | 公开 API，打包为 `oil_gas_ops_prospect.<op_family>` |
| `ascendc/pybind/csrc/<op_family>/bindings.cpp` | 直调 aclnn 两段式入口，编成 `<op_family>_npu` |

新建 `csrc/<op_family>/*.cpp` 后，`pybind_extensions.py` 会自动带上扩展，不必再手写 `setup.py` 的 `CppExtension`。写法以现有 `complex_mul.py` 为准：

| 规则 | 说明 |
|------|------|
| 函数式 API 走 `autograd.Function.apply` | 直接调 `ext.forward()` 会断梯度图 |
| 必须有独立 PyTorch 参考 | 默认 `IMPL=torch`；对拍依赖它 |
| 实现开关 | `OIL_GAS_OPS_<OP>_IMPL=torch\|ascendc\|auto`，默认 `torch` |
| 强制自定义算子 | `OIL_GAS_OPS_REQUIRE_ASCENDC_<OP>=1` 时禁止静默回退 |
| `@lru_cache` 缓存扩展 | 避免重复 import |
| 公开名蛇形、无 `npu_` | `complex_mul`，不要 `npu_complex_mul` / `ComplexMul` |

`attention_core` 这类组合封装可以放在同一模块，但必须在 [api_list.md](../api_list.md) 写明「不是独立 OPP 算子」。

### 7. 补充单元测试

AscendC 的 C++ 测试放在仓库根，算子目录只保留实现。本仓没有 ATK / `OP_API_UT`。

```text
tests/ut/op_host/${op_name}/test_${op_name}_tiling.cpp   # tiling UT（googletest）
tests/st/aclnn<OpType>/                                  # 多 case 两段式 aclnn + 真值（需要 NPU）
examples/aclnn/${op_name}/test_aclnn_${op_name}.cpp       # 内联小 tensor，两段式 aclnn（需要 NPU）
```

`tests/ascendc/ophost/CMakeLists.txt` 会自动收集 `tests/ut/op_host/*/test_*.cpp`
并加上各 `op_host` include。Python 精度对比放在 `tests/ascendc/${op_name}/`。
登记 ST / 精度 / 样例到 `tests/suites.json`。

ophost UT 建议覆盖：UB 预算约束、对齐与上限、小 tensor 收缩、退化输入（负元素数、`aivNum=0`、空张量），以及核间切分的覆盖性不变量（每个元素恰好被一个 AIV 核处理一次、区间无空洞无重叠）。融合算子另含 bias 广播 / 全尺寸、`Q≠S`、VEC / MIX 路径分发。

### 8. 编译与验证

```bash
# 打包（AscendC 侧只出 .run）
cd ascendc && bash build.sh --pkg --ops ${op_name}

# 仓库根目录
bash build.sh --pkg      # 只出 OPP .run
bash build.sh            # 编 .run 与 whl，不安装
bash build.sh --install  # 编译并安装

# 910B 上板：UT + ST + 精度 + 性能（写出 test_result/test_report.md）
bash build.sh -u --ut --st --precision --perf --ops=${op_name}
```

完整选项见 [build.md](../context/build.md)。

### 9. NPU 精度/性能测试

在 `tests/ascendc/${op_name}/` 下按现有结构组织，统一以等价的 PyTorch/torch_npu 表达式为基准：

```text
ascendc/pybind/${op_name}.py                 # Python API → oil_gas_ops_prospect.${op_name}
ascendc/pybind/csrc/${op_name}/bindings.cpp  # C++：通过自定义 aclnn 接口调用算子

tests/ascendc/${op_name}/
├── test_${op_name}_npu.py  # 精度/性能对比脚本
├── run_test.sh             # 安装 OPP 包 → 编译扩展 → 运行测试
└── README.md
```

`ascendc/pybind/${op_family}.py` 会直接变成 `oil_gas_ops_prospect.${op_family}`；
`ascendc/pybind/csrc/<op_family>/` 下的 `*.cpp` 会自动编译成扩展模块 `<op_family>_npu`，
无需改构建脚本，详见 [`ascendc/pybind/README.md`](../../../ascendc/pybind/README.md)。

精度标准以[生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)为准。本仓已交付算子的验收阈值：

| 算子 | dtype | 阈值 | 出处 |
|------|-------|------|------|
| `ComplexMul` / `Grad` | fp32 | 相对误差默认 `1e-5` | `tests/ascendc/complex_mul/` |
| `Complex64Mul` / `Grad` | complex64 | 相对误差默认 `1e-5` | `tests/ascendc/complex64_mul/` |
| `FusedBiasSoftmax` / `FusedSoftmaxGrad` | fp32 | `max_diff ≤ 1e-5` | `tests/ascendc/fused_bias_softmax/` |
| 同上 | bf16 | `atol=2e-2, rtol=4e-3` | 同上 |

各后端的报告要求见第四节。严重或主要问题未闭环不得合入。

### 10. 移植 CANN 框架算子的注意事项

部分从 CANN 原仓移植的算子的 host tiling/infershape 依赖 CANN 内部框架头（`op_host/tiling_base.h`、`op_host/tiling_templates_registry.h`、`err/ops_err.h`、`log/log.h` 等），这些头在 msopgen 自定义算子工程的 opbuild 编译环境下缺失或会拉入 slog 依赖。处理方式（保持源码改动最小）：

- 提供本地 compat shim，用等价/降级实现替换 `OP_CHECK_IF`、`OP_CHECK_NULL_WITH_CONTEXT`、`OPS_REPORT_*`、`OP_LOG*`、`ASCENDC_EXTERN_C` 等宏；
- 仅把不可用的 include 替换为该 shim，不改动 tiling 算法本身；
- 若算子确需额外 CANN 头目录，可在 `ascendc/scripts/patch_op_host.py` 的 `_EXTRA_INCLUDE_SUBDIRS` 中追加。

更多细节见 [`ascendc/README.md`](../../../ascendc/README.md)。

在 `ascendc/scripts/config.py` 的 `SOC_TARGETS` 中登记新卡型。为算子增加卡型时，更新 OpDef 的 `AICore().AddConfig(...)` 和 manifest 第四列，并在目标卡上验收。当前 `910b` 对应 `a2`，`910c` 对应 `a3`，后者仅交付 `ComplexMul` 前向。

---

## 二、Triton-Ascend 算子

### 1. 目录结构

```text
triton-ascend/${op_family}/
├── __init__.py                         # 对外导出
├── triton_${op_family}.py              # Triton kernel 与 autograd 封装
└── README.md                           # 算子说明

tests/triton/${op_family}/
└── test_triton_${op_family}.py         # CPU 回退路径精度测试
```

### 2. 必须提供 CPU 回退

kernel 需提供 **PyTorch 回退实现**，接口语义与 NPU 路径一致。现有 `real_rfft` 的写法可作参考：

```python
def real_rfft(x, dim, norm="ortho", ...):
    if norm != "ortho":
        raise ValueError(f"only norm='ortho' is supported, got {norm!r}")
    if not (_is_npu_tensor(x) and _has_triton()):
        return _torch_rfft_real(x, dim=dim, norm=norm)
    return _RealRFFTFunction.apply(x, dim, norm, ...)
```

### 3. 注册进 whl

在 `setup.py` 的 `packages` 与 `package_dir` 中登记新子包，使其进入 whl：

```python
packages=[
    ...,
    "oil_gas_ops_prospect.${op_family}",
],
package_dir={
    ...,
    "oil_gas_ops_prospect.${op_family}": "triton-ascend/${op_family}",
},
```

不要加 `triton` / `ascendc` 二级包。直接用仓内源码跑、没装 whl 时，靠 `scripts/local_pkg.py` 解析导入名；验 whl 时置 `OIL_GAS_OPS_WHL_TEST=1`。

### 4. 纳入 AOT 编译检查

新增 kernel 分支需能被 `triton-ascend/tools/aot_compile_check.py` 覆盖，保证全部分支可编译（TTIR → Linalg → bishengir → npubin）。

约束与数学定义写入 [op_list.md](../op_list.md)，签名写入 [api_list.md](../api_list.md)。

### 5. 本地源码 / whl 切换

验证脚本默认直接使用仓库里的源码（`scripts/local_pkg.py` 把各算子目录挂到
`oil_gas_ops_prospect.<算子名>`），改算子后不需要重新构建 whl：

```bash
python3 tests/triton/real_fft/verify_triton_fft_real_128_3d.py --print-shape-only
```

需要验证**已安装的 whl** 时置 `OIL_GAS_OPS_WHL_TEST=1`，避免测到仓内源码：

```bash
bash tests/run_whl_tests.sh
```

---

## 三、Composite-Torch 算子（纯 PyTorch 组合）

只用现有 torch 算子组合实现的算子（`torch.autograd.Function` 组织前/反向，无任何自定义 kernel），放在与 `triton-ascend/` 同级的 `composite-torch/` 下。

### 1. 目录结构

```text
composite-torch/${op_family}/
├── __init__.py                         # 对外导出
├── ${op_family}.py                     # torch.autograd.Function 封装 + 公开 API
└── README.md                           # 算子说明

tests/composite/${op_family}/
└── test_${op_family}.py                # pytest 用例
```

`composite-torch/` 本身不是包目录（同 `triton-ascend/`，测试目录同 `tests/triton/` 取短名 `tests/composite/`）；实现简单时可退化为顶层单文件 `composite-torch/${op_family}.py`，也可按 torch 习惯在包内拆分模块类与函数式入口（如 `conv3d_custom/` 的 `conv3d.py` + `functional.py` 分别对应 `nn.Conv3d` / `F.conv3d`）。

### 2. 注册进 whl

同 Triton 方式，在 `setup.py` 的 `packages` 与 `package_dir` 中按算子名登记：

```python
packages=[
    ...,
    "oil_gas_ops_prospect.${op_family}",
],
package_dir={
    ...,
    "oil_gas_ops_prospect.${op_family}": "composite-torch/${op_family}",
},
```

不要加二级后端包。直接用仓内源码跑、没装 whl 时，`scripts/local_pkg.py` 会**自动发现** `composite-torch/` 下的算子（子目录含 `__init__.py`，或顶层单文件 `.py`），无需手工登记；验 whl 时置 `OIL_GAS_OPS_WHL_TEST=1`。

### 3. 封装约定

| 规则 | 说明 |
|------|------|
| 函数式 API 走 `autograd.Function.apply` | 自定义 backward 时直接组合调用会断梯度图 |
| 公开名蛇形、无 `npu_` 前缀 | 与其他轨道一致 |
| 不依赖自定义扩展 | 纯 torch 算子组合；需要 kernel 时应走 AscendC / Triton 轨道 |

约束与数学定义写入 [op_list.md](../op_list.md)，签名写入 [api_list.md](../api_list.md)。

---

## 四、提交前自检

```bash
bash build.sh --install
bash build.sh -u
bash scripts/check_license_header.sh
```

新增源文件需带 Apache License 2.0 许可证头，格式参考仓内已有文件。算子语义或约束变了，必须成对更新 `docs/zh/` 与 `docs/en/` 下对应的 [op_list.md](../op_list.md)、[api_list.md](../api_list.md)，并同步对应 `README.md`。

### 逐算子精度与性能验证

AscendC、Triton-Ascend 和 Composite-Torch 均适用。每个新增或修改的算子须在 PR 描述中按[报告模板](precision_acceptance_template.md)提交精度和性能结果，可在同一文档中分节。按支持的卡型、后端、前向和反向分别在真机上验证，写明环境、复现命令、峰值显存和两项结论。缺失的结果须在合入前补齐。

1. **精度**。按[生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)和仓库适用阈值，逐项记录参考实现、shape、dtype、format、误差指标、限值及实测值。覆盖边界和异常输入。报告通过数、应测数及通过率，必测用例须 **100% 通过**。跳过的必测项计入应测数，标为未验证。
2. **性能**。即使 Issue 没有性能目标，也要测试典型输入和主要规模。优先使用算子指定的标杆，未指定时优先使用同卡等价 PyTorch 实现。对齐 shape、dtype 和计时范围，记录预热、迭代、同步及统计方法。逐例列出双方实测值和性能比，说明哪些场景更快或更慢。优化类 PR 另附优化前后数据。
3. **判定**。同时核对 Issue 和任务书中的必达要求。性能比按时延计算为 `标杆时延 / 算子时延`，按吞吐量计算为 `算子吞吐量 / 标杆吞吐量`。若 Issue 对该场景未规定性能要求，任一可比用例的性能比低于 **0.50** 时复测。若仍低于 0.50，检视者应列出该用例和双方数据，请提交者说明原因、适用场景及优化计划或暂不优化的理由。**50% 仅用于提醒，不能单凭该比例拒绝合入。**

例如，标杆耗时 1 ms，算子耗时 2 ms，性能比为 50%，未触发提醒。若算子耗时 2.5 ms，性能比为 40%，应复测。

### 交付件清单

| 类别 | 路径 |
|------|------|
| Host / Kernel | `ascendc/operators/<op>/op_host/`、`op_kernel/`（含 `*_tiling_core.h`） |
| 注册表 | `ascendc/operators/manifest.tsv` 新行 |
| Python API | `ascendc/pybind/<family>.py`（蛇形公开名、autograd、torch 参考、`OIL_GAS_OPS_*` 开关） |
| aclnn 绑定 | `ascendc/pybind/csrc/<family>/bindings.cpp` |
| ophost UT | `tests/ut/op_host/<op>/test_<op>_tiling.cpp` |
| aclnn example / ST | `examples/aclnn/<op>/`、`tests/st/aclnn<OpType>/`；登记 `tests/suites.json` |
| NPU 对比 | `tests/ascendc/<op>/`（Triton 则为 `tests/triton/<family>/`） |
| 文档 | `docs/zh/op_list.md`、`docs/zh/api_list.md` 与 `docs/en/` 下对应英文页必须成对更新；AscendC 还要 `ascendc/README.md` |
| 精度与性能报告 | 每个算子按[模板](precision_acceptance_template.md)填写，附在 PR 描述中 |
| Triton 登记 | `setup.py` 的 `packages` / `package_dir`；AOT 检查覆盖 |
| Composite-Torch 登记 | `composite-torch/<family>/`（纯 Python，`setup.py` 的 `packages` / `package_dir`；测试放 `tests/composite/<family>/`） |

不要在 `operators/<op>/` 下再建 `tests/`、`examples/`、`testplan/`、`teste2e/`、`delivery/`。`output/`、`ascendc/_work/`、`build/`、`*.so` 等已在 `.gitignore`，不要提交。
