---
name: ascendc-c64-copy-split
description: >-
  Interleaved complex64 multiply on Ascend 910B AIV: contiguous copy,
  16x8 deinterleave, and a three-stage MTE2/V/MTE3 pipeline. Use when
  the user mentions complex64_mul, DataCopyPad, deinterleave, 实部虚部,
  or replacing same-device u*v. The performance baseline is PyTorch
  u*v on the same card, not four-float ComplexMul.
---

# Complex64 拷贝切分（910B）

对象：`ascendc/operators/complex64_mul/**`、`complex64_mul_grad/**`，以及它们用到的
`og_elementwise_kernel.h` 辅助。这是逐元素 AIV 算子，不是融合注意力。

公式：

```python
w = u * v
gu = gw * torch.conj(v)
gv = gw * torch.conj(u)
```

`complex64_mul(u, v) -> w` 替换同设备 `u * v`。四路 float `complex_mul(ur, ui, vr, vi)`
是另一套入口，不要改它的公式、对齐（8 float）和切分。

当前实现以代码和 `tests/reports/complex64_mul_precision_perf.md` 为准。本技能只记录还成立的约束和已证伪路径。

开始前读：

- 硬规则：[references/hard-rules.md](references/hard-rules.md)
- 拷贝/切分：[references/copy-split.md](references/copy-split.md)
- 评测：[references/eval.md](references/eval.md)
- 已证伪：[references/evolution.md](references/evolution.md)
- 下一轮：[references/pattern_index.md](references/pattern_index.md)

## 当前实现

- GM 上 `complex64` 是 `[r, i, r, i, ...]`。整段 tile 连续 `CopyInPad` / `CopyOutPad`。
- 切分按复数个数，核间、tile、内层都对齐 **64 个复数**。尾拍补到 64，写出仍只写 `cur` 个复数。
- 前向：16×8 拆成平面，4 次乘、1 次减、1 次加，再由 `InterleaveFromPlanes` 从实部/虚部平面直接 16×8 合回。合回是向量，不走 DataCopy，不占 MTE3。
- 前向 `Process()` 三路流水：MTE2 搬下一拍，V 算本拍（拆、乘、合回），MTE3 写上一拍。`outQue` 深度 2，计算缓冲只有一套。
- 前向 UB 因子 18（队列 7 + 平面 2，每复数 2 float），单拍上限 2240 个复数，转置暂存 0。不足 65536 个复数只开 1 个 AIV。
- 正反向各自按线程缓存 `aclOpExecutor`，键是 device + stream + shape，命中后只改输入输出地址。不销毁已经复用的 executor。
- 反向仍用 `InterleaveC2`：一个整 tile 列布局槽，UB `DataCopy` 铺列后再 16×8。因子 26，单拍约 1536 个复数，不足 8192 个复数才少开核。

## 不要做

见 [hard-rules.md](references/hard-rules.md)。尤其不要 Gather，不要 `tensor[1]`，不要把前向合回退回铺列 DataCopy，不要把性能标杆改回四路 float `complex_mul`。
