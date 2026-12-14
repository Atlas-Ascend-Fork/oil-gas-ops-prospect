# 910B 拷贝 / 切分

CANN 9.0 / Atlas A2。写法是 SIMD。先定一拍能算多少，再按这个量切、搬。

## 一拍

| 层级 | 量 | 对应指令 |
|---|---|---|
| 向量计算 | 64 float（8 个 32B DataBlock） | `Mul` / `Add` / `Sub` 一次 repeat |
| B32 `TransDataTo5HD` | 16 个 DataBlock = 128 float = **64 复数** | 一拍 16×8；拆开后 64 个实部 = 一拍 Mul |
| GM `CopyInPad` / `CopyOutPad` | 整段 tile | `blockCount=1`，`blockLen` 为字节 |

三个口对齐 **64 个复数**（`C64_SIMD_COMPLEXES`）：

1. 核间 `SplitByCore`：`offset` / `per` 上取整到 64。
2. host `tileFloats`：`TILE_FLOATS_CAP` 与 `PickTileFloats` 向下对齐到 64。单位是复数个数。
3. kernel 内层按 64 个复数做 5HD。尾拍补到 64，`CopyOutPad` 只写 `cur` 个复数。

四路 float `ComplexMul` 仍用 `ALIGN_FLOATS=8`，不要改。

## UB（按核）

910B 每个 AIV 一块 192KB UB。留给 kernel 的是 `UB_KERNEL_BUDGET_BYTES` = 160KB。`ComplexMul` 仍用历史 176KB。

```
tileFloats ≤ 160KB / (UB_SLOT_FACTOR * sizeof(float))  再向下对齐到 64
```

| 算子 | 槽 | factor | 转置暂存 | 单拍上限 | 少开核 |
|---|---|---|---|---|---|
| 前向 | 队列 7 + 平面 2。合回不再占列布局槽 | 18 | 0 | 2240 复数 | `ceil(N/65536)`，不超过平台 AIV 数 |
| 反向 | 队列 9 + 平面 3 + 1 个列布局槽 | 26 | 0 | 约 1536 复数 | `ceil(N/8192)` |

`TQue` 的 `BUFFER_NUM=2` 已经是双缓冲。前向 `OUT_SLOTS=1` 时，输出队列仍有两块 tile，够「上一拍写出、本拍计算」同时占着。

## 前向拆与合

拆：整 tile 一次 B32 `TransDataTo5HD`，自定义 `dstList` 把偶数列写入实部平面、奇数列写入虚部平面。得到残差主序。逐元素乘只要求 u、v、w 同一置换，不必收成 `r0..r63` 连续下标。

合：`InterleaveFromPlanes`。源是平面，不是铺好的列。

- `srcList` 成对取 `wr` / `wi`，平面偏移 `{0, 16, 32, 48, 8, 24, 40, 56}`
- `dstList` 成对写交错：`dstEven = i*8`，`dstOdd = 64 + i*8`
- `repeatTimes = n/64`。大于 1 时 `srcStride=8` 个 DataBlock（下一块平面），`dstStride=16` 个 DataBlock（下一块交错 128 float）

这次 16×8 在向量上，和上一拍的 MTE3 写出可以重叠。不要再插入整 tile 的 UB `DataCopy` 铺列。

## 前向三路流水

`Process()` 的顺序：

1. 先 `IssueLoad` 第 0 拍。
2. 每拍：`DeQue` 本拍，立刻 `IssueLoad` 下一拍，再 `ComputePack`（拆、乘、`InterleaveFromPlanes`）。
3. `ComputePack` 之后再 `WaitStore` 上一拍，然后 `CopyOutPad` 本拍。

这样本拍的向量计算盖住上一拍的写出，下一拍的搬入盖住本拍的计算。`WaitStore` 用 `MTE3_V` 等写出结束再 `FreeTensor`。不要在 `ComputePack` 之前等上一拍。

## 反向

反向仍是 `InterleaveC2`：先把平面 `DataCopy` 铺成列，再做一次 unzip/zip 16×8，然后 `CopyOutPad`。这条 DataCopy 占 MTE3，不能和本拍写出重叠。不要把前向的 `InterleaveFromPlanes` 原样套到反向，除非同时改 UB 因子和 `tests/ut/op_host/complex64_mul_grad/`。

## DataCopyPad

| 参数 | GM | UB |
|---|---|---|
| `blockLen` | 字节 | 字节 |
| `srcStride` / `dstStride` | 字节 | DataBlock = 32B |
| `blockCount` | uint16，910B ≤ 4095 | 同左 |

910B 只有 Normal：不足 32B 的块在 UB 侧补齐到 32B。本仓 API 没有 `PaddingMode`。UB→UB 的 stride 是 32B，表达不了 8B，所以不能靠 blkStride 把 `[r,i,r,i]` 打成紧凑实部。

`LocalTensor<float>[1]` 只有 4B 对齐，不能当向量指令的地址。

## 已证伪、不要再当热路径

stride-2 的 4B DMA、Gather、官方 `TRANSPOSE_NHWC2NCHW`（C=2）、连做 6 次连续 16×8、偶数 mask 加 `dst[1]`、用 GM 中转把偶数 lane 拼回奇数。细节在 [evolution.md](evolution.md)。
