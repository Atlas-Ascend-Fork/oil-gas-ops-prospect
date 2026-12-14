# 已证伪与勘误

新一轮先看这里。和当前核不一致时，以代码和验收报告为准，再改本文件。

## 不要再走

| 路径 | 现象 | 根因 |
|---|---|---|
| `PaddingMode::Compact` stride-2 | 编译失败 | CANN 9 的 `DataCopyPad` 无该参数；Compact 只在 950 |
| stride-2 + 紧凑 UB | 每核大约只对前两个复数 | Normal 每块补 32B |
| 标量 `GetValue` / `SetValue` | 精度过，大 shape 很慢 | 标量环 |
| `Gather` / `GatherMask` | 结果错，或与未拆交织相同 | 子视图作 dest 不可靠；用户否决 Gather |
| `AscendC::Interleave` / `DeInterleave` | 910B 编不过 | 仅 3510 / 5102 |
| 向量 `tensor[1]`、`dst[1]` | `Synchronize stream failed` | 向量地址要 32B 对齐 |
| 偶数 mask + GM 中转把偶数 lane 拼回奇数 | error 约 0.09～0.45 | 合交织失败 |
| 官方 `TRANSPOSE_NHWC2NCHW`，C=2 | 小 shape 精度过，大 shape 前向约 0.11x | 内部是 32B 碎拷贝 |
| 连做 6 次连续 16×8 当逆 | 20M 前向慢于当时的四路 float 端口 | B32 16×8 的阶是 7，6 次不是逆 |
| 前向双缓冲计算槽 + 更小 tile，同时合回仍走 MTE3 DataCopy | 20M 前向不动，中等 shape 变慢 | 铺列 DataCopy 和写出抢 MTE3 |
| 前向复用 executor 时调用 `aclSetRawTensorAddr` | `munmap_chunk(): invalid pointer` | 该接口释放了 PyTorch 缓存分配器里的指针 |
| 换 shape 时销毁 repeatable executor 和三张 `aclTensor` | `free(): invalid size`，偶发绝对误差到个位数 | 析构把描述符里的地址交给 `DeAllocate`，那块内存仍属于 PyTorch |

## 勘误（相对 2026-09-14 的笔记）

- 性能门槛不再是同设备四路 float `complex_mul`。验收比的是同卡 PyTorch `u * v`。当时「全表 ≥1.03x vs complex_mul」不能当作现在的结论。
- 「合回必须先 DataCopy 铺列」只对反向 `InterleaveC2` 成立。前向 `InterleaveFromPlanes` 从平面直接 16×8，精度通过，不要加回铺列。
- 前向少开核的门槛是 65536 个复数，不是 8192。8192 只留在反向。
- 评测不要再写死某台开发机的容器名和 `build.sh --pkg -v`。当前打包参数是 `--soc=Ascend910B1`。

## 2026-11-24 留下的实现

连续搬入，16×8 拆平面，前向从平面直接合回。`Process()` 让下一拍搬入和本拍向量盖住上一拍写出。前向单槽复用 executor。实测见 [eval.md](eval.md)。
