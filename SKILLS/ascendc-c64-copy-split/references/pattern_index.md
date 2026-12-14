# 下一轮方向

先读 [evolution.md](evolution.md)。精度不过时不要改性能。一次只做一个方向。

| 症状 | 方向 |
|---|---|
| NPU 上 `view_as_real` 相对误差到 1～100 | 先 `.cpu()` 再 `view_as_real`。这不是核算错 |
| 只有前两个复数对 | 旧的 stride-2 紧凑槽。热路径已是连续搬，不要退回去 |
| `Synchronize stream failed` | 向量地址没有 32B 对齐，或用了 `tensor[1]` |
| 前向中小 shape 慢于同卡 `u * v` | 先看是不是每调用都在 `GetWorkspaceSize`，以及不足 65536 复数是否开了多核 |
| 前向 20M 级 shape 想再快一截 | 流量已经是读 u、读 v、写 w。不要加铺列 DataCopy。流水盖不住的是 HBM |
| 同一线程换 stream 或换卡结果串了 | 缓存键含 device、stream、shape。不要让两把钥匙共用一只 executor |
| 换 shape 后 `free(): invalid size` 或偶发大误差 | 不要销毁 repeatable executor 和它的 `aclTensor` |
| `aclSetRawTensorAddr` 后 `munmap_chunk` | 复用路径只调用 `aclSetInputTensorAddr` / `aclSetOutputTensorAddr` |
| 反向第二路丢 | `gu` / `gv` 是两个指针。中间隔着哨兵时，写到 `gu` 后面会改哨兵，`gv` 对不上 |
| 编译 `no matching DataCopyPad` | 不要传 `PaddingMode` |
| 只装了 `complex64_mul`，导入失败 | 打包必须带上 `complex64_mul_grad` |

不要再试：Gather、`PaddingMode::Compact`、`tensor[1]`、3510 `Interleave`、官方 C=2 Transpose、连做 6 次 16×8、把前向合回退回铺列 DataCopy、用四路 float `complex_mul` 当性能门槛。
