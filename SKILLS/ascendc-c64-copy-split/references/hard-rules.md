# 硬规则

1. **只动 Complex64Mul / Grad 与其公共搬运辅助。** 不要改四路 float `complex_mul` 的公式、8 float 对齐和切分。
2. **禁止 Gather / GatherMask / Scatter** 做拆合交织。
3. **910B 没有 `PaddingMode::Compact`。** 也不要调用 3510 的 `Interleave` / `DeInterleave`。
4. **stride-2 的 UB 必须按 32B/元素计。** 它已经不是热路径。
5. **`blockCount` 是 uint16，910B 上限 4095。**
6. **`repeatTime` 是 uint8，上限 255。**
7. **接口不变：** 前向两输入一输出 `complex64`；反向 `gu` / `gv` 是两个独立输出，中间隔 64 个复数。Python 没有公开的 `complex64_mul_grad`。
8. **精度：** 先 `.cpu()` 再 `view_as_real`。相对 CPU `u * v` / `gw * conj(*)` 的相对误差 `< 1e-5`。不要在 NPU complex 上直接 `view_as_real`。
9. **性能标杆是同一张卡上的 PyTorch `u * v` 和 `gw * conj(*)`。** 加速比 = 标杆耗时 / 本算子耗时。四路 float `complex_mul` 只做共存检查，不是门槛。
10. **前向合回保持 `InterleaveFromPlanes`。** 不要为了「先铺列再 16×8」把 DataCopy 加回去。反向的 `InterleaveC2` 铺列路径单独留在 Grad。
11. **UB 按核计。** 每个 AIV 192KB，kernel `InitBuffer` 合计 ≤160KB。不要把 40 个核的 UB 加总。
12. **切分按 64 个复数，不是按 32B。** 一次 B32 `TransDataTo5HD` = 64 个复数 = 拆开后 64 个实部，刚好一拍 Mul。四路 float 仍对齐 8 个 float。
13. **executor 按线程缓存，键是 device + stream + shape。** 正反向各一份。命中后只调用 `aclSetInputTensorAddr` / `aclSetOutputTensorAddr`。不要销毁已经 `MakeExecutorRepeatable` 的 executor 或它的 `aclTensor`，析构会释放 PyTorch 的那块地址。不要对复用对象调用 `aclSetRawTensorAddr`。
14. **报告不写 IP、容器名和账号。** 写 SoC、CANN、torch 版本和命令。
