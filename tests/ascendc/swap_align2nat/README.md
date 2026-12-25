# SwapAlign2Nat / SwapAlign2NatGrad NPU 对比测试

`SwapAlign2Nat` 与反向的精度、autograd 与性能对比。基准是仓内纯 torch 参考实现
`torch_swap_align2nat`（逐行对齐 detectron2 TensorMask CUDA 语义）。

## 算子语义

```text
X [N,C,H,W], C=V*U, V==U -> Y [N,V'*U',H',W']
V'=lambda*V, U'=lambda*U, H'=ceil(H/lambda), W'=ceil(W/lambda)
```

前向 16 点四维线性插值，越界项用 `pad_val`；反向越界项直接跳过。

## 性能口径

- 参考前向单独计时；参考反向只计 backward（前向图只构建一次，`retain_graph=True`），
  不再把参考前向约 30ms 的固定开销混入反向。
- 自定义前向 / 反向 / 端到端分别计时；覆盖 50×50、128×128、200×200 等大 shape。
- warmup 10、迭代 30，每个 case 取 3 次中位数，循环后 `torch.npu.synchronize()`。

## 运行

```bash
cd tests/ascendc/swap_align2nat
bash run_test.sh
bash run_test.sh --mode precision
bash run_test.sh --mode perf

OIL_GAS_OPS_RUN_PKG=/path/to/cann-910b-oil-gas-ops_0.1.0_linux-aarch64.run bash run_test.sh
```

## 输出

```text
[precision] (2, 4, 10, 10) lambda=2 pad=-6.0 fwd(max=...,rel=...) bwd(max=...,rel=...)
[autograd] grad max=... rel=...
[module] out shape=(1, 64, 10, 10)
[fp16] dtype=torch.float16 shape=(1, 16, 5, 5)
[empty] shape=(0, 16, 5, 5)
[invalid] non-square / lambda=0 rejected
[perf] ...
PASS
```

退出码：`0` 精度达标；`1` 超阈值 / 无 NPU / 扩展缺失。
