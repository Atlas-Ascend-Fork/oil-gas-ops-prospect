# 按任务量设置启动网格

## 原理

启动 `min(num_aicore, num_blocks)` 个程序实例。内核已按 `range(pid, num_blocks, num_programs)` 循环分配任务。

## 适用场景

- `num_blocks` 为个位数，但仍 `kernel[(20,)]`。
- 小末轴 FFT（`[8,256]`、`[4,64,64]`）相对 `torch.fft` 慢在 launch。

## 注意事项

- `num_blocks` 已大于核数（大 5D、`128³` 末轴 rows=16k）。此时 `min` 结果仍是满核，改不动。

## 验证要点

- 大形态加速比不下降。
- `tl.num_programs(0)` 与 host grid 一致；不要另传错误的 `num_core` constexpr。
