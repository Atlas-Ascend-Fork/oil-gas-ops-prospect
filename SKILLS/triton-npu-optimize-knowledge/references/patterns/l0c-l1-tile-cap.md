# 根据 L0C 和 L1 容量限制分块大小

## 原理

先调用 `_cap_fft_tiles`，再用形状作为缓存键调用 `_launch_with_block_m_backoff`。增大默认的 `BLOCK_M=512` 前，重新检查 L0C 容量（`num_acc * M * N * 4 ≤ 128 KiB`）与 L1 容量（`K*N` 和 65% 安全系数）。

## 适用场景

- 新 n / freq_len 触发 overflow。
- 想加大 tile 抢大形态，但不确定 on-chip。

## 注意事项

- 用加大 tile「修复」小形态 0.75x。小形态先看 grid / host。

## 验证要点

- overflow 后同一 `cache_key` 不再重复失败编译。
- 数值与 BLOCK_M 无关（只改切分）。
