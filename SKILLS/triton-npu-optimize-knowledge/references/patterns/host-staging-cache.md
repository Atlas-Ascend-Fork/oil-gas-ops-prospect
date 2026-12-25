# 在主机侧缓存傅里叶基矩阵及其转置

## 原理

缓存傅里叶基矩阵及其形状为 `(freq_len, n)` 的转置，供末轴 irfft 和 rfft 反向使用。若 `dim` 已是末轴，跳过 `movedim` 和额外的 `contiguous`。

## 适用场景

- 每次调用都执行 `basis.transpose(0, 1).contiguous()`。
- 输入轴已经是末轴，仍执行 `movedim(dim, -1).contiguous()`。
- 小 shape irfft 峰值显存比 `torch.fft` 高数 MB。

## 注意事项

- 改 `make_basis` 公开返回值（必须仍是 4 个 `(n, freq_len)` 矩阵）。

## 验证要点

- `tests/triton/real_fft` 里 `make_basis` 解包仍为 4 元组。
- 往返与 `torch.fft` 相对误差不升。
- 5D 非末轴仍走 axis kernel，不经过这套 transpose 基。
