# 保留非末轴专用内核

## 原理

变换轴不是末轴时，保留 `(A, n, B)` 和 `(A, freq, B)` 内核。这两条路径可避免两次整张量转置，在五维输入的 H、D 轴上已有优于 `torch.fft` 的实测结果。

## 适用场景

- 有人想把非末轴路径统一改成 `movedim` + 末轴 GEMM。
- 优化末轴时顺手改了 axis launch / tile cap。

## 注意事项

- 正在修 axis 自己的 overflow（仍只改 cap，不改回 transpose）。

## 验证要点

- `[1,35,128,128,128]` dim=-2/-3 加速比不回退。
- `dim != ndim-1` 分支没有 `movedim` 到末轴。
