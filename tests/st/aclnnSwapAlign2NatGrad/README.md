## 目录结构介绍

```text
tests/st/aclnnSwapAlign2NatGrad/   # 两段式 aclnnSwapAlign2NatGrad + 纯 torch 真值
├── cases.json                     # shape / lambda / pad
├── scripts/gen_data.py            # 生成 grad_output/attrs 与 golden grad_input
├── src/main.cpp                   # 两段式 aclnn 调用 + 结果落盘
├── src/CMakeLists.txt
├── run.sh
└── README.md
```

`gen_data.py` 对仓内纯 torch 参考实现 `torch_swap_align2nat` 求导生成 golden。

## 运行

```bash
bash build.sh -u --st --ops=swap_align2nat
# 或：
cd tests/st/aclnnSwapAlign2NatGrad && bash run.sh
```

退出码：`0` 比对通过；`1` 失败。
