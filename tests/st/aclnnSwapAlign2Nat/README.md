## 目录结构介绍

```text
tests/st/aclnnSwapAlign2Nat/       # 两段式 aclnnSwapAlign2Nat + 纯 torch 真值
├── cases.json                     # shape / lambda / pad
├── scripts/gen_data.py            # 生成 input/attrs 与 golden
├── src/main.cpp                   # 两段式 aclnn 调用 + 结果落盘
├── src/CMakeLists.txt
├── run.sh
└── README.md
```

`gen_data.py` 调用仓内纯 torch 参考实现 `torch_swap_align2nat` 生成 golden。

## 运行

```bash
bash build.sh -u --st --ops=swap_align2nat
# 或：
cd tests/st/aclnnSwapAlign2Nat && bash run.sh
```

退出码：`0` 比对通过；`1` 失败。
