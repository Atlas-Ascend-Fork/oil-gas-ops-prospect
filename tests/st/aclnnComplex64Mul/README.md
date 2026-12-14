## 目录结构介绍

```
tests/st/aclnnComplex64Mul/
├── cases.json
├── scripts/gen_data.py
├── src/main.cpp
└── run.sh
```

两段式 `aclnnComplex64Mul` + numpy 真值。输入输出为交错 `complex64`。

```bash
bash build.sh -u --st --ops=complex64_mul
# 或：
cd tests/st/aclnnComplex64Mul
bash run.sh
```
