## 目录结构介绍

```
tests/st/aclnnComplex64MulGrad/
├── cases.json
├── scripts/gen_data.py
├── src/main.cpp
└── run.sh
```

两段式 `aclnnComplex64MulGrad` + numpy 真值。输入输出为交错 `complex64`。

```bash
bash build.sh -u --st --ops=complex64_mul
# 或：
cd tests/st/aclnnComplex64MulGrad
bash run.sh
```
