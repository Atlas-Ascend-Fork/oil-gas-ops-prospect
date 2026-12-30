# Conv3DGelu / Conv3DGeluGrad Precision and Performance Report

English | [简体中文](precision_acceptance_report.md)

Filled from the [precision acceptance template](../../../../docs/en/develop/precision_acceptance_template.md). All 15 shapes were run on device in one process. Every forward relative error is `< 1e-5`. Every input-gradient max absolute error is `< 1e-4`. The default policy is `memory`.

---

## 1. Basic Information

| Item | Content |
|------|---------|
| operator / OpType | `conv3d_gelu` / `Conv3DGelu`, backward `Conv3DGeluGrad` |
| backend | AscendC (forward MIX cube+vector; GELU backward is AIV). Some large A2 shapes use window stores |
| related Issue | [#22](https://gitcode.com/cann/oil-gas-ops-prospect/issues/22), [#53](https://gitcode.com/cann/oil-gas-ops-prospect/issues/53) |
| CANN version | 9.0.0 |
| SoC model | Ascend 910B2 (OPP built for `Ascend910B1`) |
| driver / firmware | npu-smi 26.0.rc1 / firmware 9.0.0.0.205 |
| `torch` / `torch_npu` | 2.7.1+cpu / 2.7.1.post4 |
| tester | 910B2 device |
| test date | 2026-12-30 |
| commit | numbers are from the 910B2 rerun of `8b8e43a`. Later commits only merge the master report-script fix and do not change this operator |

Command: `python3 -u tests/ascendc/conv3d_gelu/test_conv3d_gelu_npu.py --mode all --policy memory`.

`ACLNN_CACHE_LIMIT=0` is set before Python starts. `OIL_GAS_OPS_CONV3D_GELU_IMPL=ascendc`, `OIL_GAS_OPS_REQUIRE_ASCENDC_CONV3D_GELU=1`, `torch_npu.npu.conv.allow_hf32=False`.

The default `policy="memory"` does not keep the pre-activation. Small outputs run in one launch. Larger outputs are split along D. On A2, window stores are enabled only for `(1,32,96,192,192)` and `(2,32,160,160,160)`. The backward calls `aclnnConv3dGeluGrad`, which recomputes the convolution, applies the GELU derivative, and writes the convolution gradients. The pre-activation stays in the workspace. A2 and A3 submit queued copies before the direct ACLNN call and no longer drop the first chunked result.

## 2. Reference

| Item | Content |
|------|---------|
| reference | `F.gelu(F.conv3d(...), approximate="tanh")` |
| device | forward precision: CPU float32. Backward, latency, and memory: the split `F.conv3d` + `F.gelu` on the same NPU |
| comparison | relative error `max(\|y_op-y_cpu\|) / max(\|y_cpu\|)`, threshold `< 1e-5`. The input gradient uses maximum absolute error. Weight and bias gradients each use relative L2 error. All three thresholds are `< 1e-4` |

CPU `nn.GELU()` defaults to erf and is not the reference. HF32 is disabled. Every case has bias except `k3_24`, `k_dilate`, and `k_replicate`.

## 3. Precision

Forward **15/15**. Data type is `float32`, format is `NCDHW`, `groups=1`. Policy is `memory`.

### Forward

| # | shape | dtype | format | relative error | threshold | result |
|---|-------|-------|--------|----------------|-----------|--------|
| 1 | k3_16, x `(1,16,16,16,16)`, w `(32,16,3,3,3)`, pad 1 | float32 | NCDHW | 8.85e-07 | `< 1e-5` | PASS |
| 2 | k3_32, x `(2,32,32,32,32)`, w `(32,32,3,3,3)`, pad 1 | float32 | NCDHW | 1.13e-06 | `< 1e-5` | PASS |
| 3 | k3_24, x `(1,8,24,24,24)`, w `(16,8,3,3,3)`, pad 0, no bias | float32 | NCDHW | 6.18e-07 | `< 1e-5` | PASS |
| 4 | k1_latent, x `(1,32,16,32,32)`, w `(64,32,1,1,1)`, pad 0 | float32 | NCDHW | 2.56e-07 | `< 1e-5` | PASS |
| 5 | k1_wide, x `(1,128,8,32,32)`, w `(64,128,1,1,1)`, pad 0 | float32 | NCDHW | 5.15e-07 | `< 1e-5` | PASS |
| 6 | k3_fullres_chunk, x `(1,32,80,128,128)`, w `(32,32,3,3,3)`, pad 1 | float32 | NCDHW | 1.18e-06 | `< 1e-5` | PASS |
| 7 | k3_96x192, x `(1,32,96,192,192)`, w `(32,32,3,3,3)`, pad 1 | float32 | NCDHW | 1.36e-06 | `< 1e-5` | PASS |
| 8 | k3_128x160, x `(1,32,128,160,160)`, w `(32,32,3,3,3)`, pad 1 | float32 | NCDHW | 1.26e-06 | `< 1e-5` | PASS |
| 9 | k3_64x256, x `(1,16,64,256,256)`, w `(32,16,3,3,3)`, pad 1 | float32 | NCDHW | 9.43e-07 | `< 1e-5` | PASS |
| 10 | k3_n2_112, x `(2,16,112,160,160)`, w `(32,16,3,3,3)`, pad 1 | float32 | NCDHW | 1.16e-06 | `< 1e-5` | PASS |
| 11 | k3_160, x `(2,32,160,160,160)`, w `(32,32,3,3,3)`, pad 1 | float32 | NCDHW | 1.31e-06 | `< 1e-5` | PASS |
| 12 | k_stride, stride `(2,1,1)`, pad `(1,1,0)` | float32 | NCDHW | 1.94e-07 | `< 1e-5` | PASS |
| 13 | k_dilate, dilation `(2,1,1)`, pad `(2,0,0)`, no bias | float32 | NCDHW | 6.63e-08 | `< 1e-5` | PASS |
| 14 | k_asym, stride `(1,1,2)`, pad `(0,1,0)` | float32 | NCDHW | 1.09e-07 | `< 1e-5` | PASS |
| 15 | k_replicate, `padding_mode=replicate`, no bias | float32 | NCDHW | 3.27e-07 | `< 1e-5` | PASS |

### Backward

The compared tensor is the input gradient. The reference is autograd of the split path on the same NPU. The gate is max absolute error `< 1e-4`. The test checks the relative L2 errors of `dW` and, when a bias is present, `db` separately. Each must be `< 1e-4`. In this run every `dW` relative L2 is below `1.2e-6` and every `db` relative L2 is below `5.6e-7`.

| # | shape | dtype | output | max absolute error | threshold | result |
|---|-------|-------|--------|--------------------|-----------|--------|
| 1 | k3_16 | float32 | `grad_x` | 3.05e-05 | `< 1e-4` | PASS |
| 2 | k3_32 | float32 | `grad_x` | 3.82e-05 | `< 1e-4` | PASS |
| 3 | k3_24 | float32 | `grad_x` | 3.05e-05 | `< 1e-4` | PASS |
| 4 | k1_latent | float32 | `grad_x` | 2.15e-05 | `< 1e-4` | PASS |
| 5 | k1_wide | float32 | `grad_x` | 2.48e-05 | `< 1e-4` | PASS |
| 6 | k3_fullres_chunk | float32 | `grad_x` | 4.58e-05 | `< 1e-4` | PASS |
| 7 | k3_96x192 | float32 | `grad_x` | 4.58e-05 | `< 1e-4` | PASS |
| 8 | k3_128x160 | float32 | `grad_x` | 4.58e-05 | `< 1e-4` | PASS |
| 9 | k3_64x256 | float32 | `grad_x` | 4.96e-05 | `< 1e-4` | PASS |
| 10 | k3_n2_112 | float32 | `grad_x` | 7.63e-05 | `< 1e-4` | PASS |
| 11 | k3_160 | float32 | `grad_x` | 4.96e-05 | `< 1e-4` | PASS |
| 12 | k_stride | float32 | `grad_x` | 1.34e-05 | `< 1e-4` | PASS |
| 13 | k_dilate | float32 | `grad_x` | 5.90e-06 | `< 1e-4` | PASS |
| 14 | k_asym | float32 | `grad_x` | 4.17e-06 | `< 1e-4` | PASS |
| 15 | k_replicate | float32 | `grad_x` | 9.30e-06 | `< 1e-4` | PASS |

`groups!=1` and a `stride` / `padding` / `dilation` whose length is not 1 or 3 raise `ValueError`. Public-parameter checks passed 3/3. Empty tensors, non-contiguous inputs, and illegal data types are not in the 15 official shapes.

## 4. Performance

Forward latency against one split forward on the same NPU. The official entry measures native and fused forwards alternately and takes the median of each side. These numbers are forward only. Policy is `memory`.

| # | shape | dtype | reference (ms) | this operator (ms) | speedup | note |
|---|-------|-------|----------------|--------------------|---------|------|
| 1 | k3_16 | float32 | 0.421 | 0.448 | 0.94 | one launch |
| 2 | k3_32 | float32 | 0.442 | 0.466 | 0.95 | one launch |
| 3 | k3_24 | float32 | 0.412 | 0.432 | 0.95 | one launch |
| 4 | k1_latent | float32 | 0.389 | 0.308 | 1.26 | 1×1 direct write, gate `> 1.05` |
| 5 | k1_wide | float32 | 0.390 | 0.308 | 1.26 | 1×1 direct write, gate `> 1.05` |
| 6 | k3_fullres_chunk | float32 | 2.363 | 2.251 | 1.05 | depth windows |
| 7 | k3_96x192 | float32 | 5.863 | 5.961 | 0.98 | cut along D |
| 8 | k3_128x160 | float32 | 5.716 | 6.543 | 0.87 | cut along D |
| 9 | k3_64x256 | float32 | 4.645 | 5.172 | 0.90 | cut along D |
| 10 | k3_n2_112 | float32 | 6.107 | 6.778 | 0.90 | cut along D |
| 11 | k3_160 | float32 | 13.679 | 14.127 | 0.97 | cut along D |
| 12 | k_stride | float32 | 0.380 | 0.430 | 0.88 | stride `(2,1,1)` |
| 13 | k_dilate | float32 | 0.377 | 0.425 | 0.89 | dilation `(2,1,1)` |
| 14 | k_asym | float32 | 0.378 | 0.429 | 0.88 | asymmetric kernel |
| 15 | k_replicate | float32 | 0.464 | 0.539 | 0.86 | Python pads first |

Both 1×1 direct-write speedups are `1.26` and `1.26`, above 1.05. The five large chunked shapes run at 0.87× to 0.98× the split forward. Those five are not required to be faster. Against master on the same card they are all faster: `k3_96x192` `8.785→5.961 ms`, `k3_128x160` `7.969→6.543 ms`, `k3_64x256` `5.353→5.172 ms`, `k3_n2_112` `7.974→6.778 ms`, `k3_160` `19.624→14.127 ms`.

`policy="speed"` passes precision on A2, but `k1_latent` / `k1_wide` are about `0.84x` and miss the `1.05` gate. The default path remains `memory`.

## 5. Memory

Forward peak is `max_memory_allocated` during the call, including inputs that are already live. Held memory is the extra allocation after a grad-enabled forward returns and before backward starts. The fused path does not keep the pre-activation between conv and GELU, so held memory is about one output smaller.

| shape | activation (MB) | peak reference | peak this op | held reference | held this op | held saved |
|-------|-----------------|----------------|--------------|----------------|--------------|------------|
| k3_16 | 0.5 | 17.6 | 17.6 | 1.0 | 0.5 | 0.5 |
| k3_32 | 8.0 | 48.2 | 48.2 | 16.0 | 8.0 | 8.0 |
| k3_24 | 0.6 | 19.1 | 19.1 | 1.3 | 0.7 | 0.7 |
| k1_latent | 4.0 | 22.0 | 22.0 | 8.0 | 4.0 | 4.0 |
| k1_wide | 2.0 | 22.0 | 22.0 | 4.0 | 2.0 | 2.0 |
| k3_fullres_chunk | 160.0 | 656.2 | 656.2 | 320.0 | 160.0 | 160.0 |
| k3_96x192 | 432.0 | 1744.2 | 1332.1 | 864.0 | 432.0 | 432.0 |
| k3_128x160 | 400.0 | 1616.2 | 980.1 | 800.0 | 400.0 | 400.0 |
| k3_64x256 | 512.0 | 1552.1 | 992.1 | 1024.0 | 512.0 | 512.0 |
| k3_n2_112 | 700.0 | 2116.1 | 1304.6 | 1400.0 | 700.0 | 700.0 |
| k3_160 | 1000.0 | 4016.2 | 2342.7 | 2000.0 | 1000.0 | 1000.0 |

Below the one-launch size the forward peak matches the split path and held memory drops by one activation. The five chunked shapes also have a lower forward peak. `160³` drops from 4016.2 MB to 2342.7 MB, and held memory drops from 2000 MB to 1000 MB. Issue #53 asks for a `k3_160` peak of 2416 MB; this run meets that target. `k3_96x192` peak is 1332.1 MB, higher than master on the same card at 1079.1 MB, and still below the split path at 1744.2 MB.

## 6. Conclusion

- [x] Precision passes: forward 15/15, input gradient 15/15
- [x] 1×1 direct-write speedups are `1.26` and `1.26`, both above 1.05
- [x] The five chunked shapes use less forward-peak and held memory than the split path. On `k3_160`, held memory drops from 2000 MB to 1000 MB and peak drops from 4016.2 MB to 2342.7 MB
- [x] Open items are minor: weight-gradient noise, uncovered empty or non-contiguous inputs, A2 `speed` 1×1 below 1.05, and first-launch priming on unrecognized platforms

Overall: **pass**
