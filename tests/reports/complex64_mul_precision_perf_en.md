# Complex64Mul / Complex64MulGrad precision and performance

English | [简体中文](complex64_mul_precision_perf.md)

Filled in from the [precision acceptance template](../../docs/en/develop/precision_acceptance_template.md). Accuracy, latency, memory, the full ophost suite, and aclnn ST were rerun on Ascend 910B2 on 2026-12-11. Accuracy pass rate is 100%. `ACLNN_CACHE_LIMIT` was left unset. Forward at `(4, 1024)` and `32³` is 0.93x and 0.92x, a little slower than same-card `u * v`. Forward at `96×160×160` is 1.16x and at `192×320×320` is 1.12x. Backward is faster on all four shapes.

This is a new operator. It does not replace the existing four-float `ComplexMul`. `complex_mul(ur, ui, vr, vi)` stays the split real/imag API. `complex64_mul(u, v) -> w` takes interleaved `complex64` in and out, runs on AIV, and replaces same-device `u * v`.

---

## 1. Basic Information

| Item | Content |
|------|---------|
| operator name / OpType | `Complex64Mul` / `Complex64MulGrad` |
| backend | AscendC, AIV |
| related Issue | none. Community PR #22 |
| CANN version | 9.0.0 |
| SoC model | Ascend 910B2 (OPP built as `Ascend910B1`) |
| driver / firmware version | npu-smi 26.0.rc1 / firmware 9.0.0.0.205 |
| `torch` / `torch_npu` version | 2.7.1+cpu / 2.7.1.post4 |
| tester | local QA container, `ASCEND_RT_VISIBLE_DEVICES=7` |
| test date | 2026-12-11 |

```bash
bash build.sh -u --ophost
bash build.sh -u --st --ops=complex64_mul,complex64_mul_grad
python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode precision
python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode perf
```

Accuracy and latency leave `ACLNN_CACHE_LIMIT` unset. The accuracy script sets `OIL_GAS_OPS_COMPLEX64_MUL_GUARD=1` and checks the 64-complex gap between `gu` and `gv`.

### Formula

```python
w = u * v
gu = gw * torch.conj(v)
gv = gw * torch.conj(u)
```

On GM, `complex64` is `[r, i, r, i, ...]`. The kernel copies a contiguous tile, splits it with 16×8 into real and imag planes, does four muls plus one sub and one add, then interleaves straight from those planes. The pack does not use DataCopy.

### Tiling

Tiles are counted in complexes.

| Item | Value |
|------|-------|
| alignment | 64 complexes (one SIMD tick / one 16×8) |
| UB per AIV | 192KB, 160KB left for the kernel |
| slots | 7 queue slots + 2 plane slots, factor 18 |
| tile cap | 2240 complexes |
| blocks | `min(platform AIV count, ceil(N / 65536))`. Host UT assumes 40 AIVs on 910B2 |

Below 65536 complexes the forward uses one AIV. `(4,1024)` and `32³` are one core; `96×160×160` is about 38 cores; `192×320×320` uses the whole device.

The forward pipeline keeps the next MTE2 load and the current vector body overlapping the previous MTE3 store. The output queue depth is 2. Compute buffers are single-buffered.

Forward and backward each keep a thread-local `aclOpExecutor` cache keyed by device, stream, and shape, and only rebind addresses on a hit. A repeatable executor and its `aclTensor` shells are not destroyed: the destructor hands the PyTorch caching-allocator address to `DeAllocate`. Backward places 64 complexes between `gu` and `gv`.

## 2. Baseline Implementation

| Item | Content |
|------|---------|
| baseline implementation | Accuracy: `u * v`, `gw * conj(v)`, `gw * conj(u)`. Latency and memory: PyTorch complex multiply on the same NPU |
| baseline device | Accuracy on CPU `complex64`. Latency and memory on `npu:0` (physical card 7) |
| comparison method | `.detach().cpu()` then `view_as_real`. Relative error `max(\|a-b\|) / max(\|b\|)`, threshold `< 1e-5`. Max abs error is recorded as well |

`view_as_real` on an NPU complex tensor reads the wrong layout. That failure is not an operator error.

## 3. Precision Results

dtype `complex64`, format `ND`, threshold `< 1e-5`. All PASS.

### Forward

| # | shape | dtype | format | max abs | relative | threshold | result |
|---|-------|-------|--------|--------:|---------:|-----------|--------|
| 1 | `(0,)` | complex64 | ND | 0 | 0 | `< 1e-5` | PASS |
| 2 | `(2, 0, 4)` | complex64 | ND | 0 | 0 | `< 1e-5` | PASS |
| 3 | `(1,)` | complex64 | ND | 2.384e-07 | 7.222e-08 | `< 1e-5` | PASS |
| 4 | `(7,)` | complex64 | ND | 2.384e-07 | 7.621e-08 | `< 1e-5` | PASS |
| 5 | `(8,)` | complex64 | ND | 5.960e-08 | 2.121e-08 | `< 1e-5` | PASS |
| 6 | `(63,)` | complex64 | ND | 2.384e-07 | 4.762e-08 | `< 1e-5` | PASS |
| 7 | `(64,)` | complex64 | ND | 2.384e-07 | 3.243e-08 | `< 1e-5` | PASS |
| 8 | `(65,)` | complex64 | ND | 2.384e-07 | 3.654e-08 | `< 1e-5` | PASS |
| 9 | `(4, 1024)` | complex64 | ND | 4.768e-07 | 5.424e-08 | `< 1e-5` | PASS |
| 10 | `(1, 1, 32, 32, 32)` | complex64 | ND | 9.537e-07 | 9.113e-08 | `< 1e-5` | PASS |
| 11 | `(1, 1, 96, 160, 160)` | complex64 | ND | 9.537e-07 | 5.611e-08 | `< 1e-5` | PASS |
| 12 | `(1, 1, 192, 320, 320)` | complex64 | ND | 9.537e-07 | 5.506e-08 | `< 1e-5` | PASS |
| 13 | non-contiguous `(8, 16)[:, ::2]` | complex64 | ND | 4.768e-07 | 7.975e-08 | `< 1e-5` | PASS |

### Backward

Direct `complex64_mul_backward`. `gu` and `gv` have 64 complexes between them, and that gap stays `7-3j`. Both gradients match CPU `gw * conj(...)`.

| # | shape | dtype | output | max abs | relative | threshold | result |
|---|-------|-------|--------|--------:|---------:|-----------|--------|
| 1 | `(0,)` | complex64 | `gu` / `gv` | 0 / 0 | 0 / 0 | `< 1e-5` | PASS |
| 2 | `(2, 0, 4)` | complex64 | `gu` / `gv` | 0 / 0 | 0 / 0 | `< 1e-5` | PASS |
| 3 | `(1,)` | complex64 | `gu` / `gv` | 2.384e-07 / 2.384e-07 | 9.525e-08 / 1.005e-07 | `< 1e-5` | PASS |
| 4 | `(7,)` | complex64 | `gu` / `gv` | 2.384e-07 / 1.192e-07 | 7.227e-08 / 6.209e-08 | `< 1e-5` | PASS |
| 5 | `(8,)` | complex64 | `gu` / `gv` | 1.192e-07 / 1.192e-07 | 5.676e-08 / 4.474e-08 | `< 1e-5` | PASS |
| 6 | `(63,)` | complex64 | `gu` / `gv` | 4.768e-07 / 2.384e-07 | 1.031e-07 / 4.807e-08 | `< 1e-5` | PASS |
| 7 | `(64,)` | complex64 | `gu` / `gv` | 4.768e-07 / 2.384e-07 | 1.080e-07 / 4.568e-08 | `< 1e-5` | PASS |
| 8 | `(65,)` | complex64 | `gu` / `gv` | 4.768e-07 / 2.384e-07 | 8.033e-08 / 3.720e-08 | `< 1e-5` | PASS |
| 9 | `(4, 1024)` | complex64 | `gu` / `gv` | 9.537e-07 / 4.768e-07 | 8.043e-08 / 5.965e-08 | `< 1e-5` | PASS |
| 10 | `(1, 1, 32, 32, 32)` | complex64 | `gu` / `gv` | 9.537e-07 / 9.537e-07 | 6.947e-08 / 7.546e-08 | `< 1e-5` | PASS |
| 11 | `(1, 1, 96, 160, 160)` | complex64 | `gu` / `gv` | 9.537e-07 / 9.537e-07 | 5.280e-08 / 6.432e-08 | `< 1e-5` | PASS |
| 12 | `(1, 1, 192, 320, 320)` | complex64 | `gu` / `gv` | 1.907e-06 / 9.537e-07 | 1.048e-07 / 5.452e-08 | `< 1e-5` | PASS |

Autograd (`w.sum().backward()`):

| # | shape | dtype | output | max abs | relative | threshold | result |
|---|-------|-------|--------|--------:|---------:|-----------|--------|
| 1 | `(65,)` | complex64 | `gu` / `gv` | 2.384e-07 / 4.768e-07 | 6.296e-08 / 1.060e-07 | `< 1e-5` | PASS |
| 2 | `(4, 1024)` | complex64 | `gu` / `gv` | 4.768e-07 / 4.768e-07 | 5.435e-08 / 5.803e-08 | `< 1e-5` | PASS |

### Edges

| Case | Expected | Actual | Result |
|------|----------|--------|--------|
| empty `(0,)`, `(2, 0, 4)` | empty result, no kernel | error 0 | PASS |
| smallest `(1,)` | matches CPU | relative error 7.222e-08 | PASS |
| unaligned `(7,)`, `(63,)`, `(65,)` | tail padded, matches CPU | relative error `< 1e-7` | PASS |
| non-contiguous | Python calls `contiguous()` first | relative error 7.975e-08 | PASS |
| alternate `(1,)` and `(7,)` for 20 rounds in one process | no abort, relative error `< 1e-5` | max relative error 1.128e-07 | PASS |
| shape mismatch | exception | `RuntimeError` | PASS |
| `float32` input | exception | `RuntimeError` | PASS |

## 4. Performance

The numbers below were measured with `OIL_GAS_OPS_COMPLEX64_MUL_IMPL=ascendc`, calling the extension function. The public entry `complex64_mul()` defaults to `torch` (same as `complex_mul`) and does not use this operator unless `ascendc` / `auto` is set.

`ACLNN_CACHE_LIMIT` was left unset. The baseline is same-card PyTorch `u * v` with the default aclnn cache. Turning that cache off makes the baseline replan every call and inflates the small-shape speedup.

Same shape, same card. Warmup 5, 20 timed iterations, `torch.npu.synchronize()` outside the loop. Speedup = baseline / this operator.

| # | shape | dtype | pass | baseline (ms) | operator (ms) | speedup | note |
|---|-------|-------|------|-------------:|-------------:|--------:|------|
| 1 | `(4, 1024)` | complex64 | forward | 0.024 | 0.026 | 0.93 | 1 AIV, slightly slower than the baseline |
| 2 | `(4, 1024)` | complex64 | backward | 0.227 | 0.051 | 4.47 | |
| 3 | `(1, 1, 32, 32, 32)` | complex64 | forward | 0.024 | 0.026 | 0.92 | 1 AIV, slightly slower than the baseline |
| 4 | `(1, 1, 32, 32, 32)` | complex64 | backward | 0.244 | 0.049 | 5.02 | |
| 5 | `(1, 1, 96, 160, 160)` | complex64 | forward | 0.030 | 0.026 | 1.16 | |
| 6 | `(1, 1, 96, 160, 160)` | complex64 | backward | 14.410 | 0.052 | 277 | torch complex backward itself is about 14 ms |
| 7 | `(1, 1, 192, 320, 320)` | complex64 | forward | 0.440 | 0.393 | 1.12 | ~19.66M complexes, near HBM |
| 8 | `(1, 1, 192, 320, 320)` | complex64 | backward | 85.217 | 0.651 | 131 | torch complex backward itself is about 85 ms |

## 5. Memory

Peak is `max_memory_allocated` during the call, including inputs that already exist.

| shape | pass | baseline (MB) | operator (MB) | delta |
|-------|------|-------------:|-------------:|-------|
| `(4, 1024)` | forward | 32.1 | 32.1 | 0 |
| `(4, 1024)` | backward | 32.2 | 32.2 | 0 |
| `(1, 1, 192, 320, 320)` | forward | 632.0 | 632.0 | 0 |
| `(1, 1, 192, 320, 320)` | backward | 934.0 | 782.0 | −152 |

Forward peaks match the baseline: both read u, read v, and write w. Large-shape backward uses 152 MB less. The extra 64-complex gap does not show up at this MB resolution.

## 6. Unit Tests

| Item | Command | cases | passed | result |
|------|---------|------:|-------:|--------|
| ophost tiling UT | `bash build.sh -u --ophost` | 88 | 88 | PASS. 15 suites, no ERROR in the log. Includes `ComplexMul*` |
| accuracy | `python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode precision` | section 3 | all | PASS, including 20 shape-change rounds and the gap check |
| latency / memory | `python3 tests/ascendc/complex64_mul/test_complex64_mul_npu.py --mode perf` | 4 shapes, both passes | all | PASS, default aclnn cache |
| ST | `bash build.sh -u --st --ops=complex64_mul,complex64_mul_grad` | 6 | 6 | PASS. 3 forward, 3 backward, `mismatch_ratio=0` |
| Triton / Composite | — | — | — | not applicable |

## 7. Remaining Issues

| # | Issue | Severity | Workaround | Plan |
|---|-------|----------|------------|------|
| 1 | Destroying a repeatable executor on shape change aborted with `free(): invalid size` | closed | Keep one executor per device + stream + shape and do not destroy it. Alternating `(1,)` / `(7,)` for 20 rounds in one process peaked at relative error 1.128e-07 | this PR |
| 2 | Forward at `(4, 1024)` and `32³` is 0.93x and 0.92x. The gap is about 0.002 ms | minor | Accept it. With the default aclnn cache the baseline is already fast; the large forward is still 1.12x | not scheduled |
| 3 | Forward at `(1, 1, 192, 320, 320)` is 1.12x. The baseline is already moving three HBM passes | minor | Accept the bandwidth ceiling | not scheduled |
| 4 | Each thread keeps an executor for every device, stream, and shape it has seen, until the process exits | minor | A fixed training shape keeps one or two. Do not destroy them on a shape change to reclaim the host descriptors | not scheduled |

No critical or major issues. Item 1 is closed in this PR. Full ophost, aclnn ST, and the gapped accuracy run were repeated on 910B.

## 8. Conclusion

- [x] Accuracy meets the bar, pass rate 100%
- [x] Performance meets the bar: with the default aclnn cache, the two large forwards beat same-card PyTorch and the two small forwards are about 0.92–0.93x. Backward is faster on all four shapes. The two-order large backward is torch complex backward taking tens of milliseconds
- [x] Full UT is green and the log has no ERROR. `bash build.sh -u --ophost` is 88/88. aclnn ST is 3 forward and 3 backward
- [x] Remaining issues are all minor

Overall: **pass**
