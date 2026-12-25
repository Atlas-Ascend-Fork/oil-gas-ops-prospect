# Real FFT Triton Ascend Kernels

[简体中文](README.md) | English

Triton-Ascend real-valued FFT kernels: the DFT basis is applied as `tl.dot` GEMMs so the
transform runs on the cube unit. Used by spectral operators in seismic imaging and
inversion workloads.

## Python API

The `oil_gas_ops_prospect.real_fft` module exports `real_rfft`, `real_irfft`, `real_rfft2` and `real_irfft2`. The internal helper `make_basis` constructs the Fourier basis.

| Operator | Definition with `norm="ortho"` | Input → output | Constraints |
|---|---|---|---|
| `real_rfft` | \(X[k]=n^{-1/2}\sum_t x[t]e^{-2\pi i k t/n}\), \(k=0,\ldots,n//2\) | `x` → `(xr, xi)`, length `n//2+1` along `dim` | Only `ortho`. The NPU kernel uses `float32`. Other devices use `torch.fft`. |
| `real_irfft` | Equivalent to `torch.fft.irfft(..., norm="ortho")`, reconstructing negative frequencies by conjugate symmetry | `(xr, xi), n` → `y` | `xr.shape == xi.shape` and `xr.shape[dim] == n//2+1` |
| `real_rfft2` | Equivalent to `torch.fft.rfft2`, built from 1D transforms | `x` → `(xr, xi)`, length `w//2+1` along `dim[1]` | `backward` (default) or `ortho` |
| `real_irfft2` | Equivalent to `torch.fft.irfft2`, the inverse of `real_rfft2` | `(xr, xi), s` → `y` | `xr.shape == xi.shape`. The half spectrum lies along `dim[1]`. |

The 2D functions in `fft2d.py` reuse the kernels in `triton_fft_real.py`.

- The forward transform applies `real_rfft` along `dim[1]`, then uses `FFT(a+ib)=FFT(a)+i·FFT(b)` along `dim[0]` to combine two real transforms.
- The inverse uses `IFFT(z)=conj(FFT(conj(z)))` before applying `real_irfft` along `dim[1]`.
- Reconstruct the missing `n-(n//2+1)` bins using `X[n-k]=conj(X[k])`. Moving the last axis to axis 0 before mirroring reduced the measured time from 11.1 ms to 0.54 ms on 910B.
- Both transforms use `ortho` internally. Scaling by `sqrt(h*w)` or its reciprocal gives `backward` normalization.
- For non-final axes longer than 320, both directions move the axis to the end to avoid compilation failures in the strided kernel.
- Non-NPU inputs, unavailable Triton or a dtype other than `float32` select `torch.fft.rfft2` or `torch.fft.irfft2`.

### Choosing a workload on 910B2

The number of transforms is `rows = numel / (h*w)`. The table shows median speedups over native PyTorch across alternating runs with `dim=(-2,-1)` and `s=(N,N)`.

| N \ rows | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 144 | 0.28× | 0.26× | 0.25× | 0.26× | 0.26× | **1.04×** |
| 288 | 0.30× | 0.25× | 0.26× | 0.25× | **1.30×** | **1.94×** |
| 576 | 0.20× | 0.22× | 0.22× | 0.59× | **1.17×** | **1.16×** |

Speedups range from 0.20× to 0.30× for up to 16 rows and from 0.25× to 0.59× for 64 rows. For N of 288 and 576, the implementation pulls ahead at 256 rows. For N of 144, only the 1024-row case in the table beats the baseline.

The output layout affects the cost of subsequent elementwise operations.

| Property | Native PyTorch | This API |
|---|---|---|
| Output | One `complex64` tensor | Two real `float32` tensors |
| Layout on 910B | Noncontiguous, `stride=(…, 1, N)` | Contiguous, `stride=(…, w//2+1, 1)` |

Measured multiplication times on 910B at the same shape:

| Operands | Time |
|---|---|
| Two contiguous `complex64` tensors | 0.06 ms |
| Two noncontiguous `float32` tensors | 0.27 ms |
| Two noncontiguous `complex64` tensors | 57.2 ms |

For small batches the native FFT is faster, but multiplication on its noncontiguous complex output can dominate runtime. If the next operation is a spectral multiply-add, try keeping the native FFT and multiplying the real and imaginary components separately. The 2D API combines this representation with axis handling. In workloads with enough rows and repeated 2D transforms, avoiding repeated axis moves gave another 1.6–1.8× speedup over composing 1D calls.

See the [operator list](../../docs/en/op_list.md) for definitions and constraints and the [API list](../../docs/en/api_list.md) for signatures and environment variables.

## Implementation and tests

This directory holds the implementation only; all test cases live under the
repository-level `tests/` directory.

- `triton_fft_real.py`: real-input `rfft` and real-output `irfft` wrappers with CPU reference fallback and NPU Triton kernels.
- [`tests/triton/real_fft/verify_triton_fft_real_128_3d.py`](../../tests/triton/real_fft/verify_triton_fft_real_128_3d.py): three-way verification/benchmark helper for `torch.fft` on CPU, native `torch-npu`, and fused Triton NPU kernels.
- [`tests/triton/real_fft/test_triton_fft_real.py`](../../tests/triton/real_fft/test_triton_fft_real.py): pytest coverage for CPU fallback, Fourier basis correctness, and opt-in NPU tests.
- [`tests/triton/real_fft/test_triton_fft2d.py`](../../tests/triton/real_fft/test_triton_fft2d.py): verifies the 2D identities using replaceable 1D primitives on CPU, shape parameter `s`, autograd and axis handling.
- [`tests/triton/real_fft/verify_real_fft2.py`](../../tests/triton/real_fft/verify_real_fft2.py): compares NPU accuracy with a float64 CPU reference and performance with `torch.fft.rfft2` and `irfft2`.

## Commands

Run these commands from the repository root.

Run the default pytest coverage. This covers CPU fallback and Fourier basis correctness, and skips NPU-only cases when NPU is unavailable:

```bash
python3 -m pytest tests/triton/real_fft/test_triton_fft_real.py -q
python3 -m pytest tests/triton/real_fft/test_triton_fft2d.py -q     # 2D functions (CPU supported)
```

Verify the 2D functions on an NPU.

```bash
python3 tests/triton/real_fft/verify_real_fft2.py --mode precision
python3 tests/triton/real_fft/verify_real_fft2.py --mode perf
```

Two cases cross-check these kernels against the downstream model code they replace.
This operator library is domain-scoped and ships no model code, so both are skipped
by default. A downstream project opts in:

```bash
export OIL_GAS_OPS_MODEL_REPO=/path/to/model-repo      # enables the cross-checks
export OIL_GAS_OPS_MODEL_CONFIG=/abs/path/config.yaml  # config for shape inference
export OIL_GAS_OPS_FFT_BACKBONE=my_pkg.backbone:MyNet  # optional, overrides the default
```

Run pytest with the opt-in 128^3 NPU backward and memory test:

```bash
OIL_GAS_OPS_RUN_128_FFT_TEST=1 \
python3 -m pytest tests/triton/real_fft/test_triton_fft_real.py -s -q
```

Use `-s` when you want pytest to show the intermediate precision, memory, and latency lines while the test is running. Without `-s`, pytest may capture stdout and only print the final pass/fail summary.

Print the shape a run will use. Give it directly with `--shape` / `--axes` — this is
the standalone form and needs no model config:

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --shape 1 41 41 41 2048 --axes 1 \
  --print-shape-only
```

Two built-in shape presets cover the profiled spectral workloads:

```bash
# profiled 3D spectral latent tensor (2, 41, 41, 41, 2048) on axis 1
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --run-latent-3d-profiled --print-shape-only

# 128^3 channels-first spectral-conv smoke tensor (1, 35, 128, 128, 128) on axes 4/3/2
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --run-spectral-3d-smoke --print-shape-only
```

Run full three-way verification for a preset shape. This checks `rfft` and `irfft` forward/backward precision, latency, and peak memory across `torch_cpu`, `torch_npu`, and `fused_npu`:

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --run-latent-3d-profiled \
  --device-id 0 \
  --rounds 3 \
  --output tmp/fft_latent_3d_profiled.json
```

Each round prints intermediate comparison results directly:

```text
axis=1 round=0
  torch_cpu: elapsed_ms=...
  torch_npu vs torch_cpu: rfft_fwd_max=(real,imag) rfft_bwd_max=... irfft_max=(fwd,bwd_real,bwd_imag) peak_mb=... elapsed_ms=...
  fused_npu vs torch_cpu: rfft_fwd_max=(real,imag) rfft_bwd_max=... irfft_max=(fwd,bwd_real,bwd_imag) peak_mb=... elapsed_ms=...
  fused_npu vs torch_npu: rfft_fwd_max=(real,imag) rfft_bwd_max=... irfft_max=(fwd,bwd_real,bwd_imag) speedup=...x memory_delta_mb=...
```

Run full NPU verification with an explicit 128^3 channels-last input shape:

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --shape 1 128 128 128 1 \
  --axes 1 2 3 \
  --device-id 0 \
  --rounds 3 \
  --output tmp/fft_128_3d.json
```

Infer the shape from a downstream model YAML config instead of passing it explicitly.
The config belongs to the downstream project, so pass an absolute path (or set
`OIL_GAS_OPS_MODEL_REPO` and use a path relative to it):

```bash
python tests/triton/real_fft/verify_triton_fft_real_128_3d.py \
  --from-model-config /abs/path/to/model-config.yaml \
  --device-id 0 \
  --rounds 3 \
  --output tmp/fft_from_model_config.json
```
