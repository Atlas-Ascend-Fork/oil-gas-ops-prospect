# Real FFT Triton Ascend Kernels

[简体中文](README.md) | English

Triton-Ascend real-valued FFT kernels: the DFT basis is applied as `tl.dot` GEMMs so the
transform runs on the cube unit. Used by spectral operators in seismic imaging and
inversion workloads.

## Python API

The `oil_gas_ops_prospect.real_fft` module exports `real_rfft`, `real_irfft`, `real_rfft2`, `real_irfft2`, `real_rfft3` and `real_irfft3`. The internal helper `make_basis` constructs the Fourier basis.

| Operator | Definition with `norm="ortho"` | Input → output | Constraints |
|---|---|---|---|
| `real_rfft` | \(X[k]=n^{-1/2}\sum_t x[t]e^{-2\pi i k t/n}\), \(k=0,\ldots,n//2\) | `x` → `(xr, xi)`, length `n//2+1` along `dim` | Only `ortho`. The NPU kernel uses `float32`. Other devices use `torch.fft`. |
| `real_irfft` | Equivalent to `torch.fft.irfft(..., norm="ortho")`, reconstructing negative frequencies by conjugate symmetry | `(xr, xi), n` → `y` | `xr.shape == xi.shape` and `xr.shape[dim] == n//2+1` |
| `real_rfft2` | Equivalent to `torch.fft.rfft2` | `x` → `(xr, xi)`, length `w//2+1` along `dim[1]` | `backward` (default) or `ortho` |
| `real_irfft2` | Equivalent to `torch.fft.irfft2`, the inverse of `real_rfft2` | `(xr, xi), s` → `y` | `xr.shape == xi.shape`. The half spectrum lies along `dim[1]`. |

### A3 two- and three-dimensional transforms

`real_rfft3(x, s=None, dim=(-3, -2, -1), norm="backward")` and
`real_irfft3(xr, xi, s=None, dim=(-3, -2, -1), norm="backward")` operate on three distinct axes.
Use `s` to specify the lengths in axis order and to reconstruct odd lengths.
Only the final axis in `dim` has a half spectrum. Both functions accept `ortho` and `backward`.

On A3 the float32 implementation applies a real transform followed by complex matrix products.
For 128 × 256 × 256 forward transforms over the last two axes, newer compilers can keep DC
and Nyquist in one column until the next transform. A separate kernel then reconstructs both columns.
The cached inference path queries the current stream and allocates fresh outputs on every call.

For 128 × 256 × 256 forward transforms involving axes 0 and 1 with either as the half-spectrum
axis, first add and subtract real inputs 64 positions apart on axis 0. Transform the sums and
differences along axis 1, then use 64 terms per even or odd frequency on axis 0. When axis 0
is the half-spectrum axis, the axis 0 product restores conjugate bins along axis 1
and emits only 65 frequencies. For (2,0), splitting the full last-axis spectrum into two
panels halves the axis 0 read stride to 32768 floats. These paths require contiguous float32
input at zero storage offset, default tiling and no gradient tracking. Version 3.2.1 keeps the old path.

For 128³ forward transforms ending in axis 2 and including axis 1, each program transforms
one plane with a frequency-major intermediate and writes 65 columns. For 128 × 256 × 256,
the radix-2 butterfly adds and subtracts rows 128 apart before the real transform. Even and
odd frequencies along axis 1 then require only 128 terms each, including endpoint recovery.
The same eligibility conditions apply as for the axis 0 optimization above.

#### DFT-32 and DFT-16 tiling on A3

The 512³ complex last-axis kernel now processes 32 rows per tile across both DFT stages.
For the 256³ middle-axis real inverse, pad the 129-bin basis to 144 and accumulate 256 time
samples for 128 columns in one tile. Both use FP32. The 16 × 16 complex decomposition for
256 points took 0.26 ms versus 0.21 ms. The two-stage 512-point real forward took 3.99 ms
versus 3.21 ms. Neither experimental path is enabled.

The [axis sweep](../../tests/triton/real_fft/a3_cube_tiles.csv) ran independently on A3 devices
4 and 10 with triton-ascend 3.6.0.post3 and ortho normalization. Native torch.fft, this version
and `8d745ac` rotated on each device. Times are medians of per-round mean NPU Event times
after warmup, excluding compilation and external conversions between native complex64 and split
FP32. Each device ran 12 rounds of 15 calls for 256³ and 6 rounds of 4 calls for 512³.
Both devices must meet each threshold. Both versions use the same native timings.

| Shape | ≥3× | ≥4× | ≥5× | 8d745ac ≥5× |
| --- | ---: | ---: | ---: | ---: |
| 256³ | 24/24 | 16/24 | 7/24 | 7/24 |
| 512³ | 24/24 | 18/24 | 13/24 | 11/24 |

Over 36 rounds of 60 calls, the 256³ (2,1) inverse fell from 0.37875 to 0.34760 ms on device 4
and from 0.37410 to 0.34645 ms on device 10. The 512³ (2,1) forward reached 7.75–8.02×.
All 40 measurements on changed paths improved. Of 96 measurements, 23 were slower by up to
1.65%. Of [166 additional cases](../../tests/triton/real_fft/a3_cube_tiles_regression.csv),
23 slowed on the first pass, two by over 2%. Longer runs showed a 0.34% improvement for the
8×144×144 (0,1,2) inverse and a 0.14% slowdown for the 16×256×256 (1,0) forward.

#### Earlier two-stage Cube FFT on A3 (8d745ac)

For complex transforms on axis 2 of 512³ inputs, write the sample index as `16k+j` and the frequency
index as `q+32l`. Apply a 32-point DFT over k, multiply by the twiddle factors and apply a 16-point
DFT over j. Both stages use FP32 Cube operations on 16 rows at a time and share intermediate values
within one kernel. Forward (2,0) gathers rows across planes to avoid copying both output components.
Real transforms and strided complex transforms use separate paths.

On A3 the original 512-point complex last-axis stage took about 4.48 ms in isolation.
The 16 × 32 split took 6.29 ms. Switching to 32 × 16 brought it to 3.72 ms and changing the
operand order in the second product reduced it to 2.34 ms. The 8 × 64 split and a two-stage
inverse using half spectra were slower. For 256³ the complex last-axis path is unchanged and
the final real inverse processes 128 rows per tile, up from 64.

The [per-axis sweep](../../tests/triton/real_fft/a3_two_cube.csv) compares native torch.fft and
commit `96b7633` with the new code on triton-ascend 3.6.0.post3. Each case ran independently on
two devices, using 12 rounds of 15 calls per device for 256³ and 6 rounds of 4 calls for 512³.
After warmup the three implementations rotated on the same device. Results use the median of
per-round mean NPU Event times with FP32 and ortho normalization. Native uses complex64 and
Triton uses split components. Compilation and external conversions are excluded.
Counts below require both devices to meet the threshold.

| Shape | ≥3× | ≥4× | ≥5× | 96b7633 ≥5× |
| --- | ---: | ---: | ---: | ---: |
| 256³ | 24/24 | 13/24 | 6/24 | 6/24 |
| 512³ | 24/24 | 18/24 | 14/24 | 6/24 |

Forward (2,1) on 512³ reached 7.25–7.28× and (2,0) reached 5.59–5.66×. Across both shapes,
28 cases fell short of 5× on at least one device. The 256³ inverse (2,1) ran 0.9% faster on
device 4 but remained 4.9% slower on device 10 in a longer run (0.35533 to 0.37265 ms).
This path is unchanged and the cause remains unresolved. Of the [116 additional cases](../../tests/triton/real_fft/a3_two_cube_regression.csv),
16 were slower on the first pass. Only the 32×64×96 inverse (0,1,2) slowed by over 2%.
It ran 0.8% faster over 36 rounds of 60 calls.

#### Earlier A3 results for 256³ and 512³

On triton-ascend 3.6.x the volume path requires contiguous float32 inputs at zero storage offset,
default tiles and no gradients. For strided complex transforms, radix-2 or radix-4 butterflies fold
panels 128 samples apart before the 128-term products. With half spectra on axis 0, the first two
axes are exchanged, folding the layout change into complex loads or stores where possible.
For 512³ inverses with a half spectrum on axis 2 and a complex transform on axis 1, pad the
intermediate to 272 columns before processing axis 0 if present. Public shapes are unchanged.

The [per-axis measurements](../../tests/triton/real_fft/a3_volumes.csv) compare native torch.fft,
commit `e89a932` and the new implementation on the same A3 with triton-ascend 3.6.0.post3.
Each case ran independently on two devices, with 12 rounds of 15 calls per device for 256³
and 6 rounds of 4 calls for 512³. After warmup we rotated the three implementations and took the
median of the per-round mean NPU Event times. All use ortho normalization. Native uses complex64
and Triton uses split float32 components. Timings include internal layout changes and output allocation
but exclude compilation and external format conversion. Counts use the lower speedup per case.

| Input | Both ≥3× | Both ≥4× | Both ≥5× | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|
| 256³ | 24/24 | 15/24 | 6/24 | 3.24× | 7.70× |
| 512³ | 24/24 | 13/24 | 5/24 | 3.20× | 7.40× |

All 96 runs beat the previous commit. For 512³ (0,1,2), forward latency fell from 67.47–67.75 ms
to 9.92–9.94 ms and inverse latency from 68.98–69.22 ms to 10.45–10.56 ms.
Fusing the output transpose into the last-axis transform gave 3.80× and 4.34× for 256³ forward (2,0).

The [regression sweep](../../tests/triton/real_fft/a3_volume_regression.csv) on device 12 found
13 latency increases in 116 cases. The two above 2% were 128³ inverses. After 36 rounds of 60 calls
on the same device, axis 1 went from 41.86 to 41.57 µs and (0,1) from 73.61 to 73.37 µs.
Retests marked verify are separate from the original runs. For 16 × 256 × 256, forward (0,1) and
(0,1,2) remained below 3× native speed while improving on the previous commit.

Set `OIL_GAS_OPS_RUN_VOLUME_FFT_TEST=1` for the large volume accuracy tests. Run
`python tests/triton/real_fft/bench_axes.py --shape 512 512 512 --rank 2 3 --all-orders --rounds 6 --repeats 4`
to measure every 2D and 3D axis order for 512³ on one device.

#### A3 plane fusion for rectangular and strided inputs

For selected shapes, one program computes both axes without writing the intermediate spectrum to global memory.
For (0,2), row strides account for the intervening batch axis. The inverse row basis includes conjugate weights.
3D transforms still process axis 0 separately. For 16 × 256 × 256 on (0,2), only the inverse uses fusion
because the forward trial was about 9% slower.

With triton-ascend 3.6.0.post3, we rotated same-device native torch.fft, commit `63b2b07` and the new code
after warmup. Native uses complex64 spectra and Triton uses separate real and imaginary tensors.
Timing excludes compilation and format conversions. Selected inverse results below show median NPU Event
latencies and speedups across [independent runs](../../tests/triton/real_fft/a3_planes_cards.csv)
on devices 2, 4 and 6, each with 24 rounds of 40 calls.

| Shape | Axes | Previous µs | New µs | vs native | Minimum |
|---|---|---:|---:|---:|---:|
| 128 × 128 | (0,1) | 74.61 | 43.96 | 6.80× | 6.52× |
| 32 × 64 × 96 | (0,2) | 73.30 | 43.78 | 6.68× | 6.31× |
| 8 × 144 × 144 | (1,2) | 93.80 | 52.13 | 8.42× | 8.03× |
| 8 × 144 × 144 | (0,1,2) | 124.15 | 83.21 | 5.48× | 5.39× |
| 128³ | (0,2) | 70.82 | 42.91 | 6.81× | 6.61× |
| 128³ | (1,2) | 80.99 | 49.43 | 7.10× | 5.85× |
| 16 × 256 × 256 | (0,2) | 79.10 | 49.96 | 7.54× | 7.37× |

Of 26 cases, 10 reached 5× and 24 reached 3× on all three devices. For 32 × 64 × 96, forward (0,1,2)
and (1,0,2) reached only 2.88× and 2.89× on device 2.

The [full sweep](../../tests/triton/real_fft/a3_planes.csv) used device 4 for 18 rounds of 30 calls,
except for 5D inputs on device 6 with 6 rounds of 10 calls. Of 116 cases, 115, 74 and 50 reached
3×, 4× and 5× respectively, up from 110, 67 and 41. The 5D input accounted for 30 cases at 5×.
All 60 cases for 128³ and 128 × 256 × 256 reached 3×, with forward (1,0) at 5.38× for the latter.
Latency increased in 24 cases, four by over 2%. On repeating those four for 36 rounds of 60 calls,
three improved and forward (0,2) for 16 × 256 × 256 went from 79.70 to 79.78 µs.
Forward (0,1) for 32 × 64 × 96 measured 2.53× initially and 3.07× on retest.
Rows marked verify retain retests separately.

#### Earlier axis 0 results

The [previous comparison](../../tests/triton/real_fft/a3_fold_cards.csv) uses commit `4b5c279`
and native torch.fft on the same device. Each of devices 2, 4 and 8 ran two sweeps of 18 rounds
of 30 calls and one longer sweep of 36 rounds of 60 calls on eight axis selections.
For forward (1,0), the median latency dropped from 128.98 to 112.74 µs. NPU Event speedups
ranged from 5.11× to 5.44× across all nine measurements. Synchronized wall time reached 5×
in eight of nine measurements, with a minimum of 4.48×. A separate [stage profile](../../tests/triton/real_fft/a3_fold_stages.csv)
of five rounds of 25 calls measured 124.19 µs overall versus 611.05 µs native, or 4.92×.
The final complex transform still took about 106 µs for the three-axis cases ending in axis 0 or 1.

In the [latest full run](../../tests/triton/real_fft/a3_fold.csv), all 116 cases reached 3×,
67 reached 4× and 42 reached 5×. Latency increased in 27 cases. The largest increase was
6.49% for forward (1,0) on 128³. A same-device repeat measured 66.84 µs versus 67.06 µs
previously. On 128³, forward (2,0,1) still took 84.02 µs versus 82.39 µs in the repeat.
Rows labeled verify are separate from the full run.

The [previous full run](../../tests/triton/real_fft/a3_butterfly.csv) compares against commit `21c8c0b`
and native torch.fft using the environment and timing protocol below. Of 116 cases, 111 reached
3× and 65 reached 4×. Latency increased in 32 cases, eight by more than 5% (maximum 37.57%).
The largest increase among those eight in a same-device recheck was 0.72%.

In [two runs on each of three devices](../../tests/triton/real_fft/a3_butterfly_cards.csv),
285 of 288 two- and three-axis measurements across both volumes reached 3×.
Including [one longer run per device](../../tests/triton/real_fft/a3_butterfly_rechecks.csv)
(36 rounds of 60 calls), all nine forward (1,2) measurements for 128 × 256 × 256 reached
3.61–3.81×. Its [complex stage](../../tests/triton/real_fft/a3_butterfly_stages.csv)
took 83.34 µs including endpoints. At 150.20 µs overall versus 545.89 µs native, reaching
4× requires another 13.73 µs reduction. For 128³, forward (1,2), (0,1,2) and (1,0,2)
each reached 3× in eight of nine runs. All three dips occurred on device 6. Separate repeats
on that device reached 3.83×, 3.63× and 3.65× respectively.

The [earlier comparison](../../tests/triton/real_fft/a3_reordered.csv) interleaves the axis 0 optimization,
commit `dd836af` and native torch.fft on the same A3 in the environment below. Each result uses
18 rounds of 30 calls, or 6 rounds of 10 for the five-dimensional input. Of 116 cases, 110 reached
3× and 66 reached 4×. Latency increased in 24 cases. The largest increase was 4.06% for the
32 × 64 × 96 forward (0,1) case, from 81.77 to 85.09 µs. A same-device repeat with 36 rounds
of 60 calls measured 83.84 and 83.36 µs respectively.

Across [two runs on each of three devices](../../tests/triton/real_fft/a3_cross_card.csv),
23 of 24 two- and three-axis cases at 128 × 256 × 256 reached 3× every time and five reached 4×.
Forward (1,0), (2,0), (1,2,0) and (2,1,0) reached minima of 4.685×, 3.546×, 3.595× and 3.577×.
Forward (1,2) remained below 3×. Its [complex stage including endpoint recovery](../../tests/triton/real_fft/a3_reordered_stages.csv)
took 131.32 µs out of 190.18 µs. At 559.50 µs native latency, the 4× target requires 139.88 µs overall.

The [previous 116-case comparison](../../tests/triton/real_fft/a3_endpoints.csv) uses NPU Events,
orthonormal scaling, warm caches and separate real and imaginary outputs. All 116 cases exceeded
2× on Ascend910_9382 with CANN 9.0.0, torch 2.10.0, torch_npu 2.10.0.post8 and triton-ascend 3.6.0.post3.
See [repeated measurements](../../tests/triton/real_fft/a3_seven_runs.csv) for variability near 3×
and [stage timings](../../tests/triton/real_fft/a3_stages.csv) for the remaining bottlenecks.

### A2 two- and three-dimensional implementation

On 910B, `real_rfft2`, `real_irfft2`, `real_rfft3` and `real_irfft3` use the fused path:
a 1-D real transform on the half-spectrum axis, then a complex DFT kernel on each remaining axis.
The public signatures, return values and `norm` semantics are unchanged.
The separable 2D implementation remains in `fft2d.py` for algebraic checks only.

Changes:

- A2 2-D no longer composes two real transforms and a Hermitian fill.
- Length-128/256 last axes use the rows kernel. Adjacent 128/256-point axes use the padded aligned layout.
- Length-128 complex axes use the resident kernel and store in place when the tensor has fewer than 16M elements.
- Padded or strided length-256 complex axes use the resident kernel. On 3.2.1 the row tile is 32.
- Contiguous `float32` inputs with a zero storage offset reuse compiled launch plans.
- Non-final axes longer than 320 are moved to the end first. A non-final length-128 axis with at least 32M elements uses the 128-column tile and transposed basis.
- Length-128 non-final inverse transforms fold the minus sign into the sine basis so both products share one accumulator.

Isolation:

- `_is_a3` still means the device name starts with `Ascend910_93`.
- A3 plane fusion, first-axis folding, packed butterflies and 256³/512³ volume paths stay A3-only.
- On 3.2.1, A2 keeps the padded aligned layout and does not take the A3 packed butterfly path.
- Existing A3 branches keep their semantics. This change only extends previously A3-only generic specializations that were revalidated on 910B.

### Choosing a workload on 910B2

Measured on Ascend910B2 with CANN 9.0.0, torch 2.7.1, torch_npu 2.7.1.post4 and triton-ascend 3.2.1.
Inputs are `float32` with `ortho` scaling. Timing is synchronized after warmup. The torch baseline is same-device `torch.fft`.
Speedup versus master uses the master composition path on the same software stack and the same class of 910B2 device.

| Case | Forward vs torch | Inverse vs torch | Forward vs master | Peak memory of this op |
|---|---:|---:|---:|---:|
| rfft2 `[1,128,128,128]` `(-2,-1)` | 2.24× | 3.35× | 10.57× | 18.1 / 18.9 MB |
| rfft2 `[1,35,128,128,128]` `(-2,-1)` | 6.61× | 7.05× | 5.01× | 636.4 / 630.0 MB |
| rfft2 `[128,256,256]` `(1,2)` | 2.07× | 2.87× | 7.29× | 68.3 / 68.0 MB |
| rfft3 `[128,128,128]` | 2.33× | 2.86× | no master API | 18.1 / 18.9 MB |
| rfft3 `[128,256,256]` `(0,1,2)` | 2.19× | 2.88× | no master API | 68.3 / 68.3 MB |
| rfft3 `[1,35,128,128,128]` | 7.43× | 7.72× | no master API | 921.4 / 638.4 MB |

The geometric mean versus master is 8.93× over 18 two-dimensional forward/inverse cases and 2.57× over 24 one-dimensional cases.
Compared with the previous A2 2-D composition path, forward `[1,128,128,128]` dropped from 1.987 ms to 0.188 ms,
and forward `[1,35,128,128,128]` dropped from 9.116 ms to 1.820 ms.
Official 1-D, 2-D, axis-order and verify checks all passed, with relative errors about `1e-7` to `6e-7`.
The API still returns two contiguous `float32` tensors. The output layout affects the cost of subsequent elementwise operations.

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

Multiplication on the native noncontiguous complex output can dominate runtime. If the next operation is a spectral multiply-add, the real and imaginary components can still be multiplied separately. This API combines the real-valued representation with 2D or 3D axis handling.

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
