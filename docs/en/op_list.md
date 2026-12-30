# Operator List

English | [简体中文](../zh/op_list.md)

This repository provides AscendC/CANN OPP, Triton-Ascend and Composite-Torch (pure PyTorch) operators. Each operator is documented with its mathematical definition, inputs/outputs and constraints. For Python / aclnn signatures see the [API List](api_list.md).

## Overview

| Name / OpType | Backend | aclnn / Python | Source | Function | dtype / format | Supported SoC |
|---------------|---------|----------------|--------|----------|----------------|---------------|
| `FullWeightingRestrict3d` | AscendC | `aclnnFullWeightingRestrict3d` / `full_weighting_restrict3d` | [`ascendc/operators/full_weighting_restrict3d/`](../../ascendc/operators/full_weighting_restrict3d/) | 3D full-weighting restriction | `float32` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/full_weighting_restrict3d_precision_perf.md) |
| `ComplexMul` | AscendC | `aclnnComplexMul` / `complex_mul` | [`ascendc/operators/complex_mul/`](../../ascendc/operators/complex_mul/) | complex element-wise multiply | `float32` / `ND` | Ascend 910B; Atlas A3 (`Ascend910_93`) |
| `HaarDwt1d` | AscendC | `aclnnHaarDwt1d` / `haar_dwt1d` | [`ascendc/operators/haar_dwt1d/`](../../ascendc/operators/haar_dwt1d/) | Single-level Haar transform | `float32` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/haar_dwt1d_precision_perf.md) |
| `ComplexMulGrad` | AscendC | `aclnnComplexMulGrad` (the backward is driven by the autograd of `complex_mul`) | [`ascendc/operators/complex_mul_grad/`](../../ascendc/operators/complex_mul_grad/) | backward of `ComplexMul` | `float32` / `ND` | Ascend 910B |
| `LocalPeakMask1d` | AscendC | `aclnnLocalPeakMask1d` / `local_peak_mask1d` | [`ascendc/operators/local_peak_mask1d/`](../../ascendc/operators/local_peak_mask1d/) | Strict local peak mask | `float32 → bool` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/local_peak_mask1d_precision_perf.md) |
| `Complex64Mul` | AscendC | `aclnnComplex64Mul` / `complex64_mul` | [`ascendc/operators/complex64_mul/`](../../ascendc/operators/complex64_mul/) | interleaved `complex64` multiply, replaces `u * v` | `complex64` / `ND` | Ascend 910B |
| `MusclMinmodReconstruct` | AscendC | `aclnnMusclMinmodReconstruct` / `muscl_minmod_reconstruct` | [`ascendc/operators/muscl_minmod_reconstruct/`](../../ascendc/operators/muscl_minmod_reconstruct/) | MUSCL reconstruction with minmod | `float32` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/muscl_minmod_reconstruct_precision_perf.md) |
| `Complex64MulGrad` | AscendC | `aclnnComplex64MulGrad` (the backward is driven by the autograd of `complex64_mul`) | [`ascendc/operators/complex64_mul_grad/`](../../ascendc/operators/complex64_mul_grad/) | backward of `Complex64Mul` | `complex64` / `ND` | Ascend 910B |
| `PhaseUnwrap1d` | AscendC | `aclnnPhaseUnwrap1d` / `phase_unwrap_1d` | [`ascendc/operators/phase_unwrap_1d/`](../../ascendc/operators/phase_unwrap_1d/) | Phase unwrapping along time | `float32` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/phase_unwrap_1d_precision_perf.md) |
| `FusedBiasSoftmax` | AscendC | `aclnnFusedBiasSoftmax` / `fused_bias_softmax` / `fused_bias_softmax_` | [`ascendc/operators/fused_bias_softmax/`](../../ascendc/operators/fused_bias_softmax/) | `softmax(x + bias1 + bias2, -1)`; Python APIs provide out-of-place and in-place forms | `fp32` / `fp16` / `bf16` / `ND` | Ascend 910B |
| `RickerWavelet` | AscendC | `aclnnRickerWavelet` / `ricker_wavelet` | [`ascendc/operators/ricker_wavelet/`](../../ascendc/operators/ricker_wavelet/) | Ricker wavelet | `float32` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/ricker_wavelet_precision_perf.md) |
| `FusedSoftmaxGrad` | AscendC | `aclnnFusedSoftmaxGrad` / `fused_softmax_grad` / `fused_softmax_grad_` | [`ascendc/operators/fused_softmax_grad/`](../../ascendc/operators/fused_softmax_grad/) | attention softmax JVP; Python APIs provide out-of-place and in-place forms | `fp32` / `fp16` / `bf16` / `ND` | Ascend 910B |
| `SeismicTimePowerGain` | AscendC | `aclnnSeismicTimePowerGain` / `seismic_time_power_gain` | [`ascendc/operators/seismic_time_power_gain/`](../../ascendc/operators/seismic_time_power_gain/) | Seismic time-power gain | `float32` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/seismic_time_power_gain_precision_perf.md) |
| `Conv3DGelu` | AscendC | `aclnnConv3dGeluCustom` / `conv3d_gelu` | [`ascendc/operators/conv3d_gelu/`](../../ascendc/operators/conv3d_gelu/) | `gelu_tanh(conv3d(x, weight, bias))` | `float32` / `NCDHW` | Ascend 910B / 910C (`Ascend910_9382`) |
| `SpectralWhiteningSmooth` | AscendC | `aclnnSpectralWhiteningSmooth` / `spectral_whitening_smooth` | [`ascendc/operators/spectral_whitening_smooth/`](../../ascendc/operators/spectral_whitening_smooth/) | Spectral whitening with amplitude smoothing | `complex64` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/spectral_whitening_smooth_precision_perf.md) |
| `Conv3DGeluGrad` | AscendC | `aclnnConv3dGeluGrad` (called by `conv3d_gelu` autograd) | [`ascendc/operators/conv3d_gelu_grad/`](../../ascendc/operators/conv3d_gelu_grad/) | Each call recomputes the convolution and evaluates GELU and convolution gradients. The A3 six-window path reuses `dZ` within the backward pass. | `float32` / `NCDHW` | Ascend 910B / 910C (`Ascend910_9382`) |
| `TraceAgcRms` | AscendC | `aclnnTraceAgcRms` / `trace_agc_rms` | [`ascendc/operators/trace_agc_rms/`](../../ascendc/operators/trace_agc_rms/) | RMS automatic gain control | `float32` / `ND` | [Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_agc_rms_precision_perf.md) |
| `CustomGRUV2` | AscendC | `aclnnCustomGRUV2` / `custom_gru_v2` | [`ascendc/operators/custom_gru_v2/`](../../ascendc/operators/custom_gru_v2/) | single-layer fused GRU kernel (gate order [r; z; n] matches PyTorch nn.GRU, tanh uses the 2·sigmoid(2x)−1 stable form), unidirectional/bidirectional, backward handled by Python autograd | `float32` / `ND` | Ascend 910B / 910C (`Ascend910_9382`) |
| `TraceLinearDetrend` | AscendC | `aclnnTraceLinearDetrend` / `trace_linear_detrend` | [`ascendc/operators/trace_linear_detrend/`](../../ascendc/operators/trace_linear_detrend/) | Linear detrending | `float32` / `ND` | [Ascend 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_linear_detrend_precision_perf.md) |
| `ROIAlignRotated` | AscendC | `aclnnROIAlignRotated` / `roi_align_rotated` | [`ascendc/operators/roi_align_rotated/`](../../ascendc/operators/roi_align_rotated/) | rotated ROIAlign: `input[N,C,H,W] + rois[K,6] -> out[K,C,PH,PW]` | `float32` / `ND` | Ascend 910B |
| `TraceZeroCrossingRate` | AscendC | `aclnnTraceZeroCrossingRate` / `trace_zero_crossing_rate` | [`ascendc/operators/trace_zero_crossing_rate/`](../../ascendc/operators/trace_zero_crossing_rate/) | Zero-crossing rate | `float32` / `ND` | [Ascend 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_zero_crossing_rate_precision_perf.md) |
| `ROIAlignRotatedGrad` | AscendC | `aclnnROIAlignRotatedGrad` (backward driven by `roi_align_rotated` autograd) | [`ascendc/operators/roi_align_rotated_grad/`](../../ascendc/operators/roi_align_rotated_grad/) | backward of `ROIAlignRotated` | `float32` / `ND` | Ascend 910B |
| `SwapAlign2Nat` | AscendC | `aclnnSwapAlign2Nat` / `swap_align2nat` | [`ascendc/operators/swap_align2nat/`](../../ascendc/operators/swap_align2nat/) | TensorMask SwapAlign2Nat: 16-point 4D linear interpolation | `float32` / `ND` | Ascend 910B |
| `SwapAlign2NatGrad` | AscendC | `aclnnSwapAlign2NatGrad` (backward driven by `swap_align2nat` autograd) | [`ascendc/operators/swap_align2nat_grad/`](../../ascendc/operators/swap_align2nat_grad/) | backward of `SwapAlign2Nat` | `float32` / `ND` | Ascend 910B |
| `real_rfft` | Triton-Ascend | `oil_gas_ops_prospect.real_fft.real_rfft` | [`triton-ascend/real_fft/`](../../triton-ascend/real_fft/) | real forward FFT: `x → (xr, xi)` | the NPU kernel is `float32` | Ascend 910B / A3 |
| `real_irfft` | Triton-Ascend | `oil_gas_ops_prospect.real_fft.real_irfft` | [`triton-ascend/real_fft/`](../../triton-ascend/real_fft/) | real reconstruction from a half spectrum: `(xr, xi), n → y` | the NPU kernel is `float32` | Ascend 910B / A3 |
| `real_rfft2` | Triton-Ascend | `oil_gas_ops_prospect.real_fft.real_rfft2` | [`triton-ascend/real_fft/`](../../triton-ascend/real_fft/) | 2-D real forward FFT: `x → (xr, xi)` | the NPU kernel is `float32` | Ascend 910B / A3 |
| `real_irfft2` | Triton-Ascend | `oil_gas_ops_prospect.real_fft.real_irfft2` | [`triton-ascend/real_fft/`](../../triton-ascend/real_fft/) | 2-D real reconstruction from a half spectrum: `(xr, xi), s → y` | the NPU kernel is `float32` | Ascend 910B / A3 |
| `real_rfft3` | Triton-Ascend | `oil_gas_ops_prospect.real_fft.real_rfft3` | [`triton-ascend/real_fft/`](../../triton-ascend/real_fft/) | 3D real FFT | `float32` | Ascend 910B / A3 |
| `real_irfft3` | Triton-Ascend | `oil_gas_ops_prospect.real_fft.real_irfft3` | [`triton-ascend/real_fft/`](../../triton-ascend/real_fft/) | 3D inverse real FFT | `float32` | Ascend 910B / A3 |
| `complex_reciprocal` | Triton-Ascend | `oil_gas_ops_prospect.complex_reciprocal.complex_reciprocal` | [`triton-ascend/complex_reciprocal/`](../../triton-ascend/complex_reciprocal/) | complex reciprocal `1/z` (`z` or `xr, xi`) | the NPU kernel is `complex64` | Ascend 910B |
| `complex_exp` | Triton-Ascend | `oil_gas_ops_prospect.complex_exp.complex_exp` | [`triton-ascend/complex_exp/`](../../triton-ascend/complex_exp/) | complex exponential `e^z` | the NPU kernel is `complex64` | Ascend 910B |
| `interpolate` | Triton-Ascend | `oil_gas_ops_prospect.interpolate.interpolate` | [`triton-ascend/interpolate/`](../../triton-ascend/interpolate/) | 2D/3D linear interpolation; 5D fp32 uses Cube GEMM, 4D uses the native kernel | `float32` for 5D; 4D is supported by the native path | Ascend 910B / 910C (`Ascend910_9382`) |
| `spectral_mlp` | Triton-Ascend | `oil_gas_ops_prospect.spectral_mlp.spectral_mlp` | [`triton-ascend/spectral_mlp/`](../../triton-ascend/spectral_mlp/) | Two-layer low-rank gated MLP on real/imag spectral inputs | `float32` for the NPU kernel | Ascend 910B |
| `Conv3d` / `conv3d` | Composite-Torch | `oil_gas_ops_prospect.conv3d_custom.Conv3d` / `.conv3d` | [`composite-torch/conv3d_custom/`](../../composite-torch/conv3d_custom/) | compatible `nn.Conv3d` / `F.conv3d` implementation within the supported parameter domain (custom forward/backward) | dtypes supported by the underlying PyTorch backend and tested here | supported by the PyTorch backend; tested on CPU / Ascend 910B |
| `complex_addcmul` | Composite-Torch | `oil_gas_ops_prospect.complex_addcmul.complex_addcmul` | [`composite-torch/complex_addcmul/`](../../composite-torch/complex_addcmul/) | complex three-input elementwise `input + value*tensor1*tensor2`, works around the missing complex dtypes in NPU `torch.addcmul` | `complex64` / `complex128` | supported by the PyTorch backend; tested on Ascend 910B |
| `complex_index_select` | Composite-Torch | `oil_gas_ops_prospect.complex_index_select.complex_index_select` | [`composite-torch/complex_index_select/`](../../composite-torch/complex_index_select/) | complex-valued `torch.index_select`, fixes the NPU backward error and bypasses the AiCPU slow forward path | `complex64` / `complex128` | supported by the PyTorch backend; tested on Ascend 910B |

Naming conventions:

- The C++ OpType is PascalCase (`ComplexMul`), the aclnn API is `aclnnComplexMul`.
- Public Python functions use snake_case (`complex_mul`) with no `npu_` prefix.
- The AscendC kernel entry is pinned to a snake_case file name through `opFile.value` / `opInterface.value` (for example `complex_mul`), so renaming the OpType does not touch the kernel sources, but the aclnn API name follows the OpType.

---

## AscendC Operators

The deliverable is a CANN OPP `.run` operator package. Once installed it exposes `aclnn` APIs, and it is called from Python through `ascendc/pybind/`.

### FullWeightingRestrict3d

3D full-weighting restriction

`fine` (`float32 [B, 2D, 2H, 2W]`) → `coarse` (`float32 [B, D, H, W]`)

`coarse[i,j,k] = Σ(u,v,w = −1…1) h[u] h[v] h[w] fine[2i+u, 2j+v, 2k+w], h = [1, 2, 1] / 4`

Center a 27-point periodic stencil on each even grid coordinate. The weights sum to one, so constant fields stay constant.

Supply a contiguous ND tensor with positive dimensions and finite values. All spatial dimensions must be even. Input magnitudes must be at most 1e6.

---

### ComplexMul

Complex element-wise multiply. An AIV-only element-wise operator supporting dynamic rank and dynamic shape.

#### Mathematical Definition

The inputs are treated as two complex numbers \(u = u_r + i u_i\) and \(v = v_r + i v_i\), and the output is \(w = u \cdot v\):

\[
\begin{aligned}
w_r &= u_r v_r - u_i v_i \\
w_i &= u_r v_i + u_i v_r
\end{aligned}
\]

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `ur`, `ui` | real and imaginary part of the first complex number | any rank, identical to each other | `float32` / `ND` |
| input | `vr`, `vi` | real and imaginary part of the second complex number | same as `ur` | `float32` / `ND` |
| output | `wr`, `wi` | real and imaginary part of the product | same as `ur` | `float32` / `ND` |

#### Constraints

- The four inputs and two outputs must share the **same shape, same dtype, `float32`, `ND`**.
- Inputs must be contiguous (the Python binding calls `contiguous()`).
- **AIV-only**: the total element count is split evenly across the AIV cores (32B aligned), and within a core it is further split into tiles by the UB budget. The forward UB model uses 13 tiles (double buffering for 4 input queues and 2 output queues, plus 1 tmp).
- The tiling algorithm lives in `op_host/complex_mul_tiling_core.h` and is covered by [`tests/ut/op_host/complex_mul/test_complex_mul_tiling.cpp`](../../tests/ut/op_host/complex_mul/test_complex_mul_tiling.cpp).
- Python uses the PyTorch reference implementation by default; this operator is called only when the tensors are on the NPU and `OIL_GAS_OPS_COMPLEX_MUL_IMPL` is `ascendc` or `auto`.
- Precision acceptance: relative error with a default threshold of `1e-5` (see [`tests/ascendc/complex_mul/`](../../tests/ascendc/complex_mul/)).
- SoC: forward pass verified on Atlas A2 / 910B and Atlas A3 (`Ascend910_93` family).

The full 910B package includes `ComplexMulGrad`. The 910C package supports only the AscendC forward pass. Python falls back to PyTorch for gradients when the backward operator is missing. With the AscendC path selected and `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1`, backward raises an error.

---

### HaarDwt1d

Single-level Haar transform

`x` (`float32 [B, T]`) → `a` (`float32 [B, ceil(T/2)]`), `d` (`float32 [B, ceil(T/2)]`)

`u = x[2i], v = x[min(2i+1, T−1)], a[i] = (u+v)/√2, d[i] = (u−v)/√2`

Return approximation and detail coefficients in that order. Pair an odd final sample with itself, making the last detail zero.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e6.

---

### ComplexMulGrad

Backward of `ComplexMul`. An AIV-only element-wise operator.

#### Mathematical Definition

For \(w = u \cdot v\) with a known \(\partial L / \partial w = g_w = g_{w_r} + i g_{w_i}\):

\[
\begin{aligned}
g_{u_r} &= g_{w_r} v_r + g_{w_i} v_i \\
g_{u_i} &= -g_{w_r} v_i + g_{w_i} v_r \\
g_{v_r} &= g_{w_r} u_r + g_{w_i} u_i \\
g_{v_i} &= -g_{w_r} u_i + g_{w_i} u_r
\end{aligned}
\]

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `gwr`, `gwi` | real and imaginary part of \(\partial L / \partial w\) | same as the forward inputs | `float32` / `ND` |
| input | `ur`, `ui`, `vr`, `vi` | the inputs saved by the forward | same as `gwr` | `float32` / `ND` |
| output | `gur`, `gui`, `gvr`, `gvi` | \(\partial L / \partial u\) and \(\partial L / \partial v\) | same as `gwr` | `float32` / `ND` |

#### Constraints

- The six inputs and four outputs must share the **same shape, same dtype, `float32`, `ND`**.
- **AIV-only**. The backward UB model uses 21 tiles (double buffering for 6 inputs and 4 outputs, plus tmp).
- The tiling algorithm lives in `op_host/complex_mul_grad_tiling_core.h`, shares `og_elementwise_tiling.h` with the forward, and is covered by the same ophost UT.
- C++ / aclnn can call it directly; from Python it is only triggered through `complex_mul(...).backward()`.

---

### LocalPeakMask1d

Strict local peak mask

`x` (`float32 [B, T]`) → `mask` (`bool [B, T]`)

`mask[i] = (0 < i < T−1) and (x[i] > x[i−1]) and (x[i] > x[i+1])`

Only interior samples strictly above both neighbors qualify. Endpoints and plateaus are never marked. Traces shorter than three samples yield all false.

Supply a contiguous ND tensor with positive dimensions and finite values. The output dtype is bool.

---

### Complex64Mul

Element-wise multiply of interleaved `complex64`. It runs on AIV (vector). Both inputs and the output are `complex64`, and it replaces same-device `u * v`. Dynamic rank and dynamic shape are supported.
On GM the values are stored contiguously as `[r,i,r,i,...]`. The kernel copies a whole tile into UB, splits it with a 16×8 `TransDataTo5HD`, multiplies the planar parts, and packs the product back into interleaved `complex64`.

Relationship to `ComplexMul`: the formula is the same and the entry points are not. `complex_mul(ur, ui, vr, vi) -> (wr, wi)` stays the four planar `float32` tensors. This operator is `complex64_mul(u, v) -> w`. It does not change the OpType, aclnn name, or Python signature of `ComplexMul`. Use this operator when the values are already complex tensors; keep `complex_mul` when the real and imaginary parts are already split. Precision, performance, and memory are in [`tests/reports/complex64_mul_precision_perf_en.md`](../../tests/reports/complex64_mul_precision_perf_en.md).

#### Mathematical Definition

Inputs \(u, v \in \mathbb{C}\), output \(w = u \cdot v\), the same operation as same-device `u * v`.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `u`, `v` | the two complex tensors | any rank, identical to each other | `complex64` / `ND` |
| output | `w` | the product | same as `u` | `complex64` / `ND` |

#### Constraints

- The two inputs and the one output must share the **same shape, same dtype, `complex64`, `ND`**.
- Inputs must be contiguous (the Python binding calls `contiguous()`).
- **AIV-only**: cores and tiles are split by the **number of complex64 values**. Alignment across cores and inside a tile is **64 complex numbers** (one SIMD step / one 16×8 `TransDataTo5HD`), not the shared 32B = 8-float alignment.
- The per-core UB budget is 160KB (192KB per AIV, with 32KB reserved). The forward UB model counts 7 queues + 2 planar buffers, two floats per complex (`UB_SLOT_FACTOR=18`).
- The tiling algorithm lives in `op_host/complex64_mul_tiling_core.h` and is covered by [`tests/ut/op_host/complex64_mul/test_complex64_mul_tiling.cpp`](../../tests/ut/op_host/complex64_mul/test_complex64_mul_tiling.cpp).
- Python uses the PyTorch reference implementation by default; this operator is called only when the tensors are on the NPU and `OIL_GAS_OPS_COMPLEX64_MUL_IMPL` is `ascendc` or `auto`.
- Precision acceptance: relative error with a default threshold of `1e-5` (see [`tests/ascendc/complex64_mul/`](../../tests/ascendc/complex64_mul/)).

There is no separate `complex64_mul_grad` function on the Python side; the backward is invoked through the `torch.autograd.Function` of `complex64_mul`, which calls `Complex64MulGrad`.

---

### MusclMinmodReconstruct

MUSCL reconstruction with minmod

`q` (`float32 [B, N]`) → `left` (`float32 [B, N]`), `right` (`float32 [B, N]`)

`s = minmod(q[i]−q[i−1], q[i+1]−q[i]), left[i] = q[i]−s/2, right[i] = q[i]+s/2`

Use periodic neighbors. For two differences of the same sign, minmod keeps the one of smaller magnitude. Otherwise the slope is zero. Return both faces of each cell.

Supply a contiguous ND tensor with positive dimensions and finite values. Require N ≥ 3 and input magnitudes at most 1e6.

---

### Complex64MulGrad

Backward of `Complex64Mul`. An AIV-only element-wise operator.

#### Mathematical Definition

For \(w = u \cdot v\) with a known \(\partial L / \partial w = g_w\):

\[
g_u = g_w \cdot \overline{v},\qquad g_v = g_w \cdot \overline{u}
\]

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `gw`, `u`, `v` | \(\partial L / \partial w\) and the forward inputs | identical to each other | `complex64` / `ND` |
| output | `gu`, `gv` | \(\partial L / \partial u\) and \(\partial L / \partial v\) | same as `gw` | `complex64` / `ND` |

#### Constraints

- The three inputs and two outputs must share the **same shape, same dtype, `complex64`, `ND`**.
- **AIV-only**. The backward UB model counts 9 queues + 3 planar buffers + 1 pack-back slot (`UB_SLOT_FACTOR=26`), so one tile is shorter than the forward. `gu` and `gv` are two independent outputs, each allocated with the input shape.
- The tiling algorithm lives in `op_host/complex64_mul_grad_tiling_core.h`, shares `og_elementwise_tiling.h` with the forward, and is covered by [`tests/ut/op_host/complex64_mul_grad/test_complex64_mul_grad_tiling.cpp`](../../tests/ut/op_host/complex64_mul_grad/test_complex64_mul_grad_tiling.cpp).
- C++ / aclnn can call it directly; from Python it is only triggered through `complex64_mul(...).backward()`.

---

### PhaseUnwrap1d

Phase unwrapping along time

`phase` (`float32 [B, T]`) → `unwrapped` (`float32 [B, T]`)

`y[0] = phase[0], y[i] = phase[i] + Σ(j=1…i) (wrap(Δ[j]) − Δ[j]), Δ[j] = phase[j] − phase[j−1]`

Keep the first phase of each trace and accumulate whole-period corrections along its time axis.

Supply a contiguous ND tensor with positive dimensions and finite values. Require T ≤ 1048576 and phases of magnitude at most 1e4 radians. The wrap function maps differences to [−π, π] and keeps the original sign at half-period ties.

---

### FusedBiasSoftmax

openfold attention forward fusion: the bias accumulation and the softmax along the last dimension are fused into a single kernel; the low-level aclnn output may alias `x`. It replaces the three launches of `attn_core_inplace_cuda.forward_` (bias1 / bias2 / in-place softmax).

#### Mathematical Definition

\[
y = \mathrm{softmax}(x + b_1 + b_2,\; \mathrm{dim}=-1)
\]

Both \(b_1\) and \(b_2\) may be absent (treated as 0). Non-`fp32` inputs are accumulated and softmaxed in the fp32 domain, then written back in the original dtype.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `x` | logits | `[B, H, Q, S]` | `fp32` / `fp16` / `bf16`, `ND` |
| input (optional) | `bias1` | broadcastable bias (for example a mask bias) | `[B, H, 1, S]` or `[B, H, Q, S]` | same as `x` |
| input (optional) | `bias2` | full-size bias (for example a triangle bias) | `[B, H, Q, S]` | same as `x` |
| output | `y` | softmax probabilities | same as `x` | same as `x` |

The Python `fused_bias_softmax` API is always out of place and accepts non-contiguous inputs. `fused_bias_softmax_` is the explicit in-place API and requires contiguous `x`. The PyTorch reference implementation is also out of place.

#### Constraints

- **Must be 4D.** `S = width` satisfies \(1 \le S \le 4096\); `Q = height`, `B` and `H` must all be greater than 0.
- The `B/H/S` of `bias1` must match `x`, and its `Q` dimension may only be `1` (broadcast) or equal to the `Q` of `x` (full size).
- If `bias2` is present it must be **exactly the same full size** as `x`.
- A bias that is present must have the **same dtype** as `x`.
- **AIV-only**. Rows (`B*H*Q`) are split evenly across the AIV cores, each row's `S` is aligned to 32B, and 32KB of UB is reserved for the high-level SoftMax API.
- tiling keys: `0=fp32`, `1=fp16`, `2=bf16`.
- The tiling algorithm lives in `op_host/fused_bias_softmax_tiling_core.h` and is covered by [`tests/ut/op_host/fused_bias_softmax/test_fused_bias_softmax_tiling.cpp`](../../tests/ut/op_host/fused_bias_softmax/test_fused_bias_softmax_tiling.cpp).
- Precision acceptance ([`tests/ascendc/fused_bias_softmax/`](../../tests/ascendc/fused_bias_softmax/)): fp32 `max_diff ≤ 1e-5`; bf16 contract `atol=2e-2, rtol=4e-3`.

---

### RickerWavelet

Ricker wavelet

`t` (`float32 [N]`) → `wavelet` (`float32 [N]`)

`u = π f (t[i] − tc), wavelet[i] = amplitude × (1 − 2u²) × exp(−u²)`

Evaluate the wavelet in the supplied time order. The center value is amplitude. Samples equidistant from tc have equal values.

Supply a contiguous ND tensor with positive dimensions and finite values. Use seconds for t and tc and Hz for the positive frequency f. All scalars must be finite and abs(amplitude) ≤ 1e6.

---

### FusedSoftmaxGrad

openfold attention backward fusion: it first computes \(g = go \cdot V^\top\), then performs the softmax Jacobian-vector product along the last dimension; the low-level aclnn output may alias `probs`. It replaces `attn_core_inplace_cuda.backward_`, that is `bmm + _softmax_backward_data + copy_`.

#### Mathematical Definition

\[
\begin{aligned}
g &= \mathrm{grad\_output} \cdot V^{\top} \\
\mathrm{out} &= P \odot \bigl(g - \mathrm{rowsum}(P \odot g)\bigr)
\end{aligned}
\]

\(P\) is the forward softmax probability (its last dimension sums to 1). The computation is done in the **fp32 domain** and then written back in the original dtype. `out` is \(\partial L / \partial \mathrm{logits}\).

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `probs` | forward softmax probability \(P\) | `[B, H, Q, S]` | `fp32` / `fp16` / `bf16`, `ND` |
| input | `gradOutput` | \(\partial L / \partial o\) | `[B, H, Q, D]` | same as `probs` |
| input | `values` | attention \(V\) | `[B, H, S, D]` | same as `probs` |
| output | `out` | \(\partial L / \partial \mathrm{logits}\) | same as `probs` | same as `probs` |

The Python `fused_softmax_grad` API is always out of place and accepts non-contiguous inputs. `fused_softmax_grad_` is the explicit in-place API and requires contiguous `probs`. The PyTorch reference implementation is also out of place.

`Q ≠ S` is legal (the openfold MSA / triangle attention shapes).

#### Constraints

- **Must be 4D.** `B/H` must match across the three inputs; the trailing dimension `D` of `gradOutput` and `values` must be identical and greater than 0; `Q` and `S` must be greater than 0.
- The three inputs must share the **same dtype**, one of `fp32` / `fp16` / `bf16`.
- Path dispatch (the tiling key, consistent with `TILING_KEY_IS` in the kernel):

  | key | Path | Condition |
  |-----|------|-----------|
  | 0 | pure vector (AIV) | `fp32` |
  | 1 | pure vector (AIV) | `fp16` |
  | 2 | pure vector (AIV) | `bf16` with `S%16 ≠ 0` or `D%16 ≠ 0` |
  | 3 | MIX_AIC_1_2 (AIC matmul → workspace → AIV JVP) | `bf16` with `S%16==0` and `D%16==0` |

- `fp32` / `fp16` do not use the cube: the Ascend 910B fixpipe C is structurally limited to 16 bits, and the quantization error of storing `g` as half would exceed the fp32 contract (`rtol=1e-4`).
- The vector path requires that the \(V\) plane (`S * pad(D) * 4` bytes) plus roughly 48KB of headroom fits into the AIV UB; otherwise tiling fails.
- The MIX path workspace is the 16MB system reservation plus a `g` buffer of `B*H*Q*S*sizeof(half)`.
- The tiling algorithm lives in `op_host/fused_softmax_grad_tiling_core.h` and is covered by [`tests/ut/op_host/fused_softmax_grad/test_fused_softmax_grad_tiling.cpp`](../../tests/ut/op_host/fused_softmax_grad/test_fused_softmax_grad_tiling.cpp).
- Precision acceptance shares the directory with the forward: fp32 `max_diff ≤ 1e-5`; bf16 `atol=2e-2, rtol=4e-3`. On the MIX path the half-`g` quantization error is amplified by `rowsum(P⊙g)` proportionally to \(\sum P^2\), so production inputs are expected to be softmax distributions.

`attention_core(q, k, v, bias1, bias2)` is a composed wrapper over the two operators above following the semantics of openfold `AttentionCoreFunction.apply`; it is not a standalone OPP operator. For its mathematical definition see the [API List](api_list.md#attention_core).

### SeismicTimePowerGain

Seismic time-power gain

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

`y[b,i] = x[b,i] × (t0 + i × dt)^p, i = 0…T−1`

Apply the same gain to all traces at a given sample index. Negative exponents are allowed. A zero exponent leaves the data unchanged.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e6. Use t0 > 0 and dt ≥ 0 in seconds. All scalars and both endpoint times t must be finite, with abs(p × ln(t)) ≤ 40 at both ends.

---

### Conv3DGelu

A cube+vector fusion of Conv3d and the tanh-approximation GELU. It matches the tanh approximation that `F.gelu` / `nn.GELU` actually run on NPU, which is also CPU `F.gelu(approximate="tanh")`. CPU `nn.GELU()` defaults to erf and is not the reference for this operator.

#### Mathematical Definition

\[
y = \text{gelu}_{\tanh}(\text{conv3d}(x, W, b))
\]

\[
\text{gelu}_{\tanh}(x) = \frac{x}{1 + \exp(-1.5957691216057308\,(x + 0.044715\, x^3))}
\]

For 1×1 kernels with unit stride and dilation and zero padding, the operator writes directly to the NCDHW output. Large volumes can be split along the output depth. The default `policy="memory"` recomputes the pre-activation for the full volume, a sample or a window during backward. The A3 six-window path for 64×256² temporarily caches `dZ` shared by adjacent windows within that backward pass. `policy="speed"` keeps the FP32 pre-activation.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `x` | feature map | `NCDHW` | `float32` |
| input | `filter` | kernel | `(C_out, C_in/groups, Kd, Kh, Kw)` | `float32` |
| input | `bias` | optional bias | `(C_out,)` | `float32` |
| output | `y` | result after GELU | `NCDHW` | `float32` |

#### Constraints

- `float32` and `groups=1` only. `groups` other than 1, or a `stride` / `padding` / `dilation` whose length is not 1 or 3, raises `ValueError`. When `padding_mode` is not `zeros`, Python pads first. `policy` accepts only `"memory"` and `"speed"`.
- Precision is checked against CPU `F.gelu(F.conv3d(...), approximate="tanh")` with `torch_npu.npu.conv.allow_hf32` off, and the relative error must be `< 1e-5`. See [`tests/ascendc/conv3d_gelu/`](../../tests/ascendc/conv3d_gelu/).
- Required shapes match the original `oil_gas_ops` conv3d_gelu cases, including `(2, 32, 160, 160, 160)` with a `3×3×3` kernel.

### SpectralWhiteningSmooth

Spectral whitening with amplitude smoothing

`z` (`complex64 [B, F]`) → `y` (`complex64 [B, F]`)

`y[i] = z[i] / max(mean(abs(z[j]) for j in W(i)), epsilon)`

Average magnitudes over the centered window, using only in-range bins. Divide both components by the same positive value to preserve phase.

Supply a contiguous ND tensor with positive dimensions and finite values. Supply the spectrum directly. Each real and imaginary component must have magnitude at most 1e4. W(i) is centered at i and clipped to the row. Use an odd window in [1, 65535], even if it exceeds the row length, and epsilon in [1e-6, 1e4].

---

### CustomGRUV2

A fused NPU kernel for a single-layer GRU with gate order `[r; z; n]` matching PyTorch `nn.GRU`. The forward writes the full-time-step hidden sequence `y` and the final hidden state `output_h`; no custom backward kernel is written — the backward is carried by Python autograd (a computation graph built from native PyTorch operators). tanh uses the `2·sigmoid(2x)−1` stable form.

#### Mathematical Definition

For time step \(t\) (\(h_{t-1} \to h_t\), gate order `[r; z; n]`):

\[
\begin{aligned}
r_t &= \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{t-1} + b_{hr}) \\
z_t &= \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{t-1} + b_{hz}) \\
n_t &= \tanh(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn})) \\
h_t &= (1 - z_t) \odot n_t + z_t \odot h_{t-1}
\end{aligned}
\]

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `x` | input sequence | `[B, T, F]` | `float32` / `ND` |
| input | `weight_ih` | input-hidden weights (stacked in gate order `[r; z; n]`) | `[3H, F]`; bidirectional `[2, 3H, F]` | `float32` / `ND` |
| input | `weight_hh` | hidden-hidden weights | `[3H, H]`; bidirectional `[2, 3H, H]` | `float32` / `ND` |
| input (optional) | `bias_ih` | input-side bias | `[3H]`; bidirectional `[2, 3H]` | `float32` / `ND` |
| input (optional) | `bias_hh` | hidden-side bias (always passed on the aclnn side; the Python wrapper fills zeros when `None`) | `[3H]`; bidirectional `[2, 3H]` | `float32` / `ND` |
| output | `y` | hidden sequence at every time step | `[num_dirs, B, T, H]` | `float32` / `ND` |
| output | `output_h` | final-time-step hidden state | `[num_dirs, B, H]` | `float32` / `ND` |

#### Constraints

- `float32` and `ND` only.
- The gate order is `[r; z; n]`, matching `torch.nn.GRU` (the `weight_ih` layout is identical to `nn.GRU.weight_ih_l0`).
- tanh is computed with the `2·sigmoid(2x)−1` stable form.
- Precision acceptance against `nn.GRU`: forward threshold `0.003` (`tests/ascendc/custom_gru_v2/unit/test_forward_precision.py:67`); `gradcheck` thresholds `atol=1e-4, rtol=1e-3, eps=1e-6` (`tests/ascendc/custom_gru_v2/unit/test_manual_backward_gradcheck.py:154`); stability requires 10 repeated runs with identical input to be fully `torch.equal` (`tests/ascendc/custom_gru_v2/test_plan.md:234`).
- Performance quota shapes: `B=1, T=1000, H=24` (single long sequence) and `B=32, T=100, H=24` (batch), see `tests/ascendc/custom_gru_v2/performance/bench_forward.py` (`test_perf_fwd_001_single_long_seq` / `test_perf_fwd_002_batch`).
- Test entry point: [`tests/ascendc/custom_gru_v2/`](../../tests/ascendc/custom_gru_v2/) (`run_test.sh` / `run_all_tests.sh`).
- See the [performance analysis and optimization plan](../../tests/reports/custom_gru_v2_precision_perf.md#性能定位与后续优化计划) (in Chinese).

---

### TraceAgcRms

RMS automatic gain control

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

`y[i] = x[i] / max(sqrt(mean(x[j]² for j in W(i))), epsilon)`

Compute the RMS over a centered window clipped to the trace. Count only valid samples and apply the floor after the square root.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e4. W(i) is centered at i and clipped to the row. Use an odd window in [1, 65535], even if it exceeds the row length, and epsilon in [1e-6, 1e4].

---

### ROIAlignRotated

detectron2 rotated ROIAlign. AIV-only; the output is split into 64B-aligned slabs.

#### Mathematical Definition

For ROI \(k\), channel \(c\), output bin \((ph,pw)\):

\[
\begin{aligned}
c_x &= x^{ctr}_k s - 0.5,\quad c_y = y^{ctr}_k s - 0.5 \\
w_r &= w_k s,\quad h_r = h_k s,\quad \theta = a_k\pi/180 \\
y &= y_y\cos\theta - x_x\sin\theta + c_y \\
x &= y_y\sin\theta + x_x\cos\theta + c_x
\end{aligned}
\]

where \(y_y = -h_r/2 + ph\cdot h_r/PH + (i_y+0.5)h_r/(PH\cdot g_h)\) and \(x_x\) is analogous;
\(g_h,g_w\) come from `sampling_ratio` (when 0, \(\lceil h_r/PH\rceil\), \(\lceil w_r/PW\rceil\)).
The result is the average over \(g_h g_w\) bilinear samples. Boundary semantics match
detectron2 CUDA exactly: return 0 when \(y<-1\) or \(y>H\) or \(x<-1\) or \(x>W\);
clamp \(y/x<0\) to 0; clamp the low index to \(H-1/W-1\).

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `input` | feature map | `[N,C,H,W]` | `float32` / `ND` |
| input | `rois` | `(batch_idx, x_ctr, y_ctr, width, height, angle_deg)` | `[K,6]` | `float32` / `ND` |
| attrs | `spatial_scale` / `pooled_height` / `pooled_width` / `sampling_ratio` | ROI scale and output bins | scalar | — |
| output | `out` | pooled features | `[K,C,PH,PW]` | `float32` / `ND` |

#### Constraints

- `input` is 4D and `rois.shape[1] == 6`; `pooled_h/pooled_w > 0`, `sampling_ratio >= 0`, `spatial_scale > 0`.
- AIV-only; output split into 64B slabs, max 16KB per slab.
- Precision: fp32 `max_abs <= 1e-5`; the independent golden is detectron2 `ROIAlignRotated_cpu.cpp`.
- Tests: [`tests/ascendc/roi_align_rotated/`](../../tests/ascendc/roi_align_rotated/), [`tests/st/aclnnROIAlignRotated/`](../../tests/st/aclnnROIAlignRotated/).

---

### TraceLinearDetrend

Linear detrending

`x` (`float32 [B, T]`) → `residual` (`float32 [B, T]`)

`c[i] = i − (T−1)/2, m = Σ(c[i] × x[i]) / Σ(c[i]²), residual[i] = x[i] − mean(x) − m × c[i]  (T > 2)`

Fit a line by least squares to each trace using centered sample indices. Return zero residuals for one or two samples.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e4.

---

### ROIAlignRotatedGrad

Backward of `ROIAlignRotated`. AIV-only; `grad_input` is split into exclusive 64B slabs.

#### Mathematical Definition

\[
g_{n,c,y_l,x_l} \mathrel{+}= \frac{g^{out}_{k,c,ph,pw} w_1}{g_h g_w},\quad \ldots
\]

The four bilinear weights \(w_1..w_4\) are the same as the forward. Out-of-bound indices are
skipped. No `atomicAdd` is used: every output element belongs to exactly one slab; each core
accumulates in UB and writes the slab back.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `grad_output` | \(\partial L/\partial out\) | `[K,C,PH,PW]` | `float32` / `ND` |
| input | `rois` | same as forward | `[K,6]` | `float32` / `ND` |
| attrs | `spatial_scale` / `pooled_height` / `pooled_width` / `sampling_ratio` / `batch_size` / `channels` / `height` / `width` | forward shape and attrs | scalar | — |
| output | `grad_input` | \(\partial L/\partial input\) | `[N,C,H,W]` | `float32` / `ND` |

#### Constraints

- Row coverage, 64B alignment and the UB budget are asserted by ophost UT.
- At most 128KB UB per core; extremely large `W` falls back to the per-element scalar path.
- Precision: fp32 `max_abs <= 1e-5`; tests share the forward directory.

---

### TraceZeroCrossingRate

Zero-crossing rate

`x` (`float32 [B, T]`) → `rate` (`float32 [B]`)

`rate = count((x[i−1] < 0) != (x[i] < 0), i = 1…T−1) / (T−1)  (T > 1)`

Count sign changes between adjacent samples. Both signed zeros are nonnegative. Return zero for a singleton trace.

Supply a contiguous ND tensor with positive dimensions and finite values. The Ascend C path requires T−1 ≤ 2147483647.

---

### SwapAlign2Nat

detectron2 TensorMask `SwapAlign2Nat`. AIV-only; the output is partitioned by complete rows (64B-aligned core boundaries) with row-wise channel mixing and Gather.

#### Mathematical Definition

Input \(X\in\mathbb{R}^{N\times C\times H\times W}\), \(C=V\cdot U\), \(V=U=\sqrt C\).
\(V'=\lambda V,\ U'=\lambda U,\ H'=\lceil H/\lambda\rceil,\ W'=\lceil W/\lambda\rceil\).

For output \((n,v',u',y,x)\):

\[
\begin{aligned}
o_x &= x\lambda + u' - U'/2 + 0.5,\quad o_y = y\lambda + v' - V'/2 + 0.5 \\
o_u &= (u'+0.5)/\lambda - 0.5,\quad o_v = (v'+0.5)/\lambda - 0.5
\end{aligned}
\]

Take floor/ceil neighbours of \((o_x,o_y,o_u,o_v)\) and sum 16 four-dimensional linear
interpolation terms; any out-of-bound axis contributes `pad_val`, not 0.

The fractional parts of \(o_y\) and \(o_x\) depend only on \(v'/u'\), not on \(y/x\). After
fixing an output channel the whole plane is a **fixed-phase 2D resample**: 1-2 source rows per
row, 1-2 source columns per column, and at most 4 source channels per pixel. The kernel loads
source rows into UB in bands, mixes channels with vector ops, and uses Gather for the fixed
stride; out-of-bound `pad_val` is handled by an analytic correction instead of per-element
branches.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `x` | input features | `[N,C,H,W]`, `C` is a perfect square | `float32` / `ND` |
| attrs | `lambda_val` / `pad_val` | unit-length ratio (>=1) / out-of-bound padding (default -6) | scalar | — |
| output | `y` | output features | `[N,V'U',H',W']` | `float32` / `ND` |

#### Constraints

- Input is 4D; `C=V*U` with `V==U`; `lambda_val >= 1`; `H/W` may be 0.
- AIV-only; output partitioned by complete rows with 64B-aligned core start offsets; at most 128KB UB per core.
- Extremely large `W` (when the vectorized buffers do not fit) automatically falls back to the per-element scalar path, so every valid shape remains executable.
- Precision: fp32 `max_abs <= 1e-5`; CPU float64 `gradcheck` plus an adjoint identity with
  the pad constant term.
- Tests: [`tests/ascendc/swap_align2nat/`](../../tests/ascendc/swap_align2nat/), [`tests/st/aclnnSwapAlign2Nat/`](../../tests/st/aclnnSwapAlign2Nat/).

---

### SwapAlign2NatGrad

Backward of `SwapAlign2Nat`. AIV-only; `grad_input` is partitioned by complete rows with 64B-aligned core boundaries.

#### Mathematical Definition

The forward is a fixed-phase λ-times upsampling; its transpose maps each input pixel to at most
one output pixel per reference output channel (up to 2x2 when λ=1 with a half phase). The
backward therefore gathers the needed output rows into UB, extracts columns per input row,
weights and accumulates them, then writes complete rows back. Out-of-bound terms are skipped;
every input element has a single owner, uses a fixed accumulation order, and no atomics.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `grad_output` | \(\partial L/\partial y\) | `[N,V'U',H',W']` | `float32` / `ND` |
| attrs | `lambda_val` / `batch_size` / `channels` / `height` / `width` | forward shape and attrs | scalar | — |
| output | `grad_input` | \(\partial L/\partial x\) | `[N,C,H,W]` | `float32` / `ND` |

#### Constraints

- Slab coverage is asserted by ophost UT.
- Precision matches the forward; forward and backward satisfy the adjoint identity.

---

## Triton-Ascend Operators

The deliverable is a set of Triton kernels inside the Python whl, with autograd support. On the NPU the dense Fourier basis matrix is run on the cube as a `tl.dot` GEMM; when not on an NPU, or when Triton is unavailable, it falls back to `torch.fft` with identical interface semantics.

### real_rfft

Performs a real forward FFT along the given dimension and returns the real and imaginary parts of the half spectrum.

#### Mathematical Definition

For a real sequence of length \(n\) (`norm="ortho"`):

\[
X[k] = n^{-1/2} \sum_{t=0}^{n-1} x[t]\, e^{-2\pi i k t / n},\quad k = 0,1,\ldots,\lfloor n/2 \rfloor
\]

The implementation builds and caches basis matrices (`make_basis`):

\[
\begin{aligned}
\mathrm{rfft\_cos}[t,k] &= n^{-1/2}\cos(2\pi k t / n) \\
\mathrm{rfft\_sin}[t,k] &= -n^{-1/2}\sin(2\pi k t / n)
\end{aligned}
\]

then computes \(X_r = x \cdot \mathrm{rfft\_cos}\) and \(X_i = x \cdot \mathrm{rfft\_sin}\). The frequency axis has length \(n//2+1\).

The backward (autograd) maps \((\partial L/\partial X_r,\, \partial L/\partial X_i)\) back to \(\partial L/\partial x\) with the same basis, matching `torch.fft.rfft(..., norm="ortho")`.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `x` | real signal | any rank, with length \(n\) along `dim` | the NPU kernel computes and returns `float32` |
| input | `dim` | dimension to transform along | scalar | `int` |
| input | `norm` | normalization | only `"ortho"` is accepted | `str` |
| input | `block_n` / `block_m` / `block_k` | Triton GEMM tiling; `None` lets the implementation choose | optional | `int` |
| output | `xr`, `xi` | real and imaginary part of the half spectrum | `dim` becomes \(n//2+1\), other dimensions unchanged | `float32` |

#### Constraints

- **Only `norm="ortho"` is supported**; other values raise `ValueError`.
- On an NPU with Triton available the fused kernel is used; otherwise it falls back to `torch.fft.rfft`, which allows a precision self-check on CPU.
- Basis matrices are cached by `(n, device, norm)`.
- `block_m` defaults to 512 and can be overridden with `OIL_GAS_OPS_FFT_BLOCK_M`; the implementation shrinks it to fit the 910B L0C capacity and automatically retries with half the value on overflow.
- autograd is supported.

---

### real_irfft

Reconstructs a real signal of length \(n\) from the real and imaginary parts of a half spectrum; the conjugate-symmetric negative frequencies are filled in by the implementation following `torch.fft.irfft`.

#### Mathematical Definition

With `norm="ortho"` it is equivalent to `torch.fft.irfft(torch.complex(xr, xi), n=n, dim=dim, norm="ortho")`. On the basis-matrix side:

\[
\begin{aligned}
w[0] &= 1,\quad w[k] = 2\ (1 \le k < (n+1)//2),\quad \text{Nyquist (}n\text{ even)}=1 \\
\mathrm{irfft\_cos}[t,k] &= n^{-1/2}\, w[k]\, \cos(2\pi k t / n) \\
\mathrm{irfft\_sin}[t,k] &= n^{-1/2}\, w[k]\, \sin(2\pi k t / n)
\end{aligned}
\]

\[
y[t] = \sum_{k=0}^{n//2} \bigl( X_r[k]\,\mathrm{irfft\_cos}[t,k] - X_i[k]\,\mathrm{irfft\_sin}[t,k] \bigr)
\]

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `xr`, `xi` | real and imaginary part of the half spectrum | identical to each other; `dim` must be \(n//2+1\) | the NPU kernel is `float32` |
| input | `n` | length of the reconstructed real signal | scalar | `int` |
| input | `dim` | dimension to transform along | scalar | `int` |
| input | `norm` | normalization | only `"ortho"` is accepted | `str` |
| input | `block_k` / `block_m` / `block_n` | Triton GEMM tiling; `None` lets the implementation choose | optional | `int` |
| output | `y` | reconstructed real signal | length \(n\) along `dim`, other dimensions unchanged | same as `xr` |

#### Constraints

- **Only `norm="ortho"` is supported**; other values raise `ValueError`.
- `xr.shape` must equal `xi.shape`, otherwise `ValueError` is raised.
- On the NPU path, `xr.shape[dim] != n//2+1` raises `ValueError`.
- When not on an NPU, or when Triton is unavailable, it falls back to `torch.fft.irfft`.
- It shares the basis cache and `OIL_GAS_OPS_FFT_BLOCK_M` with `real_rfft`.
- autograd is supported.

`make_basis(n, device, norm)` is an internal helper that normally needs no direct call; for its signature see the [API List](api_list.md#make_basis).

---

### real_rfft2

Two-dimensional real forward FFT. Both A2 and A3 use a fused complex-axis kernel that matches `torch.fft.rfft2` and returns the half spectrum as two real tensors.

#### Mathematical definition

\[
X[k_1,k_2] = \sum_{t_1}\sum_{t_2} x[t_1,t_2]\, e^{-2\pi i (k_1 t_1/h + k_2 t_2/w)},\quad k_2 = 0,\ldots,\lfloor w/2\rfloor
\]

Equivalent to `torch.fft.rfft2(x, dim=(d_1,d_2), norm=norm)`: the `d_2` axis has length \(w//2+1\) while `d_1` keeps the full spectrum length.

The NPU path applies a 1-D real transform on the half-spectrum axis, then a complex DFT kernel on each remaining axis. A2 and A3 share the 128/256 last-axis specialization, aligned layout and resident complex axis. A3 plane fusion, packed butterflies and volume paths stay A3-only.

#### Inputs / outputs

| Direction | Name | Meaning | Shape | dtype |
|-----------|------|---------|-------|-------|
| Input | `x` | real signal | any rank; the NPU path requires `float32` | `float32` |
| Input | `s` | signal lengths of the two transformed axes | optional, `None` keeps the input sizes | `int` sequence |
| Input | `dim` | the two transformed axes | must be distinct; the half spectrum lives on `dim[1]` | `int` sequence |
| Input | `norm` | normalization | `"backward"` (default) or `"ortho"` | `str` |
| Input | `block_n` / `block_m` / `block_k` | tiling forwarded to the 1-D kernels | optional | `int` |
| Output | `xr`, `xi` | half-spectrum real and imaginary parts | `dim[1]` becomes \(w//2+1\), `dim[0]` unchanged | `float32` |

#### Constraints

- `norm` accepts only `"backward"` / `"ortho"`; other values raise `ValueError`.
- `dim` must contain exactly two distinct, in-range elements.
- The truncation / zero-padding semantics of `s` match `torch.fft`.
- Outside an NPU, without Triton, or for a non-`float32` input it falls back to `torch.fft.rfft2`.
- It computes in `ortho` internally; `backward` is converted by a global \(\sqrt{hw}\) factor.
- A non-last-axis transform longer than the internal threshold (320) moves the axis to last first, avoiding a strided-kernel compile failure.
- On 910B2 the fused path versus same-device `torch.fft.rfft2` is about 2.24x forward and 3.35x inverse for `[1,128,128,128]`,
  and about 6.61x forward for `[1,35,128,128,128]`. Versus the master composition path those two forward cases are about 10.57x and 5.01x.
  See [`triton-ascend/real_fft/README_en.md`](../../triton-ascend/real_fft/README_en.md).
- autograd is supported.

---

### real_irfft2

Two-dimensional real inverse FFT, the inverse of `real_rfft2`, matching `torch.fft.irfft2`.

#### Mathematical definition

The axes run in reverse order: a complex inverse on each remaining axis, then a 1-D `real_irfft` on the half-spectrum axis. The `backward` normalization is converted by dividing by \(\sqrt{hw}\).

#### Inputs / outputs

| Direction | Name | Meaning | Shape | dtype |
|-----------|------|---------|-------|-------|
| Input | `xr`, `xi` | half-spectrum real and imaginary parts | identical to each other; `dim[1]` is \(w//2+1\) | `float32` |
| Input | `s` | output lengths of the two axes | optional; `None` infers them from the spectrum shape | `int` sequence |
| Input | `dim` | the two transformed axes | distinct | `int` sequence |
| Input | `norm` | normalization | `"backward"` (default) or `"ortho"` | `str` |
| Input | `block_k` / `block_m` / `block_n` | tiling forwarded to the 1-D kernels | optional | `int` |
| Output | `y` | real signal | `dim[0]` is \(h\), `dim[1]` is \(w\) | same as `xr` |

#### Constraints

- `xr.shape` must equal `xi.shape`, otherwise `ValueError` is raised.
- `dim[1]` must be the half-spectrum axis; `s` truncates / zero-pads that axis with the same torch semantics.
- Outside an NPU, without Triton, or for a non-`float32` input it falls back to `torch.fft.irfft2`.
- The non-last-axis `irfft` along the way also has the axis-move fallback, so lengths above the threshold do not trigger a kernel compile failure.
- autograd is supported.

For implementation and debugging details see [`triton-ascend/real_fft/README_en.md`](../../triton-ascend/real_fft/README_en.md).

---

### real_rfft3 / real_irfft3

The 3D transforms match `torch.fft.rfftn` and `torch.fft.irfftn` on three distinct axes. The lengths in `s` specify truncation or zero padding in axis order. Only `dim[-1]` has a half spectrum. The forward transform returns separate real and imaginary tensors. Specify `s` to reconstruct odd lengths. Both `backward` and `ortho` are supported. All six axis orders were tested on A3 with `float32` inputs of shape 128³ and 128 × 256 × 256. On 910B2, representative axis orders of 128³ and 128 × 256 × 256, plus `[1,35,128,128,128]`, were verified.

---

### complex_reciprocal

Reciprocal of a complex64 tensor. Seismic inversion workloads use it in place of `aclnnReciprocal`, which runs on Ai_Cpu on the NPU.

#### Mathematical Definition

For \(z = a + ib\):

\[
w = \frac{1}{z} = \frac{\bar{z}}{|z|^2} = \frac{a - ib}{a^2 + b^2}
\]

- **stable path** (default): scale by \(t = |a| + |b|\) and compute \(w = \frac{\hat{a} - i\,\hat{b}}{t\,(\hat{a}^2 + \hat{b}^2)}\) with \(\hat{a} = a/t,\ \hat{b} = b/t\), which is algebraically equal to \(\frac{a - ib}{a^2+b^2}\) but avoids overflow and underflow of \(a^2+b^2\);
- **naive path**: compute \(a^2+b^2\) directly. Bandwidth is higher (about 10%), but the result is wrong when \(|z|\) falls outside roughly \([10^{-19}, 1.8\times10^{19}]\).

Backward: \(\partial(1/z)/\partial z = -1/z^2 = -w^2\). The kernel supports both interleaved and real/imag-separated gradient outputs.

The two-argument form `complex_reciprocal(xr, xi)` computes \(1/(xr + i\,xi)\). Passing the parts separately avoids the Ai_Cpu operator that would otherwise build a complex64 tensor. Two tensors with more than one element must have matching shapes, devices, and dtypes. A scalar or single-element tensor can broadcast as a scalar.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `z` | complex tensor | arbitrary | `complex64` |
| output | `w` | reciprocal | same as `z` | `complex64` |
| input | `xr`, `xi` | real / imaginary part (at least one is a tensor) | two tensors with more than one element must have matching shapes | `float32` or a scalar |
| output | `w` | `1/(xr + i*xi)` | shape of the multi-element input, or a scalar result | `complex64` |

#### Constraints

- The NPU kernel accepts only `complex64` / `float32`. On CPU, or for other data types, it falls back to the torch reference (including autograd).
- From `2^30` elements on, the kernel takes the int64 offset branch (selected automatically; covered by AOT). A single tensor of more than `2^31 - 1` elements is rejected with `ValueError`, because the in-block int32 arithmetic would wrap around.
- `block_size` is the number of complex elements per tile, `2048` by default. It is rounded down to a power of two and clamped to `[16, 2048]`, and can be overridden with `OIL_GAS_OPS_RECIP_BLOCK`.
- autograd is supported (a custom backward kernel), as are both entries (interleaved and real/imag-separated).

For implementation and usage notes see [`triton-ascend/complex_reciprocal/README.md`](../../triton-ascend/complex_reciprocal/README.md).

---

### complex_exp

The exponential of a complex64 tensor, replacing the Ai_Cpu `aclnnExp` path on NPU (the f32 version of the same operator runs on AiCore with a "good" rating, while complex64 drops to AiCpu and degrades by roughly 2500x).

#### Mathematical definition

For \(z = a + ib\):

\[
w = e^z = e^a (\cos b + i\sin b)
\]

Backward: \(f(z) = e^z\) is holomorphic and \(f'(z) = e^z = w\). Under the torch complex autograd convention,
\(\text{grad}_z = g \cdot \overline{w}\), computed by the kernel from the saved forward output.
Second order and higher derivatives are supported: when the backward pass itself runs in grad mode
(`create_graph=True` / `gradcheck`), `backward` evaluates the equivalent `g * conj(w)` with torch ops so
autograd can differentiate the result again.

#### Inputs / outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| Input | `z` | complex exponential input | any | `complex64` |
| Output | `w` | exponential | same as `z` | `complex64` |

#### Constraints

- The NPU kernel accepts only `complex64`; on CPU or for other dtypes it falls back to `torch.exp` (including autograd).
- Numerics follow `cexpf` (what `torch.exp(complex64)` uses), including "an `inf * 0` product must not turn a zero imaginary part into NaN" and the case where the real part stays finite while `a` is in the overflow band:
  - `b == 0` (including `-0.0`) returns `exp(a) + i*b` directly, so a pure-real overflow yields `inf+0j` rather than `inf+nanj`.
  - For `a > ln(FLT_MAX)` (about 88.72) the real part may still be finite (e.g. `89+1j` → `2.43e38+infj`). The kernel uses `s = exp(a/4)` multiplied four times instead of letting `exp(a)` overflow first, so the result matches torch.
  - When `b` is `±inf` or NaN the result follows `cexpf`: `a == -inf` gives `0`, `a == +inf` gives `inf`, everything else NaN.
  - Underflow and the plain finite case match the float32 `exp/cos/sin` composition.
- **Known limitation**: the triton-ascend backend's `tl.sin` / `tl.cos` (and the CANN `libdevice` variants) do no argument reduction once `|b| >= 2^25` (33554432), so the result stops matching `torch.exp` from there. Phase angles in this operator's target workloads are small; for large-magnitude imaginary parts use `torch.exp`.
- More than `2^31` elements is unsupported; from `2^30` elements the int64 offset branch is used (selected automatically, for both forward and backward; covered by AOT).
- `block_size` is the number of complex elements per tile (a power of two, clamped to `[16, 2048]`); it can be overridden with `OIL_GAS_OPS_EXP_BLOCK`.
- The Triton kernel has a fixed host dispatch/launch overhead (about 0.26 ms per call); for very small inputs (roughly below `3×10^4` elements) it can be slower than `torch.exp`. The operator targets large tensors (measured 12x–160x); for tiny inputs, call `torch.exp` directly.
- Recorded verification results are under [`tests/triton/complex_exp/report/`](../../tests/triton/complex_exp/report/).

For implementation and usage notes see [`triton-ascend/complex_exp/README.md`](../../triton-ascend/complex_exp/README.md).

---

### interpolate

2D/3D linear interpolation. For 5D `float32` `trilinear` input, each spatial axis is evaluated as one batched GEMM on the Cube unit; 4D `bilinear` and other signatures fall back to `F.interpolate`.

#### Mathematical definition

For one axis, linear interpolation is a matrix multiply:

\[
Y = X W,\qquad W\in\mathbb{R}^{n_{\text{in}}\times n_{\text{out}}}
\]

Each column of \(W\) has two non-zero entries when `align_corners=False`:

\[
W_{i_0,j}=1-w_j,\qquad W_{i_1,j}=w_j
\]

3D trilinear interpolation is the separable composition of the three axes:

\[
Y = \bigl((X W_w) W_h\bigr) W_d
\]

The implementation runs three batched GEMMs in `W -> H -> D` order:
`M = batch × remaining spatial extent`, `K = input axis length`, and
`N = output axis length`. Each pass uses a persistent grid of `num_aicore`
programs; tile counts and block sizes are `tl.constexpr`, while shapes and
strides are runtime arguments. The weight matrices are generated by calling
PyTorch's own `F.interpolate` on an identity matrix, so they match the native
fp32 weights exactly.

#### Inputs and outputs

| Direction | Name | Meaning | Shape | Dtype |
|-----------|------|---------|-------|-------|
| Input | `x` | input features | 4D `[B,C,H,W]` or 5D `[B,C,D,H,W]` | `float32` for the NPU kernel |
| Input | `size` | target spatial size | 2- or 3-tuple | `int` |
| Input | `mode` | interpolation mode | `"bilinear"` (4D) or `"trilinear"` (5D) | `str` |
| Input | `align_corners` | alignment mode | `False` / `True` | `bool` |
| Output | `y` | interpolation result | spatial dims replaced by `size` | same as `x` |

#### Constraints

- The NPU fast path supports only 5D `float32` `trilinear`, with either `align_corners` value. 4D, `nearest`, `bicubic`, `scale_factor`, `antialias`, fp16/bf16 and fp64 fall back to `F.interpolate`.
- The fast path requires an explicit `size`; `scale_factor` uses the native kernel.
- Outputs smaller than 128 MiB use the native kernel. This threshold and the 1 GiB per-launch chunk budget are internal implementation details, not public environment variables.
- First-order autograd is supported; the backward is three axis GEMMs with transposed weights. 4D uses native `F.interpolate` autograd.
- Recorded verification results are under [`tests/triton/interpolate/report/`](../../tests/triton/interpolate/report/).

For implementation, environment variables and debugging notes see [`triton-ascend/interpolate/README.md`](../../triton-ascend/interpolate/README.md).

### spectral_mlp

A two-layer low-rank MLP over the real/imaginary parts of an rFFT spectrum:
layer 1 maps `d -> rank -> dm` with GELU, layer 2 maps `dm -> rank -> d` without
activation. The small GEMMs, per-mode gates, biases and GELU of both layers are
fused into a single kernel; the activation between the layers never round-trips
through global memory.

#### Mathematical definition

With `x = xr + i·xi` and one weight set per group `g`:

\[
\begin{aligned}
X_{1r} &= x_r U_1, & X_{1i} &= x_i U_1 \\
\text{sum}_1 &= X_{1r}\odot g_{1r} + X_{1i}\odot g_{1i}, &
\text{diff}_1 &= X_{1r}\odot g_{1r} - X_{1i}\odot g_{1i} \\
h_{1r} &= \text{diff}_1 V_1 + b_{1r}, & h_{1i} &= \text{sum}_1 V_1 + b_{1i} \\
o_{1r} &= \mathrm{GELU}(h_{1r}), & o_{1i} &= \mathrm{GELU}(h_{1i}) \\
X_{2r} &= o_{1r} U_2, & X_{2i} &= o_{1i} U_2 \\
y_r &= (X_{2r}\odot g_{2r} - X_{2i}\odot g_{2i}) V_2 + b_{2r}, &
y_i &= (X_{2r}\odot g_{2r} + X_{2i}\odot g_{2i}) V_2 + b_{2i}
\end{aligned}
\]

`U1/U2` contract the feature axis and `V1/V2` contract the low-rank axis; the
gates are indexed by `(L, G, rank)`. GELU uses
`x / (1 + exp(-1.5957691·(x + 0.044715·x³)))`.

#### Inputs and outputs

| Direction | Name | Meaning | Shape | Dtype |
|-----------|------|---------|-------|-------|
| Input | `xr` / `xi` | real / imaginary spectrum | `(B, L, *spatial, G, d)` | `float32` |
| Input | `up1` | layer-1 up projection | `(G, d, rank)` | `float32` |
| Input | `down1` | layer-1 down projection | `(G, dm, rank)` | `float32` |
| Input | `up2` | layer-2 up projection | `(G, dm, rank)` | `float32` |
| Input | `down2` | layer-2 down projection | `(G, d, rank)` | `float32` |
| Input | `gate1_r` / `gate1_i` | layer-1 gates | `(L, G, rank)` | `float32` |
| Input | `gate2_r` / `gate2_i` | layer-2 gates | `(L, G, rank)` | `float32` |
| Input | `bias1_r` / `bias1_i` | layer-1 biases | `(G, dm)` | `float32` |
| Input | `bias2_r` / `bias2_i` | layer-2 biases | `(G, d)` | `float32` |
| Input | `block_m` / `block_m_bwd` | tile size along `S` (power of two, clamped by the UB budget) | scalar | `int` |
| Output | `yr` / `yi` | output real / imaginary parts | same as `xr` | `float32` |

#### Constraints

- The NPU kernel supports `float32` only. Non-NPU input, missing Triton, or any
  non-`float32` operand falls back to the equivalent PyTorch implementation
  (`einsum` with the same GELU approximation).
- `d / dm / rank` are padded to the next power of two of at least 16 inside the
  kernel; spatial axes are arbitrary and flattened into `S`.
- First-order autograd is supported. The forward stores no intermediates; the
  backward recomputes the layer up-projections and activation from the inputs.
- **Memory**: the activation between the two layers never round-trips through GM.
  On the business shape `B=1, L=64, S=128x128, G=8, d=16, dm=16, rank=8` the
  intermediates that no longer stay resident total `16·B·L·S·G·(rank+dm)` bytes
  ≈ 3.0 GB (≈ 0.39 GB at `64³`). Training-step peak memory drops from 7.17 GB
  to 4.12 GB (-3.04 GB, -42.5%; baseline is the native `einsum + npu_gelu`).
- **Performance**: baseline is the same-device fp32 two-layer `einsum` plus
  per-mode gates, biases and `npu_gelu`. On that shape the forward goes from
  28.7 ms to 12.8 ms (2.24x, -55.3%), and forward+backward from 189.1 ms to
  165.0 ms (1.15x, -12.8%). The forward stores no intermediates; the backward
  recomputes `x1/h1/o1/x2` from the inputs. Defaults are `block_m=512` and
  `block_m_bwd=256`.
- Recorded verification results are under [`tests/triton/spectral_mlp/report/`](../../tests/triton/spectral_mlp/report/).

For implementation and tuning notes see [`triton-ascend/spectral_mlp/README.md`](../../triton-ascend/spectral_mlp/README.md).

---

## Composite-Torch Operators

The deliverable is a pure PyTorch composed module inside the Python whl (`torch.autograd.Function` organizes the forward/backward, with no custom kernel), behaving identically on CPU and NPU.

### Conv3d

A compatible implementation of `torch.nn.Conv3d` / `F.conv3d` within the supported parameter domain below. When the `torch.npu` interface is detected, the module uses the custom `conv3d` forward/backward by default; otherwise it falls back to `F.conv3d`. weight/bias remain top-level parameters, so the state_dict keys match those of `nn.Conv3d`.

#### Mathematical Definition

Within the supported parameter domain, the forward uses the same 3D cross-correlation definition as `F.conv3d`. Given \(\partial L/\partial \text{out}\), the backward produces three gradients:

\[
\begin{aligned}
\text{grad\_bias}[o] &= \sum_{n,d,h,w} \text{grad\_out}[n,o,d,h,w] \\
\text{grad\_weight} &= \texttt{torch.nn.grad.conv3d\_weight}(\text{input}, \text{grad\_out}, \ldots) \\
\text{grad\_in} &= \texttt{F.conv3d}\bigl(\widetilde{\text{grad\_out}},\ \text{flip}(W)^{\top},\ \text{pad}=d(K{-}1)-p,\ \ldots\bigr)
\end{aligned}
\]

where \(\widetilde{\text{grad\_out}}\) is the zero-dilated grad_output (with \(s-1\) zeros inserted between elements when stride>1, and `output_padding` padding it back to the input size), and \(\text{flip}(W)^{\top}\) is the spatial flip plus in/out channel transpose (transposed within each group when groups>1). Negative padding crops both sides of the dilated tensor.

#### Inputs and Outputs

| Direction | Name | Meaning | shape | dtype |
|-----------|------|---------|-------|-------|
| input | `x` | input features | \((N, C_{in}, D, H, W)\) or unbatched \((C_{in}, D, H, W)\) | data types supported by the underlying PyTorch backend and tested in this repository |
| output | `output` | output features | \((N, C_{out}, D_{out}, H_{out}, W_{out})\) or unbatched \((C_{out}, D_{out}, H_{out}, W_{out})\) | same as the input outside autocast; tested CPU autocast follows the PyTorch target dtype |

`kernel_size`, `stride`, numeric `padding`, and `dilation` accept an `int` or a 3-element sequence (tuple or list), and `groups` is an `int`. The module's `padding_mode` supports `zeros` / `reflect` / `replicate` / `circular`. The string padding values `"same"` / `"valid"` are supported and are converted to explicit padding before the convolution; `"same"` requires a stride of 1, otherwise `ValueError` is raised. The current `Conv3d` constructor does not have the `device` / `dtype` keyword arguments of `nn.Conv3d`.

#### Constraints and Behavior

- `use_custom` is enabled by default when the `torch.npu` interface is detected; tests may force `module.use_custom = True` to drive the custom path on CPU.
- Both batched 5D and unbatched 4D inputs are supported. The output preserves the input rank and input gradients retain the input shape.
- Arguments accept only the supported types and values above; mathematical consistency applies only to this parameter domain and combinations covered by this repository.
- With `padding_mode != 'zeros'`, the input goes through `F.pad` first and then enters the custom Function with `conv_padding=0`; gradients propagate through the autograd of `F.pad`.
- The weight/bias state_dict keys interoperate with `nn.Conv3d`.
- dtype support depends on the underlying PyTorch backend and must be covered by the corresponding CPU / NPU tests in this repository before being listed as supported.
- Complex inputs are supported: the backward conjugates the flipped weight, and the complex weight gradient is recombined from real-valued `conv3d_weight` calls on the real and imaginary parts (`torch.nn.grad.conv3d_weight` itself takes real tensors only).
- For the specific large-kernel depthwise NPU shapes covered here, the step-by-step backward avoids an L1 buffer limit observed in the native backward. This observation is not a guarantee for every large kernel or arbitrary shape.

#### Verification

- Precision / performance cases: [`tests/composite/conv3d_custom/`](../../tests/composite/conv3d_custom/) (the listed parameter combinations, training call patterns, and performance baselines).
- Existing cases cover selected CPU float64/float32 combinations, specified NPU float32 shapes, and CPU complex128/complex64 plus NPU complex64 ([`test_conv3d_custom_complex.py`](../../tests/composite/conv3d_custom/test_conv3d_custom_complex.py), including double backward via `gradcheck` / `gradgradcheck` on CPU complex128). Conclusions apply only to cases that were actually executed and passed, not to unlisted parameters or data types.
- With PyTorch 2.7.1+cpu, float32 inputs/parameters under CPU autocast (`dtype=torch.bfloat16`) are compared with native `F.conv3d` for the forward and input/weight/bias gradients; gradients of the original leaves remain float32. This describes only the CPU mode actually tested, not arbitrary low-precision inputs or NPU AMP support. Random gradients in this mode use an L2 relative-error limit of `1e-2`; ordinary float32 acceptance remains `1e-5`.
- The complex NPU cases run with `torch.npu.conv.allow_hf32 = False` (restored afterwards). Under the default HF32 setting some gradients show a relative error of roughly `2e-4`, which is not accepted against the full fp32 threshold.

For implementation and usage notes see [`composite-torch/conv3d_custom/README.md`](../../composite-torch/conv3d_custom/README.md) (Chinese).

### complex_addcmul

Complex three-input elementwise operator, implemented purely by composing PyTorch ops, to work around the missing complex dtype support in NPU `torch.addcmul`.

#### Definition

\[
\text{out} = \text{input} + \text{value} \cdot \text{tensor1} \cdot \text{tensor2}
\]

Complex multiplication follows \((a+bi)(c+di) = (ac-bd) + (ad+bc)i\), numerically equivalent to `torch.addcmul` within the domain where all three inputs are complex.

#### Inputs / Output

| Direction | Name | Meaning | Shape | dtype |
|-----------|------|---------|-------|-------|
| Input | `input` | Addend | any rank | `complex64` / `complex128` |
| Input | `tensor1`, `tensor2` | Multiplicands, broadcastable | may differ from `input` | `complex64` / `complex128`; promoted via `torch.promote_types` when they differ from `input` |
| Input | `value` | Scalar multiplier, default `1.0` | scalar | real or complex scalar, or a 0-dim tensor (no `requires_grad`) |
| Output | — | Broadcast shape of the three inputs | broadcast result | promoted via `torch.promote_types` |

#### Constraints

- All three inputs must be complex; real inputs should use `torch.addcmul` directly, this operator raises `TypeError`. The native `torch.addcmul` also accepts mixed forms on CPU (e.g. a complex addend with real multiplicands); that input domain is **not** covered here.
- The three dtypes may differ (e.g. `complex64` mixed with `complex128`); they are promoted via `torch.promote_types` before computing.
- Follows PyTorch broadcasting; backward reduces gradients back to each input's original shape.
- Complex multiplication is delegated to [`complex_mul`](#complexmul). `ComplexMul` accepts `float32` only, so only `complex64` maps onto the AscendC kernel (on NPU with `OIL_GAS_OPS_COMPLEX_MUL_IMPL=ascendc`); `complex128` always uses the torch expression.
- Accuracy: versus CPU `torch.addcmul`, the max absolute error is <= 1e-5 for `complex64` and <= 2e-14 for `complex128` in both forward and backward (floating-point rounding, not bit-exact).

See [`composite-torch/complex_addcmul/README.md`](../../composite-torch/complex_addcmul/README.md) for implementation and usage notes (Chinese).

The operator can be removed once upstream adds complex dtype support to `aclnnAddcmul`; see
[cann/oil-gas-ops-prospect#29](https://gitcode.com/cann/oil-gas-ops-prospect/issues/29).

---

### complex_index_select

Complex-valued `torch.index_select`, implemented purely by composing PyTorch ops, to fix two defects of the complex path on NPU: the native backward (`aclnnIndexAdd`) rejects complex dtypes outright, and the native complex64 forward is dispatched to the AiCPU scalar kernel (`GatherV2`), two orders of magnitude slower than the float32 `GatherV3` for large shapes.

#### Definition

\[
\text{out}[i_0,\dots,i_{\text{dim}}=k,\dots] = \text{input}[i_0,\dots,i_{\text{dim}}=\text{index}[k],\dots]
\]

Rows are gathered along `dim` by `index`, numerically equivalent to `torch.index_select(input, dim, index)`. The backward accumulates, for each input position, the gradients of all occurrences that selected it:

\[
\text{grad\_input}[\ldots, j, \ldots] = \sum_{k:\ \text{index}[k]=j} \text{grad\_out}[\ldots, k, \ldots]
\]

#### Inputs / Output

| Direction | Name | Meaning | Shape | dtype |
|-----------|------|---------|-------|-------|
| Input | `input` | Tensor to gather from | any rank (except 0-dim), any layout | `complex64` / `complex128` |
| Input | `dim` | Axis to gather along | scalar | `int` (negative allowed) |
| Input | `index` | Row indices, may repeat or be empty | 1-D `[M]` | `int32` / `int64` |
| Output | — | Gathered result | `input` with the `dim` axis replaced by `M` | same as `input` |

#### Constraints

- The input must be complex; real gathers are natively available on every backend and should use `torch.index_select` directly, this operator raises `TypeError`.
- Contiguous inputs with `dim < input.dim() - 1` take the flat path: after `view(float)` the row width doubles while the row count is unchanged, so the gather byte pattern matches a "complex-aware kernel" and the bandwidth matches the float32 baseline. A last-axis `dim` (including 1-D tensors) or a non-contiguous input takes the real/imag path (real and imaginary parts gathered separately, then recombined), still far faster than the native AiCPU path.
- The backward is `zeros + index_add_` (on the real view), isomorphic to the native `index_select` backward; duplicate indices accumulate by occurrence count, and first-order gradients match the native. Double backward is unavailable, same as the native (the backward formula contains no differentiable saved tensors).
- Accuracy: versus CPU `torch.index_select`, the forward is a pure gather and bit-exact; the max absolute backward error is <= 1e-5 for `complex64` and <= 2e-14 for `complex128` (measured ~2.5e-7 with duplicate indices on 910B2).
- Performance (910B2 / CANN 9.0.0 / torch_npu 2.7.1, complex64 forward vs native, public-API end-to-end): ~115-135x for the frequency volume `(4,64,80,144,144) x dim=1 x M=16` (173-189ms -> 1.4ms), ~124-144x for the row-gather `(65536,1024) x dim=0 x M=16384`, ~113-124x for the long strip `(2^20,4) x dim=0 x M=2^18`, ~30-39x for the mid-block `(16384,256) x dim=0 x M=8192` (dispatch-overhead-bound at this size), ~22-23x for the 1-D fallback `(2^20,) x M=2^17` (real/imag path); kernel-level bandwidth evidence (`GatherV3` AiCore 47.3µs vs `GatherV2` AiCPU 9.66ms) in ISSUE #61. The backward (forward + backward combined; no native baseline since the native errors out) versus the same-byte float32 native baseline: 0.99-1.00x for large shapes (>= 268MB of movement) and 0.68x for the mid-block (33MB); the gap is a constant Python dispatch/view overhead (fwd alone 0.112ms vs 0.028ms) that amortizes with data size, not a bandwidth loss; the ratio is reproducible via the `fwdbwd-baseline` lines of `verify_complex_index_select.py --mode perf`.
- Out-of-range or negative index values follow the underlying backend, same as the native.
- Verification records: ISSUE #61 and `tests/composite/complex_index_select/`.

See [`composite-torch/complex_index_select/README.md`](../../composite-torch/complex_index_select/README.md) for implementation and usage notes (Chinese).
