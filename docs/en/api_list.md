# API List

English | [简体中文](../zh/api_list.md)

All public APIs are exposed by the Python package `oil_gas_ops_prospect`. That directory does not exist in the source tree: at packaging time `setup.py` explicitly maps `ascendc/pybind/`, `triton-ascend/real_fft/`, `triton-ascend/complex_reciprocal/`, `triton-ascend/complex_exp/`, `triton-ascend/interpolate/`, `triton-ascend/spectral_mlp/`, `composite-torch/conv3d_custom/`, `composite-torch/complex_addcmul/`, and `composite-torch/complex_index_select/` under the same package name, while when running straight from the in-repo sources with no whl installed, `scripts/local_pkg.py` discovers them automatically and provides the same import path.

```text
oil_gas_ops_prospect
├── full_weighting_restrict3d # full_weighting_restrict3d, torch_full_weighting_restrict3d
├── complex_mul           # complex_mul, torch_complex_mul, torch_complex_mul_grad
├── haar_dwt1d            # haar_dwt1d, torch_haar_dwt1d
├── complex64_mul         # complex64_mul, torch_complex64_mul, torch_complex64_mul_grad
├── local_peak_mask1d     # local_peak_mask1d, torch_local_peak_mask1d
├── fused_bias_softmax    # fused_bias_softmax, fused_softmax_grad, attention_core, torch_*
├── muscl_minmod_reconstruct # muscl_minmod_reconstruct, torch_muscl_minmod_reconstruct
├── conv3d_gelu           # conv3d_gelu
├── phase_unwrap_1d       # phase_unwrap_1d, torch_phase_unwrap_1d
├── custom_gru_v2         # custom_gru_v2, CustomGRU
├── ricker_wavelet        # ricker_wavelet, torch_ricker_wavelet
├── roi_align_rotated     # roi_align_rotated, ROIAlignRotated, torch_roi_align_rotated
├── seismic_time_power_gain # seismic_time_power_gain, torch_seismic_time_power_gain
├── swap_align2nat        # swap_align2nat, SwapAlign2Nat, torch_swap_align2nat
├── spectral_whitening_smooth # spectral_whitening_smooth, torch_spectral_whitening_smooth
├── real_fft              # real_rfft, real_irfft, real_rfft2, real_irfft2, real_rfft3, real_irfft3, make_basis
├── trace_agc_rms         # trace_agc_rms, torch_trace_agc_rms
├── complex_reciprocal    # complex_reciprocal (either z or xr, xi)
├── trace_linear_detrend  # trace_linear_detrend, torch_trace_linear_detrend
├── complex_exp           # complex_exp
├── trace_zero_crossing_rate # trace_zero_crossing_rate, torch_trace_zero_crossing_rate
├── interpolate           # interpolate, bilinear, trilinear
├── spectral_mlp          # spectral_mlp
├── conv3d_custom         # Conv3d; functional submodule: conv3d
├── complex_addcmul       # complex_addcmul
└── complex_index_select  # complex_index_select
```

For mathematical definitions, shape / dtype constraints and precision thresholds see the [Operator List](op_list.md).

---

## `oil_gas_ops_prospect.full_weighting_restrict3d`

### `full_weighting_restrict3d`

`full_weighting_restrict3d(fine: torch.Tensor) -> torch.Tensor`

`fine` (`float32 [B, 2D, 2H, 2W]`) → `coarse` (`float32 [B, D, H, W]`)

Center a 27-point periodic stencil on each even grid coordinate. The weights sum to one, so constant fields stay constant.

Supply a contiguous ND tensor with positive dimensions and finite values. All spatial dimensions must be even. Input magnitudes must be at most 1e6.

`OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_FULL_WEIGHTING_RESTRICT3D=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward computes the input gradient using PyTorch operations. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/full_weighting_restrict3d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.full_weighting_restrict3d import full_weighting_restrict3d

os.environ["OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL"] = "ascendc"
fine = torch.ones(1, 2, 4, 6).to("npu:0")
coarse = full_weighting_restrict3d(fine)
print(coarse.cpu())
```

[Build and test](../../tests/ascendc/full_weighting_restrict3d/README.md) · [ACLNN](../../examples/aclnn/full_weighting_restrict3d/)

---

## `oil_gas_ops_prospect.complex_mul`

### `complex_mul`

```python
from oil_gas_ops_prospect.complex_mul import complex_mul

def complex_mul(
    ur: torch.Tensor,
    ui: torch.Tensor,
    vr: torch.Tensor,
    vi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]
```

Complex element-wise multiply \((u_r, u_i) \cdot (v_r, v_i) \rightarrow (w_r, w_i)\). Python exposes backward through `torch.autograd.Function`. There is no separate public `complex_mul_grad` function.

The full 910B package includes `ComplexMulGrad`. The 910C package supports only the AscendC forward pass. Python falls back to PyTorch for gradients when the backward operator is missing. With the AscendC path selected and `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1`, backward raises an error.

| Parameter | Type | Description |
|-----------|------|-------------|
| `ur`, `ui` | `torch.Tensor` | real and imaginary part of the first complex number. The AscendC path requires `float32`, identical shapes and contiguous memory |
| `vr`, `vi` | `torch.Tensor` | real and imaginary part of the second complex number, same shape as `ur` |

Returns `(wr, wi)` with the same shape as the inputs.

**Implementation selection**: the PyTorch reference implementation is used by default. The AscendC fused operator is called only when the tensors are on the NPU and `OIL_GAS_OPS_COMPLEX_MUL_IMPL` is set to `ascendc` or `auto`. On failure it silently falls back to PyTorch unless `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL=1` is set. With `IMPL=ascendc`, tensors not on the NPU and the custom operator being required raises `RuntimeError`.

### Reference Implementations

The same module also exports two pure PyTorch functions for comparison and CPU testing:

```python
def torch_complex_mul(
    ur: torch.Tensor, ui: torch.Tensor, vr: torch.Tensor, vi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]

def torch_complex_mul_grad(
    gwr: torch.Tensor, gwi: torch.Tensor,
    ur: torch.Tensor, ui: torch.Tensor, vr: torch.Tensor, vi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

The formulas and constraints are those of [Operator List · ComplexMul / ComplexMulGrad](op_list.md#complexmul). Neither uses the NPU custom operator.

---

## `oil_gas_ops_prospect.haar_dwt1d`

### `haar_dwt1d`

`haar_dwt1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`

`x` (`float32 [B, T]`) → `a` (`float32 [B, ceil(T/2)]`), `d` (`float32 [B, ceil(T/2)]`)

Return approximation and detail coefficients in that order. Pair an odd final sample with itself, making the last detail zero.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e6.

`OIL_GAS_OPS_HAAR_DWT1D_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_HAAR_DWT1D=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward computes the input gradient using PyTorch operations. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/haar_dwt1d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.haar_dwt1d import haar_dwt1d

os.environ["OIL_GAS_OPS_HAAR_DWT1D_IMPL"] = "ascendc"
x = torch.tensor([[1., 3., 5.]]).to("npu:0")
a, d = haar_dwt1d(x)
print(a.cpu(), d.cpu())
```

[Build and test](../../tests/ascendc/haar_dwt1d/README.md) · [ACLNN](../../examples/aclnn/haar_dwt1d/)

---

## `oil_gas_ops_prospect.complex64_mul`

### `complex64_mul`

```python
from oil_gas_ops_prospect.complex64_mul import complex64_mul

def complex64_mul(
    u: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor
```

Interleaved `complex64` element-wise multiply \(u \cdot v \rightarrow w\). It is wrapped in a `torch.autograd.Function` whose backward is carried by the OPP operator `Complex64MulGrad`; there is **no** separate public `complex64_mul_grad` function in Python.

| Parameter | Type | Description |
|-----------|------|-------------|
| `u`, `v` | `torch.Tensor` | the two complex tensors. The AscendC path requires `complex64`, identical shapes and contiguous memory |

Returns `w` with the same shape and dtype as the inputs.

**Implementation selection**: the PyTorch reference implementation is used by default. The AscendC fused operator is called only when the tensors are on the NPU and `OIL_GAS_OPS_COMPLEX64_MUL_IMPL` is set to `ascendc` or `auto`. On failure it silently falls back to PyTorch unless `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL=1` is set. With `IMPL=ascendc`, tensors not on the NPU and the custom operator being required raises `RuntimeError`.

On 910B do not call `torch.randn(..., dtype=torch.complex64)` directly (`aclnnInplaceNormal` does not support it). Draw two float tensors and combine them with `torch.complex`.

This is not a dtype overload of `complex_mul`. See [Operator List · Complex64Mul](op_list.md#complex64mul).

### Reference Implementations

```python
def torch_complex64_mul(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor

def torch_complex64_mul_grad(
    gw: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]
```

The formulas and constraints are those of [Operator List · Complex64Mul / Complex64MulGrad](op_list.md#complex64mul). Neither uses the NPU custom operator.

---

## `oil_gas_ops_prospect.local_peak_mask1d`

### `local_peak_mask1d`

`local_peak_mask1d(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `mask` (`bool [B, T]`)

Only interior samples strictly above both neighbors qualify. Endpoints and plateaus are never marked. Traces shorter than three samples yield all false.

Supply a contiguous ND tensor with positive dimensions and finite values. The output dtype is bool.

`OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_LOCAL_PEAK_MASK1D=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. The result is non-differentiable and carries no gradient. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/local_peak_mask1d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.local_peak_mask1d import local_peak_mask1d

os.environ["OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL"] = "ascendc"
x = torch.tensor([[-2., -1., -3., 0.]]).to("npu:0")
mask = local_peak_mask1d(x)
print(mask.cpu())
```

[Build and test](../../tests/ascendc/local_peak_mask1d/README.md) · [ACLNN](../../examples/aclnn/local_peak_mask1d/)

---

## `oil_gas_ops_prospect.fused_bias_softmax`

### `fused_bias_softmax`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_bias_softmax

def fused_bias_softmax(
    x: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
) -> torch.Tensor
```

\(y = \mathrm{softmax}(x + \mathrm{bias1} + \mathrm{bias2},\, -1)\).

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `torch.Tensor` | logits, `[B, H, Q, S]`, `fp32` / `fp16` / `bf16` |
| `bias1` | `torch.Tensor` or `None` | `[B, H, 1, S]` broadcast or `[B, H, Q, S]` full size; `None` means no bias |
| `bias2` | `torch.Tensor` or `None` | `[B, H, Q, S]`; `None` means no bias |

Returns softmax probabilities with the same shape / dtype as `x`. This API is always out of place and supports non-contiguous inputs without modifying `x`.

### `fused_bias_softmax_`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_bias_softmax_

def fused_bias_softmax_(x, bias1=None, bias2=None) -> torch.Tensor
```

Computes the same result in place and returns `x`. The input must be contiguous.

**Implementation selection**: PyTorch by default. AscendC is used when the tensors are on the NPU and `OIL_GAS_OPS_FUSED_BIAS_SOFTMAX_IMPL` is `ascendc` or `auto`. Failures fall back silently unless `OIL_GAS_OPS_REQUIRE_ASCENDC_FUSED_BIAS_SOFTMAX=1`.

### `fused_softmax_grad`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_softmax_grad

def fused_softmax_grad(
    probs: torch.Tensor,
    grad_output: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor
```

Computes \(g = \mathrm{grad\_output} \cdot V^{\top}\) first, then the softmax JVP, yielding \(\partial L / \partial \mathrm{logits}\).

| Parameter | Type | Description |
|-----------|------|-------------|
| `probs` | `torch.Tensor` | forward softmax probabilities, `[B, H, Q, S]` (`Q ≠ S` is legal) |
| `grad_output` | `torch.Tensor` | \(\partial L / \partial o\), `[B, H, Q, D]` |
| `values` | `torch.Tensor` | \(V\), `[B, H, S, D]` |

The three inputs share a dtype (`fp32` / `fp16` / `bf16`). Returns a tensor with the same shape as `probs`. This API is always out of place and supports non-contiguous inputs without modifying `probs`. The implementation switch is shared with `fused_bias_softmax`.

### `fused_softmax_grad_`

```python
from oil_gas_ops_prospect.fused_bias_softmax import fused_softmax_grad_

def fused_softmax_grad_(probs, grad_output, values) -> torch.Tensor
```

Computes the same result in place and returns `probs`. The input must be contiguous.

### `attention_core`

```python
from oil_gas_ops_prospect.fused_bias_softmax import attention_core

def attention_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
) -> torch.Tensor
```

An equivalent wrapper for openfold `AttentionCoreFunction.apply`. It is **not** a standalone OPP operator but a forward/backward composition:

```text
forward:   logits = q @ k^T
           probs  = softmax(logits + bias1 + bias2, -1)   # fused_bias_softmax
           o      = probs @ v
backward:  grad_v = probs^T @ go                          # before probs is overwritten, matching the original CUDA ordering
           g_logits = softmax_jvp(probs, go, v)           # the AscendC fused branch overwrites its contiguous internal probs passed to the extension
           grad_bias* = sum g_logits over the broadcast dimensions of each bias
           grad_q = g_logits @ k
           grad_k = (q^T @ g_logits)^T
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `q` | `torch.Tensor` | query, `[B, H, Q, D]` |
| `k` | `torch.Tensor` | key, `[B, H, S, D]` |
| `v` | `torch.Tensor` | value, `[B, H, S, D]` |
| `bias1` | `torch.Tensor` or `None` | typically `[B, H, 1, S]` (mask bias) |
| `bias2` | `torch.Tensor` or `None` | typically `[B, H, Q, S]` (triangle bias) |

Returns `o` with shape `[B, H, Q, D]`. autograd is supported; on an NPU with `ascendc`/`auto` the forward and backward each use one of the two fused operators. Usage matches openfold: `o = attention_core(q, k, v, mask_bias, triangle_bias)`.

For the CPU reference path with float32 inputs, biases follow PyTorch right-aligned broadcasting and each bias gradient has its original shape; for example, a `[H, 1, S]` bias receives a `[H, 1, S]` gradient. This does not broaden the fused NPU input contract; additional NPU bias shapes have not been validated by this change.

### Reference Implementations

```python
def torch_fused_bias_softmax(
    x: torch.Tensor, bias1: torch.Tensor | None = None, bias2: torch.Tensor | None = None,
) -> torch.Tensor

def torch_fused_softmax_grad(
    probs: torch.Tensor, grad_output: torch.Tensor, values: torch.Tensor,
) -> torch.Tensor
```

Both compute in the fp32 domain, are not in place, and write back in the original dtype. They exist for comparison and CPU testing.

---

## `oil_gas_ops_prospect.muscl_minmod_reconstruct`

### `muscl_minmod_reconstruct`

`muscl_minmod_reconstruct(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`

`q` (`float32 [B, N]`) → `left` (`float32 [B, N]`), `right` (`float32 [B, N]`)

Use periodic neighbors. For two differences of the same sign, minmod keeps the one of smaller magnitude. Otherwise the slope is zero. Return both faces of each cell.

Supply a contiguous ND tensor with positive dimensions and finite values. Require N ≥ 3 and input magnitudes at most 1e6.

`OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_MUSCL_MINMOD_RECONSTRUCT=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward computes the input gradient using PyTorch operations. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/muscl_minmod_reconstruct_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.muscl_minmod_reconstruct import muscl_minmod_reconstruct

os.environ["OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL"] = "ascendc"
q = torch.tensor([[0., 1., 2., 4.]]).to("npu:0")
left, right = muscl_minmod_reconstruct(q)
print(left.cpu(), right.cpu())
```

[Build and test](../../tests/ascendc/muscl_minmod_reconstruct/README.md) · [ACLNN](../../examples/aclnn/muscl_minmod_reconstruct/)

---

## `oil_gas_ops_prospect.custom_gru_v2`

Both 910B and 910C support AscendC forward. PyTorch recomputes the sequence for backward, batching input projections per direction.

### `custom_gru_v2`

```python
from oil_gas_ops_prospect.custom_gru_v2 import custom_gru_v2

def custom_gru_v2(
    x: torch.Tensor,
    weight_ih: torch.Tensor,
    weight_hh: torch.Tensor,
    bias_ih: torch.Tensor | None,
    bias_hh: torch.Tensor | None,
    hidden_size: int,
    bidirectional: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]
```

Single-layer GRU forward with gate order `[r; z; n]` matching `torch.nn.GRU`; tanh uses the `2·sigmoid(2x)−1` stable form. Returns `(y, output_h)`: `y` has shape `[num_dirs, B, T, H]` and `output_h` has shape `[num_dirs, B, H]`; with `bidirectional=True`, `num_dirs = 2` and the reverse direction walks the time axis backwards.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `torch.Tensor` | input sequence `[B, T, F]`, `float32` |
| `weight_ih` | `torch.Tensor` | input-hidden weights `[3H, F]`; bidirectional `[2, 3H, F]`. Layout matches `nn.GRU.weight_ih_l0` |
| `weight_hh` | `torch.Tensor` | hidden-hidden weights `[3H, H]`; bidirectional `[2, 3H, H]` |
| `bias_ih` | `torch.Tensor \| None` | input-side bias `[3H]` (bidirectional `[2, 3H]`); the wrapper fills zeros when `None` |
| `bias_hh` | `torch.Tensor \| None` | hidden-side bias `[3H]` (bidirectional `[2, 3H]`); the wrapper fills zeros when `None` |
| `hidden_size` | `int` | hidden dimension `H` |
| `bidirectional` | `bool` | default `False`; `True` enables bidirectional mode |

**Implementation selection**: for non-NPU tensors, or when the pybind extension `custom_gru_v2_npu` is unavailable, it falls back to a pure PyTorch reference implementation (a per-time-step loop, with autograd); for NPU tensors with the extension available it runs `aclnnCustomGRUV2`. Setting the environment variable `OIL_GAS_OPS_REQUIRE_ASCENDC_CUSTOM_GRU_V2=1` disables silent fallback: a non-NPU input or a failed extension import raises `RuntimeError` directly.

For the mathematical definition, shape / dtype constraints and precision thresholds see the [Operator List](op_list.md#customgruv2).

The module also exports the nn.Module `CustomGRU(input_size, hidden_size, bidirectional=False, bias=True)`: `weight_ih` / `weight_hh` are top-level parameters, and `forward(x)` returns `(y, output_h)` with the same semantics as the functional entry point.

**Hidden size envelope note (UB budget after the D2 numeric fix, v4 approved item)**: the kernel keeps `(batchPerBlock + 8) * Ha` floats of resident vectorized buffers per block (`Ha` = hidden rounded up to 8; 8 = gates r/z/n (3) + r/z/t1/t2 (4) + the Div constant buffer (1) introduced by the numeric accuracy fix), and the Host enforces a 176KiB (45056 float slots) budget. With a single batchPerBlock the **UB budget permits Ha=5000** (`(1+8)*5000*4 = 45000 B ≤ 176KiB`), and `Ha=5008` and above are rejected by tiling; the per-core batch cap is `floor(45056 / Ha) − 8` (further constrained by the actual batch and core count). Device verification has been performed up to H=1500 (bidirectional memcheck) and H=5000 (forward smoke; memcheck timed out only due to instrumentation overhead). The larger envelope based on 7 fixed vectors (e.g. H=5100) is no longer supported after the numeric accuracy fix.

**Bidirectional (`bidirectional=True`) semantics notice**: the module holds a single `[3H, F_in]` weight; in bidirectional mode the kernel host contract requires the wrapper to replicate this single set of weights ("tied-direction" reuse — both directions share the same parameters and only differ in time-axis traversal order). This differs from PyTorch `nn.GRU(bidirectional=True)`, which keeps independent per-direction parameters `[3H, F_in] ×2`. For the standard bidirectional parameter semantics call `custom_gru_v2` directly with `weight_ih/weight_hh` shaped `[2, 3H, F_in]` (or flat `[6H, F_in]`, first half = forward, second half = reverse). Also note: with `bidirectional=True` every `forward` copies the weights/biases once before entering the kernel (a temporary of about `6H×(F_in+H)+12H` floats); for hot paths and large models prefer the functional entry with pre-flattened persisted weights.

---

## `oil_gas_ops_prospect.phase_unwrap_1d`

### `phase_unwrap_1d`

`phase_unwrap_1d(phase: torch.Tensor) -> torch.Tensor`

`phase` (`float32 [B, T]`) → `unwrapped` (`float32 [B, T]`)

Keep the first phase of each trace and accumulate whole-period corrections along its time axis.

Supply a contiguous ND tensor with positive dimensions and finite values. Require T ≤ 1048576 and phases of magnitude at most 1e4 radians. The wrap function maps differences to [−π, π] and keeps the original sign at half-period ties.

`OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_PHASE_UNWRAP_1D=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward passes the gradient through where the winding count is locally constant. At a jump the derivative is undefined. The backward pass follows the PyTorch reference branch for half-period ties. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/phase_unwrap_1d_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.phase_unwrap_1d import phase_unwrap_1d

os.environ["OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL"] = "ascendc"
phase = torch.tensor([[3., -3., -2.8]]).to("npu:0")
unwrapped = phase_unwrap_1d(phase)
print(unwrapped.cpu())
```

[Build and test](../../tests/ascendc/phase_unwrap_1d/README.md) · [ACLNN](../../examples/aclnn/phase_unwrap_1d/)

---

## `oil_gas_ops_prospect.real_fft`

### `real_rfft`

```python
from oil_gas_ops_prospect.real_fft import real_rfft

def real_rfft(
    x: torch.Tensor,
    dim: int,
    norm: str = "ortho",
    block_n: int | None = None,
    block_m: int | None = None,
    block_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]
```

Performs a real forward FFT along `dim` and returns two real tensors `(real, imag)` whose `dim` axis has length `n // 2 + 1`. autograd is supported.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `torch.Tensor` | input real tensor with length \(n\) along `dim` |
| `dim` | `int` | dimension to transform along |
| `norm` | `str` | **only `"ortho"` is supported**; other values raise `ValueError` |
| `block_n`, `block_m`, `block_k` | `int` or `None` | Triton kernel tiling; `None` lets the implementation choose. `block_m` can also be overridden with `OIL_GAS_OPS_FFT_BLOCK_M` (default 512) |

On an NPU with Triton available the fused kernel is used (computing and returning `float32`); otherwise it falls back to `torch.fft.rfft`.

### `real_irfft`

```python
from oil_gas_ops_prospect.real_fft import real_irfft

def real_irfft(
    xr: torch.Tensor,
    xi: torch.Tensor,
    n: int,
    dim: int,
    norm: str = "ortho",
    block_k: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
) -> torch.Tensor
```

Reconstructs a real signal of length `n` from the half-spectrum real part `xr` and imaginary part `xi`. autograd is supported.

| Parameter | Type | Description |
|-----------|------|-------------|
| `xr`, `xi` | `torch.Tensor` | real and imaginary part of the half spectrum; **their shapes must be identical**, otherwise `ValueError` is raised |
| `n` | `int` | length of the `dim` axis after reconstruction |
| `dim` | `int` | dimension to transform along; the NPU path requires `xr.shape[dim] == n // 2 + 1` |
| `norm` | `str` | **only `"ortho"` is supported** |
| `block_k`, `block_m`, `block_n` | `int` or `None` | Triton kernel tiling |

When not on an NPU, or when Triton is unavailable, it falls back to `torch.fft.irfft`.

### `real_rfft2`

```python
from oil_gas_ops_prospect.real_fft import real_rfft2

def real_rfft2(
    x: torch.Tensor,
    s: Sequence[int] | None = None,
    dim: tuple[int, int] | Sequence[int] = (-2, -1),
    norm: str = "backward",
    block_n: int | None = None,
    block_m: int | None = None,
    block_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]
```

Two-dimensional real forward FFT, semantically identical to `torch.fft.rfft2(x, s=s, dim=dim, norm=norm)`: the `dim[1]` axis becomes `n // 2 + 1` while `dim[0]` keeps the full spectrum length. It returns the half-spectrum as two **real** tensors `(real, imag)` and never builds a complex dtype. autograd is supported.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `torch.Tensor` | input real tensor; the NPU path requires `float32` |
| `s` | 2-element sequence or `None` | signal lengths of the two transformed axes; `None` keeps the input sizes. Length mismatches are truncated or zero-padded with the same semantics as `torch.fft` |
| `dim` | 2-element sequence | the two transformed axes, which must be distinct; the half spectrum lives on `dim[1]` |
| `norm` | `str` | `"backward"` (default, matching the torch default) or `"ortho"` |
| `block_n`, `block_m`, `block_k` | `int` or `None` | tiling parameters forwarded to the 1-D kernels |

Both A2 and A3 use a fused complex-axis kernel. A3 plane fusion, packed butterflies and volume paths stay A3-only. When not on an NPU, when Triton is unavailable, or when the input is not `float32`, it falls back to `torch.fft.rfft2`.

### `real_irfft2`

```python
from oil_gas_ops_prospect.real_fft import real_irfft2

def real_irfft2(
    xr: torch.Tensor,
    xi: torch.Tensor,
    s: Sequence[int] | None = None,
    dim: tuple[int, int] | Sequence[int] = (-2, -1),
    norm: str = "backward",
    block_k: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
) -> torch.Tensor
```

Two-dimensional real inverse FFT: rebuilds a real tensor from the half-spectrum `(xr, xi)`. It matches `torch.fft.irfft2(complex(xr, xi), s=s, dim=dim, norm=norm)`, including how `s` truncates or zero-pads the two spectrum axes. autograd is supported.

| Parameter | Type | Description |
|-----------|------|-------------|
| `xr`, `xi` | `torch.Tensor` | real and imaginary parts of the half spectrum; **their shapes must be identical**, otherwise `ValueError` is raised |
| `s` | 2-element sequence or `None` | output lengths of the two axes; `None` uses `s = (xr.shape[dim[0]], (xr.shape[dim[1]] - 1) * 2)` |
| `dim` | 2-element sequence | the two transformed axes, which must be distinct; the half spectrum lives on `dim[1]` |
| `norm` | `str` | `"backward"` (default) or `"ortho"` |
| `block_k`, `block_m`, `block_n` | `int` or `None` | tiling parameters forwarded to the 1-D kernels |

For non-last-axis transforms of large length, `real_rfft2` / `real_irfft2` move the axis to last internally (an on-device transpose), so callers do not need to know the compile-time length limit of the 1-D kernels.

### `real_rfft3` / `real_irfft3`

```python
from oil_gas_ops_prospect.real_fft import real_rfft3, real_irfft3

xr, xi = real_rfft3(x, s=None, dim=(-3, -2, -1), norm="backward")
y = real_irfft3(xr, xi, s=x.shape[-3:], dim=(-3, -2, -1), norm="backward")
```

The 3D transforms match `torch.fft.rfftn` and `torch.fft.irfftn` on three distinct axes. The lengths in `s` specify truncation or zero padding in axis order. Only `dim[-1]` has a half spectrum. The forward transform returns separate real and imaginary tensors. Specify `s` to reconstruct odd lengths. Both `backward` and `ortho` are supported. All six axis orders were tested on A3 with `float32` inputs of shape 128³ and 128 × 256 × 256. On 910B2, representative axis orders of 128³ and 128 × 256 × 256, plus `[1,35,128,128,128]`, were verified.

### `make_basis`

```python
from oil_gas_ops_prospect.real_fft import make_basis

def make_basis(
    n: int,
    device: torch.device,
    norm: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

Builds, and caches by `(n, device, norm)`, the dense Fourier basis of length `n`. `norm` must be `"ortho"`.

Returns `(rfft_cos, rfft_sin, irfft_cos, irfft_sin)`, all `float32` with shape `(n, n // 2 + 1)`. It normally needs no direct call and is used internally by `real_rfft` / `real_irfft`.

---

## `oil_gas_ops_prospect.ricker_wavelet`

### `ricker_wavelet`

`ricker_wavelet(t: torch.Tensor, f: float, tc: float, amplitude: float=1.0) -> torch.Tensor`

`t` (`float32 [N]`) → `wavelet` (`float32 [N]`)

Evaluate the wavelet in the supplied time order. The center value is amplitude. Samples equidistant from tc have equal values.

Supply a contiguous ND tensor with positive dimensions and finite values. Use seconds for t and tc and Hz for the positive frequency f. All scalars must be finite and abs(amplitude) ≤ 1e6.

`OIL_GAS_OPS_RICKER_WAVELET_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_RICKER_WAVELET=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward computes the input gradient using PyTorch operations. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/ricker_wavelet_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.ricker_wavelet import ricker_wavelet

os.environ["OIL_GAS_OPS_RICKER_WAVELET_IMPL"] = "ascendc"
t = torch.tensor([-0.01, 0., 0.01]).to("npu:0")
wavelet = ricker_wavelet(t, f=25.0, tc=0.0)
print(wavelet.cpu())
```

[Build and test](../../tests/ascendc/ricker_wavelet/README.md) · [ACLNN](../../examples/aclnn/ricker_wavelet/)

---

## `oil_gas_ops_prospect.complex_reciprocal`

### `complex_reciprocal`

```python
from oil_gas_ops_prospect.complex_reciprocal import complex_reciprocal

def complex_reciprocal(
    z: torch.Tensor,
    xi: torch.Tensor | float | None = None,
    *,
    stable: bool = True,
    block_size: int | None = None,
) -> torch.Tensor
```

Complex64 reciprocal. The call form selects the entry:

- `complex_reciprocal(z)`: `1/z`, where `z` is a complex64 tensor. On an NPU a single Triton kernel (Vector Core) computes it; on CPU, or when Triton is unavailable, it falls back to torch `1 / z` (including autograd).
- `complex_reciprocal(xr, xi)`: `1 / (xr + i*xi)`, with the real and imaginary parts given separately, avoiding an Ai_Cpu operator that would first build a complex64 tensor. A common denominator is "a real tensor plus a constant imaginary part" (for example `1/(a - i*c)`). At least one of `xr` / `xi` must be a tensor. If both tensors have more than one element, their shapes, devices, and dtypes must match. Scalars and single-element tensors can broadcast as scalars. Float32 inputs produce complex64 output.

| Parameter | Type | Description |
|-----------|------|-------------|
| `z` | `torch.Tensor` | one-argument form: a complex64 tensor; two-argument form: a float32 real-part tensor or scalar |
| `xi` | `torch.Tensor` / `float` / `None` | imaginary part of the two-argument form, subject to the shape constraint above; omitted in the one-argument form |
| `stable` | `bool` | `True` (default) scales by `t=\|a\|+\|b\|` to avoid overflow and underflow of `a^2+b^2`; `False` uses the naive formula (about 10% higher bandwidth, wrong when `\|z\|` falls outside ~[1e-19, 1.8e19]) |
| `block_size` | `int` or `None` | complex elements per tile, rounded down to a power of two and clamped to `[16, 2048]`; `None` means `OIL_GAS_OPS_RECIP_BLOCK` if set, otherwise the default `2048` |

---

## `oil_gas_ops_prospect.seismic_time_power_gain`

### `seismic_time_power_gain`

`seismic_time_power_gain(x: torch.Tensor, t0: float, dt: float, p: float) -> torch.Tensor`

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

Apply the same gain to all traces at a given sample index. Negative exponents are allowed. A zero exponent leaves the data unchanged.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e6. Use t0 > 0 and dt ≥ 0 in seconds. All scalars and both endpoint times t must be finite, with abs(p × ln(t)) ≤ 40 at both ends.

`OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_SEISMIC_TIME_POWER_GAIN=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward computes the input gradient using PyTorch operations. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/seismic_time_power_gain_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.seismic_time_power_gain import seismic_time_power_gain

os.environ["OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL"] = "ascendc"
x = torch.ones(2, 4).to("npu:0")
y = seismic_time_power_gain(x, t0=1.0, dt=0.25, p=2.0)
print(y.cpu())
```

[Build and test](../../tests/ascendc/seismic_time_power_gain/README.md) · [ACLNN](../../examples/aclnn/seismic_time_power_gain/)

---

## `oil_gas_ops_prospect.complex_exp`

### `complex_exp`

```python
from oil_gas_ops_prospect.complex_exp import complex_exp

def complex_exp(
    z: torch.Tensor,
    *,
    block_size: int | None = None,
) -> torch.Tensor
```

The exponential `e^z` of a complex64 tensor. On NPU it is computed by a single Triton kernel (Vector Core), replacing the Ai_Cpu `aclnnExp`; on CPU or when triton is unavailable it falls back to `torch.exp` (including autograd).

| Parameter | Type | Description |
|-----------|------|-------------|
| `z` | `torch.Tensor` | complex64 tensor of any shape (non-contiguous inputs are made contiguous first) |
| `block_size` | `int` or `None` | complex elements per tile (a power of two, clamped to `[16, 2048]`); `None` lets the implementation choose, overridable with `OIL_GAS_OPS_EXP_BLOCK` |

Numerics follow `cexpf` (what `torch.exp(complex64)` uses): a pure-real overflow returns `inf+0j` (the imaginary part is never the NaN produced by `inf*0`), the real part can still be finite for `a` above `ln(FLT_MAX)` (e.g. `89+1j`), and `b` being `±inf`/NaN follows the `cexpf` special cases. The backward `grad_z = g·conj(e^z)` is computed from the saved forward output; second order and higher derivatives are supported (the backward uses the equivalent torch composition when it runs in grad mode).

Known limitation: the triton-ascend backend's `tl.sin`/`tl.cos` do no argument reduction for `|b| >= 2^25`, so results diverge from `torch.exp` from that magnitude onwards; use `torch.exp` for very large imaginary parts. See the [operator list](op_list.md#complex_exp).

Recorded verification results are under [`tests/triton/complex_exp/report/`](../../tests/triton/complex_exp/report/).

Performance note: the Triton kernel has a fixed host dispatch overhead of about 0.26 ms per call; for very small inputs (roughly below `3×10^4` elements) it can be slower than `torch.exp`; the operator targets large tensors, so call `torch.exp` directly for tiny inputs.

---

## `oil_gas_ops_prospect.spectral_whitening_smooth`

### `spectral_whitening_smooth`

`spectral_whitening_smooth(z: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`

`z` (`complex64 [B, F]`) → `y` (`complex64 [B, F]`)

Average magnitudes over the centered window, using only in-range bins. Divide both components by the same positive value to preserve phase.

Supply a contiguous ND tensor with positive dimensions and finite values. Supply the spectrum directly. Each real and imaginary component must have magnitude at most 1e4. W(i) is centered at i and clipped to the row. Use an odd window in [1, 65535], even if it exceeds the row length, and epsilon in [1e-6, 1e4].

`OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_SPECTRAL_WHITENING_SMOOTH=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward computes the input gradient using PyTorch operations. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/spectral_whitening_smooth_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.spectral_whitening_smooth import spectral_whitening_smooth

os.environ["OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL"] = "ascendc"
z = torch.tensor([[1+1j, 0j, -2j]], dtype=torch.complex64).to("npu:0")
y = spectral_whitening_smooth(z, window=3)
print(y.cpu())
```

[Build and test](../../tests/ascendc/spectral_whitening_smooth/README.md) · [ACLNN](../../examples/aclnn/spectral_whitening_smooth/)

---

## `oil_gas_ops_prospect.interpolate`

The 5D float32 trilinear path supports 910B and 910C. Each new device, spatial shape or alignment mode is checked against a one-channel CPU reference. Only successful checks are cached.

### `interpolate`

```python
from oil_gas_ops_prospect.interpolate import interpolate

def interpolate(
    x: torch.Tensor,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
    mode: str = "trilinear",
    align_corners: bool = False,
    antialias: bool = False,
    recompute_scale_factor: bool | None = None,
) -> torch.Tensor
```

2D/3D linear interpolation. On the NPU, 5D `float32` `trilinear` uses the Cube GEMM path (one batched matrix multiply per spatial axis, autograd-ready); 4D and every other signature fall back to `F.interpolate`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `torch.Tensor` | 4D `[B,C,H,W]` or 5D `[B,C,D,H,W]`; the NPU fast path requires `float32` |
| `size` | `int` / sequence / `None` | target spatial size; a 2-tuple for 4D, a 3-tuple for 5D |
| `scale_factor` | `float` / sequence / `None` | passing it falls back to `F.interpolate` |
| `mode` | `str` | `"bilinear"` for 4D, `"trilinear"` for 5D; other modes fall back |
| `align_corners` | `bool` | both values are supported |
| `antialias` | `bool` | `True` falls back to the native kernel |
| `recompute_scale_factor` | `bool` / `None` | used only on the fallback path |

Convenience entries:

```python
from oil_gas_ops_prospect.interpolate import bilinear, trilinear

y2 = bilinear(x2, size=(256, 256))
y3 = trilinear(x3, size=(160, 160, 160))
```

#### Behavior and Constraints

- The NPU fast path supports only 5D `float32` `trilinear`; 4D, fp16/bf16 and fp64 fall back to `F.interpolate`.
- Outputs smaller than 128 MiB use the native kernel. This threshold and the 1 GiB per-launch chunk budget are internal implementation details, not public environment variables.
- First-order autograd is supported; the backward is three axis GEMMs with transposed weights. 4D uses native autograd.
- Recorded verification results are under [`tests/triton/interpolate/report/`](../../tests/triton/interpolate/report/).

See [Environment Variables · Operator Behavior](#operator-behavior) for the public knob.

---

## `oil_gas_ops_prospect.trace_agc_rms`

### `trace_agc_rms`

`trace_agc_rms(x: torch.Tensor, window: int, epsilon: float=1e-6) -> torch.Tensor`

`x` (`float32 [B, T]`) → `y` (`float32 [B, T]`)

Compute the RMS over a centered window clipped to the trace. Count only valid samples and apply the floor after the square root.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e4. W(i) is centered at i and clipped to the row. Use an odd window in [1, 65535], even if it exceeds the row length, and epsilon in [1e-6, 1e4].

`OIL_GAS_OPS_TRACE_AGC_RMS_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_AGC_RMS=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. Backward computes the input gradient using PyTorch operations. [On-device results · Ascend 910B2 / 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_agc_rms_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.trace_agc_rms import trace_agc_rms

os.environ["OIL_GAS_OPS_TRACE_AGC_RMS_IMPL"] = "ascendc"
x = torch.tensor([[0., 3., 4., 0.]]).to("npu:0")
y = trace_agc_rms(x, window=3)
print(y.cpu())
```

[Build and test](../../tests/ascendc/trace_agc_rms/README.md) · [ACLNN](../../examples/aclnn/trace_agc_rms/)

---

## `oil_gas_ops_prospect.spectral_mlp`

### `spectral_mlp`

```python
from oil_gas_ops_prospect.spectral_mlp import spectral_mlp

def spectral_mlp(
    xr: torch.Tensor,
    xi: torch.Tensor,
    up1: torch.Tensor,
    down1: torch.Tensor,
    gate1_r: torch.Tensor,
    gate1_i: torch.Tensor,
    bias1_r: torch.Tensor,
    bias1_i: torch.Tensor,
    up2: torch.Tensor,
    down2: torch.Tensor,
    gate2_r: torch.Tensor,
    gate2_i: torch.Tensor,
    bias2_r: torch.Tensor,
    bias2_i: torch.Tensor,
    *,
    block_m: int = 512,
    block_m_bwd: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]
```

Two-layer low-rank gated MLP over the real/imaginary parts of an rFFT spectrum
(layer 1 with GELU, layer 2 without activation), returning `(yr, yi)`. On NPU it
runs as one fused Triton kernel and keeps the inter-layer activation off global
memory; on CPU, without Triton, or for non-`float32` operands it falls back to
the equivalent PyTorch implementation (autograd included).

| Parameter | Type | Description |
|-----------|------|-------------|
| `xr` / `xi` | `torch.Tensor` | real / imaginary spectrum, `(B, L, *spatial, G, d)`, `float32` |
| `up1` / `down1` | `torch.Tensor` | layer-1 up/down projection, `(G, d, rank)` / `(G, dm, rank)` |
| `up2` / `down2` | `torch.Tensor` | layer-2 up/down projection, `(G, dm, rank)` / `(G, d, rank)` |
| `gate1_r` / `gate1_i` | `torch.Tensor` | layer-1 gates, `(L, G, rank)` |
| `gate2_r` / `gate2_i` | `torch.Tensor` | layer-2 gates, `(L, G, rank)` |
| `bias1_r` / `bias1_i` | `torch.Tensor` | layer-1 biases, `(G, dm)` |
| `bias2_r` / `bias2_i` | `torch.Tensor` | layer-2 biases, `(G, d)` |
| `block_m` | `int` | forward tile size along `S` (rounded down to a power of two, clamped by the UB budget), default 512 |
| `block_m_bwd` | `int` | backward tile size, default 256 |

Returns `(yr, yi)` with the same shape as `xr`, `float32`; first-order autograd
covers every input and parameter. See the [operator list](op_list.md#spectral_mlp)
and [`tests/triton/spectral_mlp/report/`](../../tests/triton/spectral_mlp/report/)
for the math, constraints and recorded results.

---

## `oil_gas_ops_prospect.trace_linear_detrend`

### `trace_linear_detrend`

`trace_linear_detrend(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `residual` (`float32 [B, T]`)

Fit a line by least squares to each trace using centered sample indices. Return zero residuals for one or two samples.

Supply a contiguous ND tensor with positive dimensions and finite values. Input magnitudes must be at most 1e4.

`OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_LINEAR_DETREND=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. The NPU path uses C++ `torch::autograd::Function::apply`. Detrending is an orthogonal projection, so backward reuses the Ascend C operator. [On-device results · Ascend 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_linear_detrend_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.trace_linear_detrend import trace_linear_detrend

os.environ["OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL"] = "ascendc"
x = torch.tensor([[1., 3., 5., 7.]]).to("npu:0")
residual = trace_linear_detrend(x)
print(residual.cpu())
```

[Build and test](../../tests/ascendc/trace_linear_detrend/README.md) · [ACLNN](../../examples/aclnn/trace_linear_detrend/)

---

## `oil_gas_ops_prospect.conv3d_custom`

### `Conv3d`

```python
from oil_gas_ops_prospect.conv3d_custom import Conv3d

class Conv3d(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dilation: int | tuple[int, int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
    ) -> None
    def forward(self, x: torch.Tensor) -> torch.Tensor
```

A pure PyTorch composition that is mathematically consistent with `torch.nn.Conv3d` within the supported parameter domain below; `forward(x)` accepts batched \((N, C_{in}, D, H, W)\) or unbatched \((C_{in}, D, H, W)\) inputs and returns \((N, C_{out}, D_{out}, H_{out}, W_{out})\) or \((C_{out}, D_{out}, H_{out}, W_{out})\), respectively. Input gradients retain the input shape. The current constructor does not provide the `device` / `dtype` keyword arguments of `nn.Conv3d`.

- **Parameter range**: `kernel_size`, `stride`, numeric `padding`, and `dilation` accept an `int` or a 3-element sequence (tuple or list); `groups` is an `int`. The string padding values `"same"` / `"valid"` are supported and are converted to explicit padding before the convolution; `"same"` requires a stride of 1, otherwise `ValueError` is raised.
- **state_dict interoperability**: the keys match those of `nn.Conv3d`, so `load_state_dict` works in both directions (strict).
- **Path selection**: `use_custom` is enabled by default when the `torch.npu` interface is detected; otherwise it falls back to `F.conv3d`. Tests may force `module.use_custom = True` to drive the custom path on CPU.
- **Backward and dtype**: the internal `_Conv3dFunction` organizes forward/backward. Mathematical equivalence is limited to the supported parameter domain above and combinations covered by this repository. Supported data types are those supported by the underlying PyTorch backend and tested in this repository, including complex inputs (CPU complex128/complex64 and NPU complex64), for which the backward conjugates the weight and recombines the complex weight gradient from real-valued convolution gradients.
- **`padding_mode`**: the module supports `zeros` / `reflect` / `replicate` / `circular`; non-`zeros` modes apply `F.pad` before convolution.

### `conv3d`

```python
from oil_gas_ops_prospect.conv3d_custom.functional import conv3d

def conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int | tuple[int, int, int] = 1,
    padding: int | tuple[int, int, int] = 0,
    dilation: int | tuple[int, int, int] = 1,
    groups: int = 1,
) -> torch.Tensor
```

A pure PyTorch functional compatibility implementation whose forward/backward is always organized by the internal `_Conv3dFunction` (a `torch.autograd.Function`). `stride`, numeric `padding`, and `dilation` accept an `int` or a 3-element sequence (tuple or list), and `groups` is an `int`; the string padding values `"same"` / `"valid"` are converted to explicit padding before the convolution (`"same"` requires a stride of 1). It is mathematically consistent with `F.conv3d` for these supported parameters and data types supported by the underlying PyTorch backend and tested in this repository. Both batched 5D and unbatched 4D inputs are supported; the output preserves the batch-dimension convention and input gradients retain the input shape. For the nn.Module form and NPU fallback logic, see `Conv3d`.

---

## `oil_gas_ops_prospect.trace_zero_crossing_rate`

### `trace_zero_crossing_rate`

`trace_zero_crossing_rate(x: torch.Tensor) -> torch.Tensor`

`x` (`float32 [B, T]`) → `rate` (`float32 [B]`)

Count sign changes between adjacent samples. Both signed zeros are nonnegative. Return zero for a singleton trace.

Supply a contiguous ND tensor with positive dimensions and finite values. The Ascend C path requires T−1 ≤ 2147483647.

`OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL` defaults to `torch`. Set it to `ascendc` or `auto` to use the Ascend C extension on NPU inputs. Set `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_ZERO_CROSSING_RATE=1` to disallow fallback to PyTorch. The public API uses `autograd.Function.apply`. The NPU path uses C++ `torch::autograd::Function::apply`. The zero crossing rate is non-differentiable. [On-device results · Ascend 910B3 / 910C (`Ascend910_9382`)](../../tests/reports/trace_zero_crossing_rate_precision_perf.md)

```python
import os
import torch
import torch_npu
from oil_gas_ops_prospect.trace_zero_crossing_rate import trace_zero_crossing_rate

os.environ["OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL"] = "ascendc"
x = torch.tensor([[-1., 0., -1.], [1., 1., 1.]]).to("npu:0")
rate = trace_zero_crossing_rate(x)
print(rate.cpu())
```

[Build and test](../../tests/ascendc/trace_zero_crossing_rate/README.md) · [ACLNN](../../examples/aclnn/trace_zero_crossing_rate/)

---

## `oil_gas_ops_prospect.conv3d_gelu`

### `conv3d_gelu`

```python
from oil_gas_ops_prospect.conv3d_gelu import conv3d_gelu

def conv3d_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride=1,
    padding=0,
    dilation=1,
    groups: int = 1,
    *,
    padding_mode: str = "zeros",
    enable_hf32: bool = False,
    policy: str = "memory",
) -> torch.Tensor
```

`y = gelu_tanh(conv3d(x, weight, bias))`. On NPU this calls `Conv3DGelu`. The GELU matches NPU `F.gelu` / `nn.GELU` (both run the tanh approximation) and CPU `F.gelu(approximate="tanh")`. It does not match the erf formula used by CPU `nn.GELU()`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `torch.Tensor` | `NCDHW`, `float32` |
| `weight` | `torch.Tensor` | `(C_out, C_in/groups, Kd, Kh, Kw)` |
| `bias` | `torch.Tensor \| None` | `(C_out,)`, optional |
| `stride`, `padding`, `dilation` | `int` or a sequence of length 1 or 3 | same as `F.conv3d`. Any other length raises `ValueError` |
| `groups` | `int` | only `1` is supported. Any other value raises `ValueError` |
| `padding_mode` | `str` | when not `zeros`, pad first, then convolve |
| `enable_hf32` | `bool` | default `False`. Precision checks must keep it off |
| `policy` | `str` | default `"memory"`: the pre-activation is not saved and the backward recomputes it. `"speed"` keeps the FP32 pre-activation. Any other value raises `ValueError` |

On NPU, the default `memory` path saves only the input, weights and optional bias for backward. It processes the full volume, individual samples or depth windows. Each ACLNN call recomputes the convolution, evaluates the GELU derivative and returns the requested `dx`, `dW` and `db`. The six-window A3 path for 64×256² temporarily caches `dZ` across adjacent windows and streams within one backward pass. Neither `Z` nor `dZ` is exposed as a user output or retained across training steps.

`speed` keeps the FP32 pre-activation and requires HF32 to be disabled. Non-NPU inputs use autograd with `F.conv3d` and `F.gelu(approximate="tanh")`. In automatic mode, `memory` also uses this implementation if the extension is unavailable and fallback is allowed.

CANN 9 caches aclnn output addresses, so a later shape can read the wrong result. Export `ACLNN_CACHE_LIMIT=0` before starting Python and before `import torch`. A `setdefault` after the process has already initialized ACL cannot close that cache.

---

## `oil_gas_ops_prospect.roi_align_rotated`

### `roi_align_rotated`

```python
from oil_gas_ops_prospect.roi_align_rotated import roi_align_rotated

def roi_align_rotated(
    input: torch.Tensor,
    rois: torch.Tensor,
    output_size,
    spatial_scale: float = 1.0,
    sampling_ratio: int = 0,
) -> torch.Tensor
```

Rotated ROIAlign. `input [N,C,H,W]`, `rois [K,6] = (batch_idx, x_ctr, y_ctr, width, height, angle_deg)`;
returns `[K,C,PH,PW]`. `output_size` accepts an `int` or `(PH,PW)`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `input` | `torch.Tensor` | feature map, `float32` (fp16 is cast to fp32 internally and cast back) |
| `rois` | `torch.Tensor` | `[K,6]`, `float32`; `batch_idx` must be in `[0,N)` |
| `output_size` | `int` / `tuple` | output bins |
| `spatial_scale` | `float` | ROI coordinate scale, must be > 0 |
| `sampling_ratio` | `int` | `0` adaptive; `>0` fixed sampling |

**Implementation selection**: default `auto`; NPU + fp32 uses the AscendC fused operator, otherwise
the pure torch reference. `OIL_GAS_OPS_ROI_ALIGN_ROTATED_IMPL=torch|ascendc|auto`;
`OIL_GAS_OPS_REQUIRE_ASCENDC_ROI_ALIGN_ROTATED=1` disables fallback. Autograd is supported.

### `ROIAlignRotated`

`nn.Module` form: `ROIAlignRotated(output_size, spatial_scale, sampling_ratio)`, `forward(input, rois)`.

### `torch_roi_align_rotated`

Pure torch reference with the same signature as `roi_align_rotated`; used for CPU/NPU fallback and tests.

---

## `oil_gas_ops_prospect.swap_align2nat`

### `swap_align2nat`

```python
from oil_gas_ops_prospect.swap_align2nat import swap_align2nat

def swap_align2nat(
    x: torch.Tensor,
    lambda_val: int,
    pad_val: float = -6.0,
) -> torch.Tensor
```

TensorMask `SwapAlign2Nat`. `x [N,C,H,W]` with `C` a perfect square; returns
`[N, lambda^2*C, ceil(H/lambda), ceil(W/lambda)]`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | `torch.Tensor` | input features, `float32` (fp16 is cast internally and cast back) |
| `lambda_val` | `int` | unit-length ratio, must be >= 1 |
| `pad_val` | `float` | padding for out-of-bound pixels, default -6.0 |

**Implementation selection**: default `auto`; NPU + fp32 uses the AscendC fused operator, otherwise
the pure torch reference. `OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL=torch|ascendc|auto`;
`OIL_GAS_OPS_REQUIRE_ASCENDC_SWAP_ALIGN2NAT=1` disables fallback. Autograd is supported.

### `SwapAlign2Nat`

`nn.Module` form: `SwapAlign2Nat(lambda_val, pad_val=-6.0)`, `forward(x)`.

### `torch_swap_align2nat`

Pure torch reference with the same signature as `swap_align2nat`; used for CPU/NPU fallback and tests.

---

## aclnn APIs

Once the OPP `.run` package is installed, the CANN side uses the standard two-phase entry (`GetWorkspaceSize` + execute). The in-repo pybind bindings call it exactly this way:

| API | OpType | Tensors (in order) | Notes |
|-----|--------|--------------------|-------|
| `aclnnFullWeightingRestrict3d` / `aclnnFullWeightingRestrict3dGetWorkspaceSize` | `FullWeightingRestrict3d` | `fine → coarse` | `float32` / `ND` |
| `aclnnComplexMul` / `aclnnComplexMulGetWorkspaceSize` | `ComplexMul` | `ur, ui, vr, vi → wr, wi` | all `float32` / `ND`, identical shapes |
| `aclnnHaarDwt1d` / `aclnnHaarDwt1dGetWorkspaceSize` | `HaarDwt1d` | `x → a, d` | `float32` / `ND` |
| `aclnnComplexMulGrad` / `aclnnComplexMulGradGetWorkspaceSize` | `ComplexMulGrad` | `gwr, gwi, ur, ui, vr, vi → gur, gui, gvr, gvi` | all `float32` / `ND`, identical shapes (910B only) |
| `aclnnLocalPeakMask1d` / `aclnnLocalPeakMask1dGetWorkspaceSize` | `LocalPeakMask1d` | `x → mask` | `float32 → bool` / `ND` |
| `aclnnComplex64Mul` / `aclnnComplex64MulGetWorkspaceSize` | `Complex64Mul` | `u, v → w` | all `complex64` / `ND`, identical shapes |
| `aclnnMusclMinmodReconstruct` / `aclnnMusclMinmodReconstructGetWorkspaceSize` | `MusclMinmodReconstruct` | `q → left, right` | `float32` / `ND` |
| `aclnnComplex64MulGrad` / `aclnnComplex64MulGradGetWorkspaceSize` | `Complex64MulGrad` | `gw, u, v → gu, gv` | all `complex64` / `ND`, identical shapes; `gu` and `gv` are independent outputs |
| `aclnnPhaseUnwrap1d` / `aclnnPhaseUnwrap1dGetWorkspaceSize` | `PhaseUnwrap1d` | `phase → unwrapped` | `float32` / `ND` |
| `aclnnFusedBiasSoftmax` / `aclnnFusedBiasSoftmaxGetWorkspaceSize` | `FusedBiasSoftmax` | `x, bias1, bias2 → y` | `bias1`/`bias2` may be `nullptr`; `y` may alias `x` |
| `aclnnRickerWavelet` / `aclnnRickerWaveletGetWorkspaceSize` | `RickerWavelet` | `t, f_bits, tc_bits, amplitude_bits → wavelet` | `float32` / `ND` The binding preserves the double bit pattern of each scalar in an int64. |
| `aclnnFusedSoftmaxGrad` / `aclnnFusedSoftmaxGradGetWorkspaceSize` | `FusedSoftmaxGrad` | `probs, gradOutput, values → out` | `out` may alias `probs` |
| `aclnnSeismicTimePowerGain` / `aclnnSeismicTimePowerGainGetWorkspaceSize` | `SeismicTimePowerGain` | `x, t0_bits, dt_bits, p_bits → y` | `float32` / `ND` The binding preserves the double bit pattern of each scalar in an int64. |
| `aclnnConv3dGeluCustom` / `aclnnConv3dGeluCustomGetWorkspaceSize` | `Conv3DGelu` | `x, weight, bias, stride, padding, dilation, groups → y` | inputs and output are `float32` / `NCDHW`; `bias` may be empty |
| `aclnnSpectralWhiteningSmooth` / `aclnnSpectralWhiteningSmoothGetWorkspaceSize` | `SpectralWhiteningSmooth` | `z, window, epsilon → y` | `complex64` / `ND` |
| `aclnnConv3dGeluGrad` / `aclnnConv3dGeluGradGetWorkspaceSize` | `Conv3DGeluGrad` | `dy, x, weight, bias → dx, dW, db` | one call recomputes, applies the GELU backward and writes the conv gradients; `z` and `dz` are not exposed |
| `aclnnTraceAgcRms` / `aclnnTraceAgcRmsGetWorkspaceSize` | `TraceAgcRms` | `x, window, epsilon → y` | `float32` / `ND` |
| `aclnnROIAlignRotated` / `aclnnROIAlignRotatedGetWorkspaceSize` | `ROIAlignRotated` | `input, rois, spatial_scale, pooled_height, pooled_width, sampling_ratio → out` | output `[K,C,PH,PW]` |
| `aclnnTraceLinearDetrend` / `aclnnTraceLinearDetrendGetWorkspaceSize` | `TraceLinearDetrend` | `x → residual` | `float32` / `ND` |
| `aclnnROIAlignRotatedGrad` / `aclnnROIAlignRotatedGradGetWorkspaceSize` | `ROIAlignRotatedGrad` | `grad_output, rois, spatial_scale, pooled_height, pooled_width, sampling_ratio, N, C, H, W → grad_input` | output `[N,C,H,W]` |
| `aclnnTraceZeroCrossingRate` / `aclnnTraceZeroCrossingRateGetWorkspaceSize` | `TraceZeroCrossingRate` | `x → rate` | `float32` / `ND` |
| `aclnnSwapAlign2Nat` / `aclnnSwapAlign2NatGetWorkspaceSize` | `SwapAlign2Nat` | `x, lambda_val, pad_val → y` | output `[N,V'U',H',W']` |
| `aclnnSwapAlign2NatGrad` / `aclnnSwapAlign2NatGradGetWorkspaceSize` | `SwapAlign2NatGrad` | `grad_output, lambda_val, N, C, H, W → grad_input` | output `[N,C,H,W]` |

The opapi shared library of the custom operators lives in `${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib` and must be added to `LD_LIBRARY_PATH` before calling. For the binding implementation see [`ascendc/pybind/csrc/`](../../ascendc/pybind/csrc/).

The Triton operators have no aclnn entry.

---

## Environment Variables

Custom environment variables all use the `OIL_GAS_OPS_` prefix.

### Operator Behavior

| Environment Variable | Values | Default | Description |
|----------------------|--------|---------|-------------|
| `OIL_GAS_OPS_FULL_WEIGHTING_RESTRICT3D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `full_weighting_restrict3d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_FULL_WEIGHTING_RESTRICT3D` | `0` / `1` | `0` | `full_weighting_restrict3d` requires the Ascend C path |
| `OIL_GAS_OPS_COMPLEX_MUL_IMPL` | `torch` / `ascendc` / `auto` | `torch` | implementation selection for `complex_mul` |
| `OIL_GAS_OPS_HAAR_DWT1D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `haar_dwt1d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_HAAR_DWT1D` | `0` / `1` | `0` | `haar_dwt1d` requires the Ascend C path |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX_MUL` | `0` / `1` | `0` | set to `1` to forbid the PyTorch fallback and raise on an AscendC failure |
| `OIL_GAS_OPS_LOCAL_PEAK_MASK1D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `local_peak_mask1d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_LOCAL_PEAK_MASK1D` | `0` / `1` | `0` | `local_peak_mask1d` requires the Ascend C path |
| `OIL_GAS_OPS_COMPLEX64_MUL_IMPL` | `torch` / `ascendc` / `auto` | `torch` | implementation selection for `complex64_mul` |
| `OIL_GAS_OPS_MUSCL_MINMOD_RECONSTRUCT_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `muscl_minmod_reconstruct` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_MUSCL_MINMOD_RECONSTRUCT` | `0` / `1` | `0` | `muscl_minmod_reconstruct` requires the Ascend C path |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_COMPLEX64_MUL` | `0` / `1` | `0` | set to `1` to forbid the PyTorch fallback and raise on an AscendC failure |
| `OIL_GAS_OPS_PHASE_UNWRAP_1D_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `phase_unwrap_1d` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_PHASE_UNWRAP_1D` | `0` / `1` | `0` | `phase_unwrap_1d` requires the Ascend C path |
| `OIL_GAS_OPS_FUSED_BIAS_SOFTMAX_IMPL` | `torch` / `ascendc` / `auto` | `torch` | implementation selection for `fused_bias_softmax` / `fused_bias_softmax_` / `fused_softmax_grad` / `fused_softmax_grad_` / `attention_core` |
| `OIL_GAS_OPS_RICKER_WAVELET_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `ricker_wavelet` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_RICKER_WAVELET` | `0` / `1` | `0` | `ricker_wavelet` requires the Ascend C path |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_FUSED_BIAS_SOFTMAX` | `0` / `1` | `0` | set to `1` to forbid the PyTorch fallback and raise on an AscendC failure |
| `OIL_GAS_OPS_SEISMIC_TIME_POWER_GAIN_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `seismic_time_power_gain` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_SEISMIC_TIME_POWER_GAIN` | `0` / `1` | `0` | `seismic_time_power_gain` requires the Ascend C path |
| `OIL_GAS_OPS_CONV3D_GELU_IMPL` | `torch` / `ascendc` / `auto` | `auto` | implementation selection for `conv3d_gelu`. `auto` uses the fused operator on NPU |
| `OIL_GAS_OPS_SPECTRAL_WHITENING_SMOOTH_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `spectral_whitening_smooth` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_SPECTRAL_WHITENING_SMOOTH` | `0` / `1` | `0` | `spectral_whitening_smooth` requires the Ascend C path |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_CONV3D_GELU` | `0` / `1` | `0` | set to `1` to forbid the PyTorch fallback |
| `OIL_GAS_OPS_TRACE_AGC_RMS_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `trace_agc_rms` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_AGC_RMS` | `0` / `1` | `0` | `trace_agc_rms` requires the Ascend C path |
| `OIL_GAS_OPS_ROI_ALIGN_ROTATED_IMPL` | `torch` / `ascendc` / `auto` | `auto` | implementation selection for `roi_align_rotated` |
| `OIL_GAS_OPS_TRACE_LINEAR_DETREND_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `trace_linear_detrend` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_LINEAR_DETREND` | `0` / `1` | `0` | `trace_linear_detrend` requires the Ascend C path |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_ROI_ALIGN_ROTATED` | `0` / `1` | `0` | disallow fallback to PyTorch when set to `1` |
| `OIL_GAS_OPS_TRACE_ZERO_CROSSING_RATE_IMPL` | `torch` / `ascendc` / `auto` | `torch` | `trace_zero_crossing_rate` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_TRACE_ZERO_CROSSING_RATE` | `0` / `1` | `0` | `trace_zero_crossing_rate` requires the Ascend C path |
| `OIL_GAS_OPS_SWAP_ALIGN2NAT_IMPL` | `torch` / `ascendc` / `auto` | `auto` | implementation selection for `swap_align2nat` |
| `OIL_GAS_OPS_REQUIRE_ASCENDC_SWAP_ALIGN2NAT` | `0` / `1` | `0` | disallow fallback to PyTorch when set to `1` |
| `OIL_GAS_OPS_RECIP_BLOCK` | positive integer (power of two) | `2048` | tile size of `complex_reciprocal` (rounded down to a power of two, clamped to `[16, 2048]`); an explicit `block_size` argument takes precedence |
| `OIL_GAS_OPS_INTERPOLATE_IMPL` | `auto` / `triton` / `torch` | `auto` | implementation choice for `interpolate`; `auto` uses Cube for large 5D fp32 outputs and falls back natively for 4D, small outputs and non-fp32 inputs |
| `OIL_GAS_OPS_FFT_BLOCK_M` | positive integer | `512` | row tile size of the DFT matmul in `real_rfft` / `real_irfft` (and in `real_rfft2` / `real_irfft2`, which compose them), for performance tuning (sweep 128 / 256 / 512). Read once per process on first use, so set it before starting Python |

### Build and Artifacts

| Environment Variable | Values | Default | Description |
|----------------------|--------|---------|-------------|
| `ASCEND_HOME_PATH` | path | `/usr/local/Ascend/cann-9.0.0` | CANN installation root |
| `OIL_GAS_OPS_OUTPUT_DIR` | path | `<repo>/output` | overrides the build artifact directory |
| `OIL_GAS_OPS_SKIP_EXT` | `0` / `1` | `0` | set to `1` to make `setup.py` skip building the pybind extensions |

### Testing and Validation

| Environment Variable | Values | Default | Description |
|----------------------|--------|---------|-------------|
| `OIL_GAS_OPS_RUN_PKG` | path | auto-detected | tells `tests/ascendc/*/run_test.sh` which OPP `.run` package to install |
| `OIL_GAS_OPS_WHL_REQUIRE_NPU_EXT` | `0` / `1` | `0` | set to `1` to make the whl smoke test require the compiled NPU extension; otherwise that case is skipped |
| `OIL_GAS_OPS_WHL_TEST` | `0` / `1` | `0` | set to `1` by `tests/run_whl_tests.sh` / `bash build.sh --install` to declare that an installed whl is really being validated; in-repo sources are then not mapped onto the `oil_gas_ops_prospect` import name, and resolving to an in-repo path is a hard failure |
| `OIL_GAS_OPS_RUN_LATENT3D_FFT_TEST` | `0` / `1` | `0` | set to `1` to run the heavy NPU FFT case with the large `(2,41,41,41,2048)` shape |
| `OIL_GAS_OPS_RUN_128_FFT_TEST` | `0` / `1` | `0` | set to `1` to run the 128³ NPU backward and memory cases in `tests/triton/real_fft` |

### Cross-Validation Against an External Model Repository (optional)

Some tests of `triton-ascend/real_fft` can cross-validate against an implementation in an external model repository. They are all skipped by default and must be enabled explicitly:

| Environment Variable | Values | Description |
|----------------------|--------|-------------|
| `OIL_GAS_OPS_MODEL_REPO` | path | root of the external model repository; setting it enables cross-validation |
| `OIL_GAS_OPS_MODEL_CONFIG` | path | configuration file used for shape derivation (absolute path) |
| `OIL_GAS_OPS_FFT_BACKBONE` | `<module>:<class>` | overrides the default backbone import path |
| `OIL_GAS_OPS_SPECTRAL_CONV` | `<module>:<class>` | selects the spectral conv implementation to compare against |

For details see [`triton-ascend/real_fft/README_en.md`](../../triton-ascend/real_fft/README_en.md).

---

## `oil_gas_ops_prospect.complex_addcmul`

### `complex_addcmul`

```python
from oil_gas_ops_prospect.complex_addcmul import complex_addcmul

def complex_addcmul(
    input: torch.Tensor,
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    value: float = 1.0,
) -> torch.Tensor
```

Complex three-input elementwise operator `input + value * tensor1 * tensor2`, semantically equivalent to `torch.addcmul`. Implemented purely by composing PyTorch ops; complex multiplication is delegated to [`complex_mul`](#oil_gas_ops_prospectcomplex_mul).

Intended as a workaround for the missing complex dtype support in NPU `torch.addcmul` (`aclnnAddcmul` reports `161002`; `DT_COMPLEX64` is not in its supported dtype list).

| Parameter | Type | Description |
|-----------|------|-------------|
| `input` | `torch.Tensor` | Addend, `complex64` / `complex128` |
| `tensor1`, `tensor2` | `torch.Tensor` | Multiplicands; may differ in shape from `input` (standard PyTorch broadcasting) |
| `value` | real or complex scalar / 0-dim `torch.Tensor` (no `requires_grad`) | Multiplier, default `1.0`; this operator returns no gradient for `value` |

Returns the broadcast-shape complex tensor, with dtype promoted via `torch.promote_types`.

- **Complex only**: for real dtypes use `torch.addcmul` directly; this operator raises `TypeError`. The mixed forms native `torch.addcmul` accepts (e.g. complex times real) are not covered either. The three dtypes may differ and are promoted via `torch.promote_types`.
- **autograd**: backward follows the PyTorch complex convention `dL/dt = conj(value) * grad_output * conj(t)`, reducing broadcast dimensions back to each input's original shape.
- **Implementation path**: multiplication is delegated to `complex_mul`. `ComplexMul` accepts `float32` only, so only `complex64` lands on the AscendC kernel (on NPU with `OIL_GAS_OPS_COMPLEX_MUL_IMPL=ascendc` or `auto`); `complex128` and all other cases use the equivalent torch expression.
- **Accuracy**: versus CPU `torch.addcmul`, the max absolute error is <= 1e-5 for `complex64` and <= 2e-14 for `complex128` in forward and backward (floating-point rounding, not bit-exact).

This operator can be removed once upstream adds complex dtype support to `aclnnAddcmul`; see
[cann/oil-gas-ops-prospect#29](https://gitcode.com/cann/oil-gas-ops-prospect/issues/29).

---

## `oil_gas_ops_prospect.complex_index_select`

### `complex_index_select`

```python
from oil_gas_ops_prospect.complex_index_select import complex_index_select

def complex_index_select(
    input: torch.Tensor,
    dim: int,
    index: torch.Tensor,
) -> torch.Tensor
```

Complex-valued `torch.index_select`: gathers rows along `dim` by the 1-D `index`, semantically equivalent to `torch.index_select(input, dim, index)`. Implemented purely by composing PyTorch ops.

Fixes two defects of the complex path on NPU: the native backward (`aclnnIndexAdd`) rejects complex dtypes outright with `161002`, and the native complex64 forward is dispatched to the AiCPU scalar kernel (`GatherV2`), two orders of magnitude slower than the float32 path for large shapes.

| Parameter | Type | Description |
|-----------|------|-------------|
| `input` | `torch.Tensor` | Complex tensor to gather from (`complex64` / `complex128`), any rank, any layout (except 0-dim) |
| `dim` | `int` | Axis to gather along; negative values allowed (normalized like torch) |
| `index` | `torch.Tensor` | 1-D index tensor, `int32` / `int64`, may repeat or be empty |

The output shape replaces the `dim` axis of `input` with `M = index.numel()`; the dtype matches `input`.

- **Complex only**: real gathers are natively available on every backend; use `torch.index_select` directly, this operator raises `TypeError`.
- **Implementation path**: contiguous inputs with `dim < input.dim() - 1` take the flat path (gather on the `view(float)` reinterpretation, bandwidth on par with the float32 baseline); a last-axis `dim` (including 1-D) or a non-contiguous input takes the real/imag path.
- **autograd**: the backward is `zeros + index_add_` on the real view, isomorphic to the native `index_select` backward; duplicate indices accumulate by occurrence count. Double backward is unavailable, same as the native.
- **Accuracy**: versus CPU `torch.index_select`, the forward is bit-exact; the max absolute backward error is <= 1e-5 for `complex64` and <= 2e-14 for `complex128`.

This operator can be removed once upstream adds complex dtype support to `aclnnIndexAdd` (and moves the complex64 forward off AiCPU); see
[cann/oil-gas-ops-prospect#61](https://gitcode.com/cann/oil-gas-ops-prospect/issues/61).
