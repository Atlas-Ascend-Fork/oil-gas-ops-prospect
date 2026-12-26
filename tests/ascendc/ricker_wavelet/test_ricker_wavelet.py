# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""Run with bash tests/ascendc/ricker_wavelet/run.sh or the repository test runner."""
import argparse
import ctypes
import importlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
OP = "ricker_wavelet"


def _to_device(tensors, device_id: int):
    device = torch.device(f"npu:{device_id}")
    return {name: value.to(device) for name, value in tensors.items()}


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value


def _peak_relative_error(actual, expected):
    """Maximum component error divided by the peak reference magnitude."""
    if isinstance(expected, (tuple, list)):
        return max(_peak_relative_error(a, b) for a, b in zip(actual, expected))
    if expected.dtype == torch.bool:
        return float(not torch.equal(actual, expected))
    if expected.is_complex():
        actual, expected = torch.view_as_real(actual), torch.view_as_real(expected)
    reference = expected.double()
    diff = (actual.double() - reference).abs().max().item()
    return diff / max(reference.abs().max().item(), 1e-30)


def _build_call(function, case, device_id: int):
    device_inputs = _to_device(case.inputs, device_id)
    args = []
    kwargs = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if name in device_inputs:
            value = device_inputs[name]
        elif name in case.params:
            value = case.params[name]
        else:
            continue
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            args.append(value)
        else:
            kwargs[name] = value
    return args, kwargs, device_inputs


def _assert_inputs_unchanged(case, device_inputs) -> None:
    for name, expected in case.inputs.items():
        if name in case.mutable_inputs:
            continue
        assert torch.equal(device_inputs[name].detach().cpu(), expected), f"input {name!r} was modified"


def check_install(dest):
    ext = Path(sys.modules[OP + "_npu"].__file__).resolve()
    if dest is None:
        if "libcust_opapi.so" not in Path("/proc/self/maps").read_text():
            raise RuntimeError("Custom OPP library is not loaded")
        print(f"Ascend C extension: {ext}")
        return
    api = (dest / "opp/vendors/customize/op_api/lib/libcust_opapi.so").resolve()
    if not ext.is_relative_to(dest / "site") or str(api) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("Expected the locally installed Ascend C extension and OPP")


def _check_backward(function, device):
    from golden import as_tuple, build_case

    for case_id in range(1, 9):
        case = build_case(case_id)
        name, data = next(iter(case.inputs.items()))
        cpu = data.clone().requires_grad_()
        npu = data.to(device).requires_grad_()
        actual = as_tuple(function(npu, case.params["f"], case.params["tc"], case.params["amplitude"]))
        expected = as_tuple(case.run({name: cpu.double()}))
        rng = torch.Generator().manual_seed(1000 + case_id)
        upstream = tuple(torch.randn(t.shape, dtype=t.dtype, generator=rng) for t in expected)
        grad = torch.autograd.grad(actual, npu, tuple(t.to(device) for t in upstream))[0]
        reference = torch.autograd.grad(expected, cpu, upstream)[0]
        torch.testing.assert_close(grad.cpu(), reference, rtol=1e-3, atol=1e-4)


def _check_boundaries(function, device):
    check = unittest.TestCase()
    x = torch.ones((8,), device=device, dtype=torch.float32)
    with check.assertRaises(ValueError):
        function(x[..., :0], 15.0, 0.1)
    with check.assertRaises(ValueError):
        function(x[..., ::2], 15.0, 0.1)
    for dtype in (torch.float16, torch.int32):
        with check.assertRaises(TypeError):
            function(torch.ones_like(x, dtype=dtype), 15.0, 0.1)
    center = torch.tensor(1e-38, dtype=torch.float32)
    neighbors = torch.nextafter(center, torch.tensor([-1.0, 1.0], dtype=center.dtype))
    for sample, f, tc, amplitude in (
        (1.0, 1e7, 1.00000001, 1.0),
        (1.0, 1e7, 0.99999999, -2.0),
        (0.0, 1e-41, 1e40, 1.0),
        (0.0, 1e38, 1e-40, 1.0),
        (1.0, 1e50, 1.0, 1.0),
        (center, 1e38, center.item(), 1.0),
        (center, 1e45, center.item(), 1.0),
        (neighbors, 1e38, center.item(), 1.0),
        # At 1e45 the adjacent gradients exceed FP32 range at unit amplitude.
        (neighbors, 1e45, center.item(), 0.0625),
    ):
        time = torch.as_tensor(sample, dtype=torch.float32).reshape(-1)
        u = (time.double() - tc) * f * torch.pi
        envelope = amplitude * torch.exp(-u.square())
        value = (1 - 2 * u.square()) * envelope
        derivative = torch.pi * f * (4 * u.pow(3) - 6 * u) * envelope
        for impl in ("ascendc", "torch"):
            env = {f"OIL_GAS_OPS_{OP.upper()}_IMPL": impl,
                   f"OIL_GAS_OPS_REQUIRE_ASCENDC_{OP.upper()}": "1" if impl == "ascendc" else "0"}
            with patch.dict(os.environ, env):
                t = time.to(device).requires_grad_()
                y = function(t, f, tc, amplitude)
                grad = torch.autograd.grad(y.sum(), t)[0].cpu()
                result = y.detach().cpu()
                check.assertTrue(torch.isfinite(result).all() and torch.isfinite(grad).all())
                if (u == 0).all():
                    check.assertTrue(torch.equal(result, value.float()))
                    check.assertTrue(torch.equal(grad, derivative.float()))
                else:
                    torch.testing.assert_close(result, value.float(), rtol=2e-5, atol=2e-6)
                    torch.testing.assert_close(grad, derivative.float(), rtol=1e-5, atol=1e-4)


def evaluate(mode, dest, out):
    os.environ[f"OIL_GAS_OPS_{OP.upper()}_IMPL"] = "ascendc"
    os.environ[f"OIL_GAS_OPS_REQUIRE_ASCENDC_{OP.upper()}"] = "1"
    torch_npu = importlib.import_module("torch_npu")  # Register torch.npu before loading the operator.
    from golden import build_case
    from benchmark_ricker_wavelet import load_baselines, measure

    device = int(os.environ.get("NPU_DEVICE_ID", "0"))
    if not 0 <= device < torch.npu.device_count():
        raise RuntimeError(f"NPU device {device} is not visible")
    torch.npu.set_device(device)
    torch.npu.reset_peak_memory_stats(device)
    if dest is None:
        # build.sh exports the vendor path only for its child processes.
        # A subsequent direct invocation may only have CANN's set_env.sh.
        try:
            importlib.import_module(OP + "_npu")
        except ImportError as exc:
            home = os.environ.get("ASCEND_HOME_PATH")
            if not home or "libcust_opapi.so: cannot open shared object file" not in str(exc):
                raise
            ctypes.CDLL(str(Path(home) / "opp/vendors/customize/op_api/lib/libcust_opapi.so"))
    module = importlib.import_module("oil_gas_ops_prospect." + OP)
    if dest is not None and not Path(module.__file__).resolve().is_relative_to(dest / "site"):
        raise RuntimeError(f"Unexpected module: {module.__file__}")
    function = getattr(module, OP)
    baselines = load_baselines(OP) if mode != "precision" else {}
    print(OP, torch.npu.get_device_name(device), f"npu:{device}")
    if baselines:
        print("case category h100_us npu_median_us npu_p90_us ratio status")
    records = []
    for case_id in range(1, 21):
        case = build_case(case_id)
        if mode != "perf":
            expected = case.reference(case.inputs)
        args, kwargs, inputs = _build_call(function, case, device)
        record = dict(case_id=case_id, category=case.category, params=case.params,
                      shapes={key: list(t.shape) for key, t in case.inputs.items()},
                      dtypes={key: str(t.dtype) for key, t in case.inputs.items()})
        if mode != "perf" or case_id == 1:
            actual = function(*args, **kwargs)
            torch.npu.synchronize()
            if case_id == 1:
                check_install(dest)
        if mode != "perf":
            _assert_inputs_unchanged(case, inputs)
            observed = _to_cpu(actual)
            accuracy = case.check(observed, expected, case.inputs)
            if accuracy["passed"]:
                accuracy["peak_relative_error"] = _peak_relative_error(observed, expected)
            if not accuracy["passed"]:
                print(f"Accuracy failed for case {case_id}: {accuracy}")
            record["accuracy"] = accuracy
        if baselines:
            timing = measure(function, args, kwargs, baselines[case_id])
            record.update(timing)
            status = "PASS" if timing["performance_passed"] else "BELOW_0.3"
            print(f"{case_id:2d} {case.category:24s} {baselines[case_id]:.6f} "
                  f"{timing['npu_median_us']:.6f} {timing['npu_p90_us']:.6f} "
                  f"{timing['ratio']:.6f} {status}")
        records.append(record)
        if mode != "perf" or case_id == 1:
            del actual

    (out / "result.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    metrics = dict(operator=OP, mode=mode, soc=torch.npu.get_device_name(device), device=device,
                   torch=torch.__version__, torch_npu=torch_npu.__version__,
                   peak_allocated_bytes=torch.npu.max_memory_allocated(device),
                   peak_reserved_bytes=torch.npu.max_memory_reserved(device))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Peak allocated {metrics['peak_allocated_bytes']} B, reserved {metrics['peak_reserved_bytes']} B")
    failed = False
    if mode != "perf":
        passed = sum(row["accuracy"]["passed"] for row in records)
        print(f"Accuracy {passed}/20")
        failed = passed != 20
    if baselines:
        passed = sum(row["performance_passed"] for row in records)
        print(f"Performance {passed}/20")
        failed |= passed != 20
    if mode != "perf":
        # Keep regression checks outside all 20 cases and their memory statistics.
        target = torch.device(f"npu:{device}")
        _check_boundaries(function, target)
        _check_backward(function, target)
        print("Boundary and backward checks passed (8 gradients)")
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "precision", "perf"), default="all")
    parser.add_argument("--build-ext", action="store_true")
    parser.add_argument("--install-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    dest = options.install_dir.resolve() if options.install_dir else None
    if dest is None and importlib.util.find_spec(OP + "_npu") is None:
        # The official runner passes --build-ext on its first call even after
        # a full install. Only build when there is no usable installation.
        script = Path(__file__).with_name("run.sh")
        if (ROOT / "output" / ("active-" + OP)).is_file():
            return subprocess.call(["bash", str(script), "test", options.mode])
        if options.build_ext:
            return subprocess.call(["bash", str(script), "all", options.mode])
        raise SystemExit(f"Install the operator or run bash {script} build first")
    out = options.output
    if out is None:
        (ROOT / "output").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"{OP}.{options.mode}.", dir=ROOT / "output"))
        print(f"Results: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return evaluate(options.mode, dest, out)


if __name__ == "__main__":
    sys.exit(main())
