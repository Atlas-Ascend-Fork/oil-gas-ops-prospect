# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""Generate typed ACLNN inputs and verify outputs with the task reference."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ascendc" / "seismic_time_power_gain"))
from golden import build_case

HERE = Path(__file__).resolve().parents[1]


def generate(row):
    case = build_case(row["id"])
    tensor = case.inputs["x"]
    if list(tensor.shape) != row["shape"] or row["name"] != f"{case.case_id:02d}_{case.category}":
        raise ValueError(f"Stale ST definition {row}")
    tensor.contiguous().numpy().tofile(HERE / "input" / "input.bin")
    with (HERE / "input" / "shape.txt").open("w") as manifest:
        print(*tensor.shape, case.params["t0"], case.params["dt"], case.params["p"], file=manifest)
    return case


def verify(case):
    filename = HERE / "output" / "result.bin"
    expected = case.reference(case.inputs)
    outputs = expected if isinstance(expected, (tuple, list)) else (expected,)
    array = np.fromfile(filename, dtype=outputs[0].numpy().dtype)
    if array.size != sum(v.numel() for v in outputs):
        raise ValueError(f"Wrong output size for case {case.case_id}")
    actual = []
    offset = 0
    for ref in outputs:
        end = offset + ref.numel()
        actual.append(torch.from_numpy(array[offset:end]).reshape(ref.shape))
        offset = end
    value = tuple(actual) if len(actual) > 1 else actual[0]
    report = case.check(value, expected, case.inputs)
    path = HERE / "build" / f"case_{case.case_id:02d}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise ValueError(f"case {case.case_id} failed: {report}")
    print(f"case {case.case_id}: {report}")
