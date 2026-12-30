#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -----------------------------------------------------------------------------------------------------------

"""Actual report processing of explicit Host input fixtures; no benchmark execution."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/opensource_report.py"


@pytest.fixture
def report_module():
    spec = importlib.util.spec_from_file_location("actual_report_zero_inputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.parametrize("values", [[], [0.0], [0.0, 0.0], [-1.0, 0.0]])
def test_no_positive_values_has_no_geometric_summary(report_module, values):
    assert report_module.geo_mean(values) is None


@pytest.mark.parametrize("values", [[1.0, 4.0], [0.0, 1.0, 4.0], [-1.0, 1.0, 4.0]])
def test_existing_positive_only_geometric_mean_is_preserved(report_module, values):
    assert report_module.geo_mean(values) == pytest.approx(2.0)


def test_real_report_cli_handles_formatted_zero_ratio(tmp_path):
    # This is a parser input fixture, not an NPU timing or successful performance run.
    log = "[perf] rfft synthetic-case torch=0.001ms ascendc=10.000ms speedup=0.00x"
    source = tmp_path / "explicit-host-fixture.json"
    source.write_text(json.dumps({"jobs": [{"name": "fft_npu_perf", "status": "SKIP", "log": log}]}))
    # The real CLI also writes DOCS_OUT relative to the source location.
    # Preserve its complete behavior in an isolated temporary repository.
    sandbox = tmp_path / "repository"
    script = sandbox / "scripts/opensource_report.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, script)
    assert script.read_bytes() == SCRIPT.read_bytes()
    helper = sandbox / "tests/opensource_gates.py"
    helper.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/opensource_gates.py", helper)
    output = sandbox / "test_result/report.md"
    run = subprocess.run(
        [sys.executable, str(script), "--from-json", str(source), "--out", str(output)],
        cwd=sandbox, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert output.is_file()
    assert "synthetic-case" in output.read_text()
    assert "ZeroDivisionError" not in run.stderr

    documentation = sandbox / "docs/zh/oil-gas-ops-prospect仓开源测试报告.md"
    assert documentation.read_bytes() == output.read_bytes()
