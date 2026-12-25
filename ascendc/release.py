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

"""Build an isolated release candidate. Publishing and approval stay manual."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from email.parser import BytesParser
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

from scripts.config import OUTPUT_DIR, REPO_ROOT, SOC_TARGETS, cann_tag, operators_for_soc
from scripts.version import repo_version

# These libraries must come from the installed OPP, CANN and PyTorch stack.
EXTERNAL = ("libcust_opapi.so", "libascendcl.so", "libnnopbase.so", "libopapi.so", "libtorch*.so*", "libc10*.so*")


def single(directory: Path, pattern: str) -> Path:
    hits = list(directory.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"Expected one {pattern} in {directory}, found {len(hits)}")
    return hits[0]


def verify_wheel(path: Path, soc: str, release: str) -> None:
    with ZipFile(path) as wheel:
        info = f"cann_{soc}_oil_gas_ops-{release}.dist-info"
        metadata = BytesParser().parsebytes(wheel.read(f"{info}/METADATA"))
        if metadata["Name"].replace("-", "_") != f"cann_{soc}_oil_gas_ops" or metadata["Version"] != release:
            raise SystemExit("Wheel metadata does not match the release target")
        if not any(name.endswith(".so") for name in wheel.namelist()):
            raise SystemExit("Missing AscendC extensions")
        if any(".libs/" in name for name in wheel.namelist()):
            raise SystemExit("Unexpected bundled libraries. Review runtime dependencies before release.")


def prepare(work: Path, soc: str, release: str) -> Path:
    target = work / soc / cann_tag()
    run = single(target, f"cann-{soc}-oil-gas-ops_{release}_linux-*.run")
    wheel = single(target, f"wheels/*/cann_{soc}_oil_gas_ops-{release}-*.whl")
    stage = work / "candidate"
    stage.mkdir()
    cmd = [sys.executable, "-m", "auditwheel", "repair", "--plat", "auto", "-w", str(stage)]
    for lib in EXTERNAL:
        cmd.extend(["--exclude", lib])
    subprocess.run([*cmd, str(wheel)], check=True)
    arch = run.stem.split("_linux-")[-1]
    fixed = single(stage, f"cann_{soc}_oil_gas_ops-{release}-*-manylinux*_{arch}.whl")
    verify_wheel(fixed, soc, release)
    shutil.copy2(run, stage / run.name)
    manifest = {
        "version": release, "tag": f"v{release}", "soc": soc, "cann": cann_tag()[4:],
        "torch": version("torch"), "torch_npu": version("torch-npu"),
        "operators": operators_for_soc(soc), "external_libraries": EXTERNAL,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (run, fixed)},
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soc", required=True, choices=SOC_TARGETS)
    parser.add_argument("-j", "--jobs", type=int)
    args = parser.parse_args()
    release = repo_version()
    soc = args.soc
    dest = OUTPUT_DIR / "release" / f"v{release}" / soc / cann_tag() / f"torchnpu{version('torch-npu')}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise SystemExit(f"Candidate already exists: {dest}. Select another OIL_GAS_OPS_OUTPUT_DIR.")
    subprocess.run([sys.executable, "-m", "auditwheel", "--version"], check=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        cmd = ["bash", "build.sh", f"--soc={soc}"]
        if args.jobs:
            cmd.append(f"-j{args.jobs}")
        env = dict(os.environ, OIL_GAS_OPS_OUTPUT_DIR=tmp, OIL_GAS_OPS_SKIP_EXT="0")
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
        prepare(Path(tmp), soc, release).rename(dest)
    print(f"Release candidate: {dest}")


if __name__ == "__main__":
    main()
