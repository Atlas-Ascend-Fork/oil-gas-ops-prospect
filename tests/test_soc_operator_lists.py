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

import importlib.util
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ASCENDC_ROOT = Path(__file__).resolve().parents[1] / "ascendc"
sys.path.insert(0, str(ASCENDC_ROOT))

from scripts import config  # noqa: E402
import build as builder  # noqa: E402
from scripts.config import (  # noqa: E402
    operators_for_soc,
    select_ops_for_soc,
    soc_family,
)
from scripts.manifest import load_manifest  # noqa: E402
from scripts.version import cann_version, repo_version  # noqa: E402


class SocOperatorListTests(unittest.TestCase):
    def setUp(self):
        version = patch("scripts.version.cann_version", return_value="9.0.0")
        version.start()
        self.addCleanup(version.stop)

    def test_wheel_cli_rejects_incompatible_modes(self):
        for option in ("--pkg", "--clean", "--install", "-u"):
            with self.subTest(option=option):
                result = subprocess.run(
                    ["bash", "build.sh", "--whl", option, "--soc=910c"],
                    cwd=ASCENDC_ROOT.parent, capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--whl", result.stderr)

    def test_release_requires_full_build(self):
        for option in ("--ops=complex_mul", "--pkg", "--whl", "--install", "-u", "--clean"):
            with self.subTest(option=option):
                result = subprocess.run(
                    ["bash", "build.sh", "--release", option, "--soc=910c"],
                    cwd=ASCENDC_ROOT.parent, capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--release", result.stderr)

    def test_version_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(cann_version(root))
            for subdir, value in (("opp", "9.0.1"), ("compiler", "9.0.0")):
                (root / subdir).mkdir()
                (root / subdir / "version.info").write_text(f"Version={value}\n")
            self.assertEqual(cann_version(root), "9.0.0")
            project = root / "pyproject.toml"
            project.write_text('[other]\nversion="3"\n[project]\nversion="1.2.3"\n')
            self.assertEqual(repo_version(project), "1.2.3")
            for invalid in ("v1.2.3", "1.2", "1.2.3+cann9", "01.2.3"):
                project.write_text(f'[project]\nversion="{invalid}"\n')
                with self.assertRaises(SystemExit):
                    repo_version(project)

    def test_family_only_cli(self):
        self.assertEqual(builder.parse_soc_list("910b,910C"), ["910b", "910c"])
        self.assertEqual(config.resolve_soc("910C"), "910c")
        for name in ("Ascend910B1", "Ascend910_9382", "Ascend910_93", "950", "a2", "910b,910c"):
            with self.assertRaises(SystemExit):
                config.resolve_soc(name)

    def test_detection_and_cross_build(self):
        for name, expected in [(None, "910b"), ("Ascend910B2C", "910b"), ("Ascend910_9382", "910c"),
                               ("Ascend910_9391", "910c"), ("Ascend910C", "910c")]:
            with patch.object(config, "detect_runtime_soc", return_value=name):
                self.assertEqual(config.resolve_default_soc(), expected)
                self.assertEqual(config.resolve_soc("910b"), "910b")
        with patch.object(config, "detect_runtime_soc", return_value="Ascend950"):
            with self.assertRaises(SystemExit):
                config.resolve_default_soc()

    def test_release_naming(self):
        for soc in config.SOC_TARGETS:
            self.assertEqual(
                builder.renamed_run_filename("custom_opp_ubuntu_aarch64.run", "oil-gas-ops", soc, "0.1.0"),
                f"cann-{soc}-oil-gas-ops_0.1.0_linux-aarch64.run",
            )
        with self.assertRaises(ValueError):
            builder.renamed_run_filename("unknown.run", "oil-gas-ops", "910c", "0.1.0")

    def test_nested_cann_work_dir_is_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "_work"
            nested = work / "cann9.0.0"
            nested.mkdir(parents=True)
            os.chmod(work, 0o700)
            os.chmod(nested, 0o777)
            with patch.object(config, "WORK_ROOT", work):
                config.ensure_private_dir(nested)
            self.assertEqual(stat.S_IMODE(work.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(nested.stat().st_mode), 0o700)

    def test_private_dirs_stay_inside_work_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "_work"
            outside = Path(tmp) / "shared"
            outside.mkdir()
            outside.chmod(0o755)
            work.mkdir()
            link = work / "cann9.0.0"
            link.symlink_to(outside, target_is_directory=True)
            with patch.object(config, "WORK_ROOT", work):
                for path in (outside, work / ".." / "shared", link, link / "child"):
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        config.ensure_private_dir(path)
            self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o755)
            self.assertFalse((outside / "child").exists())

    def test_version_isolation(self):
        paths = config.artifact_dir("910c"), config.custom_op_dir("910c")
        with patch("scripts.version.cann_version", return_value="9.1.0"):
            self.assertNotEqual(paths[0], config.artifact_dir("910c"))
            self.assertNotEqual(paths[1], config.custom_op_dir("910c"))
        with patch("scripts.version.cann_version", return_value=None):
            with self.assertRaises(SystemExit):
                config.artifact_dir("910c")

    def test_a2_and_a3_soc_families(self):
        self.assertEqual(soc_family("910b"), "a2")
        self.assertEqual(soc_family("910c"), "a3")

    def test_a2_keeps_existing_ops(self):
        self.assertTrue({"complex_mul", "complex_mul_grad", "custom_gru_v2"}
                        <= set(operators_for_soc("910b")))

    def test_family_specific_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.tsv"
            path.write_text("a\tA\ta.cpp\ta2\nb\tB\tb.cpp\ta3\n")
            with patch("scripts.manifest.MANIFEST_PATH", path):
                self.assertEqual(operators_for_soc("910b"), ("a",))
                self.assertEqual(operators_for_soc("910c"), ("b",))
            for invalid in ("a\tA\ta.cpp", "a\tA\ta.cpp\ta4"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    load_manifest(path)

    def test_vendor_lookup_never_borrows_other_soc(self):
        spec = importlib.util.spec_from_file_location("pybind_extensions", ASCENDC_ROOT / "pybind_extensions.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": MagicMock(), "torch.utils.cpp_extension": MagicMock()}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, OIL_GAS_OPS_REQUIRE_BUILD_OPAPI="1"):
            work = patch.object(config, "WORK_ROOT", Path(tmp) / "_work")
            work.start()
            self.addCleanup(work.stop)
            for soc in ("910b", "910c"):
                out = config.custom_op_dir(soc) / "build_out"
                (out / "autogen").mkdir(parents=True)
                (out / "autogen" / "aclnn_complex_mul.h").touch()
                (out / "op_host").mkdir()
                (out / "op_host" / "libcust_opapi.so").touch()
            with patch.dict(os.environ, OIL_GAS_OPS_SOC_VERSION="910c"):
                headers, lib = module._vendor_opapi("910b")
                self.assertEqual(headers.parent.parent.name, "CustomOp_910b")
                self.assertEqual(lib.parent, headers.parent)
                (lib / "libcust_opapi.so").unlink()
                with self.assertRaises(FileNotFoundError):
                    module._vendor_opapi("910b")

    def test_wheel_target_wins_over_host_and_clean_is_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, work = root / "output", root / "_work"
            a2, a3 = "910b", "910c"
            with patch.multiple(builder, WORK_ROOT=work, OUTPUT_DIR=output, ensure_private_work_root=lambda: work), \
                    patch.multiple(config, WORK_ROOT=work, OUTPUT_DIR=output), \
                    patch.object(builder, "version", return_value="2.10.0.post7"), \
                    patch.dict(os.environ, OIL_GAS_OPS_SOC_VERSION=a3), \
                    patch.object(builder.subprocess, "run") as run:
                for soc in (a3, a2):
                    config.custom_op_dir(soc).mkdir(parents=True)
                    with self.assertRaises(SystemExit):
                        builder.build_wheel(soc, ["complex_mul"])
                    (config.custom_op_dir(soc) / "selected_ops.json").write_text('["complex_mul"]')
                    with self.assertRaises(SystemExit):
                        builder.build_wheel(soc, ["custom_gru_v2"])
                    builder.build_wheel(soc, ["complex_mul"])
                    args, kwargs = run.call_args
                    self.assertEqual(kwargs["env"]["OIL_GAS_OPS_SOC_VERSION"], soc)
                    self.assertEqual(kwargs["env"]["OIL_GAS_OPS_ASCENDC_OPS"], "complex_mul")
                    self.assertNotIn("-b", args[0])
                    self.assertEqual(args[0][-1], str(config.artifact_dir(soc) / "wheels" / "torchnpu2.10.0.post7"))
                builder.cmd_clean(a2)
                self.assertTrue((config.artifact_dir(a3) / "wheels").exists())
                self.assertTrue(config.custom_op_dir(a3).exists())
                self.assertFalse(config.artifact_dir(a2).exists())

    def test_a3_npu_suite_excludes_unavailable_backends(self):
        sys.path.insert(0, str(ASCENDC_ROOT.parent / "scripts"))
        try:
            from run_tests import filter_unsupported_soc_ops
        finally:
            sys.path.pop(0)
        items = [{"op": name} for name in ("complex_mul", "custom_gru_v2", "interpolate", "conv3d_custom")]
        with patch.dict(os.environ, OIL_GAS_OPS_SOC_VERSION="910c"):
            self.assertEqual(filter_unsupported_soc_ops(items, set()), items[:3])
            with self.assertRaises(SystemExit):
                filter_unsupported_soc_ops(items, {"conv3d_custom"})
        with patch.dict(os.environ, OIL_GAS_OPS_SOC_VERSION="910b"):
            self.assertEqual(filter_unsupported_soc_ops(items, set()), items)

    def test_a3_default_all_matches_manifest(self):
        expected = [entry.dir_name for entry in load_manifest() if "a3" in entry.families]
        self.assertIn("complex_mul", expected)
        self.assertNotIn("complex_mul_grad", expected)
        self.assertEqual(operators_for_soc("910c"), tuple(expected))
        self.assertEqual(select_ops_for_soc("910c", [], default_all=True), expected)

    def test_a3_rejects_operators_outside_its_list(self):
        with self.assertRaisesRegex(SystemExit, "fused_bias_softmax"):
            select_ops_for_soc(
                "910c",
                ["complex_mul", "fused_bias_softmax"],
                default_all=False,
            )


if __name__ == "__main__":
    unittest.main()
