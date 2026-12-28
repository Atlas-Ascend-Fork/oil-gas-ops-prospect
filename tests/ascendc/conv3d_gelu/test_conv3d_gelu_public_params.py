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
"""公开入口必须先拒绝非正 stride / dilation，不能落到 ``_out_dim`` 除零。"""

from __future__ import annotations

import os
import sys
import unittest
import unittest.mock
from pathlib import Path

os.environ.setdefault("ACLNN_CACHE_LIMIT", "0")

_PYBIND = Path(__file__).resolve().parents[3] / "ascendc" / "pybind"
sys.path.insert(0, str(_PYBIND))

import torch  # noqa: E402

import conv3d_gelu as gelu_mod  # noqa: E402
from conv3d_gelu import conv3d_gelu  # noqa: E402


def _tiny_inputs():
    x = torch.randn(1, 1, 2, 2, 2)
    weight = torch.randn(1, 1, 1, 1, 1)
    return x, weight


class Conv3dGeluPublicParamTests(unittest.TestCase):
    def test_positive_stride_and_dilation_still_run_on_cpu(self):
        x, weight = _tiny_inputs()
        y = conv3d_gelu(x, weight, stride=1, dilation=1)
        self.assertEqual(tuple(y.shape), (1, 1, 2, 2, 2))

    def test_nonpositive_stride_raises_before_out_dim(self):
        for stride in (0, -1, (1, 0, 1), (2, -3, 1)):
            with self.subTest(stride=stride):
                self._assert_rejected_before_out_dim("stride", stride=stride, dilation=1)

    def test_nonpositive_dilation_raises_before_out_dim(self):
        for dilation in (0, -2, (1, 1, 0), (1, -1, 1)):
            with self.subTest(dilation=dilation):
                self._assert_rejected_before_out_dim("dilation", stride=1, dilation=dilation)

    def _assert_rejected_before_out_dim(self, name, *, stride, dilation):
        calls = {"out_dim": 0}

        def _out_dim(*_args, **_kwargs):
            calls["out_dim"] += 1
            raise AssertionError("_out_dim should not run for a non-positive parameter")

        x, weight = _tiny_inputs()
        with (
            unittest.mock.patch.object(gelu_mod, "_is_npu_tensor", lambda _tensor: True),
            unittest.mock.patch.object(gelu_mod, "_load_extension", lambda: object()),
            unittest.mock.patch.object(gelu_mod, "_out_dim", _out_dim),
        ):
            with self.assertRaises(ValueError) as caught:
                conv3d_gelu(x, weight, stride=stride, dilation=dilation)
        self.assertIn(name, str(caught.exception))
        self.assertIn("must be > 0", str(caught.exception))
        self.assertEqual(calls["out_dim"], 0)


if __name__ == "__main__":
    unittest.main()
