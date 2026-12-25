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

"""读取项目和 CANN 版本。Python 3.10 无 tomllib，只解析静态 project.version。"""

from __future__ import annotations

import os
import re
from pathlib import Path

from scripts.config import REPO_ROOT

PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

DEFAULT_ASCEND_HOME = "/usr/local/Ascend/cann-9.0.0"
# CANN 自带的版本声明文件，内容形如 ``Version=9.0.0``。
# compiler 在前：.run 里的 kernel 由它编出来，它才是这个包真正对应的 CANN 版本。
_CANN_VERSION_INFO_FILES = ("compiler/version.info", "opp/version.info", "version.cfg")
_CANN_VERSION_RE = re.compile(r"^Version\s*=\s*(\S+)\s*$", re.MULTILINE)

# 只认 [project] 表里的顶层 version，避免误取 [build-system] 等处的字符串。
_PROJECT_TABLE_RE = re.compile(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", re.MULTILINE | re.DOTALL)
_VERSION_RE = re.compile(r"""^version\s*=\s*["']([^"']+)["']\s*$""", re.MULTILINE)


def repo_version(pyproject_path: Path | None = None) -> str:
    """返回 ``pyproject.toml`` 的 ``[project] version``。"""
    path = pyproject_path or PYPROJECT_PATH
    text = path.read_text(encoding="utf-8")
    table = _PROJECT_TABLE_RE.search(text)
    if table is None:
        raise SystemExit(f"{path} 里没有 [project] 表，无法确定版本号")
    found = _VERSION_RE.search(table.group(1))
    if found is None:
        raise SystemExit(f"{path} 的 [project] 表里没有静态 version 字段")
    value = found.group(1)
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
        raise SystemExit(f"发布版本须为 X.Y.Z: {value}")
    return value


def ascend_home(env: dict[str, str] | None = None) -> Path:
    environ = env if env is not None else os.environ
    return Path(environ.get("ASCEND_HOME_PATH") or DEFAULT_ASCEND_HOME)


def cann_version(ascend_home_path: Path | None = None) -> str | None:
    """探测当前 CANN 版本（如 ``9.0.0``）；探测不到返回 ``None``。

    不从目录名猜（``cann-9.0.0`` 这种命名只是惯例，装到自定义路径就失效），
    读 CANN 自己写的 ``version.info``。
    """
    root = ascend_home_path if ascend_home_path is not None else ascend_home()
    for rel in _CANN_VERSION_INFO_FILES:
        info = root / rel
        if not info.is_file():
            continue
        found = _CANN_VERSION_RE.search(info.read_text(encoding="utf-8", errors="replace"))
        if found:
            return found.group(1)
    return None
