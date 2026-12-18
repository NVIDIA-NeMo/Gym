# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exercise the native ABI and retain the newer rootless mail-server contract."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_native_uid_shim_tracks_ids_stat_and_irreversible_drop(tmp_path):
    if not shutil.which("gcc") or not shutil.which("unshare"):
        pytest.skip("Native compiler and Linux user namespaces are required")
    allowed = subprocess.run(["unshare", "--user", "--map-root-user", "true"], capture_output=True)
    if allowed.returncode:
        pytest.skip("This host disables unprivileged user namespaces")
    source = Path(__file__).parents[1] / "benchmark_v11/saas_bench/uid_shim.c"
    library = tmp_path / "uid-shim.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-nostdlib", "-o", str(library), str(source)], check=True)
    script = """import os,tempfile,errno
f=tempfile.NamedTemporaryFile()
os.setresuid(123,123,123);os.setresgid(456,456,456)
assert os.geteuid()==123 and os.getegid()==456
st=os.stat(f.name);assert (st.st_uid,st.st_gid)==(123,456)
try:os.seteuid(0)
except PermissionError as error:assert error.errno==errno.EPERM
else:raise AssertionError('Root regain must remain forbidden')
"""
    subprocess.run(
        [
            "unshare",
            "--user",
            "--map-root-user",
            "env",
            "LD_PRELOAD=" + str(library),
            "SAAS_IRREVERSIBLE_UID_DROP=1",
            sys.executable,
            "-c",
            script,
        ],
        check=True,
    )
