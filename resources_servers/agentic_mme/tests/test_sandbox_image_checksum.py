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

from pathlib import Path


def test_opencode_archive_is_pinned_and_verified_before_extraction():
    dockerfile = (Path(__file__).resolve().parents[1] / "sandbox_image" / "Dockerfile").read_text()
    assert "ARG OPENCODE_VERSION=1.17.11" in dockerfile
    assert "ARG OPENCODE_SHA256=36064327d5a3fba662264f5726f517eafa26d1aefb0d59bc95e66bddccf3497b" in dockerfile
    start = dockerfile.index("ARG OPENCODE_VERSION=")
    download = dockerfile.index("-o /tmp/opencode.tar.gz", start)
    verify = dockerfile.index('echo "${OPENCODE_SHA256}  /tmp/opencode.tar.gz" | sha256sum -c -', download)
    extract = dockerfile.index("tar -xzf /tmp/opencode.tar.gz", verify)
    assert start < download < verify < extract
