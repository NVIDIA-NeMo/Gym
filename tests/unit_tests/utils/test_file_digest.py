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
import hashlib
import os
from pathlib import Path

import pytest

from nemo_gym.utils import file_digest
from nemo_gym.utils.file_digest import sha256_hexdigest


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each full read of a file's content, by file name; the clock is a minute ahead, so every file is settled."""
    monkeypatch.setattr(file_digest, "_DIGESTS", {})
    real_now = file_digest.time.time_ns()
    monkeypatch.setattr(file_digest.time, "time_ns", lambda: real_now + 60_000_000_000)
    seen: list[str] = []
    real_file_digest = hashlib.file_digest

    def counting_file_digest(source, digest):
        seen.append(Path(source.name).name)
        return real_file_digest(source, digest)

    monkeypatch.setattr(file_digest.hashlib, "file_digest", counting_file_digest)
    return seen


def digest_of(path: Path) -> str:
    with path.open("rb") as source:
        return sha256_hexdigest(source)


def test_an_unchanged_file_is_read_once(tmp_path: Path, reads: list[str]) -> None:
    path = tmp_path / "rollouts.jsonl"
    path.write_text('{"reward": 1}\n')

    first, second = digest_of(path), digest_of(path)

    assert first == second == hashlib.sha256(path.read_bytes()).hexdigest()
    assert reads == ["rollouts.jsonl"]


def test_an_appended_file_is_read_again(tmp_path: Path, reads: list[str]) -> None:
    path = tmp_path / "rollouts.jsonl"
    path.write_text('{"reward": 1}\n')
    before = digest_of(path)
    with path.open("a") as rollouts:
        rollouts.write('{"reward": 0}\n')

    assert digest_of(path) == hashlib.sha256(path.read_bytes()).hexdigest() != before
    assert reads == ["rollouts.jsonl", "rollouts.jsonl"]


def test_a_replaced_file_with_the_same_size_and_times_is_read_again(tmp_path: Path, reads: list[str]) -> None:
    path = tmp_path / "aggregate.json"
    path.write_text("[1]\n")
    stat = path.stat()
    before = digest_of(path)
    replacement = tmp_path / "aggregate.json.tmp"
    replacement.write_text("[2]\n")
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(path)

    assert digest_of(path) == hashlib.sha256(b"[2]\n").hexdigest() != before
    assert len(reads) == 2


def test_a_file_written_just_now_is_read_every_time(
    tmp_path: Path, reads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A filesystem with coarse timestamps can rewrite a file without moving them, so a fresh file is not trusted.
    monkeypatch.setattr(file_digest.time, "time_ns", lambda: path.stat().st_mtime_ns)
    path = tmp_path / "rollouts.jsonl"
    path.write_text('{"reward": 1}\n')

    digest_of(path)
    digest_of(path)

    assert reads == ["rollouts.jsonl", "rollouts.jsonl"]


def test_a_file_that_settles_only_while_it_is_read_is_read_again(
    tmp_path: Path, reads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The read starts before the file is old enough and ends after: a rewrite during it may not move coarse times.
    path = tmp_path / "rollouts.jsonl"
    path.write_text('{"reward": 1}\n')
    written = max(path.stat().st_mtime_ns, path.stat().st_ctime_ns)
    clock = [written + file_digest._SETTLED_NS // 2]
    monkeypatch.setattr(file_digest.time, "time_ns", lambda: clock[0])
    counting_file_digest = file_digest.hashlib.file_digest

    def slow_file_digest(source, digest):
        clock[0] = written + 2 * file_digest._SETTLED_NS
        return counting_file_digest(source, digest)

    monkeypatch.setattr(file_digest.hashlib, "file_digest", slow_file_digest)

    digest_of(path)
    digest_of(path)

    assert reads == ["rollouts.jsonl", "rollouts.jsonl"]
