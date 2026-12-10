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
"""Whether a task's test script failed to reach the network before it ran any test.

Many test scripts download their test tools first (uv, pytest) and only then run the tests. When the sandbox cannot
reach the download host, for example one the sandbox's network rule does not allow, the script writes a 0 or no
reward without running a test, which says nothing about the model.
"""

import re


# What a download tool prints when it cannot resolve, connect to or open TLS to a host. An HTTP error status is an
# answer from the host and matches none of them. curl and urllib3 also run inside tests, so their errors count only
# with _RUNNER_MISSING. uv fetches only while it builds the environment the tests would run in, so its error is enough.
_UNREACHABLE = (
    # curl: "curl: (6) Could not resolve host: astral.sh" or
    # "curl: (35) OpenSSL SSL_connect: SSL_ERROR_SYSCALL in connection to releases.astral.sh:443".
    (re.compile(r"curl: \((?:6|7|35)\) [^\n]*?(?:resolve host: |connect to |connection to )(?P<host>[\w.-]+)"), False),
    # uv: "Caused by: error sending request for url (https://download-r2.pytorch.org/whl/cpu/...)".
    (re.compile(r"error sending request for url \(https?://(?P<host>[\w.-]+)"), True),
    # urllib3, which requests, pip and huggingface_hub use: "HTTPSConnectionPool(host='huggingface.co', port=443): Max
    # retries exceeded with url: /api/models (Caused by SSLError(SSLEOFError(8, ...". A ResponseError cause is an
    # error status, so it is left out.
    (
        re.compile(
            r"HTTPS?ConnectionPool\(host='(?P<host>[\w.-]+)', port=\d+\): Max retries exceeded with url: [^\n]*?"
            r"\(Caused by (?:SSLError|NewConnectionError|NameResolutionError|ConnectTimeoutError)"
        ),
        False,
    ),
)
# What the shell or Python prints when the test runner a script went on to call was never installed:
# "/tests/test.sh: line 19: uvx: command not found", "sh: pytest: not found", "No module named pytest".
_RUNNER_MISSING = re.compile(
    r"\b(?:uvx|uv|pytest|py\.test): (?:command )?not found$|No module named '?pytest'?$", re.MULTILINE
)
# What a test runner prints once it has started, at any verbosity. A test can fail on a host it cannot reach, and
# that failure is the model's, so any of these keeps the script's verdict.
_TESTS_STARTED = re.compile(
    "|".join(
        (
            # pytest's closing line, with or without the "=" borders: "==== 2 failed, 1 passed in 0.10s ====".
            r"^(?:=+ )?(?:\d+ \w+(?:, \d+ \w+)*|no tests ran) in [\d.]+s\b",
            # pytest's section headers, which -qq still prints: "==== FAILURES ====".
            r"^=+ (?:test session starts|FAILURES|ERRORS|short test summary info) =+$",
            # pytest's progress line: "..F    [100%]" or "tests/test_outputs.py .F    [ 50%]".
            r"\[\s*\d+%\]$",
            # A test pytest reports by name: "FAILED tests/test_outputs.py::test_fetch - ...".
            r"^(?:PASSED|FAILED|ERROR) \S+::",
            # unittest's closing line: "Ran 1 test in 0.331s".
            r"^Ran \d+ tests? in [\d.]+s$",
        )
    ),
    re.MULTILINE,
)
_TERMINAL_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_LOCAL_HOSTS = ("localhost", "127.", "0.0.0.0")


def unreachable_host_before_tests(output: str) -> str | None:
    """The external host a test script failed to reach while setting up its tests, or ``None``.

    ``output`` is the script's combined stdout and stderr. Any sign that pytest or unittest started means tests ran,
    so the script's verdict stands. A connection error with no evidence that the tests never started (uv failing to
    build their environment, or the test runner missing) is left to that verdict too, since a test may have printed
    it. A failed connection to a local service, which the task itself may be about, is not counted.
    """
    text = _TERMINAL_ESCAPE.sub("", output).replace("\r", "")
    if _TESTS_STARTED.search(text):
        return None
    runner_missing = _RUNNER_MISSING.search(text) is not None
    matches = sorted(
        (
            match
            for pattern, setup_only in _UNREACHABLE
            if setup_only or runner_missing
            for match in pattern.finditer(text)
        ),
        key=lambda m: m.start(),
    )
    for match in matches:
        if not match["host"].startswith(_LOCAL_HOSTS):
            return match["host"]
    return None
