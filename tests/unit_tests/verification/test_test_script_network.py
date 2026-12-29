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
import pytest

from nemo_gym.verification.test_script_network import unreachable_host_before_tests


@pytest.mark.parametrize(
    "output,host",
    [
        (
            "curl: (35) OpenSSL SSL_connect: SSL_ERROR_SYSCALL in connection to releases.astral.sh:443\n"
            "/tests/test.sh: line 19: uvx: command not found",
            "releases.astral.sh",
        ),
        ("curl: (6) Could not resolve host: astral.sh\nsh: 1: uvx: not found", "astral.sh"),
        # With no sign that the test runner is missing, a test may have printed the error, so the verdict stands.
        ("curl: (7) Failed to connect to pypi.org port 443 after 3 ms: Couldn't connect to server", None),
        # pytest -qq -s --no-summary prints a test's connection error and its F, and nothing else.
        (
            "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.example.invalid', port=443): Max "
            "retries exceeded with url: /x (Caused by NameResolutionError(...))\nF",
            None,
        ),
        # A local service the task may be about.
        ("curl: (7) Failed to connect to 127.0.0.1 port 8000 after 0 ms: Couldn't connect to server", None),
        # Tests ran, so the script's verdict stands, with or without colour codes.
        ("curl: (6) Could not resolve host: astral.sh\n===== 2 failed in 0.10s =====", None),
        ("curl: (6) Could not resolve host: astral.sh\n\x1b[31m1 failed\x1b[0m in 0.10s", None),
        # A test that cannot reach a host is the model's failure, so unittest's and quiet pytest's output keep it.
        (
            "E\n======================================================================\nERROR: test_fetch "
            "(__main__.T.test_fetch)\nrequests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.example.invalid',"
            " port=443): Max retries exceeded with url: /x (Caused by NameResolutionError(...))\n"
            "----------------------------------------------------------------------\nRan 1 test in 0.331s\n\n"
            "FAILED (errors=1)",
            None,
        ),
        (
            "F                                                                        [100%]\n"
            "=================================== FAILURES ===================================\n"
            "E   requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.example.invalid', port=443): Max "
            "retries exceeded with url: /x (Caused by NameResolutionError(...))\n"
            "=========================== short test summary info ============================\n"
            "FAILED tests/test_outputs.py::test_fetch - requests.exceptions.ConnectionError: HT...",
            None,
        ),
        # An HTTP error status is an answer from the host, not a host that could not be reached.
        ("curl: (22) The requested URL returned error: 429", None),
        # uv, from a TB2.1 verifier whose sandbox could not reach the torch wheel host.
        (
            "error: Failed to fetch: `https://download-r2.pytorch.org/whl/cpu/torch-2.7.1%2Bcpu-cp313-cp313-"
            "manylinux_2_28_x86_64.whl.metadata`\n  Caused by: Request failed after 3 retries\n  Caused by: error "
            "sending request for url (https://download-r2.pytorch.org/whl/cpu/torch-2.7.1%2Bcpu-cp313-cp313-"
            "manylinux_2_28_x86_64.whl.metadata)\n  Caused by: client error (Connect)\n  Caused by: tls handshake eof",
            "download-r2.pytorch.org",
        ),
        (
            "  cause: Failed to fetch: https://pypi.invalid/simple/pytest/\n"
            "  cause: error sending request for url (https://pypi.invalid/simple/pytest/)\n  cause: dns error",
            "pypi.invalid",
        ),
        # urllib3, from a setup step's huggingface_hub call and from pip on a name that does not resolve, each
        # followed by the test runner that step should have provided.
        (
            "urllib3.exceptions.MaxRetryError: HTTPSConnectionPool(host='huggingface.co', port=443): Max retries "
            "exceeded with url: /BAAI/bge-small-zh-v1.5/resolve/7999e1d3359715c523056ef9478215996d62a620/"
            "adapter_config.json (Caused by SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF "
            "occurred in violation of protocol (_ssl.c:1017)')))\n/usr/bin/python3: No module named pytest",
            "huggingface.co",
        ),
        (
            "HTTPSConnectionPool(host='pypi.invalid', port=443): Max retries exceeded with url: /simple/ (Caused by "
            "NameResolutionError(\"HTTPSConnection(host='pypi.invalid', port=443): Failed to resolve 'pypi.invalid' "
            '([Errno -2] Name or service not known)"))\n/tests/test.sh: line 7: pytest: command not found',
            "pypi.invalid",
        ),
        # Too many error statuses is an answer from the host.
        (
            "HTTPSConnectionPool(host='pypi.org', port=443): Max retries exceeded with url: /simple/ (Caused by "
            "ResponseError('too many 503 error responses'))",
            None,
        ),
    ],
)
def test_unreachable_host_before_tests(output: str, host: str | None) -> None:
    assert unreachable_host_before_tests(output) == host
