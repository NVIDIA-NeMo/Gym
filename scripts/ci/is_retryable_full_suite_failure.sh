#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ "$#" -ne 1 ]]; then
    echo "usage: $0 FAILED_JOB_LOG" >&2
    exit 2
fi

readonly failed_job_log="$1"
if [[ ! -r "${failed_job_log}" ]]; then
    echo "Failed job log is not readable: ${failed_job_log}" >&2
    exit 2
fi

# Keep this list limited to runner and transport failures. Product assertions, dependency
# conflicts, and other deterministic failures must remain visible rather than being retried.
readonly retryable_pattern='(server certificate verification failed|x509: certificate signed by unknown authority|SSL certificate problem|Could not resolve host|Temporary failure in name resolution|Connection reset by peer|Connection timed out|Failed to connect to github\.com port [0-9]+|TLS handshake timeout|No space left on device|Insufficient runner disk space|The (self-hosted |hosted )?runner lost communication|The runner has received a shutdown signal)'

# pytest prints test node IDs, failure headers and the log records a test captured. Each can quote one of these
# messages, so those lines are not searched. Traceback lines are: a test that meets a real outage reports it there.
readonly pytest_output_pattern='(\.py::[A-Za-z_]|_{3,} .+ _{3,}|(DEBUG|INFO|WARNING|ERROR|CRITICAL) +[^ ]+:[^ ]+\.py:[0-9]+ )'

# The second grep reads all of its input: with -q it would exit at the first match and could fail the pipeline.
if LC_ALL=C grep -aEv -- "${pytest_output_pattern}" "${failed_job_log}" |
    LC_ALL=C grep -aEi -- "${retryable_pattern}" > /dev/null; then
    echo "Retrying failed jobs after a recognized runner or transport failure."
    exit 0
fi

echo "Failed jobs do not contain a recognized retryable infrastructure failure."
exit 1
