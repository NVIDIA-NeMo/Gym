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
"""The names of the files and keys a run writes next to its rollouts."""

from __future__ import annotations


QUALITY_SUMMARY_FILENAME = "quality_summary.json"
ROLLOUT_VERDICTS_FILENAME = "rollout_verdicts.jsonl"
# The key under the quality summary's ``run`` that names the rollouts file(s) it was computed from, relative to
# the folder it is written in: the reports keep one name per folder whatever the rollouts file is called.
QUALITY_SUMMARY_SOURCES_KEY = "rollouts"


# Where a submitted job keeps what a benchmark produced, beside the logs: the artifacts directory holds the rollouts and
# the status files, and the export step writes one typed result per exporter into the exports directory, named
# ``<exporter><EXPORT_RESULT_SUFFIX>``. The export step writes them and `gym eval status` reads them.
ARTIFACTS_DIRNAME = "artifacts"
# The submission's manifest, in the directory that holds the benchmarks' directories.
JOB_MANIFEST_FILENAME = "gym-job.json"
EXPORTS_DIRNAME = "exports"
# Beside them: the logs, the telemetry collector's files and the model calls captured per rollout.
LOGS_DIRNAME = "logs"
OTEL_DIRNAME = "otel"
MODEL_CALLS_DIRNAME = "model-calls"
# The job's script, also in the benchmark's directory. Only its owner may read it, so it is not part of an export.
JOB_SCRIPT_FILENAME = "job.sh"
# A resumable Slurm job records its job IDs and allocation history next to the script.
JOB_CHAIN_NAME = ".gym_job_chain"
JOB_ALLOCATIONS_NAME = "job-allocations.jsonl"
EXPORT_RESULT_SUFFIX = ".result.json"

AGGREGATION_ERROR_KEY = "aggregation_error"
