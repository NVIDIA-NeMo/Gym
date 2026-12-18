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
"""Run harness processes inside task sandboxes under a shared supervisor.

The harness adapter installs its runtime, stages activation input, and parses
harness output. SandboxSession uploads the supervisor, runs and stops the harness
process, collects artifacts, and releases the sandbox. The supervisor client
implements the shell protocol over session control files. All three run on the
agent server.

Adapters can copy process_supervisor.sh, harness_runner.sh, install_python_runtime.sh,
and request_gzip.mjs from this package into the task sandbox. The supervisor
enforces deadlines, stops the harness process group and writes its termination receipt.
A forced stop also kills the harness's descendants in other groups and processes that
inherited its marker; processes that had left the harness before the stop, and detached
processes after a natural exit, remain for the sandbox owner to stop. Core sandbox APIs
and providers live in :mod:`nemo_gym.sandbox`.
"""

from nemo_gym.agents.utils.sandbox_observation import lifecycle_observation


__all__ = ["lifecycle_observation"]
