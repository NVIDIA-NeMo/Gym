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
"""The checkpoint e2e suite's slow-verify resources server, declaring its ``/verify`` safe to replay."""

from tests.e2e.checkpoint.slow_verify_server.app import SlowVerifyResourcesServer


class ReplayVerifyResourcesServer(SlowVerifyResourcesServer):
    checkpoint_verify = "replay"


if __name__ == "__main__":
    ReplayVerifyResourcesServer.run_webserver()
