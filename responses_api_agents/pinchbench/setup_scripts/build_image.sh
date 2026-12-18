#!/bin/bash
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
# Build the per-task PinchBench container image (Node 22 + openclaw@2026.6.5 + brave plugin).
#   Docker (default):   bash build_image.sh
#   Apptainer/Slurm:    bash build_image.sh --apptainer   (also builds pinchbench.sif)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # responses_api_agents/pinchbench
TAG="${PINCHBENCH_IMAGE:-pinchbench-openclaw:latest}"

# The Dockerfile clones the PinchBench skill (pinned tag) + applies nvidia-pinchbench.patch,
# and COPYs run_task.sh + the patch from this dir, so the build context is the agent dir.
docker build -f "$HERE/Dockerfile.benchmark" -t "$TAG" "$HERE"
echo "built docker image: $TAG"

if [ "${1:-}" = "--apptainer" ]; then
  SIF="${PINCHBENCH_SIF:-$HERE/pinchbench.sif}"
  apptainer build "$SIF" "docker-daemon://$TAG"
  echo "built $SIF — set container_runtime=apptainer and sif_path=$SIF in configs/pinchbench.yaml"
fi
