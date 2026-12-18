# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sourced by run.sh before `gym eval prepare`. Downloads the OSWorld VM disk once with Gym's own
# script (later runs only re-check its checksum) and points the agent at it.
# OSWORLD_VM_DIR: where to keep it (default: docker_vm_data in the Gym repo root).
OSWORLD_VM_DIR="${OSWORLD_VM_DIR:-$PWD/docker_vm_data}"
VM_DIR="$OSWORLD_VM_DIR" bash benchmarks/osworld/tools/prepare_osworld_vm.sh
export OSWORLD_VM_PATH="$OSWORLD_VM_DIR/Ubuntu.qcow2"
# Absolute paths for osworld.yaml: the agent server runs in its own directory.
export OSWORLD_TASKS="$PWD/$RECIPES/osworld_tasks.jsonl"
export OSWORLD_SETUP_CACHE="$PWD/benchmarks/osworld/.cache/setup"
