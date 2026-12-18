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
# One log file for both stdout and stderr
#SBATCH --output=slurm-logs/%j-%x.log
### Give all resources to a single Ray task, ray can manage the resources internally
#SBATCH --ntasks-per-node=1

set -euo pipefail

# Input arguments and validation
CONTAINER=$CONTAINER
MOUNTS=$MOUNTS

# Get the Ray head node IP
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node_hostname=${nodes_array[0]}
head_node_ip=$(getent hosts "$head_node_hostname" | awk '{print $1}')
RAY_HEAD_NODE_IP=$head_node_ip:6379
echo "Ray head node IP address: $RAY_HEAD_NODE_IP"

# Start Ray cluster using symmetric_run.py on all nodes.
# Symmetric run will automatically start Ray on all nodes and run the script ONLY the head node.
# The '--' separator is used to separate Ray arguments and the entrypoint command.
# The --min-nodes argument ensures all nodes join before running the script.

if (( $# == 0 )); then
    # If there are no arguments provided, then we just block forever so the Ray cluster stays up.
    command=(sleep infinity)
    mkdir -p slurm-attach

    # Adapted from https://github.com/NVIDIA-NeMo/RL/blob/d5824c0644e5afde3ffdc9372be06c4a017f0a3d/ray.sub#L1060
    cat <<EOF > slurm-attach/$SLURM_JOB_ID.sh
srun -A $SLURM_JOB_ACCOUNT \
    -p $SLURM_JOB_PARTITION \
    --container-name=container-on-node \
    --no-container-mount-home \
    --container-workdir=$SLURM_SUBMIT_DIR \
    --overlap \
    --nodes=1 \
    --ntasks=1 \
    -w "$head_node_hostname" \
    --jobid $SLURM_JOB_ID \
    --pty bash
EOF
    echo "No arguments were provided to this script. Run 'bash slurm-attach/$SLURM_JOB_ID.sh' to enter interactive shell."
else
    command=("$@")
fi

# All nodes (including head and workers) will execute this block.
# The command after '--' will only run on the head node
# We set the container here on the srun because container support is not universal across sbatch.
# We name all instances of this container on our nodes as `container-on-node`, referenced in the interactive script above.
# We set --no-container-mount-home because our mounts are covered via --container-mounts instead.
# We assume ray is available with the right version inside the container.
srun --nodes=$SLURM_JOB_NUM_NODES --ntasks=$SLURM_JOB_NUM_NODES \
    --container-image=$CONTAINER \
    --container-name=container-on-node \
    --container-mounts=$MOUNTS \
    --container-workdir=$SLURM_SUBMIT_DIR \
    --no-container-mount-home \
    bash -lc '
        echo "Running from $SLURM_SUBMIT_DIR on $(hostname)"
        cd $SLURM_SUBMIT_DIR

        ray symmetric-run \
        --address "'"$RAY_HEAD_NODE_IP"'" \
        --min-nodes "'"$SLURM_JOB_NUM_NODES"'" \
        --num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} \
        --num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE} \
        -- "$@"
    ' bash "${command[@]}"

# TODO @bxyu-nvidia: Currently with ray symmetric-run, there are some unwanted/dirty prints at the end of the job. The job itself can succeed.
