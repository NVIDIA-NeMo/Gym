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
set -e
set -x

setup_dir=$SETUP_DIR
rebench_dir=$REBENCH_DIR

cd $setup_dir

# Clone SWE-rebench-V2 (contains log parsers needed for evaluation)
if [ ! -d "$rebench_dir/.git" ]; then
    echo "Cloning SWE-rebench-V2..."
    rm -rf "$rebench_dir"
    git clone https://github.com/SWE-rebench/SWE-rebench-V2.git "$rebench_dir"
else
    echo "SWE-rebench-V2 already cloned at $rebench_dir"
fi

cd "$rebench_dir"
echo "SWE-rebench-V2 setup complete!"
