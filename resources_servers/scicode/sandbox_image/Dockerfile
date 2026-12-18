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
# Preserve the 2024/2025 grading environments used by EFB, without reinstalling packages.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY test_data_cleaned.h5 /data/test_data_cleaned.h5
RUN echo '2b41a7df40ddc23ce651ec05b8ecb6f8  /data/test_data_cleaned.h5' | md5sum --check
