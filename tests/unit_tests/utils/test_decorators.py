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

from nemo_gym.utils.decorators import experimental


def test_experimental_warns_on_every_call_by_default(capsys):
    @experimental
    def answer():
        return 42

    assert answer() == 42
    assert answer() == 42

    assert capsys.readouterr().err.count("Warning:") == 2


def test_experimental_once_warns_the_first_time_in_a_process_and_runs_the_function_each_time(capsys):
    @experimental(once=True)
    def answer():
        return 42

    assert answer() == 42
    assert answer() == 42

    err = capsys.readouterr().err
    assert err.count("Warning:") == 1
    assert "answer" in err
