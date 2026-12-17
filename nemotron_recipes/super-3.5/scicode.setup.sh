# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sourced by run.sh before `gym eval prepare`. SciCode's test_data.h5 must be readable by the
# user running the recipe; otherwise every test case fails and the run scores 0 with no error.
TEST_DATA="${TEST_DATA:?export TEST_DATA (path to SciCode test_data.h5)}"
[ -r "$TEST_DATA" ] || { echo "test_data.h5 not readable at $TEST_DATA" >&2; exit 1; }
export TEST_DATA="$(cd "$(dirname "$TEST_DATA")" && pwd)/$(basename "$TEST_DATA")"
