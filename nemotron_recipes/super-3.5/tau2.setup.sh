# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sourced by run.sh before `gym eval prepare`. Pins the tau2-bench tasks and the data the agent
# reads to the published run's commits; Gym otherwise follows branches of the repo.
export NEMO_GYM_TAU2_BENCH_DATA_REF=7245a8f6f12a6046e3443b120428dcb695fe1f6e
export NEMO_GYM_TAU2_BENCH_REF=346f74d9752f80af8ca3e083467bafcee961bd74

# Tau2 and Tau3 share the agent's data folder, and Gym reuses it if present: clear it so this
# run fetches its own pinned data (Gym re-creates it on start).
rm -rf responses_api_agents/tau2/tau2_data
