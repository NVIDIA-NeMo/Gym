// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Keep Gym's model, sampling and tool configuration. Only the model API route changes.
export async function BenchCADMeter() {
  return {
    async config(config) {
      config.provider.nemo_gym.options.baseURL = "http://meter:8080/openai/v1"
    },
  }
}
