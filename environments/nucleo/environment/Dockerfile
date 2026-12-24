# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The agent's sandbox for the Nucleo benchmark: Nucleo, its three conda environments, the released weights and the
# staged inputs of the 32 public targets, on an NVIDIA GPU of compute capability below 10 (A100, H100, H200, L4).
#
# Everything comes from pinned public sources at build time: the Nucleo repository at one commit, the weights and the
# evaluation inputs from Hugging Face, each checked against the release's own SHA256SUMS. The one file taken from the
# build context is strip_eval_templates.py, this benchmark's own script (see below). Build it on Linux
# x86-64 (about 30 GB, a few hours): `gym dataset validate environments/nucleo ...` builds and pushes it to
# `$NEMO_GYM_BUILD_REPOSITORY`; see README.md.
#
# The agent must work blind, so the checkout loses what carries a reference structure before anything else is
# installed, in the same layer that fetches it (a later `rm` would leave it in the image): benchmark/data, evals,
# casp17, the benchmark's results and effort study, the tutorial ground truths, and .git (a shallow clone still holds
# every blob, so `git checkout` would restore them). The evaluation inputs are downloaded, staged to
# /opt/nucleo_inputs and deleted in one step, keeping only the chemical component dictionary supplement they bring.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

# The Nucleo commit (v1.0.4) that the staged inputs, the references and the task table are pinned to. Keep it equal to
# PINNED_COMMIT in benchmarks/nucleo_prepare/prepare_tasks.py and to the one in tests/Dockerfile.
ARG NUCLEO_COMMIT=c48a9cb3f3f8977841b53160efa7352deb462c3e
ARG MINIFORGE_VERSION=24.11.3-0

LABEL org.opencontainers.image.title="nucleo-agentic-folding" \
      org.opencontainers.image.source="https://github.com/RNA-Structure-AI-HHMI/nucleo" \
      org.opencontainers.image.revision="${NUCLEO_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# A compiler and ninja for the fused layer-norm kernel's fallback build; the rest is what a coding agent reaches for.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential bzip2 ca-certificates curl git jq less ninja-build procps unzip wget \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh \
    && /opt/conda/bin/mamba clean -afy

# The checkout, pruned of everything that carries a reference structure. The commit is recorded in a file because
# .git is gone.
RUN git init -q /opt/nucleo \
    && cd /opt/nucleo \
    && git remote add origin https://github.com/RNA-Structure-AI-HHMI/nucleo.git \
    && git fetch -q --depth 1 origin "${NUCLEO_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${NUCLEO_COMMIT}" \
    && rm -rf benchmark/data evals casp17 agentic/benchmark/results agentic/benchmark/effort_study \
        tutorial/examples/*/groundtruth.cif .git \
    && echo "${NUCLEO_COMMIT}" > NUCLEO_COMMIT

WORKDIR /opt/nucleo

# nucleo: prediction, relaxation, USalign, MMseqs2 and the selection scripts. nucleo_ost: OpenStructure for the
# stereochecked lDDT. nucleo_openmm: the holo relaxation. (nucleo_bw, for Blackwell GPUs, is not installed.)
RUN /opt/conda/bin/mamba env create -y -f environment.yml && /opt/conda/bin/mamba clean -afy
RUN /opt/conda/bin/mamba env create -y -f benchmark/env/nucleo_ost.yml && /opt/conda/bin/mamba clean -afy
RUN /opt/conda/bin/mamba env create -y -f scripts/relax_qc/nucleo_openmm.yml && /opt/conda/bin/mamba clean -afy
RUN /opt/conda/envs/nucleo/bin/pip install --no-cache-dir --no-deps -e .

# The weights, the chemical component dictionary and the prebuilt layer-norm kernel, checked against
# release_data/checkpoints/SHA256SUMS (about 13 GB).
RUN bash scripts/fetch_weights.sh && rm -rf release_data/checkpoints/.download

ENV NUCLEO_ROOT_DIR=/opt/nucleo \
    NUCLEO_DATA_ROOT=/opt/nucleo_data \
    NUCLEO_PREDICT_ROOT=/workspace/predict \
    NUCLEO_AGENTIC_INPUTS=/opt/nucleo_inputs \
    NUCLEO_INFER_ENV=nucleo \
    NUCLEO_OPENMM_ENV=nucleo_openmm \
    NUCLEO_OST_ENV=nucleo_ost \
    NUCLEO_OST=/opt/conda/envs/nucleo_ost/bin/ost \
    NUCLEO_USALIGN=/opt/conda/envs/nucleo/bin/USalign \
    NUCLEO_KERNEL_CACHE=/var/cache/nucleo/kernels \
    CONDA_PREFIX=/opt/conda/envs/nucleo \
    PATH=/opt/conda/envs/nucleo/bin:/opt/conda/bin:${PATH}

# The evaluation inputs of the 32 public targets, staged in the layout the benchmark's agents read, then deleted except
# the chemical component dictionary supplement (the ligands of 9M6D and the custom ligand za1 need it). stage_public.py
# exits non-zero unless every staged target is byte for byte what the paper's cells ran on.
RUN bash scripts/fetch_eval_data.sh --dest "${NUCLEO_DATA_ROOT}" \
    && python agentic/benchmark/stage_public.py --data-root "${NUCLEO_DATA_ROOT}" --out "${NUCLEO_AGENTIC_INPUTS}" \
    && find "${NUCLEO_DATA_ROOT}" -mindepth 1 -maxdepth 1 ! -name ccd_cache -exec rm -rf {} + \
    && mkdir -p "${NUCLEO_KERNEL_CACHE}" /workspace/predict

# The staged inputs are the paper's, byte for byte, and one table holds structures of an answer: the MMseqs table of
# 9M6CMONO lists 18 entries released after its cutoff, two of them of 9M6D, another evaluation target. This image gives
# every target's folder to every agent, so the script blanks each template slot that names an evaluation target or was
# released after its target's cutoff, then reads its output again and fails the build if one is left. It runs after
# stage_public.py (which checks the inputs against the paper's), so those slots are the one way the staged inputs differ.
COPY strip_eval_templates.py /tmp/strip_eval_templates.py
RUN python /tmp/strip_eval_templates.py "${NUCLEO_AGENTIC_INPUTS}" \
    && rm /tmp/strip_eval_templates.py

# The file the workflow loads first (`set -a; . ./.env; set +a`): the same variables as the ENV above.
RUN printenv | grep -E '^NUCLEO_(ROOT_DIR|DATA_ROOT|PREDICT_ROOT|AGENTIC_INPUTS|INFER_ENV|OPENMM_ENV|OST_ENV|OST|USALIGN|KERNEL_CACHE)=' | sort > .env

WORKDIR /workspace
