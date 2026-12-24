# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The verifier's sandbox for the Nucleo benchmark: Nucleo's scorer (`benchmark/scoring`), the 32 reference structures
# that ship with it, and the two binaries it insists on (USalign 20241108 and OpenStructure 2.11.1). CPU only, a few GB,
# and a different sandbox from the agent's: the references never exist where the agent works.
#
# Everything comes from pinned public sources at build time, apart from the two scripts of this folder, which are the
# last layer: Harbor builds a separate verifier's image from tests/ and uploads no tests/ into it, so /tests/test.sh must
# be in the image (Gym then skips its own upload), and a script edit rebuilds that layer alone. The scorer's Python
# dependencies are not re-pinned here: they are read from the pinned commit's own environment.yml, so the scorer runs
# on the versions its authors validated it with. Build it on Linux x86-64 (`gym dataset validate environments/nucleo
# ...` builds and pushes it to `$NEMO_GYM_BUILD_REPOSITORY`); see README.md.
FROM ubuntu:22.04

# The Nucleo commit (v1.0.4) that the references and the task table are pinned to. Keep it equal to PINNED_COMMIT in
# benchmarks/nucleo_prepare/prepare_tasks.py and to the one in environment/Dockerfile.
ARG NUCLEO_COMMIT=c48a9cb3f3f8977841b53160efa7352deb462c3e
ARG MINIFORGE_VERSION=24.11.3-0

LABEL org.opencontainers.image.title="nucleo-agentic-folding-verifier" \
      org.opencontainers.image.source="https://github.com/RNA-Structure-AI-HHMI/nucleo" \
      org.opencontainers.image.revision="${NUCLEO_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# bash, timeout, tar, gzip and find (what Gym needs of a verifier image) are in the base image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends bzip2 ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh \
    && /opt/conda/bin/mamba clean -afy

# The checkout, cut down to benchmark/ (the scorer, the OpenStructure environment file and the references). Before
# the rest goes, the scorer's pins are read from environment.yml: python and usalign for conda, numpy, scipy, biopython
# and gemmi for pip. (The bioconda package usalign=20241201 installs a binary that reports 20241108, which is what the
# scorer asserts; environment.yml explains.) Each count is checked, so a pin that moves out of that file fails the
# build instead of being dropped.
RUN git init -q /opt/nucleo \
    && cd /opt/nucleo \
    && git remote add origin https://github.com/RNA-Structure-AI-HHMI/nucleo.git \
    && git fetch -q --depth 1 origin "${NUCLEO_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${NUCLEO_COMMIT}" \
    && grep -E '^[[:space:]]+- (python|usalign)=[0-9.]+$' environment.yml | sed -E 's/^[[:space:]]+- //' > /opt/score-conda-specs.txt \
    && test "$(wc -l < /opt/score-conda-specs.txt)" = 2 \
    && grep -E '^[[:space:]]+- (numpy|scipy|biopython|gemmi)==[0-9.]+$' environment.yml | sed -E 's/^[[:space:]]+- //' > /opt/score-requirements.txt \
    && test "$(wc -l < /opt/score-requirements.txt)" = 4 \
    && find . -mindepth 1 -maxdepth 1 ! -name benchmark -exec rm -rf {} + \
    && echo "${NUCLEO_COMMIT}" > NUCLEO_COMMIT

WORKDIR /opt/nucleo

# nucleo_score: Python and USalign at the versions of Nucleo's own environment, with the scorer's four packages.
# nucleo_ost: OpenStructure, from the environment file next to the scorer.
RUN /opt/conda/bin/mamba create -y -n nucleo_score -c conda-forge -c bioconda pip $(cat /opt/score-conda-specs.txt) \
    && /opt/conda/envs/nucleo_score/bin/pip install --no-cache-dir -r /opt/score-requirements.txt \
    && /opt/conda/bin/mamba clean -afy
RUN /opt/conda/bin/mamba env create -y -f benchmark/env/nucleo_ost.yml && /opt/conda/bin/mamba clean -afy

ENV NUCLEO_ROOT_DIR=/opt/nucleo \
    NUCLEO_OST=/opt/conda/envs/nucleo_ost/bin/ost \
    NUCLEO_USALIGN=/opt/conda/envs/nucleo_score/bin/USalign \
    PATH=/opt/conda/envs/nucleo_score/bin:${PATH}

# The scorer refuses any other USalign or OpenStructure, so a wrong pair stops the build here, not a rollout.
RUN cd benchmark && python -c "from scoring import tools; print(tools.assert_environment())"

# The verifier itself, last: the layers above are the expensive ones.
COPY . /tests/
RUN chmod +x /tests/test.sh

WORKDIR /workspace
