# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Grading image for the pareval resources server. The runner next to this file is uploaded with every
# verification (see ../app.py). The image holds what it builds and runs submissions with:
#   - ParEval's C++ drivers (drivers/cpp) and LICENSE (MIT, University of Maryland) in /opt/pareval, from
#     https://github.com/parallelcodefoundry/ParEval at the revision benchmarks/pareval/prepare.py takes its
#     prompts from. They are fetched while the image builds and are not part of this repository.
#   - Kokkos 4.7.01 (Apache-2.0 WITH LLVM-exception) with its OpenMP and Serial backends in /opt/kokkos/openmp.
#     ParEval's README builds the Threads backend from its tpl/kokkos submodule instead.
#   - g++ and OpenMPI (mpicxx, mpirun) from Ubuntu 24.04, and python3 for the runner.
# Grading needs no network. The base image is digest-pinned, as in competitive_coding_challenges/sandbox.
FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b

ARG PAREVAL_REVISION=9e2a9afafa2c9686fdd3310defde0f9a8c3731c1
# Tag 4.7.01.
ARG KOKKOS_REVISION=b601b82d0f4b4491aeafb7b19cde557e92aa761d

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates cmake g++ git libopenmpi-dev make openmpi-bin python3 \
    && rm -rf /var/lib/apt/lists/*

RUN git init -q /tmp/pareval \
    && git -C /tmp/pareval fetch -q --depth 1 https://github.com/parallelcodefoundry/ParEval "${PAREVAL_REVISION}" \
    && git -C /tmp/pareval checkout -q FETCH_HEAD \
    && mkdir -p /opt/pareval/drivers \
    && cp -r /tmp/pareval/drivers/cpp /opt/pareval/drivers/cpp \
    && cp /tmp/pareval/LICENSE /opt/pareval/LICENSE \
    && rm -rf /tmp/pareval

RUN git init -q /tmp/kokkos \
    && git -C /tmp/kokkos fetch -q --depth 1 https://github.com/kokkos/kokkos "${KOKKOS_REVISION}" \
    && git -C /tmp/kokkos checkout -q FETCH_HEAD \
    && cmake -S /tmp/kokkos -B /tmp/kokkos-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
        -DCMAKE_CXX_STANDARD=20 -DKokkos_ENABLE_OPENMP=ON -DKokkos_ENABLE_SERIAL=ON \
        -DCMAKE_INSTALL_PREFIX=/opt/kokkos/openmp -DCMAKE_INSTALL_LIBDIR=lib \
    && cmake --build /tmp/kokkos-build -j"$(nproc)" \
    && cmake --install /tmp/kokkos-build \
    && rm -rf /tmp/kokkos /tmp/kokkos-build

# Ranks of one sandbox share memory by copy: a container may not allow the cross-process reads (CMA) OpenMPI
# otherwise uses.
ENV OMPI_MCA_btl_vader_single_copy_mechanism=none
