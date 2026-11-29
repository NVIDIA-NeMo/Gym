# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The MolDraft agent and grading sandbox image (x86_64). Build it yourself and run it with no network.
# Agent side: the tool versions MolDraft's session records show (Python 3.12, RDKit 2026.03.1, xTB 6.7.1,
# Open Babel 3.2.1) plus matplotlib and ASE for view_molecule. Grading side: MAPPA at the commit the released
# verifier pins. Licences of what it installs: RDKit BSD-3-Clause, xTB LGPL-3.0, Open Babel GPL-2.0, MAPPA MIT.
FROM condaforge/miniforge3:26.9.4-2
USER root
RUN mamba create -y -p /opt/md -c conda-forge python=3.12 rdkit=2026.03.1 xtb=6.7.1 openbabel=3.2.1 \
      numpy scipy pillow ase matplotlib networkx sympy git cxx-compiler make pybind11 setuptools wheel \
 && mamba clean -afy
# mamba run activates the environment, so its compilers build MAPPA's C++ extension.
RUN mamba run -p /opt/md pip install --no-cache-dir \
      "mappa[postprocessing] @ git+https://github.com/yunhzou/MAPPA-AAM.git@2f9762e1e09801e619cfd537abf3798ae8b0f3de" \
 && rm -rf /root/.cache
ENV PATH=/opt/md/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /workspace
