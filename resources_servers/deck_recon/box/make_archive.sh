#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Deck render archive (config deck_archive) for a plain sandbox image such as python:3.12-slim. Run it as root inside a
# container of that exact image with an output directory mounted at /out. It downloads every .deb that LibreOffice
# Impress, poppler and the fonts need on top of that base, plus the python-pptx wheels. The server unpacks it under
# /opt in both boxes, installs the wheels (pip install --no-index) in the box that runs the script and the .debs
# (dpkg -i) in the box that converts the deck.
set -euo pipefail
apt-get update -qq
apt-get install -y -qq --no-install-recommends --download-only libreoffice-impress libreoffice-core poppler-utils \
  fonts-dejavu fonts-liberation fonts-crosextra-carlito fonts-crosextra-caladea fonts-noto-core >/dev/null
mkdir -p /out/deckbox/debs /out/deckbox/wheels
cp /var/cache/apt/archives/*.deb /out/deckbox/debs/
pip download -q -d /out/deckbox/wheels python-pptx==1.0.2 pillow==11.3.0 numpy==2.3.4
ls /out/deckbox/debs | wc -l; du -sh /out/deckbox/debs /out/deckbox/wheels
tar -C /out -czf /out/deck-box-archive.tar.gz deckbox && sha256sum /out/deck-box-archive.tar.gz
