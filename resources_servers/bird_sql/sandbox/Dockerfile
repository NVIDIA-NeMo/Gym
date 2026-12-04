# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Runtime for bird_sql's sandboxed SQL execution (SQLite). The runner next to this file and eval_utils.py are
# uploaded with every verification, not built in (see ../sandbox_execution.py), so the image holds only Python and
# the databases.
#
# The interpreter is uv's managed CPython, the same build the server venv uses, so both paths run the same bundled
# SQLite library: another SQLite version can plan, round or reject a query differently.
#
# The databases come from a second build context named `databases`, laid out as <db_id>/<db_id>.sqlite, so nothing
# from a dataset has to sit in this repo. ../build_sandbox_image.py stages that context (BIRD dev or train, or any
# folder of databases), builds and pushes:
#
#   python -m resources_servers.bird_sql.build_sandbox_image --split dev --image <registry>/bird-sql-verifier:<tag>
#
# Every sandbox starts from this image, so each verification finds the databases on its disk, downloads nothing,
# and gets its own copy: a query that writes to one cannot affect another verification.
#
# TODO: the other dialects. Spark needs a JDK, pyspark and the Parquet copy of the databases; PostgreSQL needs a
# server and a loaded data directory. See ../build_sandbox_image.py.
#
# Base images are digest-pinned, as in code_gen/sandbox.
FROM debian:bookworm-slim@sha256:7c7b2c966bc9ee8cedfeef67e0e279108992c77681fa595db4a9d65c06ccc587

COPY --from=ghcr.io/astral-sh/uv:0.12.7@sha256:95f2aa1fe59274951cfe9b0cbc7972e879ff1004bc8945d130a32eb0dbd85945 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH=/opt/venv/bin:$PATH

RUN uv venv --python 3.13.14 /opt/venv

COPY --from=databases . /data/bird_sql/databases/
