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

# Runtime for bird_sql's sandboxed SQL execution, in every dialect: Python, a JDK and pyspark for Spark, a
# PostgreSQL server, a MySQL server, and the databases as SQLite files, Parquet tables and loaded PostgreSQL and
# MySQL data directories.
# The runner next to this file and the server's eval_utils.py are uploaded with every verification, not built in
# (see ../sandbox_execution.py), so the reward logic is never frozen into an image.
#
# Nothing here comes from this folder alone. ../build_sandbox_image.py assembles the build context: this file, a
# `databases` folder laid out as <db_id>/<db_id>.sqlite (BIRD dev or train, or any folder of databases),
# `requirements.txt` pinned to the server's uv.lock, and `build/` with the server's own loaders. It then builds and
# pushes. One ordinary build context, so the legacy docker builder works as well as BuildKit:
#
#   python -m resources_servers.bird_sql.build_sandbox_image --split dev --image <registry>/bird-sql-verifier:<tag>
#
# Every sandbox starts from this image, so each verification finds the databases on its disk, downloads and
# converts nothing, and gets its own copy: a query that writes to one cannot affect another verification.
#
# Versions follow the host path. The interpreter is uv's managed CPython, the same build the server venv uses, so
# both run the same bundled SQLite library; pyspark, sqlglot and psycopg are the server's locked versions; and
# PostgreSQL is the official 16 image that benchmarks/birdbench/README.md starts for the host path.
#
# With --gold-queries, the gold queries' results are stored in the image too, so a verification runs only the
# model's query (see ../gold_results.py).
#
# A dataset written per dialect (postgres_gold / mysql_gold) brings its own dumps instead (--postgres-dumps-dir,
# --mysql-dumps-dir): they are loaded here into the PostgreSQL and MySQL servers, and nothing is converted from
# SQLite. MySQL is Oracle's 8.4 LTS server from its own apt repository; Debian ships MariaDB, which is another
# dialect.
#
# Base images are digest-pinned, as in code_gen/sandbox.
FROM postgres:16-bookworm@sha256:cd0e9518bda5f2ea667ff84d22795d089720c883f288e215d97ce57437e8ef37

# Spark's JVM. The headless JRE is enough: pyspark ships Spark's own jars.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# MySQL 8.4 LTS: the server and client binaries only (no service, no initialized data directory). mysql.asc is
# Oracle's repository signing key (https://repo.mysql.com/RPM-GPG-KEY-mysql-2025), kept next to this file so the
# build does not trust whatever key a download returns.
COPY mysql.asc /usr/share/keyrings/mysql.asc
RUN echo "deb [signed-by=/usr/share/keyrings/mysql.asc] http://repo.mysql.com/apt/debian bookworm mysql-8.4-lts" \
        > /etc/apt/sources.list.d/mysql.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        mysql-community-server-core mysql-community-client-core \
    && rm -rf /var/lib/apt/lists/* \
    && (id mysql >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin mysql)

COPY --from=ghcr.io/astral-sh/uv:0.12.7@sha256:95f2aa1fe59274951cfe9b0cbc7972e879ff1004bc8945d130a32eb0dbd85945 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH=/opt/venv/bin:$PATH

COPY requirements.txt /opt/bird_sql_build/requirements.txt
RUN uv venv --python 3.13.14 /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-cache -r /opt/bird_sql_build/requirements.txt

COPY databases/ /data/bird_sql/databases/

# The Spark and PostgreSQL copies, written once here by the server's own loaders. The data directory is outside
# the base image's declared volume (/var/lib/postgresql/data), so it stays in this image's layers. Each copy is
# its own layer: registries cap a layer's size, and a large set of databases would not fit both in one.
# LOAD_COPIES=0 skips them for an image that only serves SQLite.
ARG LOAD_COPIES=1
COPY build/ /opt/bird_sql_build/
RUN if [ "$LOAD_COPIES" = "1" ]; then \
        PYTHONPATH=/opt/bird_sql_build python /opt/bird_sql_build/load_database_copies.py \
            spark /data/bird_sql/databases /data/bird_sql/spark_warehouse; \
    fi
RUN if [ "$LOAD_COPIES" = "1" ]; then \
        PYTHONPATH=/opt/bird_sql_build python /opt/bird_sql_build/load_database_copies.py \
            postgres /data/bird_sql/databases /data/bird_sql/pgdata; \
    fi

# A dataset's own dumps, when the build was given any (the folders are empty otherwise). They are removed
# afterwards, as the gold queries are below.
COPY dumps/ /opt/bird_sql_build/dumps/
RUN cd /opt/bird_sql_build \
    && PYTHONPATH=/opt/bird_sql_build python load_database_dumps.py postgres dumps/postgres /data/bird_sql/pgdata \
    && rm -rf dumps/postgres
RUN cd /opt/bird_sql_build \
    && PYTHONPATH=/opt/bird_sql_build python load_database_dumps.py mysql dumps/mysql /data/bird_sql/mysql \
    && rm -rf dumps/mysql

# The gold queries' results, when the build was given gold queries (the file is empty otherwise). The queries are
# removed afterwards: model-written Spark SQL can read files, and must not find the gold queries in the sandbox.
ARG GOLD_TIMEOUT_S=600
COPY gold_queries.jsonl /opt/bird_sql_build/gold_queries.jsonl
RUN PYTHONPATH=/opt/bird_sql_build python /opt/bird_sql_build/precompute_gold_results.py \
        /data/bird_sql/databases /opt/bird_sql_build/gold_queries.jsonl /data/bird_sql/gold_results "$GOLD_TIMEOUT_S" \
    && rm /opt/bird_sql_build/gold_queries.jsonl

# The base image's entrypoint would initialize and run a server as the container's main process. A sandbox runs
# the provider's own keepalive command; the runner starts the server when a PostgreSQL verification needs it.
ENTRYPOINT []
CMD ["sleep", "infinity"]
