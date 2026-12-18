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

# The episode sandbox for BIRD-Interact Lite and Full: PostgreSQL with every database of the release restored at build
# time, plus the Python that grading.py needs. Each episode starts its own sandbox from this image, so it gets its own
# copy of the databases without restoring them.
#
# The base is BIRD-Interact's official image, which holds the dumps and the scripts that restore them. On its own it
# restores them whenever a container first starts. Here they are restored once, into a data directory outside the
# base image's declared volume, so they stay in this image's layers.
#
#   Lite: docker build --platform linux/amd64 --tag benchmarks/bird_interact:lite benchmarks/bird_interact
#   Full: docker build --platform linux/amd64 --tag benchmarks/bird_interact:full \
#           --build-arg BIRD_INTERACT_IMAGE=docker.io/shawnxxh/bird-interact-postgresql-full@sha256:de4b88f6f3211238318a3dc265914f4e38122ec67ece642bbf3df0c3b781040c \
#           benchmarks/bird_interact
#
# Base images are digest-pinned: BIRD-Interact publishes only :latest.
ARG BIRD_INTERACT_IMAGE=docker.io/shawnxxh/bird-interact-postgresql@sha256:1ae45d7aa5d64dd8eb82e4058f56b4b9625d5035b9b9dc0d2afa0295d9d3053c
FROM ${BIRD_INTERACT_IMAGE}

# libpq reads PGHOST and PGUSER, so grading.py connects over the local socket as the release's superuser, root, to
# set up the task and copy its database. It runs the agent's SQL and grading as BIRD_INTERACT_AGENT_ROLE, a role that
# is not a superuser and owns each <db>_template's objects (agent_role.sql), so agent SQL cannot read the server's files
# or logs, run programs or change its settings. The superuser keeps owning the databases themselves and grants the role
# CREATE and TEMPORARY on them, so agent SQL cannot change a database's comment or settings, which its copies share.
ENV PGDATA=/var/lib/postgresql/bird_interact \
    PGHOST=/var/run/postgresql \
    PGUSER=root \
    BIRD_INTERACT_AGENT_ROLE=bird_agent

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-psycopg2 \
    && rm -rf /var/lib/apt/lists/*

# Restore the release's <db>_template databases with its own scripts, on a server that listens on the socket only.
# The scripts connect to the database named after their user, root, which the base image's entrypoint would create.
# They print failed imports and go on, so the build fails when they print an error or a dump folder did not become a
# database.
COPY --chmod=644 agent_role.sql /tmp/agent_role.sql
RUN set -eu; \
    install -d -o postgres -g postgres -m 0700 "$PGDATA"; \
    gosu postgres initdb --username=root --auth=trust --encoding=UTF8; \
    gosu postgres pg_ctl start --wait --log=/tmp/restore.log --options="-c listen_addresses="; \
    gosu postgres createdb root; \
    for script in /docker-entrypoint-initdb.d/*.sh; do \
        gosu postgres bash "$script" > /tmp/restore-output.log 2>&1 || { cat /tmp/restore-output.log; exit 1; }; \
        if grep -qE "^Error" /tmp/restore-output.log; then cat /tmp/restore-output.log; exit 1; fi; \
    done; \
    gosu postgres psql --dbname=postgres --quiet \
        --command="CREATE ROLE bird_agent LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE"; \
    for database in $(gosu postgres psql --dbname=postgres --tuples-only --no-align \
        --command="SELECT datname FROM pg_database WHERE datname LIKE '%\_template' AND datname <> 'sql_test_template'"); do \
        gosu postgres psql --dbname="$database" --quiet --set=ON_ERROR_STOP=1 --file=/tmp/agent_role.sql; \
        gosu postgres psql --dbname=postgres --quiet \
            --command="GRANT CREATE, TEMPORARY ON DATABASE \"$database\" TO bird_agent"; \
    done; \
    restored="$(gosu postgres psql --dbname=postgres --tuples-only --no-align \
        --command="SELECT count(*) FROM pg_database WHERE datname LIKE '%\_template' AND datname <> 'sql_test_template'")"; \
    gosu postgres pg_ctl stop --wait --mode=fast; \
    dumps="$(find /docker-entrypoint-initdb.d/postgre_table_dumps -mindepth 1 -maxdepth 1 -type d -name '*_template' | wc -l)"; \
    echo "Restored ${restored} of ${dumps} databases"; \
    test "${restored}" -eq "${dumps}"
