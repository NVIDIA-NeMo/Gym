#!/bin/sh
# NVIDIA first-party qualification extension; first committed with this Gym integration.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Enroot's single mapped uid cannot satisfy kernel SO_PEERCRED for the image's
# postgres account. Adapt only that role's private Unix socket rule; leave all
# TCP/password and other-role rules unchanged. No task data is modified.
set -eu
changed=0
for conf in /etc/postgresql/*/*/pg_hba.conf; do
  [ -f "$conf" ] || continue
  if grep -Eq '^[[:space:]]*local[[:space:]]+all[[:space:]]+postgres[[:space:]]+peer([[:space:]]|$)' "$conf"; then
    sed -i -E 's/^([[:space:]]*local[[:space:]]+all[[:space:]]+postgres[[:space:]]+)peer([[:space:]]|$)/\1trust\2/' "$conf"
    cluster_dir=${conf%/pg_hba.conf}
    cluster=${cluster_dir##*/}
    version_dir=${cluster_dir%/*}
    version=${version_dir##*/}
    if [ -s "/var/run/postgresql/$version-$cluster.pid" ]; then
      pid=$(head -n 1 "/var/run/postgresql/$version-$cluster.pid")
      case "$pid" in ''|*[!0-9]*) exit 1;; esac
      [ "$(cat "/proc/$pid/comm")" = postgres ]
      kill -HUP "$pid"
      changed=1
    fi
  fi
done
# An idempotent second run may have no changes, but must prove a valid read.
su - postgres -c 'psql -X -d openproject -t -A -c "SELECT 1"' | grep -qx 1
