# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rewrite an OCI bundle config.json in place: /proc and /sys become recursive binds of this namespace's /proc and /sys.
A fresh proc or sysfs mount is refused in a nested user namespace while the box's /proc and /sys carry masked paths,
a bind of them is allowed. Called by runc-wrap before every runc call that has a bundle."""

import json
import os
import sys


# The box's lxcfs serves /sys/devices/system/cpu: cpuN dirs keep their real ids but "online" is renumbered 0..n-1,
# so hwloc (Seastar, Redpanda) finds no online CPU. Containers get the real list (written by inner.sh) over it.
# "possible" and "present" list the whole host (0-191), and glibc's configured CPU count comes from "possible": the
# Erlang VM made 192 schedulers + 192 dirty ones (RabbitMQ outgrew its 512Mi). They get the same list.
ONLINE = "/tmp/sre/cpu-online"
# Incident Arena runs its agent as this uid (our datagen tasks use another, unique one).
AGENT_UID = 10001

path = sys.argv[1]
with open(path) as f:
    spec = json.load(f)
for m in spec.get("mounts", []):
    if m["destination"] == "/proc" and m.get("type") == "proc":
        m.update(type="bind", source="/proc", options=["rbind", "nosuid", "noexec", "nodev"])
    elif m["destination"] == "/sys" and m.get("type") == "sysfs":
        m.update(type="bind", source="/sys", options=["rbind", "nosuid", "noexec", "nodev", "ro"])
for dest in ("/sys/devices/system/cpu/online", "/sys/devices/system/cpu/possible", "/sys/devices/system/cpu/present"):
    if os.path.exists(ONLINE) and all(m["destination"] != dest for m in spec.get("mounts", [])):
        spec["mounts"].append({"destination": dest, "type": "bind", "source": ONLINE, "options": ["bind", "ro"]})
# Pods share the box's /proc (a fresh procfs is refused under the box's masked /proc), so a process listing shows
# box pids. A container that joins its pod's shared pid namespace (shareProcessNamespace, like a task's agent pod
# whose freezer signals what it lists) runs in the box pid namespace, where the listed pids are its to signal.
namespaces = spec.get("linux", {}).get("namespaces", [])
pid = next((n for n in namespaces if n["type"] == "pid"), None)
if pid and pid.get("path"):
    namespaces.remove(pid)
# In that shared view one uid spans every pod. The agent's uid stays the agent's: any other container started as it
# moves to the next uid (gid unchanged), so a uid-wide freeze reaches only the agent pod. The files its image gave that
# uid move with it (e.g. Loki's /loki data dir): the native snapshotter gives each container a private rootfs copy.
elif pid and spec["process"]["user"]["uid"] == AGENT_UID:
    spec["process"]["user"]["uid"] = AGENT_UID + 1
    rootfs = os.path.join(os.path.dirname(path), spec["root"]["path"])
    for top, dirs, files in os.walk(rootfs):
        for p in [os.path.join(top, n) for n in dirs + files]:
            if os.lstat(p).st_uid == AGENT_UID:
                os.lchown(p, AGENT_UID + 1, -1)
with open(path, "w") as f:
    json.dump(spec, f)
