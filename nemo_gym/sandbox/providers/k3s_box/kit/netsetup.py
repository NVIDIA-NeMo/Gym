# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inner network namespace: lo up, dummy0 10.99.0.2/24 as the k3s node interface, default route on it (no egress)."""

import sys


sys.path.insert(0, sys.argv[1])
from pyroute2 import IPRoute  # noqa: E402


ip = IPRoute()
ip.link("set", index=ip.link_lookup(ifname="lo")[0], state="up")
ip.link("add", ifname="dummy0", kind="dummy")
i = ip.link_lookup(ifname="dummy0")[0]
ip.addr("add", index=i, address="10.99.0.2", prefixlen=24)
ip.link("set", index=i, state="up")
ip.route("add", dst="0.0.0.0/0", oif=i)
print("NET_OK")
