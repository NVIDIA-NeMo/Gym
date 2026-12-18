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

"""Standalone loopback TCP relay executed inside a sandbox."""

import asyncio
import errno
import socket
import sys
from pathlib import Path


async def main():
    target, ready_file, *ports = sys.argv[1:]

    async def relay(reader, writer):
        upstream = None
        try:
            remote_reader, upstream = await asyncio.open_connection(target, writer.get_extra_info("sockname")[1])

            async def copy(source, destination):
                while data := await source.read(65536):
                    destination.write(data)
                    await destination.drain()
                if destination.can_write_eof():
                    destination.write_eof()

            await asyncio.gather(copy(reader, upstream), copy(remote_reader, writer))
        except (OSError, ConnectionError):
            pass
        finally:
            writer.close()
            if upstream is not None:
                upstream.close()

    servers = []
    try:
        for port in ports:
            servers.append(await asyncio.start_server(relay, "127.0.0.1", int(port)))
            try:
                servers.append(await asyncio.start_server(relay, "::1", int(port), family=socket.AF_INET6))
            except OSError as error:
                if error.errno not in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL):
                    raise
        Path(ready_file).write_text("ready\n")
        await asyncio.Event().wait()
    finally:
        for server in servers:
            server.close()
        await asyncio.gather(*(server.wait_closed() for server in servers))


if __name__ == "__main__":
    asyncio.run(main())
