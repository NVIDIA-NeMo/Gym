#!/usr/bin/env bash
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
set -euo pipefail
trap 'status=$?; echo "OpenClaw installer failed (exit $status) at line $LINENO: $BASH_COMMAND" >&2; exit "$status"' ERR

runtime=$1
openclaw_version=$2
node_version=24.22.3
if [ "$(uname -s)" != Linux ]; then
  echo 'OpenClaw sandbox execution requires a Linux sandbox.' >&2
  exit 1
fi
case "$(uname -m)" in
  x86_64) arch=x64 ;;
  aarch64) arch=arm64 ;;
  *) echo 'OpenClaw sandbox execution supports Linux x86_64/aarch64 only.' >&2; exit 1 ;;
esac
platform="linux-${arch}"
node_dist="https://nodejs.org/dist/v${node_version}"
if getconf GNU_LIBC_VERSION >/dev/null 2>&1; then
  :
elif [[ "$(ldd --version 2>&1 || true)" == *musl* ]]; then
  if [ "$arch" != x64 ]; then
    echo "OpenClaw sandbox execution's pinned Node ${node_version} musl build supports x86_64 only" >&2
    exit 1
  fi
  platform=linux-x64-musl
  node_dist="https://unofficial-builds.nodejs.org/download/release/v${node_version}"
else
  echo 'OpenClaw sandbox execution requires glibc or musl; could not identify the sandbox libc' >&2
  exit 1
fi

install_packages() {
  if [ "$(id -u)" -ne 0 ]; then
    echo "OpenClaw sandbox execution requires $*: preinstall these packages (automatic installation requires root)." >&2
    exit 1
  fi
  if command -v apk >/dev/null 2>&1; then
    apk add --no-cache "$@"
  elif command -v apt-get >/dev/null 2>&1; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
  else
    echo "OpenClaw sandbox execution requires $*: preinstall these packages (automatic installation requires apt-get or apk)." >&2
    exit 1
  fi
}

# One sandbox can receive overlapping session setup attempts. Keep the ready
# check and all cache writes under a version-scoped advisory lock.
if ! command -v flock >/dev/null 2>&1; then
  install_packages util-linux
fi
mkdir -p "$runtime"
exec 9>"$runtime/.install.lock"
flock -x 9
mkdir -p "$runtime/home" "$runtime/cache"
export HOME="$runtime/home"
export npm_config_cache="$runtime/cache/npm"
export XDG_CACHE_HOME="$runtime/cache"
verify_version() {
  "$runtime/node/bin/node" -e \
    'const p=require(process.argv[1]); if(p.version!==process.argv[2])throw Error("OpenClaw version mismatch")' \
    "$runtime/openclaw/node_modules/openclaw/package.json" "$openclaw_version"
}
# OpenClaw 2026.11.5 runs exec-tool commands through its compiled process helper (@openclaw/proc-safe), whose glibc
# build needs glibc 2.33 or newer. Releases without the helper pass. Exit 3 marks an image that cannot run the tool.
exec_helper_loads() {
  "$runtime/node/bin/node" -e \
    'const r=require("module").createRequire(process.argv[1]); let p; try { p=r.resolve("@openclaw/proc-safe/reaper") } catch { process.exit(0) } import(require("url").pathToFileURL(p).href).then((m)=>process.exit(m.isSupported()?0:4))' \
    "$runtime/openclaw/node_modules/openclaw/package.json"
}
verify_exec_helper() {
  if ! exec_helper_loads; then
    echo "OpenClaw ${openclaw_version} cannot run its exec tool in this image: its compiled process helper does not load (it needs glibc 2.33 or newer, or musl)." >&2
    exit 3
  fi
}
# Puts Debian 12's glibc beside the runtime and makes our Node binary alone use it, preserving task libraries: the
# commands the agent runs keep the image's own. Needs dpkg-deb to unpack it; an image without it is left as it is.
use_newer_glibc() {
  local package_arch libraries loader patchelf_arch package_sha256 patchelf_sha256
  case "$arch" in
    x64)
      package_arch=amd64 libraries=x86_64-linux-gnu loader=ld-linux-x86-64.so.2 patchelf_arch=x86_64
      package_sha256=ba4f88f73dbc3ae9055f3c20f4523bfdbaf1ad13ff95e258924f77d20b4fbedf
      patchelf_sha256=ce84f2447fb7a8679e58bc54a20dc2b01b37b5802e12c57eece772a6f14bf3f0
      ;;
    arm64)
      package_arch=arm64 libraries=aarch64-linux-gnu loader=ld-linux-aarch64.so.1 patchelf_arch=aarch64
      package_sha256=01f4330719fd4f65580e16ea5a0527f372fca750e8f588d26deaf09f2d3b1cf4
      patchelf_sha256=ae13e2effe077e829be759182396b931d8f85cfb9cfe9d49385516ea367ef7b2
      ;;
  esac
  command -v dpkg-deb >/dev/null 2>&1 || return 0
  curl -fsSL --retry 3 \
    "https://snapshot.debian.org/archive/debian/20260504T025922Z/pool/main/g/glibc/libc6_2.36-9+deb12u14_${package_arch}.deb" \
    -o libc6.deb
  echo "${package_sha256}  libc6.deb" | sha256sum -c -
  curl -fsSL --retry 3 \
    "https://github.com/NixOS/patchelf/releases/download/0.18.0/patchelf-0.18.0-${patchelf_arch}.tar.gz" \
    -o patchelf.tar.gz
  echo "${patchelf_sha256}  patchelf.tar.gz" | sha256sum -c -
  mkdir -p libc6 patchelf glibc
  dpkg-deb -x libc6.deb libc6
  cp "libc6/lib/${libraries}/"*.so* glibc/
  tar -xzf patchelf.tar.gz -C patchelf ./bin/patchelf
  # patchelf 0.18.0 writes a file that does not start when one call changes both, or changes the interpreter first.
  patchelf/bin/patchelf --set-rpath "$runtime/glibc" "$runtime/node/bin/node"
  patchelf/bin/patchelf --set-interpreter "$runtime/glibc/$loader" "$runtime/node/bin/node"
  rm -rf libc6.deb libc6 patchelf.tar.gz patchelf
}
if [ -f "$runtime/ready" ]; then
  verify_version
  "$runtime/node/bin/node" "$runtime/openclaw/node_modules/openclaw/openclaw.mjs" --version
  # A runtime that was marked ready before a newer glibc was tried, as earlier versions of this installer did, is
  # given one now, under the lock. One that has it already, or whose image lacks the tools to fetch it, is refused
  # as it is; a runtime whose helper loads is left untouched.
  if ! exec_helper_loads; then
    if [ "$platform" != linux-x64-musl ] && [ ! -d "$runtime/glibc" ] &&
      command -v curl >/dev/null 2>&1 && command -v sha256sum >/dev/null 2>&1; then
      cd "$runtime"
      use_newer_glibc
    fi
    verify_exec_helper
  fi
  exit 0
fi

missing=()
for prerequisite in curl tar gzip sha256sum awk; do
  command -v "$prerequisite" >/dev/null 2>&1 || missing+=("$prerequisite")
done
if [ ! -s /etc/ssl/certs/ca-certificates.crt ] && [ ! -s /etc/pki/tls/certs/ca-bundle.crt ]; then
  missing+=(ca-certificates)
fi
if [ "${#missing[@]}" -gt 0 ]; then
  echo "OpenClaw sandbox execution prerequisites missing: ${missing[*]}. Preinstall curl, ca-certificates, tar, gzip, coreutils, gawk." >&2
  install_packages curl ca-certificates tar gzip coreutils gawk
fi
# musl task images are Alpine-based; apk records whether the C++ runtime Node needs is installed.
if [ "$platform" = linux-x64-musl ] && command -v apk >/dev/null 2>&1 && ! apk info -e libstdc++ >/dev/null; then
  install_packages libstdc++
fi
cd "$runtime"
archive="node-v${node_version}-${platform}.tar.gz"
curl -fsSL --retry 3 "${node_dist}/${archive}" -o "$archive"
curl -fsSL --retry 3 "${node_dist}/SHASUMS256.txt" -o SHASUMS256.txt
awk -v archive="$archive" '$2 == archive' SHASUMS256.txt | sha256sum -c -
mkdir -p node
# A root in a user namespace (rootless Podman) cannot take the archive's owner, uid 1000.
tar --no-same-owner -xzf "$archive" --strip-components=1 -C node
if [ "$platform" = linux-x64-musl ] && ! "$runtime/node/bin/node" --version; then
  # Confine the newer C++ runtime to our Node binary, preserving task libraries.
  command -v patchelf >/dev/null 2>&1 || install_packages patchelf
  curl -fsSL --retry 3 \
    'https://dl-cdn.alpinelinux.org/alpine/v3.19/main/x86_64/libstdc++-13.2.1_git20231014-r0.apk' \
    -o libstdc++.apk
  echo '3cf66a7164240ef590106496d3c75f486bac46cba9cf2198c0c3b318c53ad027  libstdc++.apk' | sha256sum -c -
  mkdir -p libstdcpp
  tar -xzf libstdc++.apk -C libstdcpp usr/lib
  patchelf --set-rpath '$ORIGIN/../../libstdcpp/usr/lib' "$runtime/node/bin/node"
fi
"$runtime/node/bin/node" --version
PATH="$runtime/node/bin:$PATH" "$runtime/node/bin/node" \
  "$runtime/node/lib/node_modules/npm/bin/npm-cli.js" install \
  --prefix "$runtime/openclaw" --no-audit --no-fund "openclaw@${openclaw_version}"
"$runtime/node/bin/node" -e \
  'const p=require(process.argv[1]); if(p.version!==process.argv[2])throw Error("OpenClaw version mismatch")' \
  "$runtime/openclaw/node_modules/openclaw/package.json" "$openclaw_version"
"$runtime/node/bin/node" "$runtime/openclaw/node_modules/openclaw/openclaw.mjs" --version
helper_loads=true
exec_helper_loads || helper_loads=false
if [ "$helper_loads" = false ] && [ "$platform" != linux-x64-musl ]; then
  use_newer_glibc
fi
# Written once a newer glibc is in place or cannot be: a download that failed is retried by the next setup.
printf '%s\n' "$openclaw_version" > "$runtime/ready"
[ "$helper_loads" = true ] || verify_exec_helper
