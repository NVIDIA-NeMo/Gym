#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run only in the build sandbox. The task sandbox receives just the finished artifact.
set -euo pipefail
name=$1
repo=$2
commit=$3
root=$4
mkdir -m 700 "$root"
export CI=true GIT_TERMINAL_PROMPT=0
git init -q "$root/source"
cd "$root/source"
git fetch --quiet --no-tags --depth=1 "$repo.git" "$commit"
git checkout --quiet --detach FETCH_HEAD
[[ $(git rev-parse HEAD) == "$commit" ]] || { echo "Git checkout mismatch" >&2; exit 1; }

# Use the checkout's exact package manager, without letting a repository supply an arbitrary npm install spec.
manager=$(node -p 'require("./package.json").packageManager')
manager=${manager%%+*}
if [[ "$name" == opencode ]]; then
    [[ $manager =~ ^bun@[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Expected a Bun pin" >&2; exit 1; }
else
    [[ $manager =~ ^pnpm@[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Expected a pnpm pin" >&2; exit 1; }
fi
npm install --prefix "$root/tools" --no-audit --no-fund "$manager"
export PATH="$root/tools/node_modules/.bin:$PATH"
if [[ "$name" == opencode ]]; then
    [[ $(uname -sm) == "Linux x86_64" ]] && getconf GNU_LIBC_VERSION || {
        echo "OpenCode builds require a Linux x86_64 glibc builder" >&2
        exit 1
    }
    # Only the CLI dependencies are needed. Optional native rebuilds require a host compiler.
    bun install --frozen-lockfile --ignore-scripts
    # The 1.x tree also contains packages/cli, which builds a different executable.
    if [[ -f packages/opencode/script/build.ts ]]; then
        cd packages/opencode
        skip_ui=--skip-embed-web-ui
        target=opencode-linux-x64
    else
        cd packages/cli
        skip_ui=--skip-web-ui
        target=cli-linux-x64
    fi
    version=$(node -p 'require("./package.json").version')
    OPENCODE_VERSION="$version" bun run script/build.ts --single --skip-install "$skip_ui"
    mv "dist/$target/bin/opencode" "$root/artifact"
    actual=$("$root/artifact" --version)
    [[ "$actual" == "$version" || "$actual" == "opencode v$version" ]] || {
        echo "Expected OpenCode $version, got $actual" >&2
        exit 1
    }
else
    version=$(node -p 'require("./package.json").version')
    pnpm install --frozen-lockfile
    # Bundle unpublished workspace dependencies. Plain pnpm pack can resolve them from the registry.
    OPENCLAW_TSDOWN_MAX_OLD_SPACE_MB=12288 node scripts/package-openclaw-for-docker.mjs \
        --allow-unreleased-changelog --output-dir "$root/out"
    mv "$root/out"/openclaw-*.tgz "$root/artifact"
fi
digest=$(sha256sum "$root/artifact")
printf '%s %s\n' "$version" "${digest%% *}" >"$root/receipt"
