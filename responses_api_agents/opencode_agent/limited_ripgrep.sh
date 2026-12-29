#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The `rg` that OpenCode's grep and glob tools run in a sandbox session (search_timeout_seconds). It runs the sandbox's
# own rg and stops it at the limit in the `seconds` file beside this script. OpenCode itself waits for rg without one.
directory=$(cd -- "${BASH_SOURCE[0]%/*}" && pwd) || exit 2
seconds=$(<"$directory/seconds") || exit 2

# The rg OpenCode would run: the first other one on PATH, else the one in its cache.
IFS=: read -r -a entries <<<"$PATH"
rg=${XDG_CACHE_HOME:-$HOME/.cache}/opencode/bin/rg
for entry in "${entries[@]}"; do
  if [ "$entry" != "$directory" ] && [ -f "$entry/rg" ] && [ -x "$entry/rg" ]; then
    rg=$entry/rg
    break
  fi
done

# A search stuck in the kernel, as on a mount that stopped answering, survives SIGKILL and keeps its files open. It
# gets pipes of its own, so that OpenCode's output still closes when this script ends.
pipes=$directory/search.$$
mkdir -- "$pipes" && mkfifo -- "$pipes/out" "$pipes/err" "$pipes/state" "$pipes/open" || exit 2
stop() {
  disown -a  # bash would report each killed job on stderr
  kill -KILL "$search" "$waiter" "$out" "$err" 2>/dev/null
  rm -rf -- "$pipes"
}
trap 'stop; exit 143' TERM INT HUP
# The background jobs below keep fd 5 open and never write to it. Fd 6 ends when the last of them does, which is after
# rg has ended and all its output has been passed on, also the output of a process that rg left behind.
exec 3<&0 4<>"$pipes/state" 5<>"$pipes/open" 6<"$pipes/open"
cat <"$pipes/out" 3<&- 4<&- 6<&- &
out=$!
cat <"$pipes/err" >&2 3<&- 4<&- 6<&- &
err=$!
{
  "$rg" "$@" <&3 >"$pipes/out" 2>"$pipes/err" 3<&- 4<&- 5<&- 6<&- &
  echo "$!" >&4
  wait "$!"
  echo "$?" >&4
} </dev/null >/dev/null 2>&1 &
waiter=$!
exec 5<&-
read -r search <&4
read -r -t "$seconds" <&6
if [ "$?" -le 128 ]; then  # above 128 is the time limit
  read -r status <&4
  rm -rf -- "$pipes"
  exit "$status"
fi
stop
# Neither 1 nor 2: OpenCode reads those as "no matches" and "some paths were unreadable".
echo "Search stopped after $seconds seconds without finishing. Search a smaller directory." >&2
exit 124
