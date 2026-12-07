#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Runs one window-RL NOOA episode's worker in its own namespaces (local_sandbox_runner.py).
# Settings:
# - helper scripts are found next to this file, not under /workspace/scripts;
# - NOOA_STAGE_ROOT: the staged-data root is covered and only NOOA_DATA_ROOT (one dir,
#   read-only) is bound back;
# - NOOA_HIDE_PATHS (colon-separated): each existing dir is covered by an empty tmpfs;
# - NOOA_LANDLOCK_RO (colon-separated): more read-only Landlock paths (an interpreter outside /opt);
#   the image paths /workspace/{scripts,agents} and /home/instructions*.txt are not allowed.
# - NOOA_VALIDATOR_ALIAS (default /home/validate_submission.sh, the path NOOA's prompt names): if
#   it exists, this sandbox's validate_submission.sh is bound over it read-only (the image's
#   script needs a grading server the sandbox cannot reach), and it is allowed read-only.
# - with NOOA_SPLIT_QUEUE_DIR, the episode's data dir is written to <queue>/data_dirs/<key>
#   before the sandbox starts; the sandbox sees only <queue>/tasks/<key>, so the GPU worker pool
#   can trust it to show a gpu.run job only this episode's data.
# - NOOA_CPU_LIST (e.g. 20,21,22): the whole sandbox runs under taskset on these CPUs (the
#   episode's CPU slot, cpu_slots.py); no taskset in the image -> unpinned, with a warning.
# - oom_score_adj 500: on memory pressure (a job memory limit or the whole node) the kernel
#   kills agent code before the Gym servers or the trainer.
#
# Give one worker-local task a private PID namespace.
#
# The persistent worker intentionally runs many same-UID tasks in one
# container. Process groups make coordinator-driven cleanup reliable, but they
# do not stop a task from using a broad command such as `pkill -f python` to
# signal the coordinator or a sibling. A private PID namespace removes those
# processes from the task's PID address space, so broad matches cannot signal
# them.
#
# Isolation (all fail closed):
# - NOOA_LLM_SOCKET set: private network namespace; the only route out is
#   127.0.0.1:8000, bridged to the model server.
# - NOOA_TASK_ROOT set (needs NOOA_RUNS_ROOT): private mount namespace in which
#   the runs root (and /workspace/runs) is an empty tmpfs with only this task's
#   run dir bound back at the same path. NOOA_SPLIT_QUEUE_DIR, if set, shows
#   only this task's GPU queue (<queue>/tasks/<key>). /tmp, /dev/shm and HF_HOME
#   are private (the bridge sockets in /tmp are bound back). TORCH_HOME is a
#   private tmpfs with the image's pre-staged files bound back read-only. A nested user
#   namespace locks these mounts, so the task cannot unmount them.
# - NOOA_LANDLOCK=1: Landlock allowlist (landlock_exec.py): the task root, its
#   queue view, /tmp, /dev, HF_HOME, TORCH_HOME writable; system, /opt, repo scripts and
#   NOOA_DATA_ROOT read-only; nothing else. No Landlock -> refuse to run.
set -euo pipefail

if [[ "$#" -eq 0 ]]; then
  echo "Usage: $0 COMMAND [ARG ...]" >&2
  exit 2
fi
self="$(readlink -f "${BASH_SOURCE[0]}")"
here="${self%/*}"  # Gym: helper scripts live next to this file
unshare_bin="${NOOA_UNSHARE_BIN:-/usr/bin/unshare}"
python_bin="${NOOA_ISOLATE_PYTHON:-/opt/nooa-venv/bin/python}"

queue_key() { printf %s "$1" | sha256sum | cut -c1-16; }

# Runs as namespace root in the new mount namespace (propagation private).
hide_other_runs() {
  local runs="$NOOA_RUNS_ROOT" task="$NOOA_TASK_ROOT" queue="${NOOA_SPLIT_QUEUE_DIR:-}"
  local stage=/dev/shm/.nooa-stage cwd="$PWD" sock rel
  cd /
  # Stage what stays visible on a private tmpfs, then cover the shared trees.
  mount -t tmpfs -o mode=1777 nooa-shm /dev/shm
  mkdir -p "$stage/task" "$stage/queue" "$stage/tmp"
  mount --bind "$task" "$stage/task"
  [[ -z "$queue" ]] || mount --bind "$queue/tasks/$(queue_key "$task")" "$stage/queue"
  # Gym: keep only this episode's data dir of the staged-data root.
  local data="${NOOA_DATA_ROOT:-}" stage_root="${NOOA_STAGE_ROOT:-}"
  if [[ -n "$stage_root" ]]; then
    mkdir -p "$stage/data"
    mount --bind "$data" "$stage/data"
  fi
  mount -t tmpfs -o mode=1777 nooa-tmp "$stage/tmp"
  for sock in "${NOOA_LLM_SOCKET:-}" "${NOOA_OSB_SOCKET:-}"; do
    [[ "$sock" == /tmp/* && -S "$sock" ]] || continue
    rel="${sock#/tmp/}"
    mkdir -p "$(dirname "$stage/tmp/$rel")"
    : >"$stage/tmp/$rel"
    mount --bind "$sock" "$stage/tmp/$rel"
  done
  mount -t tmpfs -o mode=755,size=16m nooa-hidden "$runs"
  mkdir -p "$task"
  mount --move "$stage/task" "$task"
  if [[ -n "$queue" ]]; then
    mkdir -p "$queue"
    mount --move "$stage/queue" "$queue"
  fi
  [[ ! -d /workspace/runs ]] || mount -t tmpfs -o mode=755,size=1m nooa-hidden /workspace/runs
  if [[ -n "$stage_root" ]]; then
    mount -t tmpfs -o mode=755,size=1m nooa-hidden "$stage_root"
    mkdir -p "$data"
    mount --move "$stage/data" "$data"
    # Read-only: staged files are hard links to the shared public bank.
    mount -o remount,bind,ro "$data"
  fi
  local hide
  IFS=: read -r -a hide <<<"${NOOA_HIDE_PATHS:-}"
  for path in "${hide[@]}"; do
    [[ -z "$path" || ! -d "$path" ]] || mount -t tmpfs -o mode=755,size=1m nooa-hidden "$path"
  done
  mount --move "$stage/tmp" /tmp
  # TORCH_HOME (the image sets one with pre-staged weights): a private tmpfs, with each
  # pre-staged file bound back read-only at its path. Writable, nothing shared with siblings.
  local torch="${TORCH_HOME:-}" file
  if [[ -n "$torch" && -d "$torch" ]]; then
    mkdir -p "$stage/torch"
    mount --bind "$torch" "$stage/torch"
    mount -t tmpfs -o mode=755 nooa-torch "$torch"
    while IFS= read -r file; do
      mkdir -p "$(dirname "$torch/$file")"
      : >"$torch/$file"
      mount --bind "$stage/torch/$file" "$torch/$file"
      mount -o remount,bind,ro "$torch/$file"
    done < <(cd "$stage/torch" && find . -type f)
    umount "$stage/torch"
  fi
  rm -rf "$stage"
  [[ -z "${HF_HOME:-}" || ! -d "$HF_HOME" ]] || mount -t tmpfs -o mode=755 nooa-hf "$HF_HOME"
  local validator_alias="${NOOA_VALIDATOR_ALIAS:-/home/validate_submission.sh}"  # Gym
  if [[ -f "$validator_alias" ]]; then
    mount --bind "$here/validate_submission.sh" "$validator_alias"
    mount -o remount,bind,ro "$validator_alias"
  fi
  [[ "${TMPDIR:-}" != /tmp/* ]] || mkdir -p "$TMPDIR"
  mkdir -p /tmp/home
  cd "$cwd" 2>/dev/null || cd /
}

case "${NOOA_ISOLATE_STAGE:-}" in
  "")
    if [[ "${NOOA_TASK_PID_NAMESPACE_ACTIVE:-0}" == "1" ]]; then
      exec "$@"
    fi
    [[ -x "$unshare_bin" ]] || {
      echo "Task PID isolation required, but unshare is unavailable: $unshare_bin" >&2
      exit 125
    }
    # --map-root-user maps namespace-local root to the calling UID, so durable
    # output files remain owned by the calling user. Some container runtimes
    # reject a nested /proc mount; the inherited procfs can
    # still list outer processes (Landlock denies their /proc/<pid>/root etc.).
    # --kill-child tears down PID 1 and every descendant on termination.
    ns_args=(--user --map-root-user --pid --fork --kill-child=KILL)
    [[ -z "${NOOA_LLM_SOCKET:-}" ]] || ns_args+=(--net)
    env_args=()
    if [[ -n "${NOOA_TASK_ROOT:-}" ]]; then
      : "${NOOA_RUNS_ROOT:?NOOA_RUNS_ROOT is required with NOOA_TASK_ROOT}"
      task="$(readlink -f "$NOOA_TASK_ROOT")" runs="$(readlink -f "$NOOA_RUNS_ROOT")"
      [[ "$task" == "$runs"/?* && -d "$task" ]] || {
        echo "Task root must be a directory under the runs root: $task" >&2
        exit 125
      }
      env_args=(NOOA_TASK_ROOT="$task" NOOA_RUNS_ROOT="$runs")
      if [[ -n "${NOOA_STAGE_ROOT:-}" ]]; then
        # Gym: the data dir must be a directory under the staged-data root.
        stage_root="$(readlink -f "$NOOA_STAGE_ROOT")" data="$(readlink -f "${NOOA_DATA_ROOT:?NOOA_DATA_ROOT is required with NOOA_STAGE_ROOT}")"
        [[ "$data" == "$stage_root"/?* && -d "$data" ]] || {
          echo "Data dir must be a directory under the stage root: $data" >&2
          exit 125
        }
        env_args+=(NOOA_STAGE_ROOT="$stage_root" NOOA_DATA_ROOT="$data")
      fi
      if [[ -n "${NOOA_SPLIT_QUEUE_DIR:-}" ]]; then
        queue="$(readlink -f "$NOOA_SPLIT_QUEUE_DIR")"
        mkdir -p "$queue/tasks/$(queue_key "$task")"
        if [[ -n "${NOOA_DATA_ROOT:-}" ]]; then  # Gym: see the header
          mkdir -p "$queue/data_dirs"
          printf '%s\n' "$(readlink -f "$NOOA_DATA_ROOT")" >"$queue/data_dirs/.$(queue_key "$task").tmp"
          mv -f "$queue/data_dirs/.$(queue_key "$task").tmp" "$queue/data_dirs/$(queue_key "$task")"
        fi
        env_args+=(NOOA_SPLIT_QUEUE_DIR="$queue")
      fi
      ns_args+=(--mount)
    fi
    echo 500 >/proc/self/oom_score_adj 2>/dev/null || echo "could not raise oom_score_adj" >&2  # Gym
    pin=()  # Gym: the episode's CPU slot, inherited by every process in the sandbox
    if [[ -n "${NOOA_CPU_LIST:-}" ]]; then
      if command -v taskset >/dev/null; then
        pin=(taskset --cpu-list "$NOOA_CPU_LIST")
      else
        echo "taskset not found; running unpinned" >&2
      fi
    fi
    exec "${pin[@]}" "$unshare_bin" "${ns_args[@]}" /usr/bin/env NOOA_TASK_PID_NAMESPACE_ACTIVE=1 \
      NOOA_ISOLATE_STAGE=setup "${env_args[@]}" /bin/bash "$self" "$@"
    ;;
  setup)
    # The bridge needs the user namespace that owns the network namespace (to bring lo up),
    # so it starts here; its server stays outside the nested namespace below.
    bridge=() lock=()
    if [[ -n "${NOOA_LLM_SOCKET:-}" ]]; then
      bridge=("$python_bin" "$here/net_bridge.py" task "$NOOA_LLM_SOCKET" 8000 --)
    fi
    if [[ -n "${NOOA_TASK_ROOT:-}" ]]; then
      hide_other_runs
      # A nested user namespace locks the mounts above.
      lock=("$unshare_bin" --user --map-root-user --mount)
    fi
    exec "${bridge[@]}" "${lock[@]}" /usr/bin/env NOOA_ISOLATE_STAGE=run \
      ${NOOA_TASK_ROOT:+HOME=/tmp/home} /bin/bash "$self" "$@"
    ;;
  run)
    landlock=()
    if [[ "${NOOA_LANDLOCK:-0}" == "1" ]]; then
      landlock=("$python_bin" -I "$here/landlock_exec.py" --rw /tmp --rw /dev)
      validator_alias="${NOOA_VALIDATOR_ALIAS:-/home/validate_submission.sh}"
      [[ -f "$validator_alias" ]] || validator_alias=""
      for path in /usr /lib /lib32 /lib64 /bin /sbin /etc /opt /proc /sys /run \
                  "$here" "${NOOA_DATA_ROOT:-}" "$validator_alias"; do
        [[ -z "$path" ]] || landlock+=(--ro "$path")
      done
      IFS=: read -r -a extra_ro <<<"${NOOA_LANDLOCK_RO:-}"  # Gym
      for path in "${extra_ro[@]}"; do
        [[ -z "$path" ]] || landlock+=(--ro "$path")
      done
      for path in "${NOOA_TASK_ROOT:-}" "${NOOA_SPLIT_QUEUE_DIR:-}" "${HF_HOME:-}"; do
        [[ -z "$path" ]] || landlock+=(--rw "$path")
      done
      # TORCH_HOME is private (writable) only in the task's mount namespace; else read-only.
      [[ -z "${TORCH_HOME:-}" ]] || landlock+=("$([[ -n "${NOOA_TASK_ROOT:-}" ]] && echo --rw || echo --ro)" "$TORCH_HOME")
      landlock+=(--)
    fi
    exec /usr/bin/env -u NOOA_ISOLATE_STAGE "${landlock[@]}" "$@"
    ;;
  *)
    echo "Unknown NOOA_ISOLATE_STAGE" >&2
    exit 2
    ;;
esac
